"""Offline QLoRA fine-tuning & routing evaluation on MARKET_AI/data/zena_routing.jsonl.

Designed to run inside the isolated Python 3.12 ROCm environment
(``C:\\AI\\venvs\\unsloth_exp\\Scripts\\python.exe``) strictly offline once
``unsloth/gemma-4-E2B-it`` has been cached into ``C:\\AI\\Models\\.hf_cache``.

Zero LGPL-3.0 code is embedded or copied here. All model weights and adapter
artifacts stay outside git repositories under ``C:\\AI\\Models``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import importlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_DATASET_PATH = Path(
    r"c:\Users\dvdze\Desktop\GitHub\GeoHab\MARKET_AI\data\zena_routing.jsonl"
)
DEFAULT_HF_HOME = Path(r"C:\AI\Models\.hf_cache")
DEFAULT_ADAPTER_DIR = Path(r"C:\AI\Models\adapters\gemma4_e2b_zena_routing")
DEFAULT_REPORT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_ID = "unsloth/gemma-4-E2B-it"

ALLOWED_ROUTES = ("deterministic", "fast_path", "generate")
ALLOWED_INTENTS = ("QUANT_LOOKUP", "RESEARCH_CONSENSUS", "MARKET_ANALYSIS", "GENERAL_CHAT", None)

ROUTING_SYSTEM_PROMPT = (
    "You are MARKET_AI's Zena query router. Classify the user's question into one JSON object "
    'with exactly two keys: "route" and "intent".\n'
    'Allowed "route" values:\n'
    '- "deterministic": tier-0 math, portfolio P&L/VaR/next events, data freshness, price or 5d band lookup (intent MUST be null)\n'
    '- "fast_path": ticker-specific quantitative lookup or research consensus brief\n'
    '- "generate": broad macro/market commentary, multi-ticker/open-ended analysis, or general chat\n'
    'Allowed "intent" values:\n'
    '- null (required when route is "deterministic")\n'
    '- "QUANT_LOOKUP" (stops, volatility regime, 13F institutional holdings, quantitative metrics)\n'
    '- "RESEARCH_CONSENSUS" (buy/sell consensus, analyst research, ticker health)\n'
    '- "MARKET_ANALYSIS" (macro market regime, breadth, market direction, opportunities)\n'
    '- "GENERAL_CHAT" (greetings, conversational/open-ended chat, non-ticker queries)\n'
    "Output ONLY valid minified JSON with no markdown or extra text."
)


def run_preflight_probe() -> dict[str, Any]:
    """Probe PyTorch/ROCm GPU, Triton, bitsandbytes, and unsloth availability."""
    import torch

    diag: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "torch_version": torch.__version__,
        "torch_hip_version": getattr(torch.version, "hip", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_total_memory_mb": (
            int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            if torch.cuda.is_available()
            else 0
        ),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        diag["gcn_arch_name"] = getattr(props, "gcnArchName", None)

    for pkg in ("transformers", "peft", "accelerate", "datasets", "bitsandbytes", "trl", "triton"):
        try:
            mod = importlib.import_module(pkg)
            diag[f"{pkg}_version"] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            diag[f"{pkg}_version"] = f"error: {type(exc).__name__}: {exc}"

    # Probe unsloth in an isolated child process so partial import patches never
    # mutate transformers/peft inside this training process.
    probe_code = (
        "import os, sys\n"
        "try:\n"
        "    import unsloth\n"
        "    print('OK:' + str(getattr(unsloth, '__version__', 'installed')))\n"
        "except Exception as exc:\n"
        "    print('ERR:' + type(exc).__name__ + ': ' + str(exc))\n"
        "sys.stdout.flush(); sys.stderr.flush(); os._exit(0)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    probe_lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    ok_line = next((ln for ln in probe_lines if ln.startswith("OK:")), None)
    err_line = next((ln for ln in probe_lines if ln.startswith("ERR:")), None)
    if ok_line:
        diag["unsloth_available"] = True
        diag["unsloth_version"] = ok_line[3:]
        diag["unsloth_error"] = None
    else:
        diag["unsloth_available"] = False
        diag["unsloth_version"] = None
        diag["unsloth_error"] = (
            err_line[4:]
            if err_line
            else f"subprocess_rc={proc.returncode}: {(proc.stderr or '').strip()[-400:]}"
        )

    return diag


def load_routing_rows(dataset_path: Path) -> list[dict[str, Any]]:
    """Load JSONL records from zena_routing.jsonl."""
    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            obj["_row_index"] = idx
            rows.append(obj)
    return rows


def build_group_stratified_split(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Create a deterministic 28-train / 8-eval split with zero question leakage.

    Groups identical normalized questions together so duplicate queries never appear
    in both train and held-out splits, while stratifying across all 5 (route, intent)
    classes.
    """
    # Target held-out quotas per (route, intent) stratum summing to 8 (for n=36 -> 28/8)
    target_eval_quotas: dict[tuple[str, str | None], int] = {
        ("deterministic", None): 2,
        ("generate", "MARKET_ANALYSIS"): 2,
        ("fast_path", "QUANT_LOOKUP"): 2,
        ("generate", "GENERAL_CHAT"): 1,
        ("fast_path", "RESEARCH_CONSENSUS"): 1,
    }

    rng = random.Random(seed)
    by_stratum_groups: dict[tuple[str, str | None], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        stratum = (row["route"], row["intent"])
        q_norm = " ".join(str(row["question"]).strip().lower().split())
        by_stratum_groups[stratum][q_norm].append(row)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for stratum, groups in sorted(
        by_stratum_groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))
    ):
        quota = target_eval_quotas.get(stratum, 1)
        # Prefer singleton question groups for held-out so eval preserves exact row quota (8)
        singletons = [q for q, grp in sorted(groups.items()) if len(grp) == 1]
        multi = [q for q, grp in sorted(groups.items()) if len(grp) > 1]
        rng.shuffle(singletons)
        chosen_eval_qs: set[str] = set()
        for q in singletons:
            if len(chosen_eval_qs) >= quota:
                break
            chosen_eval_qs.add(q)
        if len(chosen_eval_qs) < quota:
            rng.shuffle(multi)
            for q in multi:
                if len(chosen_eval_qs) >= quota:
                    break
                chosen_eval_qs.add(q)

        for q, grp in sorted(groups.items()):
            if q in chosen_eval_qs:
                eval_rows.extend(grp)
            else:
                train_rows.extend(grp)

    train_rows.sort(key=lambda r: r["_row_index"])
    eval_rows.sort(key=lambda r: r["_row_index"])

    train_qs = {" ".join(r["question"].strip().lower().split()) for r in train_rows}
    eval_qs = {" ".join(r["question"].strip().lower().split()) for r in eval_rows}
    overlap = sorted(train_qs & eval_qs)
    if overlap:
        raise RuntimeError(f"Question leakage detected across split: {overlap}")

    split_meta = {
        "seed": seed,
        "total_rows": len(rows),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "unique_train_questions": len(train_qs),
        "unique_eval_questions": len(eval_qs),
        "question_overlap_count": len(overlap),
        "train_stratum_counts": {
            f"{k[0]}|{k[1]}": v
            for k, v in sorted(
                Counter((r["route"], r["intent"]) for r in train_rows).items(),
                key=lambda x: str(x[0]),
            )
        },
        "eval_stratum_counts": {
            f"{k[0]}|{k[1]}": v
            for k, v in sorted(
                Counter((r["route"], r["intent"]) for r in eval_rows).items(),
                key=lambda x: str(x[0]),
            )
        },
        "statistical_limit_note": (
            "Dataset has n=36 total rows (27 unique questions). Held-out n_eval=8 represents 1-2 examples "
            "per stratum (12.5% per sample), so accuracy/F1 are proof-of-concept indicators on zena_routing.jsonl "
            "and must not be overclaimed as broad out-of-distribution generalization."
        ),
    }
    return train_rows, eval_rows, split_meta


def format_user_prompt(row: dict[str, Any]) -> str:
    """Format routing input prompt from a zena_routing.jsonl row."""
    return f"{ROUTING_SYSTEM_PROMPT}\n\nQuestion: {row['question']}"


def format_target_json(row: dict[str, Any]) -> str:
    """Canonical target JSON string for supervised fine-tuning."""
    return json.dumps({"route": row["route"], "intent": row["intent"]}, ensure_ascii=False)


def parse_predicted_json(raw_text: str) -> dict[str, Any]:
    """Extract {route, intent} JSON from model generation output."""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    match = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not match:
        return {"valid_json": False, "route": None, "intent": "__INVALID__", "raw": raw_text}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"valid_json": False, "route": None, "intent": "__INVALID__", "raw": raw_text}
    if not isinstance(obj, dict) or "route" not in obj:
        return {"valid_json": False, "route": None, "intent": "__INVALID__", "raw": raw_text}
    route = obj.get("route")
    intent = obj.get("intent", None)
    return {
        "valid_json": True,
        "route": route,
        "intent": intent,
        "raw": raw_text,
    }


def compute_macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    """Compute unweighted macro-F1 across *labels* without external dependencies."""
    f1_scores: list[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0


def evaluate_model(
    model: Any,
    tokenizer: Any,
    eval_rows: list[dict[str, Any]],
    *,
    max_new_tokens: int = 48,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run deterministic greedy inference over held-out examples and score accuracy."""
    import torch

    model.eval()
    predictions: list[dict[str, Any]] = []
    route_confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    intent_confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    y_true_route: list[str] = []
    y_pred_route: list[str] = []
    y_true_intent: list[str] = []
    y_pred_intent: list[str] = []

    t_eval_start = time.perf_counter()
    for row in eval_rows:
        prompt_msgs = [{"role": "user", "content": format_user_prompt(row)}]
        prompt_str = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
        prompt_len = int(inputs["input_ids"].shape[1])

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        gen_ids = out_ids[0][prompt_len:]
        raw_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        parsed = parse_predicted_json(raw_out)

        true_route = row["route"]
        true_intent = row["intent"]
        pred_route = parsed["route"]
        pred_intent = parsed["intent"]

        route_ok = pred_route == true_route
        intent_ok = pred_intent == true_intent
        joint_ok = bool(parsed["valid_json"] and route_ok and intent_ok)

        true_intent_lbl = str(true_intent) if true_intent is not None else "null"
        pred_intent_lbl = str(pred_intent) if pred_intent is not None else "null"
        pred_route_lbl = str(pred_route) if pred_route is not None else "INVALID"

        y_true_route.append(true_route)
        y_pred_route.append(pred_route_lbl)
        y_true_intent.append(true_intent_lbl)
        y_pred_intent.append(pred_intent_lbl)

        route_confusion[true_route][pred_route_lbl] += 1
        intent_confusion[true_intent_lbl][pred_intent_lbl] += 1

        predictions.append(
            {
                "row_index": row["_row_index"],
                "question": row["question"],
                "true_route": true_route,
                "true_intent": true_intent,
                "pred_route": pred_route,
                "pred_intent": pred_intent,
                "valid_json": parsed["valid_json"],
                "route_correct": route_ok,
                "intent_correct": intent_ok,
                "joint_correct": joint_ok,
                "raw_output": raw_out,
            }
        )

    eval_wall_s = round(time.perf_counter() - t_eval_start, 3)
    n = len(eval_rows)
    route_acc = round(sum(1 for p in predictions if p["route_correct"]) / n, 4) if n else 0.0
    intent_acc = round(sum(1 for p in predictions if p["intent_correct"]) / n, 4) if n else 0.0
    joint_acc = round(sum(1 for p in predictions if p["joint_correct"]) / n, 4) if n else 0.0
    json_rate = round(sum(1 for p in predictions if p["valid_json"]) / n, 4) if n else 0.0

    route_macro_f1 = compute_macro_f1(y_true_route, y_pred_route, sorted(set(y_true_route)))
    intent_macro_f1 = compute_macro_f1(y_true_intent, y_pred_intent, sorted(set(y_true_intent)))

    return {
        "n_eval": n,
        "eval_wall_s": eval_wall_s,
        "valid_json_rate": json_rate,
        "route_accuracy": route_acc,
        "intent_accuracy": intent_acc,
        "joint_exact_match": joint_acc,
        "route_macro_f1": route_macro_f1,
        "intent_macro_f1": intent_macro_f1,
        "route_confusion": {k: dict(v) for k, v in sorted(route_confusion.items())},
        "intent_confusion": {k: dict(v) for k, v in sorted(intent_confusion.items())},
        "predictions": predictions,
    }


def build_tokenized_train_dataset(rows: list[dict[str, Any]], tokenizer: Any) -> Any:
    """Build completion-masked tokenized SFT records (prompt tokens masked with -100)."""
    from datasets import Dataset

    items: list[dict[str, list[int]]] = []
    for row in rows:
        user_msg = {"role": "user", "content": format_user_prompt(row)}
        asst_msg = {"role": "assistant", "content": format_target_json(row)}

        prompt_text = tokenizer.apply_chat_template(
            [user_msg], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            [user_msg, asst_msg], tokenize=False, add_generation_prompt=False
        )

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if len(full_ids) <= len(prompt_ids):
            raise ValueError(f"Expected full sequence > prompt length for row {row['_row_index']}")

        labels = ([-100] * len(prompt_ids)) + full_ids[len(prompt_ids) :]
        items.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )

    return Dataset.from_list(items)


class CompletionDataCollator:
    """Pad variable-length input_ids/attention_mask/labels cleanly with -100 for label padding."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def write_markdown_report(summary: dict[str, Any], out_md: Path) -> None:
    """Render concise Markdown summary report (no weights or LGPL code)."""
    pre = summary["preflight"]
    split = summary["split"]
    tr = summary["training"]
    base_ev = summary["eval_zero_shot_base"]
    ft_ev = summary["eval_finetuned_qlora"]

    lines = [
        "# Zena Routing QLoRA Experiment (`gemma-4-E2B-it`)",
        "",
        "## 1. Environment & Pre-Flight Probe",
        f"- **Backend Used:** `{summary['backend']}` (`{summary['precision']}`)",
        f"- **Base Model:** `{summary['model_id']}` (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)",
        f"- **PyTorch / ROCm:** `torch=={pre['torch_version']}`, `hip={pre['torch_hip_version']}`, GPU=`{pre['device_name']}` (`{pre.get('gcn_arch_name')}`, `{pre['device_total_memory_mb']} MB`)",
        f"- **Packages:** `transformers=={pre['transformers_version']}`, `peft=={pre['peft_version']}`, `bitsandbytes=={pre['bitsandbytes_version']}`, `triton=={pre['triton_version']}`",
        f"- **Unsloth Pre-Flight Diagnostic:** `unsloth_available={pre['unsloth_available']}` (`{pre['unsloth_error']}`)",
        "",
        "## 2. Dataset Split & Statistical Limits",
        f"- **Dataset:** `MARKET_AI/data/zena_routing.jsonl` (`{split['total_rows']}` rows, `{split['unique_train_questions'] + split['unique_eval_questions']}` unique questions)",
        f"- **Split:** `{split['train_rows']}` train / `{split['eval_rows']}` held-out (`seed={split['seed']}`, `question_overlap_count={split['question_overlap_count']}`)",
        f"- **Train strata:** `{json.dumps(split['train_stratum_counts'])}`",
        f"- **Held-out strata:** `{json.dumps(split['eval_stratum_counts'])}`",
        f"- **Statistical Caveat:** {split['statistical_limit_note']}",
        "",
        "## 3. Offline QLoRA Training Summary",
        f"- **LoRA Config:** `r={tr['lora_r']}`, `alpha={tr['lora_alpha']}`, `trainable_params={tr['trainable_params']:,}` (`{tr['trainable_pct']:.4f}%` of `{tr['total_params']:,}`)",
        f"- **Steps / Epochs:** `{tr['total_steps']}` optimizer steps (`{tr['num_train_epochs']}` epochs, effective batch `{tr['effective_batch_size']}`, `lr={tr['learning_rate']}`)",
        f"- **Training Loss:** initial step `{tr['initial_loss']}` -> final step `{tr['final_step_loss']}` (trainer `train_loss={tr['trainer_train_loss']}`)",
        f"- **Training Wall Time:** `{tr['train_wall_s']} s`",
        f"- **Adapter Artifact Dir:** `{summary['adapter_dir']}`",
        "",
        "## 4. Held-Out Evaluation (`n_eval=8`, Offline Greedy Decoding)",
        "",
        "| Metric | Base Zero-Shot | Fine-Tuned QLoRA | Delta |",
        "|---|---:|---:|---:|",
        f"| Valid JSON Rate | {base_ev['valid_json_rate']:.2%} | {ft_ev['valid_json_rate']:.2%} | {ft_ev['valid_json_rate'] - base_ev['valid_json_rate']:+.2%} |",
        f"| Route Accuracy | {base_ev['route_accuracy']:.2%} | {ft_ev['route_accuracy']:.2%} | {ft_ev['route_accuracy'] - base_ev['route_accuracy']:+.2%} |",
        f"| Intent Accuracy | {base_ev['intent_accuracy']:.2%} | {ft_ev['intent_accuracy']:.2%} | {ft_ev['intent_accuracy'] - base_ev['intent_accuracy']:+.2%} |",
        f"| Joint Exact Match | {base_ev['joint_exact_match']:.2%} | {ft_ev['joint_exact_match']:.2%} | {ft_ev['joint_exact_match'] - base_ev['joint_exact_match']:+.2%} |",
        f"| Route Macro-F1 | {base_ev['route_macro_f1']:.4f} | {ft_ev['route_macro_f1']:.4f} | {ft_ev['route_macro_f1'] - base_ev['route_macro_f1']:+.4f} |",
        f"| Intent Macro-F1 | {base_ev['intent_macro_f1']:.4f} | {ft_ev['intent_macro_f1']:.4f} | {ft_ev['intent_macro_f1'] - base_ev['intent_macro_f1']:+.4f} |",
        "",
        "### Held-Out Sample Predictions (Fine-Tuned QLoRA)",
        "",
        "| # | Question | Expected `(route, intent)` | Predicted `(route, intent)` | Exact |",
        "|---:|---|---|---|:---:|",
    ]
    for p in ft_ev["predictions"]:
        exp_lbl = f"({p['true_route']}, {p['true_intent']})"
        got_lbl = f"({p['pred_route']}, {p['pred_intent']})"
        q_short = p["question"].replace("|", "/")[:55]
        mark = "PASS" if p["joint_correct"] else "FAIL"
        lines.append(f"| {p['row_index']} | {q_short} | `{exp_lbl}` | `{got_lbl}` | {mark} |")

    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline QLoRA experiment on zena_routing.jsonl")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    args = parser.parse_args(argv)

    # Enforce strict offline execution before importing transformers/hf_hub
    os.environ["HF_HOME"] = str(args.hf_home)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

    preflight = run_preflight_probe()
    print("[preflight]", json.dumps(preflight, indent=2), flush=True)

    if not preflight["cuda_available"]:
        raise RuntimeError("Expected ROCm/CUDA GPU device to be available in unsloth_exp.")

    import math

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )

    exit_code = 0
    model = None
    train_ds = None
    try:
        torch.manual_seed(args.seed)

        rows = load_routing_rows(args.dataset)
        train_rows, eval_rows, split_meta = build_group_stratified_split(rows, seed=args.seed)
        print(
            f"[split] train={len(train_rows)} eval={len(eval_rows)} overlap={split_meta['question_overlap_count']}",
            flush=True,
        )

        t_load0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            local_files_only=True,
            quantization_config=bnb_cfg,
            device_map={"": 0},
        )
        load_wall_s = round(time.perf_counter() - t_load0, 3)
        print(f"[model] loaded {type(model).__name__} in {load_wall_s}s", flush=True)

        print("[eval-base] evaluating zero-shot base model on held-out split...", flush=True)
        eval_base = evaluate_model(model, tokenizer, eval_rows)
        print(
            f"[eval-base] route_acc={eval_base['route_accuracy']} intent_acc={eval_base['intent_accuracy']} joint={eval_base['joint_exact_match']}",
            flush=True,
        )

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            # Target language_model linear projections explicitly to avoid vision_tower Gemma4ClippableLinear wrappers
            target_modules=r".*language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        trainable_params, total_params = model.get_nb_trainable_parameters()
        trainable_pct = round(100.0 * trainable_params / total_params, 4) if total_params else 0.0
        print(
            f"[lora] trainable={trainable_params:,} / {total_params:,} ({trainable_pct}%)",
            flush=True,
        )

        train_ds = build_tokenized_train_dataset(train_rows, tokenizer)
        collator = CompletionDataCollator(pad_token_id=tokenizer.pad_token_id)
        loader = DataLoader(
            list(train_ds),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collator,
            generator=torch.Generator().manual_seed(args.seed),
        )

        args.adapter_dir.mkdir(parents=True, exist_ok=True)
        steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
        total_steps = steps_per_epoch * args.epochs

        trainable_param_list = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_param_list, lr=args.lr, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=min(3, total_steps), num_training_steps=total_steps
        )

        t_train0 = time.perf_counter()
        loss_curve: list[dict[str, Any]] = []
        global_step = 0
        running_loss_sum = 0.0
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for epoch_idx in range(args.epochs):
            accum_loss = 0.0
            accum_count = 0
            for batch_idx, batch in enumerate(loader):
                batch_gpu = {k: v.to("cuda") for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(**batch_gpu)
                    loss = outputs.loss
                scaled_loss = loss / args.grad_accum
                scaled_loss.backward()
                accum_loss += float(loss.detach())
                accum_count += 1

                is_step_boundary = (accum_count == args.grad_accum) or (
                    batch_idx + 1 == len(loader)
                )
                if is_step_boundary:
                    torch.nn.utils.clip_grad_norm_(trainable_param_list, max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    step_loss = accum_loss / accum_count
                    running_loss_sum += step_loss
                    cur_lr = float(scheduler.get_last_lr()[0])
                    epoch_prog = round(epoch_idx + (batch_idx + 1) / len(loader), 4)
                    loss_curve.append(
                        {
                            "step": global_step,
                            "epoch": epoch_prog,
                            "loss": round(step_loss, 6),
                            "learning_rate": cur_lr,
                        }
                    )
                    print(
                        f"[step {global_step:02d}/{total_steps:02d}] epoch={epoch_prog:.2f} loss={step_loss:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )
                    accum_loss = 0.0
                    accum_count = 0

        train_wall_s = round(time.perf_counter() - t_train0, 3)
        avg_train_loss = round(running_loss_sum / global_step, 6) if global_step else 0.0

        model.save_pretrained(str(args.adapter_dir))
        tokenizer.save_pretrained(str(args.adapter_dir))

        print(
            f"[train] done in {train_wall_s}s; steps={global_step}; final_step_loss={loss_curve[-1]['loss'] if loss_curve else None}",
            flush=True,
        )

        print("[eval-ft] evaluating fine-tuned QLoRA adapter on held-out split...", flush=True)
        eval_ft = evaluate_model(model, tokenizer, eval_rows)
        print(
            f"[eval-ft] route_acc={eval_ft['route_accuracy']} intent_acc={eval_ft['intent_accuracy']} joint={eval_ft['joint_exact_match']}",
            flush=True,
        )

        adapter_files = sorted(p.name for p in args.adapter_dir.iterdir() if p.is_file())
        summary: dict[str, Any] = {
            "experiment": "M9_R4_zena_routing_qlora",
            "model_id": args.model_id,
            "backend": "peft_transformers_bnb_4bit_rocm_fallback",
            "precision": "4bit_nf4_bf16_compute",
            "offline_enforced": {
                "HF_HOME": str(args.hf_home),
                "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
                "local_files_only": True,
            },
            "preflight": preflight,
            "split": split_meta,
            "training": {
                "load_wall_s": load_wall_s,
                "train_wall_s": train_wall_s,
                "num_train_epochs": args.epochs,
                "per_device_train_batch_size": args.batch_size,
                "gradient_accumulation_steps": args.grad_accum,
                "effective_batch_size": args.batch_size * args.grad_accum,
                "learning_rate": args.lr,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "target_modules": lora_cfg.target_modules,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "trainable_pct": trainable_pct,
                "total_steps": global_step,
                "trainer_train_loss": avg_train_loss,
                "initial_loss": loss_curve[0]["loss"] if loss_curve else None,
                "final_step_loss": loss_curve[-1]["loss"] if loss_curve else None,
                "loss_curve": loss_curve,
            },
            "adapter_dir": str(args.adapter_dir),
            "adapter_files": adapter_files,
            "eval_zero_shot_base": eval_base,
            "eval_finetuned_qlora": eval_ft,
        }

        eval_metrics_path = args.adapter_dir / "eval_metrics.json"
        eval_metrics_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        args.report_dir.mkdir(parents=True, exist_ok=True)
        report_json_path = args.report_dir / "zena_routing_qlora_report.json"
        report_md_path = args.report_dir / "zena_routing_qlora_report.md"
        report_json_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        write_markdown_report(summary, report_md_path)

        print(f"[artifacts] wrote {eval_metrics_path}", flush=True)
        print(f"[artifacts] wrote {report_json_path}", flush=True)
        print(f"[artifacts] wrote {report_md_path}", flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        exit_code = 1
    finally:
        # Clean GPU release + avoid Windows ROCm DLL teardown deadlock
        del model, train_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sys.stdout.flush()
        sys.stderr.flush()
        if sys.platform == "win32":
            ctypes.windll.kernel32.TerminateProcess(
                ctypes.windll.kernel32.GetCurrentProcess(), exit_code
            )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
