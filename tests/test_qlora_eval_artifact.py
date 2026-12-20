"""Acceptance & hygiene checks for M9 Gemma-4-E2B QLoRA routing artifacts."""

from __future__ import annotations

import ast
import json
import re
import struct
from pathlib import Path

import pytest

LLM_TESTBED_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = LLM_TESTBED_ROOT / "experiments"
ADAPTER_DIR = Path(r"C:\AI\Models\adapters\gemma4_e2b_zena_routing")
REPORT_JSON = EXPERIMENTS_DIR / "zena_routing_qlora_report.json"
TRAIN_SCRIPT = EXPERIMENTS_DIR / "run_zena_routing_qlora.py"
WEIGHT_EXTS = {".safetensors", ".bin", ".gguf", ".pt", ".pth", ".onnx"}


@pytest.mark.skipif(not ADAPTER_DIR.is_dir(), reason="M9 QLoRA adapter directory absent on CI")
def test_adapter_artifacts_exist_and_are_valid() -> None:
    safetensors_path = ADAPTER_DIR / "adapter_model.safetensors"
    config_path = ADAPTER_DIR / "adapter_config.json"
    eval_path = ADAPTER_DIR / "eval_metrics.json"

    assert safetensors_path.is_file()
    assert config_path.is_file()
    assert eval_path.is_file()

    raw = safetensors_path.read_bytes()
    assert len(raw) > 1_000_000
    header_len = struct.unpack("<Q", raw[:8])[0]
    assert 2 <= header_len < len(raw)
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert len(header) > 0

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    assert cfg["peft_type"] == "LORA"
    assert cfg["base_model_name_or_path"] == "unsloth/gemma-4-E2B-it"
    assert cfg["r"] == 16
    assert cfg["lora_alpha"] == 16


def test_experiments_clean_of_lgpl_and_model_weights() -> None:
    assert TRAIN_SCRIPT.is_file()
    assert REPORT_JSON.is_file()

    for py_file in EXPERIMENTS_DIR.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "unsloth_zoo" not in alias.name
                    assert "notebooks" not in alias.name.split(".")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "unsloth_zoo" not in node.module
                assert "notebooks" not in node.module.split(".")
        assert "unsloth_zoo" not in src
        assert not re.search(r"unsloth[./]notebooks", src, re.IGNORECASE)

    found_weights = [
        p
        for p in LLM_TESTBED_ROOT.rglob("*")
        if p.is_file()
        and p.suffix.lower() in WEIGHT_EXTS
        and not any(part in {".venv", ".git", "node_modules"} for part in p.parts)
    ]
    assert found_weights == [], f"Unexpected model weights inside LLM_TestBed: {found_weights}"


def test_offline_flags_enforced_and_recorded() -> None:
    script_src = TRAIN_SCRIPT.read_text(encoding="utf-8")
    assert 'os.environ["HF_HUB_OFFLINE"] = "1"' in script_src
    assert 'os.environ["TRANSFORMERS_OFFLINE"] = "1"' in script_src
    assert "local_files_only=True" in script_src

    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    offline = report["offline_enforced"]
    assert offline["HF_HUB_OFFLINE"] == "1"
    assert offline["TRANSFORMERS_OFFLINE"] == "1"
    assert offline["local_files_only"] is True


def test_training_loss_decreased_and_eval_metrics_recorded() -> None:
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    eval_metrics_path = ADAPTER_DIR / "eval_metrics.json"
    if eval_metrics_path.is_file():
        eval_metrics = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
        assert report == eval_metrics

    split = report["split"]
    assert split["eval_rows"] == 8
    assert split["question_overlap_count"] == 0

    training = report["training"]
    curve = training["loss_curve"]
    assert len(curve) == training["total_steps"] >= 21
    assert training["final_step_loss"] < training["initial_loss"]
    assert curve[-1]["loss"] < curve[0]["loss"]

    for key in ("eval_zero_shot_base", "eval_finetuned_qlora"):
        block = report[key]
        assert block["n_eval"] == 8
        assert len(block["predictions"]) == 8
        assert 0.0 <= block["valid_json_rate"] <= 1.0
        assert 0.0 <= block["route_accuracy"] <= 1.0
        assert 0.0 <= block["intent_accuracy"] <= 1.0
        assert 0.0 <= block["joint_exact_match"] <= 1.0
