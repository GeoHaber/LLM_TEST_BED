"""Tests for Skill Lab JSONL export and skill_trainer LoRA/DPO -> GGUF pipeline."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import skill_optimizer as so
import skill_trainer as st


@pytest.fixture
def isolated_governor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect zen_core_libs governor files to tmp_path so live ~/.zen_llm/ is untouched."""
    import zen_core_libs.resource.governor as gov_mod

    flag_file = tmp_path / "priority_active"
    state_file = tmp_path / "governor_state.json"
    monkeypatch.setattr(gov_mod, "_PRIORITY_FLAG", flag_file)
    monkeypatch.setattr(gov_mod, "_STATE_FILE", state_file)
    gov = gov_mod.get_governor()
    gov._cached_state = {}
    gov._cache_time = 0.0
    # Default to ignoring live :8800 in unit tests unless a test mocks service_url
    monkeypatch.setenv("ZEN_LLM_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(st, "DEFAULT_SERVICE_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("ZEN_TESTBED_IGNORE_GOVERNOR", raising=False)
    return flag_file, state_file


class TestSkillLabTrajectoryExport:
    def test_export_session_trajectories_writes_sft_and_dpo_jsonl(self, tmp_path: Path):
        with so._skill_sessions_lock:
            so._skill_sessions.clear()
        sess_info = so.create_skill_session(
            {"SKILL.md": "---\nname: triage\n---\nClassify tickers cleanly."}, ["SKILL.md"]
        )
        sid = sess_info["session_id"]
        sess = so.get_skill_session(sid)
        assert sess is not None
        sess["final_result"] = {
            "sft_examples": [
                {
                    "instruction": "Classify market intent",
                    "input": "Price of NVDA?",
                    "output": '{"label": "LIVE_MARKET_DATA"}',
                },
                {"instruction": "Empty output skipped", "input": "x", "output": "   "},
            ],
            "dpo_pairs": [
                {
                    "chosen": "Improved skill with strict JSON rule.",
                    "rejected": "Old vague skill.",
                    "margin": 25.0,
                },
                {"chosen": "same", "rejected": "same", "margin": 5.0},
            ],
        }
        feedback = [
            {
                "judge_name": "jev_triage",
                "prompt": "Compare AAPL vs MSFT",
                "response": '{"label": "RESEARCH_SYNTHESIS"}',
                "auto_score": 9.0,
                "human_score": 9.5,
            },
            {
                "judge_name": "jev_triage",
                "prompt": "Compare AAPL vs MSFT",
                "response": "Not sure maybe buy",
                "auto_score": 3.0,
                "human_score": 2.0,
            },
        ]

        out = so.export_session_trajectories(sid, tmp_path, feedback_rows=feedback)
        assert out["sft_count"] == 2
        assert out["dpo_count"] == 2

        sft_rows = st.load_jsonl(out["sft_path"])
        dpo_rows = st.load_jsonl(out["dpo_path"])
        assert len(sft_rows) == 2
        assert sft_rows[0]["output"] == '{"label": "LIVE_MARKET_DATA"}'
        assert sft_rows[1]["score"] == 9.5
        assert len(dpo_rows) == 2
        assert dpo_rows[0]["chosen"].startswith("Improved skill")
        assert dpo_rows[1]["prompt"] == "Compare AAPL vs MSFT"
        assert dpo_rows[1]["margin"] == 7.5

    def test_export_feedback_trajectories_standalone(self, tmp_path: Path):
        rows = [
            {
                "judge_name": "nl_sql",
                "prompt": "Count beds",
                "response": "SELECT COUNT(*) FROM bed_situation",
                "auto_score": 8.5,
            },
            {
                "judge_name": "nl_sql",
                "prompt": "Count beds",
                "response": "DROP TABLE bed_situation;",
                "auto_score": 1.0,
            },
        ]
        res = so.export_feedback_trajectories(rows, tmp_path / "fb")
        assert res["sft_count"] == 1
        assert res["dpo_count"] == 1
        assert Path(res["sft_path"]).is_file()
        assert Path(res["dpo_path"]).is_file()


class TestPresetsProfilesAndDatasets:
    @pytest.mark.parametrize(
        "profile_key,expected_repo,expected_preset",
        [
            ("MARKET_AI", "MARKET_AI", "gemma-4-E2B"),
            ("jev", "MARKET_AI", "gemma-4-E2B"),
            ("Lens_LLM", "Lens_LLM", "Qwen3"),
            ("spam_filter", "Lens_LLM", "Qwen3"),
            ("ZenAIos-Dashboard", "ZenAIos-Dashboard", "Qwen3"),
            ("nl_sql", "ZenAIos-Dashboard", "Qwen3"),
            ("X_Ray_v4", "X_Ray_v4", "gemma-4-E2B"),
            ("xray4", "X_Ray_v4", "gemma-4-E2B"),
        ],
    )
    def test_all_four_domain_profiles_and_aliases(
        self, profile_key: str, expected_repo: str, expected_preset: str
    ):
        prof = st.get_domain_profile(profile_key)
        assert prof.repo == expected_repo
        assert prof.recommended_preset == expected_preset
        assert len(prof.labels) >= 2
        assert prof.system_prompt

    def test_unknown_profile_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown domain profile"):
            st.get_domain_profile("nonexistent_repo")

    def test_model_presets_and_local_gguf_resolution(self, tmp_path: Path):
        gemma_dir = tmp_path / "gemma4_e2b"
        qwen_dir = tmp_path / "qwen35_2b"
        gemma_dir.mkdir()
        qwen_dir.mkdir()
        gemma_gguf = gemma_dir / "gemma-4-E2B-it-Q4_K_M.gguf"
        qwen_gguf_exact = qwen_dir / "Qwen3.5-2B-Q4_K_M.gguf"
        gemma_gguf.write_bytes(b"GGUF")
        qwen_gguf_exact.write_bytes(b"GGUF")

        r_gemma = st.resolve_model_preset("gemma-4-E2B", search_dirs=[tmp_path])
        r_qwen = st.resolve_model_preset("Qwen3", search_dirs=[tmp_path])
        assert r_gemma["preset_name"] == "gemma-4-E2B"
        assert r_gemma["local_gguf_path"] == str(gemma_gguf)
        assert r_qwen["preset_name"] == "Qwen3"
        assert r_qwen["local_gguf_path"] == str(qwen_gguf_exact)

    def test_sft_formatting_folds_system_for_gemma_and_keeps_system_for_qwen3(self):
        examples = [
            {
                "instruction": "Classify input",
                "input": "Buy crypto now!",
                "output": "CRYPTO_OR_SCAM_SPAM",
            }
        ]
        gemma_recs = st.build_sft_records(
            examples,
            profile=st.get_domain_profile("Lens_LLM"),
            preset=st.MODEL_PRESETS["gemma-4-E2B"],
        )
        qwen_recs = st.build_sft_records(
            examples,
            profile=st.get_domain_profile("Lens_LLM"),
            preset=st.MODEL_PRESETS["Qwen3"],
        )
        assert len(gemma_recs) == 1
        assert all(m["role"] != "system" for m in gemma_recs[0]["messages"])
        assert "<start_of_turn>user" in gemma_recs[0]["text"]
        assert gemma_recs[0]["completion"] == "CRYPTO_OR_SCAM_SPAM"

        assert qwen_recs[0]["messages"][0]["role"] == "system"
        assert "<|im_start|>system" in qwen_recs[0]["text"]
        assert "<|im_start|>assistant" in qwen_recs[0]["text"]

    def test_dpo_formatting_and_margin_filtering(self):
        pairs = [
            {
                "prompt": "Triage XRAY-DOC-CALLER",
                "chosen": "Fix stale docstring",
                "rejected": "Ignore",
                "margin": 12.0,
            },
            {"prompt": "Low margin", "chosen": "A", "rejected": "B", "margin": 0.5},
            {"prompt": "Identical", "chosen": "Same", "rejected": "Same", "margin": 9.0},
        ]
        recs = st.build_dpo_records(
            pairs,
            profile=st.get_domain_profile("X_Ray_v4"),
            preset=st.MODEL_PRESETS["gemma-4-E2B"],
            min_margin=2.0,
        )
        assert len(recs) == 1
        assert recs[0]["chosen"] == "Fix stale docstring"
        assert recs[0]["margin"] == 12.0
        assert "<start_of_turn>user" in recs[0]["prompt"]

    def test_load_jsonl_rejects_corrupt_line(self, tmp_path: Path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"ok": 1}\n{not valid json}\n', encoding="utf-8")
        with pytest.raises(ValueError, match=":2:"):
            st.load_jsonl(bad)


class TestLazyBackendsAndGGUFExport:
    def test_unsloth_not_imported_at_module_import(self):
        # skill_trainer must keep unsloth lazy so Python 3.14 works cleanly
        assert "unsloth" not in sys.modules or sys.modules.get("unsloth") is None

    def test_missing_all_training_deps_raises_trainer_dependency_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_governor
    ):
        sft = st.write_jsonl(
            tmp_path / "sft.jsonl",
            [{"instruction": "sql", "input": "count", "output": "SELECT 1"}],
        )
        monkeypatch.setattr(st, "_has_module", lambda name: False)

        cfg = st.TrainConfig(
            preset="Qwen3",
            profile="ZenAIos-Dashboard",
            mode="sft",
            sft_path=str(sft),
            output_dir=str(tmp_path / "out"),
            dry_run=False,
        )
        with pytest.raises(st.TrainerDependencyError) as exc_info:
            st.run_training(cfg)
        assert "unsloth" in exc_info.value.install_hint.lower()
        assert exc_info.value.missing

    def test_mocked_unsloth_sft_dpo_and_gguf_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_governor
    ):
        sft = st.write_jsonl(
            tmp_path / "sft.jsonl",
            [{"instruction": "triage", "input": "AAPL price?", "output": "LIVE_MARKET_DATA"}],
        )
        dpo = st.write_jsonl(
            tmp_path / "dpo.jsonl",
            [
                {
                    "prompt": "triage",
                    "chosen": "LIVE_MARKET_DATA",
                    "rejected": "ABSTAIN",
                    "margin": 4.0,
                }
            ],
        )

        fake_model = MagicMock()
        fake_tokenizer = MagicMock()
        fake_flm = MagicMock()
        fake_flm.from_pretrained.return_value = (fake_model, fake_tokenizer)
        fake_flm.get_peft_model.return_value = fake_model

        sft_trainer_inst = MagicMock()
        dpo_trainer_inst = MagicMock()
        fake_unsloth = types.SimpleNamespace(FastLanguageModel=fake_flm)
        fake_trl = types.SimpleNamespace(
            SFTTrainer=MagicMock(return_value=sft_trainer_inst),
            DPOTrainer=MagicMock(return_value=dpo_trainer_inst),
            DPOConfig=MagicMock(return_value=types.SimpleNamespace()),
        )
        fake_datasets = types.SimpleNamespace(
            Dataset=types.SimpleNamespace(from_list=lambda rows: rows)
        )
        fake_transformers = types.SimpleNamespace(
            TrainingArguments=MagicMock(return_value=types.SimpleNamespace())
        )

        monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
        monkeypatch.setitem(sys.modules, "trl", fake_trl)
        monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setattr(st, "_has_module", lambda name: True)

        cfg = st.TrainConfig(
            preset="gemma-4-E2B",
            profile="MARKET_AI",
            mode="sft+dpo",
            sft_path=str(sft),
            dpo_path=str(dpo),
            output_dir=str(tmp_path / "unsloth_out"),
            export_gguf=True,
            quantization="Q4_K_M",
        )
        res = st.run_training(cfg)
        assert res["status"] == "trained"
        assert res["backend"] == "unsloth"
        assert res["stages_run"] == ["sft", "dpo"]
        sft_trainer_inst.train.assert_called_once()
        dpo_trainer_inst.train.assert_called_once()
        fake_model.save_pretrained.assert_called_once()
        fake_model.save_pretrained_gguf.assert_called_once()

    def test_peft_trl_fallback_when_unsloth_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_governor
    ):
        sft = st.write_jsonl(
            tmp_path / "sft.jsonl",
            [
                {
                    "instruction": "filter",
                    "input": "Buy now 50% off #ad",
                    "output": "PRODUCT_AD_OR_AFFILIATE",
                }
            ],
        )
        fake_model = MagicMock()
        fake_tok = MagicMock()
        fake_tok.pad_token = None
        fake_tok.eos_token = "</s>"
        sft_inst = MagicMock()

        fake_transformers = types.SimpleNamespace(
            AutoModelForCausalLM=types.SimpleNamespace(
                from_pretrained=MagicMock(return_value=fake_model)
            ),
            AutoTokenizer=types.SimpleNamespace(from_pretrained=MagicMock(return_value=fake_tok)),
            TrainingArguments=MagicMock(return_value=types.SimpleNamespace()),
        )
        fake_peft = types.SimpleNamespace(
            LoraConfig=MagicMock(return_value="lora_cfg"),
            get_peft_model=MagicMock(return_value=fake_model),
        )
        fake_trl = types.SimpleNamespace(
            SFTTrainer=MagicMock(return_value=sft_inst),
            DPOTrainer=MagicMock(),
            DPOConfig=MagicMock(),
        )
        fake_datasets = types.SimpleNamespace(
            Dataset=types.SimpleNamespace(from_list=lambda rows: rows)
        )

        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)
        monkeypatch.setitem(sys.modules, "trl", fake_trl)
        monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
        monkeypatch.setattr(st, "_has_module", lambda name: name != "unsloth")

        cfg = st.TrainConfig(
            preset="Qwen3",
            profile="Lens_LLM",
            mode="sft",
            sft_path=str(sft),
            output_dir=str(tmp_path / "peft_out"),
            export_gguf=False,
        )
        res = st.run_training(cfg)
        assert res["status"] == "trained"
        assert res["backend"] == "peft_trl"
        assert res["stages_run"] == ["sft"]
        sft_inst.train.assert_called_once()
        fake_model.save_pretrained.assert_called_once()

    def test_gguf_export_command_builder_and_runner(self, tmp_path: Path):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        exp_bin = bin_dir / "llama-export-lora.exe"
        qnt_bin = bin_dir / "llama-quantize.exe"
        exp_bin.write_bytes(b"exe")
        qnt_bin.write_bytes(b"exe")

        cmds = st.build_gguf_export_commands(
            tmp_path / "base.gguf",
            tmp_path / "lora.gguf",
            tmp_path / "gguf_out",
            quantization="q4_k_m",
            model_name="jev-gemma4",
            bin_dirs=[bin_dir],
        )
        assert cmds["export_bin_found"] is True
        assert cmds["quantize_bin_found"] is True
        assert cmds["export_cmd"][1:5] == [
            "-m",
            str(tmp_path / "base.gguf"),
            "--lora",
            str(tmp_path / "lora.gguf"),
        ]
        assert cmds["quantize_cmd"][-1] == "Q4_K_M"

        called = []

        def fake_run(cmd, **kw):
            called.append(cmd)
            return types.SimpleNamespace(returncode=0)

        out = st.export_gguf_adapter(
            tmp_path / "base.gguf",
            tmp_path / "lora.gguf",
            tmp_path / "gguf_out",
            bin_dirs=[bin_dir],
            runner=fake_run,
        )
        assert out["status"] == "exported"
        assert len(called) == 2

    def test_gguf_export_missing_binary_raises_dependency_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(st.shutil, "which", lambda _name: None)
        with pytest.raises(st.TrainerDependencyError, match="llama-export-lora"):
            st.export_gguf_adapter(
                tmp_path / "base.gguf",
                tmp_path / "lora.gguf",
                tmp_path / "out",
                bin_dirs=[tmp_path / "empty_bin"],
                dry_run=False,
            )

    def test_plan_training_and_cli_dry_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_governor, capsys
    ):
        gguf_dir = tmp_path / "models" / "gemma4_e2b"
        gguf_dir.mkdir(parents=True)
        local_gguf = gguf_dir / "gemma-4-E2B-it-Q4_K_M.gguf"
        local_gguf.write_bytes(b"GGUF")

        sft = st.write_jsonl(
            tmp_path / "sft.jsonl",
            [{"instruction": "Classify", "input": "NVDA price", "output": "LIVE_MARKET_DATA"}],
        )
        monkeypatch.setattr(st, "_DEFAULT_MODEL_SEARCH_DIRS", (str(tmp_path / "models"),))
        rc = st.main(
            [
                "--profile",
                "MARKET_AI",
                "--preset",
                "gemma-4-E2B",
                "--mode",
                "sft",
                "--sft-jsonl",
                str(sft),
                "--output-dir",
                str(tmp_path / "out"),
                "--dry-run",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "dry_run"
        assert payload["profile"]["repo"] == "MARKET_AI"
        assert payload["preset"]["name"] == "gemma-4-E2B"
        assert payload["local_gguf_path"] == str(local_gguf)
        assert payload["dataset"]["sft_count"] == 1
