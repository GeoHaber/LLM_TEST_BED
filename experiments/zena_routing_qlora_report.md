# Zena Routing QLoRA Experiment (`gemma-4-E2B-it`)

## 1. Environment & Pre-Flight Probe
- **Backend Used:** `peft_transformers_bnb_4bit_rocm_fallback` (`4bit_nf4_bf16_compute`)
- **Base Model:** `unsloth/gemma-4-E2B-it` (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)
- **PyTorch / ROCm:** `torch==2.9.1+rocm7.2.1`, `hip=7.2.53211-158bd99533`, GPU=`AMD Radeon(TM) 890M Graphics` (`gfx1150`, `60386 MB`)
- **Packages:** `transformers==5.18.0`, `peft==0.22.0`, `bitsandbytes==0.51.0`, `triton==3.9.0`
- **Unsloth Pre-Flight Diagnostic:** `unsloth_available=False` (`ModuleNotFoundError: No module named 'torch._C._distributed_c10d'; 'torch._C' is not a package`)

## 2. Dataset Split & Statistical Limits
- **Dataset:** `MARKET_AI/data/zena_routing.jsonl` (`36` rows, `27` unique questions)
- **Split:** `28` train / `8` held-out (`seed=42`, `question_overlap_count=0`)
- **Train strata:** `{"deterministic|None": 7, "fast_path|QUANT_LOOKUP": 6, "fast_path|RESEARCH_CONSENSUS": 2, "generate|GENERAL_CHAT": 6, "generate|MARKET_ANALYSIS": 7}`
- **Held-out strata:** `{"deterministic|None": 2, "fast_path|QUANT_LOOKUP": 2, "fast_path|RESEARCH_CONSENSUS": 1, "generate|GENERAL_CHAT": 1, "generate|MARKET_ANALYSIS": 2}`
- **Statistical Caveat:** Dataset has n=36 total rows (27 unique questions). Held-out n_eval=8 represents 1-2 examples per stratum (12.5% per sample), so accuracy/F1 are proof-of-concept indicators on zena_routing.jsonl and must not be overclaimed as broad out-of-distribution generalization.

## 3. Offline QLoRA Training Summary
- **LoRA Config:** `r=16`, `alpha=16`, `trainable_params=24,158,208` (`0.4711%` of `5,128,455,712`)
- **Steps / Epochs:** `21` optimizer steps (`3` epochs, effective batch `4`, `lr=0.0002`)
- **Training Loss:** initial step `1.336784` -> final step `0.000201` (trainer `train_loss=0.209021`)
- **Training Wall Time:** `1005.83 s`
- **Adapter Artifact Dir:** `C:\AI\Models\adapters\gemma4_e2b_zena_routing`

## 4. Held-Out Evaluation (`n_eval=8`, Offline Greedy Decoding)

| Metric | Base Zero-Shot | Fine-Tuned QLoRA | Delta |
|---|---:|---:|---:|
| Valid JSON Rate | 100.00% | 100.00% | +0.00% |
| Route Accuracy | 75.00% | 75.00% | +0.00% |
| Intent Accuracy | 75.00% | 75.00% | +0.00% |
| Joint Exact Match | 62.50% | 75.00% | +12.50% |
| Route Macro-F1 | 0.7667 | 0.5833 | -0.1834 |
| Intent Macro-F1 | 0.6600 | 0.7333 | +0.0733 |

### Held-Out Sample Predictions (Fine-Tuned QLoRA)

| # | Question | Expected `(route, intent)` | Predicted `(route, intent)` | Exact |
|---:|---|---|---|:---:|
| 9 | What is the volatility regime and stop loss for ENPH? | `(fast_path, QUANT_LOOKUP)` | `(fast_path, QUANT_LOOKUP)` | PASS |
| 10 | Show institutional 13F whale concentrations for ENPH | `(fast_path, QUANT_LOOKUP)` | `(fast_path, QUANT_LOOKUP)` | PASS |
| 11 | What are the macro market regime and breadth conditions | `(generate, MARKET_ANALYSIS)` | `(generate, MARKET_ANALYSIS)` | PASS |
| 14 | how is nvisoa doing | `(fast_path, RESEARCH_CONSENSUS)` | `(fast_path, RESEARCH_CONSENSUS)` | PASS |
| 18 | what is the band for NVDA | `(deterministic, None)` | `(fast_path, QUANT_LOOKUP)` | FAIL |
| 20 | NVDA price | `(deterministic, None)` | `(fast_path, QUANT_LOOKUP)` | FAIL |
| 29 | Zena mă spune în românește ce dracu se întâmplă | `(generate, GENERAL_CHAT)` | `(generate, GENERAL_CHAT)` | PASS |
| 33 | what is happening with the stock market on monday tell  | `(generate, MARKET_ANALYSIS)` | `(generate, MARKET_ANALYSIS)` | PASS |
