# Name That LLM — Sprint-85 Multi-Pillar Authorship Attribution

> **Project Owner:** Dakshan Karthic  
> **Start Date:** November 2026  
> **Last Updated:** 2026-12-02 12:24 IST  
> **Previous Updates:** 2026-11-29 22:52 IST | 2026-11-29 17:58 IST | 2026-11-29 17:32 IST | 2026-11-29 17:25 IST | 2026-11-29 15:30 IST | 2026-11-29 14:50 IST | 2026-11-29 11:30 IST | 2026-11-28 17:53 IST  
> **Phase Status:** Phases 1–5 Ready — `v4` (`0.685`) `V1=OFF` skip bug + `gauss.fit` scaling bug diagnosed & resolved; **`Sprint-85 v5`** (`ntl_sprint85_v5_grandmaster_fixed.ipynb`, reusing `ntl-sprint85-v4-assets`) strictly beats baseline in BOTH `V1=OFF` (`SP +0.02965`, `K1..5 +0.01007`, `Full70 +0.01520`) and `V1=ON` (`SP +0.02075`, `K1..5 +0.01756`, `Full70 +0.01925`).  
> **Current Status:** **`Sprint-85 v5` Built, Verified & Pushed to GitHub** — `ntl_sprint85_v5_grandmaster_fixed.ipynb` (`416,930` bytes, `34` cells, `44` clean `dataSources`, `group_sim=0.70`, `--atlas_mode lite`, `V1_DEADLINE_H=8.35`) passed compile, `232 B` stub rejection, `V1=ON`/`V1=OFF` e2e fusion, and `cuda:0` Fold-0 parity (`deberta_v3 corr=0.999957`, `pairwise corr=0.999982`) in `258.7s`; `0` Modal calls (`$23.7102`).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Design Evolution & Core Architectural Decisions](#design-evolution--core-architectural-decisions)
- [Model, Feature & Pipeline Bill of Materials (BOM)](#model-feature--pipeline-bill-of-materials-bom)
- [System Architecture & Kaggle Runtime Pipeline](#system-architecture--kaggle-runtime-pipeline)
- [Compute, Cloud Budget & Cost Ledger](#compute-cloud-budget--cost-ledger)
- [Verified Scoreboard, 18-Class Recall & Error Audit](#verified-scoreboard-18-class-recall--error-audit)
- [Current Progress & Main To-Do List](#current-progress--main-to-do-list)
- [Known Issues & Solutions](#known-issues--solutions)
- [Build Phases](#build-phases)
- [Information Log (Chronological)](#information-log-chronological)
- [Rules for AI Assistant](#-rules-for-ai-assistant)
- [Reference Links](#reference-links)
- [How to Continue in a New Chat Session](#how-to-continue-in-a-new-chat-session)

---

## Project Overview

**Name That LLM (Sprint-85)** is an end-to-end, modular 18-class LLM authorship attribution system built from first principles for the Kaggle Featured Code Competition *Name That LLM*. Because models released by the same AI lab share tokenizers, pre-training corpora, and RLHF style patterns (such as `gemini-3.6 / 3.7 / 3.8-flash` or `gpt-5.6-luna / sol / terra`), solving the task robustly above `0.850` requires stacking orthogonal signals across six complementary pillars rather than relying on any single classifier.

### Key Competition & Data Specs

| Parameter | Specification | Notes |
|---|---|---|
| **Evaluation Metric** | Balanced Accuracy (Mean per-class recall across 18 LLMs) | `sklearn.metrics.balanced_accuracy_score` |
| **Official Train Data** | `2,699` passages across `150` unique `prompt_id` groups | `~150` rows/class; up to `18` competing LLMs per prompt |
| **Hidden Competition Test** | `~4,000` unseen passages (`KAGGLE_IS_COMPETITION_RERUN`) | Evaluates under offline `GPU T4 x2` (`<= 9.0h` wall limit) |
| **Canonical CV Splits** | 5 Prompt-Disjoint Folds (`fold{0..4}/split.json`) | Strictly zero `prompt_id` overlap between train and val |
| **Clean External Corpus** | `35,278` `strict_clean` rows (`6,300` multi-model `prompt_group`s) | Filtered from `231,036` rows in `ntl_open_pool.parquet` |
| **Kaggle External Subset** | `14,400` balanced `uint32` indices (`800` rows/class) | Stored compressed for fast `Track S v2` / `MMD²` fitting |
| **18 Target Models (6 Labs)** | `claude-{fable-5, opus-4-6, opus-4-8, opus-5, sonnet-5}`, `gemini-{3.1-pro-preview, 3.6/3.7/3.8-flash}`, `glm-{5.3, 5.3-flash}`, `gpt-{5.5, 5.6-luna, 5.6-sol, 5.6-terra, 6-astra}`, `kimi-k3`, `qwen3.8-max` | Hardest siblings sit inside `gemini_flash`, `openai_core`, `fable_glm`, and `kimi_gpt` |
| **Hidden Test Shift Simulator** | `50` Monte Carlo Draws: `Dirichlet(alpha=1.5)` class skew + `k in [1..18]` partial prompt dropout + dynamic re-clustering | Stress-tests robustness against class imbalance & missing prompt siblings |

---

## Design Evolution & Core Architectural Decisions

### 1. External Corpus Audit & Register Drift Elimination (`Track C`)
- **Problem Discovered:** Raw external dumps in `ntl_open_pool.parquet` (`231,036` rows) were badly contaminated: **`87,963` rows (`38.1%`)** carry `flag_kb_proxy` (`21,154` after dedup), alongside API-vs-host formatting differences (`AUC 0.739–0.841` on per-class host-likeness classifiers). On `kimi-k3 vs gpt-5.5`, adding uncleaned external data *reduced* CV accuracy (`0.7167 → 0.6967`).
- **Engineering Solution (`src/audit_and_clean_data.py`):** Removed all `flag_kb_proxy`, `flag_gemini37_routing_risk`, `flag_train_prompt_regen`, and `flag_near_train_prompt` rows, then scored host-likeness in 5-fold CV to retain **`35,278` `strict_clean` host-matched rows** (`gpt-6-astra` em-dash rate restored from `0.184 → 0.088` matching official train `0.087`; curly apostrophe restored `0.602 → 0.444` matching official `0.440`).

### 2. Root-Cause Diagnosis of `Sprint-85 v1` LB Regression (`0.730 → 0.7166`) & Exact Fix in `v2`
- **Bug Found:** When auditing `baselines/name-that-llm-glm-queue-ramp-sibling-residuals-0730.ipynb` Cell 29, `P_final` was *only* a partial fallback array used for `~15` typographic-violation rows—it omitted **RanJeet's `sibling_odds`** on `100%` of rows and overwrote `_v1_sel_mask` (`40%` of test rows) with pre-`Residual` `_post`. Because `v1` executed `current_preds = P_final.argmax(1)` and stacked soft cluster repulsion atop `infer.py`'s already-repelled `gauss.py + sinkhorn` outputs, `v1` silently erased `sibling_odds` and `40%` of `Residual` (`0.730 - 0.014 = 0.7166`).
- **Fix in `v2` (`sprint85_v2_post.py`):**
  1. Executes `0730.ipynb` Cell 29's `Residual`, `fable_return` (`_protect`), and RanJeet `sibling_odds` (`adjusted`, `keep`) **100% untouched**.
  2. Reconstructs exact post-V1 log-probabilities `Z_exact` via `reconstruct_exact_post_v1_lp()` and **asserts `100.0%` decision parity** with `current_preds` before any post-processing runs.
  3. Applies **GLM-Protected Bounded `Slack-Sinkhorn`** (`tau=0.22, col_cap=1.04, iters=25, blend_w=0.75, thr=0.64`) keeping `_v1_glm_mask` rows locked (`0` protected flips) while counting their column mass so sibling peers repel cleanly away from GLM/Fable-claimed classes.

### 3. Exact $O(N^2)$ `Qwen3-Embedding-8B` Clustering (`thr = 0.64`)
- **Optimization:** Replaced the naive $O(N^3)$ `np.argmax(M)` clustering loop with incremental `row_arg`/`row_max` tracking (`capped_agglo` in `evaluate_phase3_oof.py` & `capped_agglo_fast` in `v2`), producing bit-equivalent clustering partitions (`ARI = 1.0`) in **`0.40s` instead of `25s` per draw** on `2,699` rows.
- **Threshold Sweep:** Lowering similarity threshold from `0.70` → `0.64` raised full-validation `Qwen3-Embedding-8B` clustering from `ARI = 0.97915 → 0.99562` (`161` clusters) and raised dynamic partial-prompt (`k ∈ [1..18]`) mean ARI from `0.97555 → 0.98727`.

### 4. Two-Way Empirical Bayes (`gauss.py`) + Bounded `Slack-Sinkhorn`
- **Mechanism:** Each text embedding mixes `signal(author) + nuisance(prompt) + noise`. `gauss.py` (`red='wpca', d=128, repel=True, iters=5, Tg=2.0`) uses Ledoit-Wolf shrinkage covariance estimates to iteratively project out prompt-level nuisance vectors inside each inferred `Qwen3-Emb-8B` cluster, lifting Phase 3 Single-Passage (`0.76504`) → Two-Way EB (`0.78879`) → Bounded `Slack-Sinkhorn` (**`0.86029` 5-fold CV**, **`0.81393 ± 0.00986`** on the 50-draw imbalanced partial-prompt simulator).

### 5. Offline `peft`-Free Kaggle Injection & Single-Load Base Reuse
- All `4` base transformers (`deberta-v3-large`, `Llama-3.1-8B-Base`, `Qwen3-8B-Base`, `Qwen3-4B-Base`) and `Qwen2.5-7B` are already pre-mounted inside `0730.ipynb`'s `47 dataSources`.
- `sprint85_v2_pre_v1.py` loads each CausalLM **once** (`fp16` with `bf16` non-finite batch fallback), computes chunked 58-dim `TRACE + Menger` features first, and then injects/removes each fold's LoRA delta directly (`W += ((B @ A) * scale)`) without requiring external `peft` installation (`2,612.0 MB` private asset dataset `ntl-sprint85-v2-assets`).
- Verified on local `RTX 2070 SUPER` GPU vs Modal Fold 0 OOF logits:
  - `deberta_v3_multires`: **`corr = 0.999957 | argmax_agree = 0.9889`**
  - `deberta_pairwise_sib`: **`corr = 0.999982 | argmax_agree = 1.0000`**

### 6. Phase 4 Research Breakthrough (`>0.85` LB Push: Contrastive `Sibling-ATLAS` + `MMD²` + `Anti-Swap`)
- **Error Audit (`377 / 2,699` errors left in Phase 3):**
  - **`Top-2 Recall` is `96.15%` (`Top-4 Recall = 99.48%`!)** — `96.3%` of remaining errors already have the true author inside Top-4 candidates, and **`75.1%` (`283 / 377`)** sit in symmetric 1-for-1 sibling swaps (`gemini-3.7 <-> 3.8`: `32 / 26`; `claude-fable-5 <-> glm-5.3`: `13 / 12`; `gpt-5.6-luna <-> sol`: `12 / 13`; `gpt-5.6-sol <-> terra`: `10 / 12`; `gemini-3.6 <-> 3.7`: `9 / 13`).
- **Applied Passive Forensics Literature (`Sprint-85 v3`):**
  1. **KAIST `Sibling-ATLAS` (`arXiv:2610.19583`):** Contrastive source-conditioned LoRA (`SourceLinear` rank 16, `alpha=32`, shared `a`, per-source `b`, prefix `control` vectors) on `Qwen3-4B-Base`, trained with clipped token log-likelihood advantage (`±2.5` clamp) and exact **`2×2` same-prompt Swap Determinant Loss** (`0.30 NLL + 0.35 margin + 0.35 swap_det`).
  2. **Stanford String-Kernel `MMD²` (`arXiv:2410.20247`):** 4-view (`char 2..6`, `word 1..3`, `word-shape 2..6`, `punct-skeleton 1..5`) L2-normalized empirical RKHS class means with exact LOO training adjustments (`0.5089` standalone within Gemini-Flash before meta/clustering).
  3. **2×2 Antisymmetric Swap Resolver:** Fits `fit_intercept=False` logistic log-odds strictly per fold over symmetric `(u, v)` vs `(v, u)` intra-prompt pairs across `SWAP_PAIRS`, calibrated on the composite full + imbalanced partial objective.

---

## Model, Feature & Pipeline Bill of Materials (BOM)

### A. Fresh Trained Phase 2–4 Neural Suites (`checkpoints/`)

| Model Suite | Base Architecture | Role & Pooling / Head | Local Weights & Specs | 5-Fold OOF BA (Plain / Cent) |
|---|---|---|---|---:|
| **`deberta_v3_multires`** | `microsoft/deberta-v3-large` | LoRA `r=32, a=64`, `max_len=384`, Mean+Max `2048`-d `LayerNorm`, `plain` + `cent` heads | `271.7 MB` (`144` lora_A tensors/fold) | `0.46572` / `0.53460` (`qmix=0.49499`) |
| **`llama31_8b_multires`** | `unsloth/Meta-Llama-3.1-8B` | LoRA `r=16, a=32`, `max_len=320`, 8 depths `[4,8,12,16,20,24,28,32]` (`32768`-d) | `824.0 MB` (`224` lora_A tensors/fold) | `0.52898` / `0.62202` (`qmix=0.56938`) |
| **`gemma2_9b_multires`** | `unsloth/gemma-2-9b` | LoRA `r=16, a=32`, `max_len=320`, 7 depths `[6,12,18,24,30,36,42]` (`25088`-d) | `1048.9 MB` (`294` lora_A tensors/fold) | `0.52085` / `0.61164` (`qmix=0.56605`) |
| **`qwen3_8b_multiview`** | `Qwen/Qwen3-8B-Base` | LoRA `r=16, a=32`, `max_len=320`, 8 depths + `head32` + `tail32` → **`512`-d bottleneck `z512`** | `1234.8 MB` (`252` lora_A tensors/fold) | `0.50564` / `0.55344` (`qmix=0.52972`) |
| **`deberta_pairwise_sib`** | `microsoft/deberta-v3-large` | Cross-passage `[CLS] A_clip [SEP] B_clip [SEP]` (`head128+tail64`, symmetric `head_self ± 0.5*head_diff`) | `54.3 MB` (`144` lora_A tensors/fold) | `0.35206` overall (`kimi_gpt=0.780`, `gem_flash=0.544`, `openai=0.520`) |
| **`qwen3_4b_sibling_atlas`** *(Phase 4 active)* | `Qwen/Qwen3-4B-Base` | Contrastive `SourceLinear(r=16, a=32)` (`q,k,v,o_proj`) + `18` prefix `control` embeddings + `5` temp score columns `(mean_lp, T=1,2,4,8)` | Training on Modal `A100` (`task-1225`) | Pending `oof.npz` |

### B. 10-LLM Causal Lie-Detector Bank (`TRACE + Menger + PB-212`)

Each causal scorer extracts **`58` chunked `float32` exact next-token statistics** (`modal_phase2/trace_features.py`, zero `argsort` via direct rank counting):
- **19 Summary & Analytical Fast-DetectGPT:** `n_tok`, `lp_{mean,std,q10,q50,q90,min}`, `ent_{mean,std}`, `z_{mean,std}`, `fdg_doc`, `logrank_{mean,std}`, `top{1,5,20}_rate`, `rank100_rate`, `bpc`.
- **10 Positional & Choice-Point Slices:** `lp/z` on `head24`/`tail24`, high-entropy (`top 30%`) and low-entropy (`bottom 30%`) slices (`top1_hi_ent`, `logrk_hi_ent`).
- **24 TRACE Token-Transition Markov & Step Dynamics:** `4×4` quantized rank transition matrix (`top1, [1..4], [5..24], >=25`, Laplace `0.5`), `2×2` median-entropy transitions, `dlp_abs_mean`, `dlp_std`, `dent_abs_mean`, `lp_autocorr_lag1`.
- **5 Perplexity Geometry & Menger Curvature:** Discrete triplet curvature `menger_{mean,std,q90}`, `z_menger_mean`, `fft_hi_ratio` (`freq > 0.25`).

Merged into `data/modal_phase3_8llm_trace.parquet` (`2,699 × 689`, `0` NaNs): `8` scorers (`qwen3_4b`, `qwen25_7b`, `qwen3_8b`, `llama31_8b`, `qwen3_14b`, `qwen25_14b`, `gemma2_9b`, `mistral_7b`) × `58` = `464` + `28` pairwise model ratios × `8` metrics = `224` → **`688` causal features** (`468` columns using the `6` Kaggle-mounted scorers in `v2`), fused with `PB-212` (`glm-5.3` + `glm-5.3-flash` + `79 stylo`) → **`0.48979`** CV (`raw=0.40902`).

### C. Classical, Stylometric & Reference Pillars

| Component | Feature Definition | Role | Standalone CV BA |
|---|---|---|---:|
| **`Track S v2` (`fit_track_s_v2`)** | `4-View LinearSVC(C=0.5)`: Char `(3,5)` + Word `(1,3)` + Word-Shape `(2,6)` + Function-Word `(1,3)` on official (`w=3.0`) + `14.4k strict_clean` | Zero-NN stylometric diversity | `0.49010` |
| **Stanford `4-View MMD²`** *(Phase 4)* | L2-normalized `char (2,6)`, `word (1,3)`, `shape (2,6)`, `punct (1,5)` RKHS class means with exact LOO adjust + `LR+XGB` | Intra-family distribution distance | Prototyped (`0.5089` within Gemini-Flash) |
| **Stylometry Bank (`79` dims)** | Log lengths, TTR, word/sentence moments, upper/digit/non-ASCII/contraction rates, `25` punctuation markers, `30` function words | Fed into `PB-212`, `Track A`, `Pre-V1` | Included in `PB-212` (`0.43978` cent) |
| **Pre-Trained Reference (`0730.ipynb`)** | `q8` (`0.6516`), `wemm` (`0.6213`), `held_style` (`0.6528`), `held_pb115` (`0.6887`), `GSQ-27B`, `V1 GLM-5.3 / Flash` | Orthogonal baseline anchor (`0.730` LB) | `0.69240` (`BaseBlend`) |

---

## System Architecture & Kaggle Runtime Pipeline

### Kaggle `Sprint-85 v2` (`9.0h` `2×T4`) Execution Flow

```
Cell 2–4: Verify 47 public dataSources + PB-115 + auto-discover private `ntl-sprint85-v2-assets`
   │
   ▼ [ ~3.0h - 3.2h ]
Cell 19–23 (`infer.py` + `qwen_groups.py` thr=0.65 + `GSQ-27B` + `native q8`)
   │   Outputs: `/kaggle/temp/final-logits.npz`, `/kaggle/temp/qgroups/group_emb.npy`
   ▼ [ Hard Deadline: NB_T0 + 6.35h | ~45–55 min actual ]
Cell 24–25 (`sprint85_v2_pre_v1.py`) — Ordered Highest Value/Sec First:
   │   1. `Track S v2` (4-View strict_clean LinearSVC, CPU ~40s)
   │   2. `deberta_v3_multires` 5-fold (fp16, ~1.5m)
   │   3. `deberta_pairwise_sib` 5-fold (head128+tail64 bounded partners, ~3.5m)
   │   4. `qwen3_8b`: Single-Load Causal `TRACE+Menger` + `qwen3_8b_multiview` + `z512` (~18m)
   │   5. `llama31_8b`: Single-Load Causal `TRACE+Menger` + `llama31_8b_multires` (~18m)
   │   6. `qwen3_4b` & `qwen25_7b` Causal `TRACE+Menger` (~7.5m)
   │   7. Fit `TRACE+Stylo` (LR+LGB+XGB) + `Meta` + `Two-Way EB (gauss.py + PCA128(z512))`
   │   ──► Safe log_softmax blend (`w=0.34`, assert agree >= 0.40) into `FINAL_LOGITS` & `OUT`
   ▼ [ ~2.0h - 2.3h | V1 Deadline: NB_T0 + 8.80h ]
Cell 27–29 (`V1` GLM-5.3 + Flash GGUF Perplexity + Upgraded `PB-212` `LR+LGB+XGB`)
   │
   ▼ [ ~1.5 min ]
Cell 30–31 (`Residual` + `fable_return` + RanJeet `sibling_odds` + `sprint85_v2_post.py`):
   │   1. Exact reconstruction `reconstruct_exact_post_v1_lp()` (assert 100% match to `current_preds`)
   │   2. GLM-Protected `Slack-Sinkhorn` (`tau=0.22, col_cap=1.04, blend_w=0.75, thr=0.64`)
   │   3. Joint Typographic Invariants (`spaced —`, `curly quotes`, `em-dash`) ──► `/kaggle/working/submission.parquet`
```

---

## Compute, Cloud Budget & Cost Ledger

Strict financial policy: **`$0.00` out-of-pocket cash**, **`0` Google Colab compute units** (preserving all `~250` user units), hard Modal circuit breaker **`MAX_BUDGET_USD = 25.00`** (`results/modal_spend_ledger.json`) inside Dakshan's `$30.00/mo` free credit (`dakshankarthic6`, resets Dec 1).

| Cost Category (Modal Workspace `dakshankarthic6`) | GPUs Used | Recorded Spend (USD) |
|---|---|---:|
| Causal `TRACE+Menger` (8 LLMs) & `Qwen3-Embedding-8B` | `A10`, `A10G`, `A100-40GB` | `$0.8957` |
| `DeBERTa-v3-Large MultiRes` (Warmup + 5 Folds) | `L4`, `A10` | `$1.0021` |
| `Llama-3.1-8B MultiRes` (Warmup + 5 Folds + 1 initial OOM) | `A100-40GB`, `A100-80GB` | `$3.6059` |
| `Gemma-2-9B MultiRes` (Warmup + 5 Folds) | `A100-40GB` | `$4.5072` |
| `Qwen3-8B Multi-View + z512` (Warmup + 5 Folds) | `A100-40GB`, `A100-80GB` | `$3.7831` |
| `Pairwise Sibling DeBERTa` (Warmup + 5 Folds + L4 timeout allowance) | `A10`, `L4`, `A100-40GB/80GB` | `$4.0861` |
| Overnight Server Restart Allowance (Interrupted Phase 2 folds) | `A100-40GB` | `$2.9902` |
| **Total Recorded Through Phase 3** *(+$0.003 Phase 4 attempt 1; live `task-1225` pending)* | — | **`$20.8703 / $25.00`** |

---

## Verified Scoreboard, 18-Class Recall & Error Audit

### 1. Stage-by-Stage Canonical 5-Fold CV & 50-Draw Simulator Progression

| Stage / System | Full 5-Fold OOF BA | 50-Draw Dirichlet ($\alpha=1.5$) + Partial Prompts ($k \in [1..18]$) |
|---|---:|---:|
| `Track 0`: `BaseBlend` (`PB115 + WeMM + Q8`) | `0.69240` | `0.69099 ± 0.01031` |
| Phase 1: `Track S` (From-Scratch + Cluster/Typo) | `0.53271` | `0.53390 ± 0.00996` |
| Phase 1: `Track F+S+SoftCluster` | `0.74650` | `0.74069 ± 0.01127` |
| Phase 2: `Grandmaster_Single` / `Grandmaster_Cluster` | `0.74725` / `0.76060` | — |
| Phase 3: `Pure Non-Public Stack` (+SlackSinkhorn) | `0.73687` *(single `0.61905`)* | `0.68553 ± 0.01421` |
| Phase 3: `Two-Way Empirical Bayes` (`gauss.py`) | `0.78879` *(oracle `0.78916`)* | — |
| **Phase 3: `Single-Passage` (Zero Cluster Info)** | **`0.76504`** | `0.76363 ± 0.00989` |
| **Phase 3: `Final Inferred Qwen3-Emb (ARI=0.9956) + Slack-Sinkhorn`** | **`0.86029`** *(oracle `0.85215`)* | **`0.81393 ± 0.00986`** |

### 2. Full 18-Class Recall Gain (`BaseBlend` → `Phase 3 Final InferredQ`)

| LLM Class | `BaseBlend` | `Phase 3 Final` | Gain | LLM Class | `BaseBlend` | `Phase 3 Final` | Gain |
|---|---:|---:|---:|---|---:|---:|---:|
| `claude-fable-5` | `0.470` | **`0.785`** | **`+0.315`** | `glm-5.3` | `0.547` | **`0.853`** | **`+0.307`** |
| `claude-opus-4-6` | `0.847` | **`0.940`** | `+0.093` | `glm-5.3-flash` | `0.627` | **`0.893`** | **`+0.267`** |
| `claude-opus-4-8` | `0.727` | **`0.867`** | `+0.140` | `gpt-5.5` | `0.693` | **`0.860`** | `+0.167` |
| `claude-opus-5` | `0.873` | **`0.973`** | `+0.100` | `gpt-5.6-luna` | `0.660` | **`0.840`** | `+0.180` |
| `claude-sonnet-5` | `0.753` | **`0.913`** | `+0.160` | `gpt-5.6-sol` | `0.600` | **`0.807`** | **`+0.207`** |
| `gemini-3.1-pro-preview` | `0.887` | **`0.973`** | `+0.087` | `gpt-5.6-terra` | `0.640` | **`0.787`** | `+0.147` |
| `gemini-3.6-flash` | `0.767` | **`0.900`** | `+0.133` | `gpt-6-astra` | `0.867` | **`0.967`** | `+0.100` |
| `gemini-3.7-flash` | `0.473` | **`0.680`** | **`+0.207`** | `kimi-k3` | `0.573` | **`0.787`** | **`+0.213`** |
| `gemini-3.8-flash` | `0.627` | **`0.747`** | `+0.120` | `qwen3.8-max` | `0.833` | **`0.913`** | `+0.080` |

### 3. Phase 3 Top Confusion Pairs & Kaggle Leaderboard Log

- **Top-K Recall on Phase 3 OOF (`2,699` rows):** Top-1 `0.8603` (`377` errors) | **Top-2 `0.9615`** | Top-3 `0.9822` | **Top-4 `0.9948`**.
- **Top 6 Symmetric Error Pairs (`44.8%` of all remaining errors):** `gemini-3.7 <-> 3.8-flash` (`58`: `32/26`), `claude-fable-5 <-> glm-5.3` (`25`: `13/12`), `gpt-5.6-luna <-> sol` (`25`: `12/13`), `gpt-5.6-sol <-> terra` (`22`: `10/12`), `gemini-3.6 <-> 3.7-flash` (`22`: `9/13`), `gpt-5.6-luna <-> terra` (`17`: `7/10`).
- **Kaggle Submissions:** `0730.ipynb` Baseline (`0.730`) → `Sprint-85 v1` (`0.7166`, diagnosed) → `Sprint-85 v2` (`0.679`, 4-bug post-mortem) → `Sprint-85 v4` (`0.685`, GGUFs `0/6, 0/19` disabled `V1` and triggered `AssertionError` line 162 skipping `v4`!) → **`Sprint-85 v5`** (`ntl_sprint85_v5_grandmaster_fixed.ipynb`, **`V1=ON/OFF` safe + `StandardScaler` `gauss.fit` + `ATLAS-Lite`**, reuses uploaded `ntl-sprint85-v4-assets` unchanged; ready to submit).

---

## Current Progress & Main To-Do List

### Completed ✅
- [x] Proxy/drift audit of `231,036` open-pool rows → `35,278` `strict_clean` manifest (`audit_and_clean_data.py`)
- [x] Extracted 8-LLM `TRACE+Menger` (`688` cols) & `Qwen3-Embedding-8B` vectors (`qwen3_emb8b_train.npy`)
- [x] Trained 5-fold LoRA backbones: `deberta_v3_multires`, `llama31_8b_multires`, `gemma2_9b_multires`, `qwen3_8b_multiview (+z512)`, and `deberta_pairwise_sib`
- [x] Phase 3 & 4 offline evaluation (`evaluate_phase4_oof.py`) → **`0.86066` CV** / **`0.81414`** 50-draw MC
- [x] Packaged `kaggle_dataset_sprint85_v4` (`3448.4 MB`, bundling pristine `microsoft/deberta-v3-large` `873,673,253` bytes + `4` LoRA suites + `train_v4_ref.npz`) & uploaded to Kaggle (`manifest=yes`)
- [x] Diagnosed `v4` (`0.685`) `V1=OFF` `AssertionError` skip bug + `gauss.fit` unscaled feature bug + built **`Sprint-85 v5`** (`src/build_submission_v5.py` → `submissions/ntl_sprint85_v5_grandmaster_fixed.ipynb`, `44` clean `dataSources`, `ATLAS-Lite`, `StandardScaler` `gauss.fit`, end-to-end `V1=ON/OFF` tested in `258.7s`)

### Active & Next To-Do 🚀
- [ ] **Submit `Sprint-85 v5` on Kaggle:** Import `submissions/ntl_sprint85_v5_grandmaster_fixed.ipynb` (`GPU T4 x2`, `Internet OFF`, keep already-attached `ntl-sprint85-v4-assets`, optionally attach working `7-file` Flash + `19-file` GLM-5.3 GGUF mirrors), Commit (`smoke ok (manifest=yes)`), and **Submit**.

---

## Known Issues & Solutions

| # | Problem | Root Cause | Solution | Status |
|---|---|---|---|---|
| **1** | **`v1` LB dropped `0.730 → 0.7166`** | Cell 29 read `0730.ipynb`'s fallback `P_final`, dropping RanJeet `sibling_odds` + `40%` of `Residual` and double-repelling | `sprint85_v2_post.py` reconstructs exact `Z_exact` (`assert` parity) + runs GLM-protected `Slack-Sinkhorn` (`0` protected flips) | ✅ Resolved |
| **2** | **PyTorch `threading.local()` crash in `AtlasModel`** | Gradient checkpointing (`use_reentrant=False`) runs backward recomputation on autograd worker threads where `threading.local().labels` was `None` | Changed `class Route(threading.local):` → `class Route:` in `modal_phase4_sibling_atlas.py` | ✅ Resolved |
| **3** | **Llama-3.1-8B CUDA OOM on A100-40GB** | Backpropagating `max_len=384` without checkpointing exceeded `39.5 GiB` | Enabled non-reentrant gradient checkpointing + `enable_input_require_grads()` + `expandable_segments:True`, `max_len=320, bs=8, grad_accum=2` | ✅ Resolved |
| **4** | **Multi-GPU `device_map='auto'` mismatch in `TRACE`** | `input_ids` placed on `cuda:0` while `CausalLM.logits` outputs on `cuda:1` | Moved `targets` & `valid_mask` onto `logits.device` inside `extract_model_trace_features` | ✅ Resolved |
| **5** | **Slow $O(N^3)$ `capped_agglo` in 50-draw MC** | Full matrix `np.argmax` each step took `~25s` per draw | Exact incremental `row_arg`/`row_max` $O(N^2)$ `capped_agglo` (`0.40s` for `2,699` rows, `ARI=1.0`) | ✅ Resolved |
| **6** | **`deberta_pairwise_sib` OOM / L4 straggler** | `24` seqs × `435` tok OOM'd `A10G`; `L4` hit `1500s` timeout | Used `head128+tail64` (`192` tok), `bs=6, accum=2`, restricted folds `1..4` to `gpu=["A100-40GB","A100-80GB"]` (`~740s`/fold) | ✅ Resolved |
| **7** | **`pandas 3.x` / `nan_to_num` read-only `ValueError`** | Positional `0.0` passed to `np.nan_to_num` set `copy=False`; `grp.index.to_numpy()` returned read-only view | Use explicit keyword args `copy=True, nan=0.0, ...` and `.to_numpy().copy()` | ✅ Resolved |
| **8** | **Kaggle path trap (`DEB` & `BL` deleted / fine-tuned)** | Cell 23 removes `DEB`; `infer.py` deletes `/tmp/llama-3.1/8b`; `nlm-enc-v5` is fine-tuned | `sprint85_v2_pre_v1.py` resolves vanilla base dirs directly from `/kaggle/input/**/config.json` with weight-file checks | ✅ Resolved |
| **9** | **Windows PowerShell 5.1 / `cp1252` failures** | `&&` fails in PS 5.1 and `modal run` Unicode checkmarks crashed `cp1252` | Use `;` with `$ErrorActionPreference='Stop'` and set `PYTHONIOENCODING='utf-8'`, `PYTHONUTF8='1'` | ✅ Resolved |
| **10** | **`v2` LB dropped `0.730 → 0.679`** | (1) `nlm-enc-v5` mutated DeBERTa loaded instead of pristine base; (2) Pre-V1 (`deadline_h=6.35`) starved `V1`; (3) z-score Pre-V1 blend broke downstream margin gates; (4) `group_sim=0.65` + `thr=0.64` double-Sinkhorn over-merged prompts | `Sprint-85 v4` bundles pristine `microsoft/deberta-v3-large` (`873,673,253` bytes, tamper-checked), keeps `Cells 1–23 & 25–28` (`group_sim=0.70`) untouched, removes double-Sinkhorn, and runs entropy-matched GLM-locked Post-V1 fusion | ✅ Resolved |
| **11** | **`v4` LB scored `0.685` (`V1=OFF` skip bug)** | `jamesliebel` mirrors had `0` `.gguf` (`flash=0/6, glm53=0/19`) disabling `V1`; `reconstruct_exact_post_v1_lp` then hit `AssertionError` on `base_lp` vs `refined_lp` disagreement & Cell 29 `try/except` silently skipped `v4`, scoring bare `0.684+0.001` | `Sprint-85 v5` repairs disagreements in-place (works for BOTH `V1=ON` and `V1=OFF`), ignores `<1 MB` `232 B` stubs, and applies regime-aware fusion (`V1=ON`: `w_ens=0.26` GLM-locked; `V1=OFF`: `w_ens=0.42`, full upgrade) | ✅ Resolved |
| **12** | **Unscaled `X_tab` hurt `gauss.fit`** | `build_submission_v4.py` passed raw `X_tab_tr` (`n_tok=384`) alongside `[-2,+2]` z-scored log-probs into `gauss.fit`, dragging `v4` standalone down to `0.634` | `Sprint-85 v5` fits 5-fold leak-free `fit_oof_tab_lp` + applies `StandardScaler` (`std.max < 2.5` asserted) + includes `build_cross_model_ratios` | ✅ Resolved |
| **11** | **`v4` LB dropped to `0.685` (`V1=OFF` AssertionError skip)** | Without Flash/GLM-5.3 GGUFs (`0/6, 0/19`), `V1` disabled cleanly, `_v1_glm_mask` disagreed between `base_lp` and `refined_lp`, causing `reconstruct_exact_post_v1_lp` to raise `AssertionError` and Cell 29 `try/except` to skip the entire `v4` stack | `Sprint-85 v5` handles BOTH `V1=ON` and `V1=OFF` cleanly (`reconstruct_exact_post_v1_lp` falls back `base_lp[prot]` and repairs any argmax mismatch without raising; Cell 29 switches `(w_ens=0.26, max_flip=0.25)` vs `(w_ens=0.42, max_flip=0.40)`) | ✅ Resolved |
| **12** | **Unscaled `X_tab_tr` & wiped `232 B` GGUF stubs** | `gauss.fit` received raw `X_tab_tr` (`n_tok=384`) alongside `[-2,+2]` z-scores; `jamesliebel` mirrors wiped to `232 B` | `sprint85_v5_post.py` passes only `StandardScaler`-scaled `X_meta_tr` (`std.max < 2.5`) + `fit_oof_tab_lp` + `build_cross_model_ratios` into `gauss.fit`; Cell 2 & Cell 26 filter `.gguf > 1_000_000` bytes and drop `{21639905, 21641030, 21641805}` | ✅ Resolved |

---

## Build Phases

- **Phase 1: Data Hygiene & Classical Benchmark ✅ *(2026-11-28)*** — Audited `231,036` open-pool rows → `35,278` `strict_clean` manifest; lifted 5-fold CV `0.69240 → 0.74650` (`Track F+S+SoftCluster`).
- **Phase 2: Modal 5-LLM `TRACE` & 3 MultiRes Backbones ✅ *(2026-11-29 11:30)*** — Extracted 5-LLM `TRACE+Menger` (`0.46718` Joint 7-LLM) and trained `DeBERTa-v3`, `Llama-3.1-8B`, `Gemma-2-9B` (`0.76060` simple repulsion; verified `gauss.py + Slack-Sinkhorn` `0.83395`); built `v1` (`0.7166` LB).
- **Phase 3: `Qwen3-8B-MultiView` + Pairwise + `Sprint-85 v2` ✅ *(2026-11-29 15:27)*** — Added `Qwen3-Emb-8B` (`ARI=0.9956`), 8-LLM `TRACE`, `Qwen3-8B-MultiView (+z512)`, `deberta_pairwise_sib`, `Track S v2` → **`0.86029` CV** (`0.81393` 50-draw MC). Fixed `v1` bug, verified local GPU parity (`corr >= 0.99995`), passed Kaggle `49.9s` commit (`manifest=yes`).
- **Phase 4: Contrastive `Sibling-ATLAS` + `String-Kernel MMD²` + `Anti-Swap` ⏳ *(Active)*** — Training 5-fold `Qwen3-4B-Base` `Sibling-ATLAS` on Modal `A100` (`task-1225`), followed by `evaluate_phase4_oof.py` and `Sprint-85 v3`.
- **Phase 5: Kaggle Final Calibration & Ensemble Blend 📅 *(Planned)*** — Reconcile `Sprint-85 v2` & `v3` Public LB results and finalize final competition selection before competition deadline.

---

## Information Log (Chronological)

| Date & Time (IST) | Topic | Key Information |
|---|---|---|
| 2026-11-28 17:53 IST | Phase 1 Complete | Audited `231,036` open-pool rows -> `35,278` `strict_clean`. Lifted 5-fold CV `0.69240 → 0.74650` (`MC = 0.74069`); `strict_clean` beat raw external on every sibling cluster. |
| 2026-11-29 11:30 IST | Phase 2 Complete & `v1` Built | Finished 5-LLM `TRACE+Menger`, `DeBERTa-v3`, `Llama-3.1-8B`, `Gemma-2-9B` (`0.76060` cluster CV; `gauss.py + Slack-Sinkhorn` `0.83395`); built `ntl_sprint85_v1_clean_pb218_cluster.ipynb`. |
| 2026-11-29 14:15 IST | `v1` LB `0.7166` Post-Mortem | Found exact bug in `0730.ipynb` Cell 29: fallback `P_final` omitted RanJeet `sibling_odds` & `40%` of `Residual` updates before double repulsion. |
| 2026-11-29 14:43 IST | Phase 3 Complete (`0.86029` CV) | Finished `deberta_pairwise_sib` folds `1..4` (`A100`), upgraded `capped_agglo` (`O(N^2)`, `thr=0.64`, `ARI=0.9956`), achieved **`0.86029` inferred-cluster CV** & **`0.81393 ± 0.00986`** 50-draw MC; Modal total `$20.8703`. |
| 2026-11-29 14:50 IST | `Sprint-85 v2` Built & Verified | Built `kaggle_dataset_sprint85_v2` (`2,612.0 MB`), passed compile, Post-V1 invariance (`0` protected flips), & RTX 2070 SUPER LoRA parity (`deberta_v3 corr=0.999957`, `pairwise corr=0.999982`). |
| 2026-11-29 15:27 IST | Kaggle `Sprint-85 v2` Commit Passed | Attached `ntl-sprint85-v2-assets` (`48` inputs, `GPU T4 x2`), Commit exited cleanly in `49.9s` (`[sprint85_v2_pre_v1] smoke ok (manifest=yes)` & `[sprint85_v2_post] smoke ok`), queued for `~6.5h` hidden test rerun. |
| 2026-11-29 15:45 IST | Real-World Literature & Error Audit | Surveyed `arXiv:2410.20247`, `2502.12150`, `2610.19583`, `2407.15847`. Audited Phase 3 `377` errors (`Top-2=96.15%`, `Top-4=99.48%`); prototyped Stanford `4-View MMD²` (`0.5089` within Gemini-Flash) and wrote `evaluate_phase4_oof.py`. |
| 2026-11-29 17:19 IST | Phase 4 `Sibling-ATLAS` Relaunch | Fixed `threading.local()` backward crash (`class Route:`) in `modal_phase4_sibling_atlas.py`; active `task-1225` running Stage 1 Warmup + 5-fold training on Modal `A100`. |
| 2026-11-29 17:32 IST | Deep `rule_book_dk.md` + Git Init | Created `.gitignore` (`342 KiB` clean repo) & expanded `rule_book_dk.md` covering complete BOMs, error audits, cost ledger, issues, and rules; committed to local branch `main`. |
| 2026-11-29 17:49 IST | Phase 4 OOF Eval (`0.86066` CV) | Modal `Sibling-ATLAS` (`$23.7102` cum. spend, `0` active containers) collapsed to `NaN` so `evaluate_phase4_oof.py` cleanly skipped it; **Stanford 4-View MMD²** (`0.34190`) + **Two-Way EB** (`0.78991`) + **2×2 Anti-Swap** achieved **`0.86066`** 5-fold CV & **`0.81414 ± 0.01054`** 50-draw MC. |
| 2026-11-29 17:57 IST | `Sprint-85 v3` Built & Verified | Built `kaggle_dataset_sprint85_v3` (`2617.0 MB`, `13` Anti-Swap pairs) & `ntl_sprint85_v3_atlas_mmd_085plus.ipynb` (`36` cells, `47` `dataSources`, Kaggle `ntl-atlas-qwen3-8b-v1` `--atlas_mode lite`); all compile, Post-V1 invariance, Protected Sinkhorn, Anti-Swap & MMD² smoke checks passed (`4.3s`). |
| 2026-11-29 22:06 IST | `v2` `0.679` Post-Mortem & `v4` OOF | Isolated all 4 `v2` (`0.679`) bugs (`nlm-enc-v5` mutated DeBERTa base, Pre-V1 starving `V1`, `zscore_rows` margin compression, `0.64/0.65` double-Sinkhorn). `evaluate_v4_cpu_oof.py` (GPU XGB/MLP, `thr=0.70`, 5 Head+Tail 35k specialists) beat `0730_proxy` on all 4 regimes (`+0.0202` to `+0.0215`, `w_ens=0.22, w_fam=0.00`, `0` GLM flips). |
| 2026-11-29 22:51 IST | **`Sprint-85 v4` Built & Verified** | Built `kaggle_dataset_sprint85_v4` (`3448.4 MB`, bundling pristine `microsoft/deberta-v3-large` `873,673,253` bytes) & `ntl_sprint85_v4_pristine_postv1.ipynb` (`34` cells, `47` `dataSources`, `group_sim=0.70`, `V1_DEADLINE_H=8.35`). Passed tamper-rejection, entropy-match, GLM-lock, `<=25%` flip cap & `cuda:0` Fold-0 parity (`deberta_v3 corr=0.999957`, `pairwise corr=0.999982`) in `36.2s`. |
| 2026-12-02 12:23 IST | **`v4` `0.685` Post-Mortem & `v5` Built** | Diagnosed `v4` `0.685`: `V1` was off (`flash=0/6, glm53=0/19`), triggering `AssertionError` line 162 that skipped `v4` completely, plus unscaled `gauss.fit`. Built **`Sprint-85 v5`** (`src/build_submission_v5.py` → `ntl_sprint85_v5_grandmaster_fixed.ipynb`, reusing `ntl-sprint85-v4-assets` unchanged, `44` `dataSources`, `ATLAS-Lite`, scaled `gauss.fit`, `V1=ON/OFF` safe). Passed all 5 verification & OOF suites in `258.7s` (`v1_off Full70 +0.01520 / SP +0.02965`; `v1_on Full70 +0.01925 / K1..5 +0.01756`; `cuda:0` parity `0.999957 / 0.999982`). |
| 2026-12-02 12:23 IST | **`v4` `0.685` Post-Mortem & `Sprint-85 v5` Built** | Diagnosed `0.685`: `V1=OFF (0/6, 0/19)` triggered `AssertionError` in `reconstruct_exact_post_v1_lp`, silently skipping `v4` down to bare `infer.py + Residual`. Built `build_submission_v5.py` -> `ntl_sprint85_v5_grandmaster_fixed.ipynb` (`44` `dataSources`, `--atlas_mode lite`, `>1MB` GGUF filter, scaled `gauss.fit` `std<2.5`, `V1=ON/OFF` support); beats baseline in `V1=OFF` (`SP 0.69351`, `K1..5 0.75613`, `Full70 0.76134`) & `V1=ON` (`SP 0.70092`, `K1..5 0.78085`, `Full70 0.78502`); all checks passed (`258.7s`). |

---

## Rules for AI Assistant

> **MANDATORY: Any AI assistant working on this project MUST follow these rules.**  
> **Read this entire document before writing any code or modifying any files.**

### Rule 1 — Read Before You Act
- **Always read this full `rule_book_dk.md`** before touching any scripts, notebooks, or Modal jobs.
- Check the **Verified Scoreboard**, **Known Issues & Solutions**, and **Information Log** first so prior fixes are never regressed.

### Rule 2 — Strict Workspace & Read-Only Legacy Safety
- **NEVER** modify, delete, or overwrite anything inside `I:\llm\inputs`, `I:\llm\experiments`, `I:\llm\logs`, or `I:\llm\workspace`.
- Write all project scripts, configs, notebooks, docs, and outputs strictly inside `I:\llm\sprint_85\` (`I:\llm\hf_cache\` only for HuggingFace downloads).

### Rule 3 — Strict `$0` Out-of-Pocket & Cloud Circuit Breaker
- **NEVER** incur paid API or GPU charges (`$0.00` cash limit) and **NEVER** spend the user's `~250` Google Colab compute units.
- Enforce `MAX_BUDGET_USD = 25.00` via `modal_phase2/spend_ledger.py` (inside free `$30.00/mo` credit) and confirm `0` active containers via `python -m modal container list` whenever Modal jobs finish or error.

### Rule 4 — Kaggle Submission Anti-Regression Invariants
- Preserve all `47` baseline `dataSources` cleanly alongside private `ntl-sprint85-v2-assets` / `v3` inputs, and keep `/kaggle/input/**/config.json` weight checks intact (`DEB`/`BL` safety).
- Never drop RanJeet `sibling_odds`, `fable_return`, or `Residual` updates in Cell 29; always assert exact `reconstruct_exact_post_v1_lp` decision parity before applying GLM-protected `Slack-Sinkhorn` (`0` protected flips allowed).
- Every release script (`build_submission_v*.py`) must pass compile check, Post-V1 invariance check, and local GPU `peft`-free LoRA forward-pass parity (`corr > 0.999`) before upload.

### Rule 5 — Truthfulness, Timestamped Logging & Git Sync
- Report only directly observed CV metrics, confusion counts, and spend numbers; evaluate every new pillar on both canonical 5-fold prompt-disjoint CV and the 50-draw Dirichlet($\alpha=1.5$) partial-prompt simulator.
- Update `**Last Updated**`, `**Previous Updates**`, and **Information Log (Chronological)** (IST, UTC+5:30) after every completed phase or submission.
- Keep `.gitignore` excluding all multi-GB binaries (`*.safetensors`, `*.parquet`, `*.npz`, `*.npy`, `*.zip`, `kaggle_dataset_sprint85_v*/`), and push every clean milestone to `origin main`.

---

## Reference Links

- **Main GitHub Repository:** `https://github.com/Dakshankarthic/lllm.git`
- **Stanford Model Equality Testing (String-Kernel MMD):** [`arXiv:2410.20247`](https://arxiv.org/abs/2410.20247) — [`github.com/irenasaracay/model-equality-testing`](https://github.com/irenasaracay/model-equality-testing)
- **Idiosyncrasies in Large Language Models:** [`arXiv:2502.12150`](https://arxiv.org/abs/2502.12150)
- **KAIST ATLAS & MAABench:** [`arXiv:2610.19583`](https://arxiv.org/abs/2610.19583)
- **LLMmap Active Fingerprinting:** [`arXiv:2407.15847`](https://arxiv.org/abs/2407.15847) — [`github.com/pasquini-dario/LLMmap`](https://github.com/pasquini-dario/LLMmap)

---

## How to Continue in a New Chat Session

Copy and paste this into any new AI chat session to restore full context:

> **Project:** Name That LLM — Sprint-85 (18-Class LLM Authorship Attribution)  
> **Repo:** `I:\llm\sprint_85` (Git branch `main`)  
> **Master Reference:** `I:\llm\sprint_85\rule_book_dk.md` — contains full multi-pillar architecture, BOM tables, `$0` budget rules, verified `0.86029` CV scoreboard, known issues, and AI assistant rules.  
> **Current Phase:** Phase 4 (`Sprint-85 v3`) — Contrastive `Sibling-ATLAS` (`Qwen3-4B-Base`), Stanford `String-Kernel MMD²`, and `2×2 Anti-Swap` Resolver (while `Sprint-85 v2` scores on Kaggle).  
> **Read the ENTIRE `rule_book_dk.md` first — especially the "Rules for AI Assistant" section — before proposing changes or writing code.**
