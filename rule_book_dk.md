# Name That LLM — Sprint-85 Multi-Pillar Authorship Attribution

> **Project Owner:** Dakshan Karthic  
> **Start Date:** November 2026  
> **Last Updated:** 2026-11-29 17:25 IST  
> **Previous Updates:** 2026-11-29 15:30 IST | 2026-11-29 14:50 IST | 2026-11-29 11:30 IST | 2026-11-28 17:53 IST  
> **Phase Status:** Phases 1–3 Complete & Submitted (`Sprint-85 v2` live on Kaggle, 5-fold CV = `0.86029` / 50-Draw Simulator = `0.81393 ± 0.00986`).  
> **Current Status:** Phase 4 (`Sprint-85 v3`) — Contrastive `Sibling-ATLAS` (`Qwen3-4B-Base`) training on Modal `A100`, Stanford String-Kernel `MMD²`, and `2×2 Anti-Swap` Resolver for `>0.85` LB target; initializing Git remote sync + permanent `rule_book_dk.md`.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Architecture & Signal Pillars](#architecture--signal-pillars)
- [Compute, Storage & Cost Ledger](#compute-storage--cost-ledger)
- [Directory & Codebase Map](#directory--codebase-map)
- [Verified Scoreboard (5-Fold CV & Simulator)](#verified-scoreboard-5-fold-cv--simulator)
- [Current Progress & To-Do List](#current-progress--to-do-list)
- [Known Issues & Solutions](#known-issues--solutions)
- [Build Phases](#build-phases)
- [Information Log (Chronological)](#information-log-chronological)
- [Rules for AI Assistant](#-rules-for-ai-assistant)
- [Reference Links](#reference-links)
- [How to Continue in a New Chat Session](#how-to-continue-in-a-new-chat-session)

---

## Project Overview

**Name That LLM (Sprint-85)** is a first-principles, modular ensemble system built for the Kaggle Featured Code Competition *Name That LLM* (18 frontier models across 6 labs, Balanced Accuracy metric on `~4,000` hidden test passages, strict `9h` `2×T4` GPU offline rerun limit).

Rather than relying on a single classifier or trusting noisy proxy-contaminated external dumps, Sprint-85 stacks orthogonal signal pillars across cleaned external data, cross-model perplexity curvature, diverse fine-tuned MultiRes/MultiView backbones, pairwise sibling comparison, empirical Bayes prompt denoising, bounded `Slack-Sinkhorn` assignment, and contrastive intra-family likelihood modeling (`Sibling-ATLAS` + `String-Kernel MMD²`).

### Key Competition & Data Specs

| Parameter | Specification | Notes |
|---|---|---|
| **Task** | 18-Class LLM Authorship Attribution | Mean per-class recall (`balanced_accuracy_score`) |
| **Official Train Set** | `2,699` passages (`150` unique `prompt_id` groups) | Balanced ~150/class; ~18 models per prompt group |
| **Hidden Test Set** | `~4,000` passages (`KAGGLE_IS_COMPETITION_RERUN`) | Offline `2×T4` GPU (`32 GB` VRAM), `Internet = Off`, `<= 9h` |
| **Clean External Pool** | `35,278` `strict_clean` rows (`6,300` multi-model groups) | Filtered from `231,036` `ntl_open_pool.parquet` rows (`flag_kb_proxy`, regen & drift removed) |
| **18 Target Classes** | `claude-{fable-5, opus-4-6, opus-4-8, opus-5, sonnet-5}`, `gemini-{3.1-pro-preview, 3.6/3.7/3.8-flash}`, `glm-5.3`, `glm-5.3-flash`, `gpt-{5.5, 5.6-luna/sol/terra, 6-astra}`, `kimi-k3`, `qwen3.8-max` | Top-4 remaining confusion pairs sit inside sibling families (`gemini-3.6/3.7/3.8`, `gpt-5.6-*`, `claude-fable-5 <-> glm-5.3`, `kimi-k3 <-> gpt-5.5`) |
| **CV Split Standard** | Canonical 5-fold prompt-disjoint (`fold{0..4}/split.json`) | Zero `prompt_id` leakage across train/val folds |
| **Prompt Clustering** | `Qwen3-Embedding-8B` `capped_agglo(cap=18, thr=0.64)` | `ARI = 0.9956` on validation folds (`0.9873` partial prompts) |

---

## Architecture & Signal Pillars

```
Official train.csv (2,699) + Host-Matched strict_clean (35,278 / 14,400 sampled)
   ├── Pillar 1 (Track S v2): 4-View LinearSVC (Char 3-5, Word 1-3, Shape, Function-Word)
   ├── Pillar 2 (Track A 10-LLM Lie-Detector): 8 Modal Causal LLMs + GLM PB-212 (TRACE + Menger Curvature)
   ├── Pillar 3 (Track D 4x MultiRes/View LoRAs): DeBERTa-v3-Large, Llama-3.1-8B, Gemma-2-9B, Qwen3-8B (+z512)
   ├── Pillar 4 (Track P Pairwise Cross-Encoder): DeBERTa-v3-Large Sibling Pair Comparator
   ├── Pillar 5 (Phase 4 Contrastive Attribution): 5-Fold Sibling-ATLAS (Qwen3-4B-Base) + 4-View String-Kernel MMD^2
   └── Pillar 6 (Joint Set Inference):
         Two-Way Empirical Bayes (gauss.py, d=128) + Level-2 Meta (LR+XGB+MLP)
            ──► Pre-V1 Blend into 0730 Base (FINAL_LOGITS)
            ──► V1 Causal Prefix Likelihood (GLM-5.3 + Flash + PB-212)
            ──► GLM-Protected Slack-Sinkhorn (thr=0.64) [+ 2x2 Anti-Swap Resolver]
            ──► Joint Typographic Invariants (" — ", curly quotes, "—")
```

### Typographic Hard Invariants
- ` — ` (spaced em-dash) → only `{"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}`
- `’`, `‘`, `“`, `”` (curly quotes/apostrophes) → forbids all `claude-*` and `glm-*`
- `—` (any em-dash) → forbids all `gemini-*`

---

## Compute, Storage & Cost Ledger

| Resource | Usage & Allocation | Financial Constraint |
|---|---|---|
| **Out-of-Pocket Cash** | Local orchestration, Phase 1 CV, `build_submission_v2.py` parity verification | **`$0.00`** strictly |
| **Google Colab** | Reserved emergency compute (`~250` compute units) | **`0` units spent** |
| **Local PC GPU** | `NVIDIA GeForce RTX 2070 SUPER (8 GB)` — Phase 1 + CPU/XGBoost Meta + DeBERTa GPU parity tests | Unlimited / `$0.00` |
| **Modal Cloud (`dakshankarthic6`)** | Free tier (`$30.00/mo`, resets Dec 1); circuit breaker `MAX_BUDGET_USD = 25.00` in [spend_ledger.py](modal_phase2/spend_ledger.py) | **`$20.8703 / $25.00`** recorded after Phase 3 (`modal container list` verified `0` idle containers) |
| **Kaggle Submission GPU** | Offline `GPU T4 x2` (`32 GB` VRAM), `9h` limit (`v2` runtime `~6.0–6.75h`, pre-V1 hard deadline `6.35h`) | Free competition rerun quota |

---

## Directory & Codebase Map

| Path (under `I:\llm\sprint_85\`) | Purpose | Tracked in Git? |
|---|---|---|
| `rule_book_dk.md` | Master engineering log, architecture spec & AI rules (this file) | Yes |
| `src/audit_and_clean_data.py` | Audits `231,036` open-pool rows, scores host-likeness, builds `strict_clean` manifest | Yes |
| `src/run_phase1_tracks.py` | Phase 1 5-fold benchmark, `Track S/F/E/B`, `apply_typographic_invariants`, 50-draw MC simulator | Yes |
| `src/tune_submission_post.py` | Calibrates `PB-212` matrix (`54 + 61 + 18 diffs + 79 stylo`) & compressed `strict_clean` indices | Yes |
| `src/build_submission_v1.py` | Initial `v1` notebook builder (archived; exposed Cell 29 bug on LB `0.7166`) | Yes |
| `src/build_submission_v2.py` | Builds private dataset folder (`2,612 MB`) & bug-fixed `v2` notebook + GPU parity tests | Yes |
| `modal_phase2/spend_ledger.py` | Process-safe `$25.00` Modal budget circuit breaker & JSONL ledger | Yes |
| `modal_phase2/trace_features.py` | 58-dim GPU vectorized `TRACE` Markov transitions + Fast-DetectGPT + Menger curvature | Yes |
| `modal_phase2/modal_track_a_multillm_trace.py` | Extracts 5-LLM `TRACE+Menger` features (`gemma2_9b`, `llama31_8b`, `mistral_7b`, `qwen25_7b`, `qwen3_4b`) | Yes |
| `modal_phase2/modal_phase3_14b_trace_and_qemb.py` | Adds `qwen3_14b`, `qwen25_14b`, `qwen3_8b` + `Qwen3-Embedding-8B` normalized vectors | Yes |
| `modal_phase2/modal_track_d_fresh_lora.py` | 5-fold `DeBERTa-v3-Large` MultiRes LoRA training | Yes |
| `modal_phase2/modal_track_d_llm_lora.py` | 5-fold `Llama-3.1-8B` & `Gemma-2-9B` MultiRes LoRA training | Yes |
| `modal_phase2/modal_phase3_qwen3_8b_multiview.py` | 5-fold `Qwen3-8B-Base` 10-view MultiView LoRA + `z512` bottleneck | Yes |
| `modal_phase2/modal_phase3_pairwise_comparators.py` | 5-fold `DeBERTa-v3-Large` cross-passage pairwise sibling comparator | Yes |
| `modal_phase2/modal_phase4_sibling_atlas.py` | Phase 4 contrastive 5-fold `Sibling-ATLAS` (`Qwen3-4B-Base`, KAIST ATLAS + swap loss) | Yes |
| `modal_phase2/evaluate_phase2_oof.py` / `evaluate_phase3_oof.py` / `evaluate_phase4_oof.py` | Strict leak-free 5-fold CV + 50-draw Dirichlet partial-prompt simulators | Yes |
| `results/*.json`, `checkpoints/*/fold*/meta.json` | All verified metrics, hyperparameters, per-fold validation scores & spend records | Yes |
| `submissions/*.ipynb`, `baselines/*.ipynb` | Kaggle notebooks (`0730.ipynb` baseline, `v1`, `v2` bug-fixed Phase 3) | Yes |
| `*.safetensors`, `*.parquet`, `*.npz`, `*.npy`, `*.zip`, `kaggle_dataset_sprint85_v*/` | Multi-GB checkpoints & datasets | **No (`.gitignore`d)** |

---

## Verified Scoreboard (5-Fold CV & Simulator)

All CV numbers were evaluated strictly out-of-fold (`2,699` passages, `150` prompt groups, zero prompt leakage):

| Pipeline / Track | Full 5-Fold OOF BA | 50-Draw Dirichlet ($\alpha=1.5$) + Partial Prompts ($k \in [1..18]$) | Notes |
|---|---:|---:|---|
| `Track 0`: `BaseBlend` (`PB115 + WeMM + Q8`) | `0.69240` | `0.69099 ± 0.01031` | Frozen public baseline reference |
| Phase 1: `Track S` (From-Scratch + Cluster/Typo) | `0.53271` | `0.53390 ± 0.00996` | `0` external weights (`plain=0.49491`) |
| Phase 1: `Track F+S+SoftCluster` | `0.74650` | `0.74069 ± 0.01127` | Clean external data + TF-IDF soft repulsion |
| Phase 2: `Grandmaster_Cluster` | `0.76060` | — | Added 5-LLM `TRACE+Menger` + `DeBERTa/Llama31/Gemma2` |
| Phase 3: `10-LLM Lie-Detector` (+QwenCluster) | `0.48979` | — | `8-LLM` raw `0.21378`, centered `0.28232` |
| Phase 3: `Track S v2` (4-View `strict_clean` SVC) | `0.49010` | — | Char + Word + Shape + Function-Word |
| Phase 3: `Pure Non-Public Stack` (+SlackSinkhorn) | `0.73687` | `0.68553 ± 0.01421` | `single=0.61905` (zero public Kaggle checkpoints) |
| Phase 3: `Two-Way Empirical Bayes` (`gauss.py`) | `0.78879` | — | Inferred Qwen3-Emb `ARI=0.9956` (`oracle=0.78916`) |
| **Phase 3: `Single-Passage` (No Clusters)** | **`0.76504`** | `0.76363 ± 0.00989` | Pure per-passage accuracy |
| **Phase 3: `Final InferredQ + Slack-Sinkhorn`** | **`0.86029`** | **`0.81393 ± 0.00986`** | Oracle ceiling `0.85215`; **18/18 classes improved** |

### Kaggle Leaderboard Submissions Log

| Version | Notebook | Public LB | Notes / Status |
|---|---|---:|---|
| Baseline (`0730.ipynb`) | `name-that-llm-glm-queue-ramp-sibling-residuals-0730.ipynb` | `0.730` | Public reference (`47` inputs) |
| **`Sprint-85 v1`** | `submissions/ntl_sprint85_v1_clean_pb218_cluster.ipynb` | `0.7166` | Exposed Cell 29 fallback-`P_final` overwrite + double-repulsion bug (fixed in `v2`) |
| **`Sprint-85 v2`** | `submissions/ntl_sprint85_v2_phase3_085.ipynb` | *Pending rerun* | `FAST_COMMIT` passed in `49.9s` (`manifest=yes`, `48` inputs, `GPU T4 x2`). GPU forward parity verified (`corr >= 0.99995`) |
| **`Sprint-85 v3`** | *(In Development — Phase 4)* | *Target `>0.85`* | Adds 5-fold `Sibling-ATLAS` (`Qwen3-4B`) + Stanford `MMD²` + `2×2 Anti-Swap` + enabled `infer.py --atlas_mode lite` |

---

## Current Progress & To-Do List

### Completed ✅
- [x] Audited `231,036` open-pool rows & extracted `35,278` `strict_clean` host-matched rows (`clean_pool_manifest.parquet`)
- [x] Extracted 8-LLM `TRACE+Menger` features + `Qwen3-Embedding-8B` vectors (`qwen3_emb8b_train.npy`)
- [x] Trained 5-fold LoRA checkpoints for `deberta_v3_multires`, `llama31_8b_multires`, `gemma2_9b_multires`, `qwen3_8b_multiview`, and `deberta_pairwise_sib`
- [x] Reached **`0.86029`** inferred-cluster 5-fold CV & **`0.81393`** 50-draw simulator via Two-Way Empirical Bayes (`gauss.py`) + Bounded `Slack-Sinkhorn`
- [x] Diagnosed `v1` (`0.7166`) Cell 29 bug, engineered `Sprint-85 v2` (`peft`-free inference + GLM-protected Sinkhorn + `PB-212`), passed local GPU parity tests & Kaggle `FAST_COMMIT` (`49.9s`)
- [x] Prototyped Stanford 4-view `String-Kernel MMD²` (`0.5089` standalone within Gemini-Flash) & designed Phase 4 `evaluate_phase4_oof.py`

### Active & Next To-Do 🚀
- [ ] **Git Remote Sync:** Commit clean `I:\llm\sprint_85\` codebase + `rule_book_dk.md` and push to user's GitHub remote (`origin main`)
- [ ] **Phase 4 Modal Training:** Finish 5-fold `qwen3_4b_sibling_atlas` (`modal_phase4_sibling_atlas.py`, currently running Warmup + Folds `0..4` on `A100` after `Route` fix) & confirm `0` active Modal containers
- [ ] **Phase 4 Evaluation:** Run `modal_phase2/evaluate_phase4_oof.py` to benchmark `Sibling-ATLAS` + `String-Kernel MMD²` + `2×2 Anti-Swap` on 5-fold CV & 50-draw simulator
- [ ] **Build & Verify `Sprint-85 v3`:** Write `src/build_submission_v3.py`, package `kaggle_dataset_sprint85_v3`, enable `infer.py --atlas_mode lite`, and verify parity before Kaggle upload
- [ ] **Log Kaggle Scores:** Record `Sprint-85 v2` Public LB result once the ~6.5h rerun finishes

---

## Known Issues & Solutions

| # | Problem | Root Cause | Solution | Status |
|---|---|---|---|---|
| **1** | **`v1` LB dropped `0.730 → 0.7166`** | Cell 29 used `0730.ipynb`'s incomplete `P_final` (dropped RanJeet `sibling_odds` and 40% of `Residual` updates) and double-repelled `infer.py` outputs | `sprint85_v2_post.py` reconstructs exact post-V1 posterior (`reconstruct_exact_post_v1_lp`) and runs GLM-protected `Slack-Sinkhorn` | ✅ Resolved |
| **2** | **`threading.local()` crash in `AtlasModel` backward** | PyTorch `use_reentrant=False` gradient checkpointing executes backward recomputation on autograd threads where `threading.local().labels` was `None` | Replaced `class Route(threading.local):` with plain `class Route: labels = None` in `modal_phase4_sibling_atlas.py` | ✅ Resolved |
| **3** | **Multi-GPU `device_map='auto'` mismatch in `TRACE`** | `input_ids` resided on `cuda:0` while `CausalLM.logits` returned on `lm_head` (`cuda:1`) | Moved `targets` and `valid_mask` onto `logits.device` inside `extract_model_trace_features` | ✅ Resolved |
| **4** | **Slow $O(N^3)$ `capped_agglo` in MC draws** | Recomputing full `np.argmax` over `N×N` every merge step took ~25s/draw | Implemented exact incremental `row_arg`/`row_max` $O(N^2)$ `capped_agglo` (`0.40s` for `2,699` rows, `ARI = 1.0`) | ✅ Resolved |
| **5** | **`pandas 3.x` / `nan_to_num` read-only ValueError** | Positional `0.0` passed to `np.nan_to_num(arr, 0.0, ...)` set `copy=False`; `grp.index.to_numpy()` returned read-only view | Always pass explicit `copy=True, nan=0.0, posinf=0.0, neginf=0.0` and `.to_numpy().copy()` | ✅ Resolved |
| **6** | **Kaggle Base Path Pitfall (`DEB` & `BL`)** | `infer.py` deletes `/tmp/llama-3.1/8b` and Cell 23 deletes `DEB`; `nlm-enc-v5` is fine-tuned, not vanilla DeBERTa | `sprint85_v2_pre_v1.py` discovers vanilla `/deberta-v3-large/`, `/llama-3-1-8b-base/`, etc. from `/kaggle/input/**/config.json` with weight-file checks | ✅ Resolved |
| **7** | **External Data `kimi_gpt` Regression** | Uncleaned `ntl_open_pool.parquet` proxy rows caused heavy domain drift | `audit_and_clean_data.py` filters to `35,278` proxy-free host-matched `strict_clean` rows | ✅ Resolved |

---

## Build Phases

- **Phase 1: Data Audit & Classical Ensemble ✅** — Audited open pool (`35,278` `strict_clean` rows), built stylometry + `Track S/E/F/B` (`0.69240 → 0.74650`).
- **Phase 2: Cloud 5-LLM `TRACE` & 3 MultiRes Backbones ✅** — Extracted 5-LLM `TRACE+Menger` and trained `DeBERTa-v3-Large`, `Llama-3.1-8B`, `Gemma-2-9B` (`0.76060` fixed cluster CV; discovered `gauss.py + Slack-Sinkhorn` jump to `0.83395`).
- **Phase 3: `Qwen3-8B-MultiView` + `Pairwise DeBERTa` + `Sprint-85 v2` ✅** — Added `Qwen3-Emb-8B` clustering (`thr=0.64, ARI=0.9956`), 8-LLM `TRACE`, `Qwen3-8B-MultiView (+z512)`, Pairwise DeBERTa -> **`0.86029` CV** (`0.81393` 50-draw MC). Built & committed `Sprint-85 v2` (`49.9s` smoke pass).
- **Phase 4: Contrastive `Sibling-ATLAS` + `String-Kernel MMD²` + `Anti-Swap` ⏳** — Research-backed intra-family separation (`arXiv:2610.19583`, `arXiv:2410.20247`); currently training 5-fold `Qwen3-4B-Base` `Sibling-ATLAS` on Modal `A100` for `Sprint-85 v3`.

---

## Information Log (Chronological)

| Date & Time (IST) | Topic | Key Information |
|---|---|---|
| 2026-11-28 17:53 IST | Phase 1 Complete | Audited `231,036` external rows -> `35,278` `strict_clean`. Phase 1 CV reached `0.74650` (`MC = 0.74069`); proved `strict_clean` beats raw external on all 4 sibling clusters. |
| 2026-11-29 11:30 IST | Phase 2 Modal Backbones + `v1` Submission | Trained 5-LLM `TRACE`, `DeBERTa-v3`, `Llama-3.1-8B`, `Gemma-2-9B`. Phase 2 reached `0.76060` (`gauss.py + SlackSinkhorn` `0.83395` exploratory). Generated `ntl_sprint85_v1_clean_pb218_cluster.ipynb`. |
| 2026-11-29 14:15 IST | `v1` LB `0.7166` Root-Cause Diagnosis | User reported `0.7166` LB. Diagnosed Cell 29 fallback `P_final` bug stripping RanJeet `sibling_odds` & `40%` of `Residual` + double repulsion. |
| 2026-11-29 14:43 IST | Phase 3 Complete (`0.86029` CV) | Finished `Qwen3-Emb-8B` (`ARI=0.9956`), `Qwen3-8B-MultiView (+z512)`, `deberta_pairwise_sib` 5-fold, `Track S v2`. Full inferred CV = **`0.86029`**, 50-draw MC = **`0.81393 ± 0.00986`**. Total Modal spend = `$20.8703`. |
| 2026-11-29 14:50 IST | `Sprint-85 v2` Verified & Built | Packaged `kaggle_dataset_sprint85_v2` (`2,612.0 MB`), passed compile, Post-V1 invariance (`0` protected flips), and local RTX 2070 SUPER LoRA parity (`deberta_v3 corr=0.999957`, `pairwise corr=0.999982`). |
| 2026-11-29 15:27 IST | Kaggle `Sprint-85 v2` Commit Passed | User attached `ntl-sprint85-v2-assets` (`48` inputs) and ran Kaggle Commit: exited clean in `49.9s` with `[sprint85_v2_pre_v1] smoke ok (manifest=yes)` and `[sprint85_v2_post] smoke ok`. |
| 2026-11-29 15:45 IST | Real-World Attribution Research & Phase 4 Design | Surveyed Stanford *Model Equality Testing* (`2410.20247`), CMU *Idiosyncrasies* (`2502.12150`), KAIST *ATLAS* (`2610.19583`), and *LLMmap* (`2407.15847`). Audited Phase 3 `377` errors (`Top-2 recall = 96.15%`, symmetric sibling swaps). |
| 2026-11-29 17:19 IST | Phase 4 `Sibling-ATLAS` Relaunch | Fixed `threading.local()` autograd backward bug in `modal_phase4_sibling_atlas.py` (`class Route:`); relaunched Stage 1+2 on Modal `A100` (`task-1225`). |
| 2026-11-29 17:25 IST | Master `rule_book_dk.md` & Git Setup | Created `rule_book_dk.md` and `.gitignore` inside `I:\llm\sprint_85` for Git remote synchronization (`main`). |

---

## Rules for AI Assistant

> **MANDATORY: Any AI assistant working on this project MUST follow these rules.**  
> **Read this entire document before writing any code or modifying configurations.**

### Rule 1 — Read Before You Act
- **Always read this full `rule_book_dk.md`** before modifying pipelines or submitting new versions.
- Check the **Verified Scoreboard**, **Known Issues & Solutions**, and **Information Log** before proposing experiments.

### Rule 2 — Strict Workspace & Read-Only Legacy Safety
- **NEVER** modify anything in `I:\llm\inputs`, `I:\llm\experiments`, `I:\llm\logs`, or `I:\llm\workspace`.
- Write all project scripts, docs, configs, and artifacts strictly inside `I:\llm\sprint_85\` (`I:\llm\hf_cache\` only for HF downloads).

### Rule 3 — Strict `$0` Out-of-Pocket & Cloud Circuit Breaker
- **NEVER** spend paid cash (`$0.00` limit) and **NEVER** consume the user's `~250` Google Colab compute units.
- Keep cumulative Modal usage strictly below `MAX_BUDGET_USD = $25.00` via `modal_phase2/spend_ledger.py` and always run `python -m modal container list` to confirm `0` active containers when finished.

### Rule 4 — Anti-Regression Kaggle Submission Invariants
- Never drop `RanJeet` `sibling_odds`, `fable_return` (`_protect`), or `Residual` updates in Cell 29; always validate `reconstruct_exact_post_v1_lp` decision parity before applying protected `Slack-Sinkhorn`.
- Run automated compile + Post-V1 invariance + `peft`-free LoRA GPU forward-pass parity (`corr > 0.999`) before releasing any new submission notebook.
- Never extrapolate or fabricate unprinted CV metrics; always evaluate both Full 5-Fold Prompt-Disjoint OOF and the **50-Draw Dirichlet($\alpha=1.5$) + Partial-Prompt Simulator**.

### Rule 5 — Log & Sync Git Consistently
- Update **Information Log (Chronological)**, **Last Updated**, and **Previous Updates** whenever a major milestone finishes.
- Keep `.gitignore` blocking all multi-GB binary checkpoints (`*.safetensors`, `*.parquet`, `*.npz`, `*.npy`, `*.zip`, `kaggle_dataset_sprint85_v*/`), and push completed milestones cleanly to `origin main`.

---

## Reference Links

- **Stanford Model Equality Testing (String-Kernel MMD):** [`arXiv:2410.20247`](https://arxiv.org/abs/2410.20247)
- **Idiosyncrasies in Large Language Models:** [`arXiv:2502.12150`](https://arxiv.org/abs/2502.12150)
- **KAIST ATLAS & MAABench:** [`arXiv:2610.19583`](https://arxiv.org/abs/2610.19583)
- **LLMmap Active Fingerprinting:** [`arXiv:2407.15847`](https://arxiv.org/abs/2407.15847)

---

## How to Continue in a New Chat Session

Copy and paste this into any new AI chat session to restore full context:

> **Project:** Name That LLM — Sprint-85 (18-Class LLM Authorship Attribution)  
> **Repo:** `I:\llm\sprint_85` (branch `main`)  
> **Master Reference:** `I:\llm\sprint_85\rule_book_dk.md` — contains full signal architecture, `$0` budget rules, verified CV/simulator scoreboard, known issues, and AI assistant rules.  
> **Current Phase:** Phase 4 (`Sprint-85 v3`) — finishing contrastive `Sibling-ATLAS`, Stanford `String-Kernel MMD²`, and `2×2 Anti-Swap` on top of Phase 3 (`0.86029` inferred-cluster CV).  
> **Read the ENTIRE `rule_book_dk.md` first — especially the "Rules for AI Assistant" section — before proposing changes or writing code.**
