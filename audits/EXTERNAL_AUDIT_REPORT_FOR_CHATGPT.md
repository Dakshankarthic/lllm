# Sprint-85 v5.3 — External Audit Dossier (paste into ChatGPT)

## Prompt to give ChatGPT
> You are an adversarial Kaggle/ML code auditor. Attached: `src/build_submission_v5.py` (builds the notebook + embeds `sprint85_v5_post.py`), `submissions/ntl_sprint85_v5_grandmaster_fixed.ipynb`, `audits/v5_verification_log.txt`, `results/v5_grandmaster_results.json`. The notebook runs on Kaggle (2x T4, 9h limit, internet off) for the "Name That LLM" 18-class authorship task. Find any bug that could (a) crash, (b) silently skip the post-fusion stage, (c) exceed 9h, (d) leak data / mismatch train-vs-test feature distributions, (e) lower the leaderboard score vs the 0.730 baseline. Cite file/line. Do not assume anything passes; check each claim against the code.

## Score history & root causes
| Version | LB | Cause |
|---|---|---|
| baseline `0730` | 0.730 | reference |
| v1 | 0.7166 | Cell 29 used fallback `P_final`, dropping sibling_odds + 40% of Residual updates |
| v2 | 0.679 | mutated DeBERTa base dir matched; pre-V1 stage starved V1; zscore compressed margins; group_sim 0.65 + 2nd Sinkhorn over-merged |
| v4 | 0.685 | GLM GGUF mirrors wiped -> V1 off -> `reconstruct_exact_post_v1_lp` AssertionError -> whole v4 skipped silently; unscaled `gauss.fit` input |

## Fixes in v5.1 -> v5.3 (this pass)
1. Cell 22 left identical to baseline (no `--atlas_mode`; atlas would dilute 16 blend members and run before GSQ/Native stages).
2. `V1_DEADLINE_H = 8.20` (was 8.8) to leave room for post-V1 before 9h.
3. `safe_zscore_rows` (handles -inf/NaN/extreme negatives) on all log-prob streams.
4. `reconstruct_exact_post_v1_lp` takes `base_glm_mask`; under V1=OFF GLM rows keep `base_lp` margins (tie-break bump only as last resort, logged).
5. TF-IDF vectorizers fit on train+ext only (non-transductive); family specialists vectorize once.
6. Train OOF and test tabular/meta predictors both use the same multi-C LogisticRegression (removed LGBM/XGB mismatch).
7. **v5.2 Kaggle `transformers 5.x` fix:** Replaced `AutoModel.from_pretrained(None, config=cfg, state_dict=...)` with `AutoModel.from_config(cfg)` + `load_state_dict(clean_sd, strict=False)` (`missing=[]`, `max_abs_diff=0.0`), plus `dtype`/`torch_dtype` fallback in `score_llm_and_optional_lora`.
8. **v5.3 Kaggle `2x T4` thread-local `torch.no_grad()` fix:** Added `with torch.no_grad():` directly inside `_run_chunks_on_replicas`'s `_worker(rep_idx)` threads (plus `.requires_grad_(False)` on replicas/heads and `.detach().cpu().numpy()`), added a 2-thread `no_grad` unit test in Verification 3, and extended `run_smoke_check` to also run `score_deberta_pairwise` live.

## Measured facts (from `v5_verification_log.txt`, latest run)
- Compile of all 34 cells OK; 44 dataSources; no jamesliebel pins; `AutoModel.from_pretrained(None` asserted absent.
- 2-thread `torch.no_grad()` worker check & tight-deadline cutoff passed 100%.
- E2E fusion on 54 rows (V1=OFF, 1 DeBERTa fold, no LLMs): 217.1 s, 9 streams fused (`smoke ok (manifest=yes, deb_forward=ok, pair_forward=ok)`).
- GPU parity fold0: multires corr 0.999957 / agree 0.9889; pairwise corr 0.999982 / agree 1.0000.
- `weights_only=True` `from_config+load_state_dict` `max_abs_diff = 0.0`.
- 5-fold OOF (balanced acc): V1=OFF SP 0.66387->0.69685, K1..5 0.74606->0.75819, Full70 0.74613->0.76393; V1=ON SP 0.68017->0.70240, K1..5 0.76329->0.78057, Full70 0.76577->0.78613.

## Known limits / NOT verified (be honest)
- Real Kaggle Commit for v5.3 has not been re-run yet (v5.1 caught `from_pretrained(None)` and v5.2 caught 2-thread `no_grad()` before submission). Runtime of Qwen3-8B / Llama-8B LoRA+TRACE stages and full-size test set timing on 2x T4 are NOT measured locally; only the deadline guards bound them.
- The 217.1 s E2E excludes the LLM stages; the CPU fixed cost (~150 s) was measured on a local machine, Kaggle CPUs may differ.
- OOF gains are on train folds with simulated clusters; hidden-test LB may differ. LB numbers quoted earlier (0.705-0.755) were estimates, not measurements.
- The smoke check intentionally uses synthetic random data, so it prints "tie-break adjusted N rows" there; the dedicated V1=OFF test (Verification 3) asserts zero tie-breaks.
- If V1 GGUF mirrors are not attached, V1 runs OFF; whether Kaggle accepts the submission depends on dataset versioning, which cannot be checked locally.

## Full verification log
See `audits/v5_verification_log.txt` (verbatim, includes library warnings).
