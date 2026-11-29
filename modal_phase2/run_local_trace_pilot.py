"""Local RTX 2070 SUPER Pilot: Validate TRACE + Menger Curvature on 2,699 Official Passages."""
import os

os.environ["HF_HOME"] = "I:/llm/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "I:/llm/hf_cache"
os.environ["HF_HUB_DISABLE_XET"] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer
from xgboost import XGBClassifier

sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
sys.path.insert(0, "I:/llm/sprint_85/src")
from trace_features import FEAT_NAMES, build_cross_model_ratios, extract_model_trace_features

TRAIN_PATH = Path("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
SPLIT_DIR = Path("I:/llm/workspace/work/public_oof/ntl-native-q8-multidepth-fivefold-0679")
OUT_PARQUET = Path("I:/llm/sprint_85/data/local_pilot_trace_2llm.parquet")
OUT_JSON = Path("I:/llm/sprint_85/results/phase2_local_trace_pilot.json")

MODELS = [
    ("gpt2", "gpt2"),
    ("pythia160", "EleutherAI/pythia-160m"),
]


def load_causal_lm(repo_id):
    tok = AutoTokenizer.from_pretrained(repo_id)
    try:
        mdl = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=torch.float16, use_safetensors=True)
    except Exception:
        mdl = AutoModelForCausalLM.from_pretrained(repo_id, torch_dtype=torch.float16)
    return mdl.to("cuda").eval(), tok


def eval_5fold(X, y, folds, seed=42):
    oof_lr = np.zeros((len(y), 18), dtype=np.float64)
    oof_xgb = np.zeros((len(y), 18), dtype=np.float64)
    for f_i, (tr_i, va_i) in enumerate(folds):
        sc = StandardScaler().fit(X[tr_i])
        X_tr = np.clip(sc.transform(X[tr_i]), -8.0, 8.0)
        X_va = np.clip(sc.transform(X[va_i]), -8.0, 8.0)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500, random_state=seed + f_i).fit(X_tr, y[tr_i])
        xgb = XGBClassifier(
            n_estimators=240, max_depth=3, learning_rate=0.04, subsample=0.8,
            colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=seed + f_i,
        ).fit(X_tr, y[tr_i])
        oof_lr[va_i] = np.log(np.clip(lr.predict_proba(X_va), 1e-8, 1.0))
        oof_xgb[va_i] = np.log(np.clip(xgb.predict_proba(X_va), 1e-8, 1.0))
    lp = 0.45 * oof_lr + 0.55 * oof_xgb
    return lp, float(balanced_accuracy_score(y, lp.argmax(1)))


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required for local pilot"
    tr = pd.read_csv(TRAIN_PATH, dtype={"id": str})
    texts = tr["text"].fillna("").astype(str).tolist()
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = np.array([lbl2i[m] for m in tr["model"].values], dtype=np.int64)

    folds = []
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        folds.append((np.array(sp["training_rows"], dtype=np.int64), np.array(sp["validation_rows"], dtype=np.int64)))

    dfs = {}
    timings = {}
    for short, repo in MODELS:
        ts = time.time()
        print(f"Loading & scoring {repo} ({short}) on RTX 2070 SUPER...", flush=True)
        mdl, tok = load_causal_lm(repo)
        df_m = extract_model_trace_features(mdl, tok, texts, short, batch_size=8, max_length=384, chunk_tokens=64)
        dfs[short] = df_m
        timings[short] = float(time.time() - ts)
        print(f"  {short}: extracted {df_m.shape} in {timings[short]:.1f}s", flush=True)
        del mdl, tok
        gc.collect()
        torch.cuda.empty_cache()

    ratio_df = build_cross_model_ratios(dfs)
    full_df = pd.concat([tr[["id"]].reset_index(drop=True)] + [dfs[k] for k, _ in MODELS] + [ratio_df], axis=1)
    full_df.to_parquet(OUT_PARQUET, index=False)
    print(f"Saved local pilot features {full_df.shape} -> {OUT_PARQUET}", flush=True)

    # Compare Basic-19 Summary vs Full-58 TRACE+Menger (+ Ratios) on 5-fold CV
    basic_cols = [f"{k}:{c}" for k, _ in MODELS for c in FEAT_NAMES[:19]]
    trace_cols = [c for c in full_df.columns if c != "id"]

    X_basic = np.nan_to_num(full_df[basic_cols].to_numpy(np.float32), 0.0, 0.0, 0.0)
    X_trace = np.nan_to_num(full_df[trace_cols].to_numpy(np.float32), 0.0, 0.0, 0.0)

    lp_basic, ba_basic = eval_5fold(X_basic, y, folds)
    lp_trace, ba_trace = eval_5fold(X_trace, y, folds)
    print(f"5-Fold Standalone Basic-19 Summary (2 small LLMs): {ba_basic:.5f}")
    print(f"5-Fold Standalone TRACE+Menger+Ratios (2 small LLMs): {ba_trace:.5f} ({ba_trace - ba_basic:+.5f})")

    # Hard sibling clusters breakdown
    gem_idx = [lbl2i[m] for m in ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")]
    gpt_idx = [lbl2i[m] for m in ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra")]
    cluster_cmp = {}
    for cname, m_idx in [("gemini_flash", gem_idx), ("openai_core", gpt_idx)]:
        mask = np.isin(y, m_idx)
        y_loc = np.array([m_idx.index(int(v)) for v in y[mask]])
        ba_b_c = float(balanced_accuracy_score(y_loc, lp_basic[mask][:, m_idx].argmax(1)))
        ba_t_c = float(balanced_accuracy_score(y_loc, lp_trace[mask][:, m_idx].argmax(1)))
        cluster_cmp[cname] = {"basic_19": ba_b_c, "trace_menger": ba_t_c, "delta": ba_t_c - ba_b_c}
        print(f"  Cluster {cname:14s}: basic19={ba_b_c:.4f} -> trace+menger={ba_t_c:.4f} ({ba_t_c - ba_b_c:+.4f})")

    # Check additive lift on top of PB115 + centered base
    held = np.load("I:/llm/workspace/work/calibrator_trial/heldout_scores.npz", allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz")
    wemm = np.load("I:/llm/workspace/work/public_oof/ntl-native-wemm4-fivefold-0679/oof_reference.npz")
    perm = [list(held["labels"]).index(l) for l in labels]
    def z(x): return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
    base_regB = 0.72 * (0.35 * z(q8["plain"][:, perm]) + 0.25 * z(q8["centered"][:, perm]) + 0.25 * z(wemm["plain"][:, perm]) + 0.15 * z(wemm["centered"][:, perm])) + 0.28 * z(held["pb115"][:, perm])
    ba_regB_0 = float(balanced_accuracy_score(y, base_regB.argmax(1)))
    ba_regB_plus = float(balanced_accuracy_score(y, (base_regB + 0.08 * z(lp_trace)).argmax(1)))
    print(f"Base RegimeB: {ba_regB_0:.5f} -> +0.08*(2 small TRACE LLMs): {ba_regB_plus:.5f} ({ba_regB_plus - ba_regB_0:+.5f})")

    out_res = {
        "models": [r for _, r in MODELS],
        "timings_s": timings,
        "n_basic_feats": len(basic_cols),
        "n_trace_feats": len(trace_cols),
        "standalone_basic19_ba": ba_basic,
        "standalone_trace_menger_ba": ba_trace,
        "trace_over_basic_delta": ba_trace - ba_basic,
        "cluster_comparison": cluster_cmp,
        "regB_base_ba": ba_regB_0,
        "regB_plus_2small_trace_ba": ba_regB_plus,
        "elapsed_s": float(time.time() - t0),
    }
    OUT_JSON.write_text(json.dumps(out_res, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
