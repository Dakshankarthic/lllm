"""Audit external corpus drift/poisoning and build host-matched clean manifest."""
import gc
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path("I:/llm/sprint_85")
TRAIN_PATH = Path("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
POOL_PATH = Path("I:/llm/workspace/work/original_external_assets/ntl_open_pool.parquet")
PASSAGES_PATH = Path("I:/llm/workspace/work/original_external_assets/passages.csv")
BASELINE_NB = OUT_DIR / "baselines/name-that-llm-glm-queue-ramp-sibling-residuals-0730.ipynb"

WORDS_RX = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
MD_RX = re.compile(r"(?:\*\*|^#{1,6}\s|^[-*+]\s|```)", re.M)


def text_stats(texts):
    """Compute vector of typographic & structural register statistics."""
    rows = []
    for t in texts:
        s = t if isinstance(t, str) else str(t)
        words = WORDS_RX.findall(s)
        nw = len(words)
        nc = max(1, len(s))
        em = int("—" in s)
        sp_em = int(" — " in s)
        ca = int("’" in s)
        cq = int(("“" in s) or ("”" in s))
        sq = int('"' in s)
        sa = int("'" in s)
        semi = s.count(";") / max(1, nw)
        col = s.count(":") / max(1, nw)
        md = int(MD_RX.search(s) is not None)
        sent = max(1, len(re.findall(r"[.!?]+", s)))
        rows.append((
            nw, nc, em, sp_em, ca, cq, sq, sa, semi, col, md,
            nw / sent,
            sum(c.isupper() for c in s) / nc,
            sum(ord(c) > 127 for c in s) / nc,
        ))
    cols = [
        "n_words", "n_chars", "has_em", "has_spaced_em", "has_curly_apos",
        "has_curly_dq", "has_straight_dq", "has_straight_apos",
        "semi_per_w", "colon_per_w", "has_md", "words_per_sent",
        "upper_ratio", "nonascii_ratio",
    ]
    return pd.DataFrame(rows, columns=cols)


def summarize_register(df_stats, labels):
    """Aggregate per-model register rates."""
    tmp = df_stats.copy()
    tmp["model"] = labels
    g = tmp.groupby("model")
    out = {}
    for m, sub in g:
        out[m] = {
            "count": int(len(sub)),
            "median_words": float(sub["n_words"].median()),
            "em_dash_rate": float(sub["has_em"].mean()),
            "spaced_em_dash_rate": float(sub["has_spaced_em"].mean()),
            "curly_apos_rate": float(sub["has_curly_apos"].mean()),
            "curly_dq_rate": float(sub["has_curly_dq"].mean()),
            "markdown_rate": float(sub["has_md"].mean()),
            "words_per_sent": float(sub["words_per_sent"].mean()),
        }
    return out


def main():
    nb = json.loads(BASELINE_NB.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 33, f"Expected 33 cells, got {len(nb['cells'])}"
    print(f"Baseline notebook verified: {len(nb['cells'])} cells")

    train = pd.read_csv(TRAIN_PATH)
    print(f"Official train: {len(train)} rows, {train['prompt_id'].nunique()} prompts, {train['model'].nunique()} models")

    # Read passages.csv lightweight summary
    passages_meta = pd.read_csv(PASSAGES_PATH, usecols=["id", "model", "split", "passes_funnel", "passes_funnel_regen"], low_memory=False)
    passages_summary = {
        "total_rows": int(len(passages_meta)),
        "by_split": {k: int(v) for k, v in passages_meta["split"].value_counts().items()},
        "passes_funnel_by_split": {
            k: int(v) for k, v in passages_meta.groupby("split")["passes_funnel"].sum().items()
        },
    }
    del passages_meta
    gc.collect()

    cols = [
        "id", "text", "model", "lab", "prompt_group", "source_dataset", "n_words",
        "max_cos_train", "max_sim_train_prompt", "style_score",
        "flag_kb_proxy", "flag_kb_proxy_after_ruling",
        "flag_gemini37_routing_risk", "flag_near_train_prompt", "flag_train_prompt_regen",
        "gen_route", "gen_served_model",
    ]
    pool = pd.read_parquet(POOL_PATH, columns=cols)
    print(f"Loaded ntl_open_pool: {len(pool)} rows")

    flag_cols = [
        "flag_gemini37_routing_risk", "flag_train_prompt_regen",
        "flag_near_train_prompt", "flag_kb_proxy", "flag_kb_proxy_after_ruling",
    ]
    flag_counts = {c: int(pool[c].fillna(False).astype(bool).sum()) for c in flag_cols}
    print("Flag counts in ntl_open_pool:", flag_counts)

    # Breakdown of gemini37 routing risk and sources
    g37_mask = pool["model"] == "gemini-3.7-flash"
    g37_risk_by_src = pool.loc[g37_mask].groupby("source_dataset")["flag_gemini37_routing_risk"].agg(["count", "sum"]).to_dict("index")

    # Compute text stats for official train and open pool
    print("Computing register statistics on train & pool...")
    tr_stats = text_stats(train["text"].tolist())
    pool_stats = text_stats(pool["text"].tolist())

    # Strict flag clean mask (excludes routing risk, train prompt leakage/regen, and kb proxy)
    no_leak = (~pool["flag_train_prompt_regen"].fillna(False).astype(bool)) & (~pool["flag_near_train_prompt"].fillna(False).astype(bool))
    no_poison = ~pool["flag_gemini37_routing_risk"].fillna(False).astype(bool)
    no_proxy = ~pool["flag_kb_proxy"].fillna(False).astype(bool)
    word_ok = (pool["n_words"] >= 35) & (pool["n_words"] <= 275)
    strict_flag_mask = no_leak & no_poison & no_proxy & word_ok

    # Fit per-class Host-Likeness Scorer (train positives vs flag-clean external)
    print("Fitting per-class Host-Likeness Scorer...")
    host_likeness = np.zeros(len(pool), dtype=np.float32)
    rng = np.random.default_rng(42)

    stat_cols = [
        "n_words", "n_chars", "has_em", "has_spaced_em", "has_curly_apos",
        "has_curly_dq", "has_straight_dq", "has_straight_apos",
        "semi_per_w", "colon_per_w", "has_md", "words_per_sent",
        "upper_ratio", "nonascii_ratio",
    ]

    model_host_cv_auc = {}
    from sklearn.metrics import roc_auc_score

    for m in sorted(train["model"].unique()):
        tr_idx = np.where(train["model"].values == m)[0]
        ext_idx = np.where((pool["model"].values == m) & strict_flag_mask.values)[0]
        if len(ext_idx) == 0:
            continue

        # Subsample up to 2500 external rows per class to fit discriminator fast & balanced
        if len(ext_idx) > 2500:
            fit_ext_idx = rng.choice(ext_idx, size=2500, replace=False)
        else:
            fit_ext_idx = ext_idx

        tr_texts = train["text"].iloc[tr_idx].tolist()
        ext_texts = pool["text"].iloc[fit_ext_idx].tolist()
        all_ext_texts = pool["text"].iloc[ext_idx].tolist()

        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=6000, sublinear_tf=True, dtype=np.float32)
        X_txt_tr = vec.fit_transform(tr_texts + ext_texts)
        scaler = StandardScaler()
        X_num_tr = scaler.fit_transform(np.vstack([tr_stats.iloc[tr_idx][stat_cols].values, pool_stats.iloc[fit_ext_idx][stat_cols].values]))
        X_fit = hstack([X_txt_tr, csr_matrix(X_num_tr * 0.25)], format="csr")
        y_fit = np.r_[np.ones(len(tr_idx), dtype=np.int32), np.zeros(len(fit_ext_idx), dtype=np.int32)]

        # Quick 5-fold prompt-grouped CV check on train positives + random ext splits to log discriminator AUC
        groups_tr = train["prompt_id"].iloc[tr_idx].values
        groups_ext = np.array([f"ext_{i % 5}" for i in range(len(fit_ext_idx))])
        groups_all = np.concatenate([groups_tr, groups_ext])
        oof_p = np.zeros(len(y_fit))
        gkf = GroupKFold(n_splits=5)
        for f_tr, f_va in gkf.split(X_fit, y_fit, groups_all):
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=42)
            clf.fit(X_fit[f_tr], y_fit[f_tr])
            oof_p[f_va] = clf.predict_proba(X_fit[f_va])[:, 1]
        model_host_cv_auc[m] = float(roc_auc_score(y_fit, oof_p))

        # Fit on all balanced positives+negatives and score all external candidates of this model
        clf_full = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=42)
        clf_full.fit(X_fit, y_fit)

        X_txt_all = vec.transform(all_ext_texts)
        X_num_all = scaler.transform(pool_stats.iloc[ext_idx][stat_cols].values)
        X_all = hstack([X_txt_all, csr_matrix(X_num_all * 0.25)], format="csr")
        host_likeness[ext_idx] = clf_full.predict_proba(X_all)[:, 1].astype(np.float32)

    # Strict clean = passes flags AND host_likeness >= 0.45 (or top 50% within model if smaller)
    strict_clean = np.zeros(len(pool), dtype=bool)
    for m in sorted(train["model"].unique()):
        cand = (pool["model"].values == m) & strict_flag_mask.values
        if cand.sum() == 0:
            continue
        thr = max(0.40, float(np.quantile(host_likeness[cand], 0.40)))
        strict_clean[cand & (host_likeness >= thr)] = True

    hard_models = {
        "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
        "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
        "claude-fable-5", "glm-5.3", "glm-5.3-flash", "kimi-k3",
    }
    hard_cluster_top_clean = np.zeros(len(pool), dtype=bool)
    for m in hard_models:
        cand = (pool["model"].values == m) & strict_flag_mask.values
        if cand.sum() == 0:
            continue
        thr = float(np.quantile(host_likeness[cand], 0.65))
        hard_cluster_top_clean[cand & (host_likeness >= thr)] = True

    # Summaries before vs after cleaning
    reg_train = summarize_register(tr_stats, train["model"].values)
    reg_raw_pool = summarize_register(pool_stats, pool["model"].values)
    reg_strict_clean = summarize_register(pool_stats.loc[strict_clean], pool.loc[strict_clean, "model"].values)

    drift_comparison = {}
    for m in sorted(train["model"].unique()):
        rt = reg_train[m]
        rr = reg_raw_pool.get(m, {})
        rc = reg_strict_clean.get(m, {})
        drift_comparison[m] = {
            "train": rt,
            "raw_pool": rr,
            "strict_clean_pool": rc,
            "host_vs_pool_auc": model_host_cv_auc.get(m),
            "em_dash_gap_before": abs(rt["em_dash_rate"] - rr.get("em_dash_rate", 0.0)),
            "em_dash_gap_after": abs(rt["em_dash_rate"] - rc.get("em_dash_rate", 0.0)),
            "curly_apos_gap_before": abs(rt["curly_apos_rate"] - rr.get("curly_apos_rate", 0.0)),
            "curly_apos_gap_after": abs(rt["curly_apos_rate"] - rc.get("curly_apos_rate", 0.0)),
        }

    manifest = pd.DataFrame({
        "id": pool["id"].astype(str),
        "model": pool["model"].astype(str),
        "lab": pool["lab"].astype(str),
        "prompt_group": pool["prompt_group"].astype(str),
        "source_dataset": pool["source_dataset"].astype(str),
        "n_words": pool["n_words"].astype(np.int32),
        "flag_gemini37_routing_risk": pool["flag_gemini37_routing_risk"].fillna(False).astype(bool),
        "flag_train_prompt_regen": pool["flag_train_prompt_regen"].fillna(False).astype(bool),
        "flag_near_train_prompt": pool["flag_near_train_prompt"].fillna(False).astype(bool),
        "flag_kb_proxy": pool["flag_kb_proxy"].fillna(False).astype(bool),
        "strict_flag_ok": strict_flag_mask.astype(bool),
        "host_likeness": host_likeness,
        "strict_clean": strict_clean,
        "hard_cluster_top_clean": hard_cluster_top_clean,
    })
    manifest_path = OUT_DIR / "data/clean_pool_manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)

    audit_out = {
        "official_train_rows": int(len(train)),
        "official_train_prompts": int(train["prompt_id"].nunique()),
        "ntl_open_pool_rows": int(len(pool)),
        "flag_counts": flag_counts,
        "strict_flag_ok_rows": int(strict_flag_mask.sum()),
        "strict_clean_rows": int(strict_clean.sum()),
        "hard_cluster_top_clean_rows": int(hard_cluster_top_clean.sum()),
        "gemini37_routing_risk_by_source": {
            str(k): {"total": int(v["count"]), "risk_flagged": int(v["sum"])}
            for k, v in g37_risk_by_src.items()
        },
        "passages_csv_summary": passages_summary,
        "drift_comparison": drift_comparison,
    }
    audit_path = OUT_DIR / "results/external_data_audit.json"
    audit_path.write_text(json.dumps(audit_out, indent=2), encoding="utf-8")

    print(f"Saved manifest ({len(manifest)} rows, strict_clean={strict_clean.sum()}) -> {manifest_path}")
    print(f"Saved audit JSON -> {audit_path}")
    print("\nKey Drift Fixes (Train vs Raw Pool vs Strict-Clean Pool):")
    for m in ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "kimi-k3", "gpt-6-astra", "claude-fable-5"]:
        dc = drift_comparison[m]
        print(
            f"  {m:20s} | raw={dc['raw_pool'].get('count',0):5d} clean={dc['strict_clean_pool'].get('count',0):5d} "
            f"| em_dash: tr={dc['train']['em_dash_rate']:.3f} raw={dc['raw_pool'].get('em_dash_rate',0):.3f} clean={dc['strict_clean_pool'].get('em_dash_rate',0):.3f} "
            f"| curly_apos: tr={dc['train']['curly_apos_rate']:.3f} raw={dc['raw_pool'].get('curly_apos_rate',0):.3f} clean={dc['strict_clean_pool'].get('curly_apos_rate',0):.3f} "
            f"| AUC={dc['host_vs_pool_auc']:.3f}"
        )


if __name__ == "__main__":
    main()
