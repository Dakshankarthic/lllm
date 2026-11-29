"""Build and locally verify the Sprint-85 v1 Kaggle submission notebook."""
import base64
import hashlib
import json
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("I:/llm/sprint_85")
BASE_NB = OUT_DIR / "baselines/name-that-llm-glm-queue-ramp-sibling-residuals-0730.ipynb"
CV_CHECK = OUT_DIR / "results/submission_v1_cv_check.json"
DEST_NB = OUT_DIR / "submissions/ntl_sprint85_v1_clean_pb218_cluster.ipynb"

STYLOMETRY_BLOCK = '''
import re as _re_sty

_WORDS_RX_STY = _re_sty.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_SENT_RX_STY = _re_sty.compile(r"[.!?]+")
_CONTR_RX_STY = _re_sty.compile(r"\\b\\w+(?:'|’)(?:s|t|re|ve|ll|d|m)\\b", _re_sty.I)
_PUNCT_MARKERS_STY = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "‘", "“", "”",
    "'", '"', "(", ")", "[", "]", "%", "**", " — ", "  ", "...", "…", "--",
)
_FUNC_WORDS_STY = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "indeed", "rather", "yet", "while", "whilst", "thus", "hence",
    "nonetheless", "nevertheless", "we", "you", "i", "it",
)


def extract_stylometry(texts):
    """Extract 79 fine-grained stylometric & structural features per passage."""
    rows = []
    for raw in texts:
        s = raw if isinstance(raw, str) else str(raw)
        tokens = _WORDS_RX_STY.findall(s)
        nw = max(1, len(tokens))
        nc = max(1, len(s))
        lower = [w.lower() for w in tokens]
        w_lens = np.array([len(w) for w in tokens] or [0], dtype=np.float64)
        sents = [seg.strip() for seg in _SENT_RX_STY.split(s) if seg.strip()]
        s_lens = np.array([len(_WORDS_RX_STY.findall(seg)) for seg in sents] or [nw], dtype=np.float64)
        head5 = " ".join(tokens[:5])
        tail5 = " ".join(tokens[-5:])
        head_s = s[:40]
        tail_s = s[-40:]
        shape = [
            np.log1p(len(tokens)), np.log1p(len(s)), nc / nw, len(set(lower)) / nw,
            w_lens.mean(), w_lens.std(), float(np.percentile(w_lens, 90)),
            len(sents), s_lens.mean(), s_lens.std(), s_lens.min(), s_lens.max(),
            sum(c.isupper() for c in s) / nc, sum(c.isdigit() for c in s) / nc,
            sum(ord(c) > 127 for c in s) / nc, sum(c.isspace() for c in s) / nc,
            len(_CONTR_RX_STY.findall(s)) / nw,
            sum(1 for w in tokens if len(w) >= 10) / nw,
            sum(1 for w in tokens if len(w) <= 3) / nw,
            float("," in head_s), float(":" in head_s or "—" in head_s),
            float(any(c in tail_s for c in ("—", ";", "”", "’"))),
            float(head5.lower().startswith(("in ", "the ", "a ", "to ", "when ", "at "))),
            float(len(tail5) > 0 and tail5[-1].isalpha()),
        ]
        punct_rates = [s.count(m) / nw for m in _PUNCT_MARKERS_STY]
        func_rates = [lower.count(w) / nw for w in _FUNC_WORDS_STY]
        rows.append(np.r_[shape, punct_rates, func_rates])
    return np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
'''


def patch_prefix_variant_stage(orig_src):
    """Upgrade fit_and_predict_pb115 to PB212 (115 + 18 extra diffs + 79 stylo) with safe fallback."""
    old_sig = "def fit_and_predict_pb115(pb115_dir, train_csv, feats_te, sel_ids, flash_npz, glm53_npz, labels):"
    assert old_sig in orig_src
    src = orig_src.replace("PREFIX = '[gMASK]", STYLOMETRY_BLOCK + "\nPREFIX = '[gMASK]", 1)

    new_fn = '''def fit_and_predict_pb115(pb115_dir, train_csv, feats_te, sel_ids, flash_npz, glm53_npz, labels, test_texts_map=None):
    """Fit upgraded PB-212 (54 + 61 + 18 extra diffs + 79 stylo) LR+LGB+XGB with safe PB-115 fallback."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    import v1_token_features as vtf

    pb_dir = Path(pb115_dir)
    spec = json.loads((pb_dir / 'spec.json').read_text())
    assert spec['format'] == 'ntl-prefixb-115-v1'
    tr = pd.read_csv(train_csv, dtype={'id': str})
    tr_ids = tr['id'].tolist()
    l2i = {l: i for i, l in enumerate(labels)}
    y = tr['model'].map(l2i).to_numpy(dtype=np.int64)
    g53, gf = l2i['glm-5.3'], l2i['glm-5.3-flash']

    tr_feats = {
        t: pd.read_csv(pb_dir / f'{t}_features.csv', dtype={'id': str}).set_index('id').loc[tr_ids]
        for t in ('flash', 'glm53')
    }
    X_tr_54 = build_54_matrix(tr_feats, tr_ids, spec['features_54'], spec['diff_features'])
    p_tr_61 = pd.read_parquet(pb_dir / 'paired_token_features.parquet').loc[tr_ids][spec['features_61']].to_numpy(np.float64)
    X_tr_115 = np.hstack([X_tr_54, p_tr_61])
    assert np.isfinite(X_tr_115).all() and X_tr_115.shape == (len(tr_ids), 115)

    X_te_54 = build_54_matrix(feats_te, sel_ids, spec['features_54'], spec['diff_features'])
    p_te_df = vtf.extract_paired_score_features(flash_npz, glm53_npz)
    p_te_61 = p_te_df.loc[sel_ids][spec['features_61']].to_numpy(np.float64)
    X_te_115 = np.hstack([X_te_54, p_te_61])
    assert np.isfinite(X_te_115).all() and X_te_115.shape == (len(sel_ids), 115)

    use_212 = False
    if test_texts_map is not None:
        try:
            extra_cols = [c for c in tr_feats['flash'].columns if c not in spec['diff_features']]
            d_tr = tr_feats['glm53'][extra_cols].to_numpy(np.float64) - tr_feats['flash'][extra_cols].to_numpy(np.float64)
            d_te = feats_te['glm53'].reindex(sel_ids)[extra_cols].to_numpy(np.float64) - feats_te['flash'].reindex(sel_ids)[extra_cols].to_numpy(np.float64)
            s_tr = extract_stylometry(tr['text'].fillna('').astype(str).tolist())
            s_te = extract_stylometry([test_texts_map[sid] for sid in sel_ids])
            X_tr_212 = np.nan_to_num(np.hstack([X_tr_115, d_tr, s_tr]), nan=0.0, posinf=0.0, neginf=0.0)
            X_te_212 = np.nan_to_num(np.hstack([X_te_115, d_te, s_te]), nan=0.0, posinf=0.0, neginf=0.0)
            if np.isfinite(X_tr_212).all() and np.isfinite(X_te_212).all() and X_tr_212.shape[1] == 212:
                use_212 = True
        except Exception as _e212:
            print(f'PB212 feature build fallback to PB115: {_e212!r}', flush=True)

    X_tr = X_tr_212 if use_212 else X_tr_115
    X_te = X_te_212 if use_212 else X_te_115
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)
    X_te_s = sc.transform(X_te)

    lr18 = LogisticRegression(C=0.025, max_iter=1000).fit(X_tr_s, y)
    p18_lr = lr18.predict_proba(X_te_s)
    p18_lgb_list = []
    for sd in (42, 1042, 2042):
        clf = lgb.LGBMClassifier(
            objective='multiclass', num_class=len(labels), n_estimators=240 if use_212 else 220, learning_rate=0.03,
            num_leaves=15, min_child_samples=25, subsample=0.8, colsample_bytree=0.65 if use_212 else 0.7,
            reg_alpha=1.0, reg_lambda=4.5 if use_212 else 5.0, random_state=sd, verbose=-1, n_jobs=4,
        ).fit(X_tr_s, y)
        p18_lgb_list.append(clf.predict_proba(X_te_s))
    p18_lgb = np.mean(p18_lgb_list, axis=0)

    p18_xgb = None
    if use_212:
        try:
            from xgboost import XGBClassifier
            xclf = XGBClassifier(
                n_estimators=260, max_depth=3, learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=4.5,
                tree_method='hist', n_jobs=4, random_state=42,
            ).fit(X_tr_s, y)
            p18_xgb = xclf.predict_proba(X_te_s)
        except Exception as _exgb:
            print(f'PB212 XGB skipped: {_exgb!r}', flush=True)

    if p18_xgb is not None:
        p18 = np.clip(0.45 * p18_lr + 0.30 * p18_lgb + 0.25 * p18_xgb, 1e-8, 1.0)
    else:
        p18 = np.clip(0.55 * p18_lr + 0.45 * p18_lgb, 1e-8, 1.0)
    ll_18 = np.log(p18)
    ll_m3 = marginal_logodds(ll_18, labels)
    assert np.isfinite(ll_18).all() and np.isfinite(ll_m3).all()
    return ll_18, ll_m3'''

    start = src.index(old_sig)
    end = src.index("\n\ndef compute_hybrid_delta(")
    src = src[:start] + new_fn + src[end:]

    old_call = """            ll, ll_m3_override = fit_and_predict_pb115(
                a.pb115_dir, a.train_csv, feats, sel_ids,
                Path(a.outdir) / 'flash_scores.npz', Path(a.outdir) / 'glm53_scores.npz', labels,
            )"""
    new_call = """            _texts_map = dict(zip(frame['id'].astype(str), frame['text'].fillna('').astype(str)))
            ll, ll_m3_override = fit_and_predict_pb115(
                a.pb115_dir, a.train_csv, feats, sel_ids,
                Path(a.outdir) / 'flash_scores.npz', Path(a.outdir) / 'glm53_scores.npz', labels,
                test_texts_map=_texts_map,
            )"""
    assert old_call in src
    src = src.replace(old_call, new_call, 1)
    src = src.replace("member_mode = f'pb115_lr_lgb_direct3", "member_mode = f'pb212_lr_lgb_xgb_direct3", 1)
    return src


def make_sprint85_post_cell(cv):
    cfg = cv["best_cfg"]
    b64 = cv["strict_clean_indices_b64"]
    return f'''%%writefile /kaggle/working/sprint85_post.py
"""Sprint-85 Post-Processing: strict_clean host-matched residual, sibling specialists & post-GLM cluster repulsion."""
import base64
import glob
import os
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import logsumexp, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

CFG = {json.dumps(cfg)}
POOL_EXPECTED_ROWS = {cv["pool_expected_rows"]}
POOL_FIRST_ID = "{cv["pool_first_id"]}"
POOL_LAST_ID = "{cv["pool_last_id"]}"
STRICT_CLEAN_INDICES_B64 = "{b64}"

WORDS_RX = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENT_RX = re.compile(r"[.!?]+")
CONTR_RX = re.compile(r"\\b\\w+(?:'|’)(?:s|t|re|ve|ll|d|m)\\b", re.I)
PUNCT_MARKERS = (
    ",", ".", ";", ":", "!", "?", "—", "–", "’", "‘", "“", "”",
    "'", '"', "(", ")", "[", "]", "%", "**", " — ", "  ", "...", "…", "--",
)
FUNC_WORDS = (
    "the", "and", "but", "which", "however", "therefore", "moreover", "because",
    "perhaps", "might", "would", "could", "should", "also", "although", "overall",
    "finally", "indeed", "rather", "yet", "while", "whilst", "thus", "hence",
    "nonetheless", "nevertheless", "we", "you", "i", "it",
)


def extract_stylometry(texts):
    rows = []
    for raw in texts:
        s = raw if isinstance(raw, str) else str(raw)
        tokens = WORDS_RX.findall(s)
        nw = max(1, len(tokens))
        nc = max(1, len(s))
        lower = [w.lower() for w in tokens]
        w_lens = np.array([len(w) for w in tokens] or [0], dtype=np.float64)
        sents = [seg.strip() for seg in SENT_RX.split(s) if seg.strip()]
        s_lens = np.array([len(WORDS_RX.findall(seg)) for seg in sents] or [nw], dtype=np.float64)
        head5 = " ".join(tokens[:5])
        tail5 = " ".join(tokens[-5:])
        head_s = s[:40]
        tail_s = s[-40:]
        shape = [
            np.log1p(len(tokens)), np.log1p(len(s)), nc / nw, len(set(lower)) / nw,
            w_lens.mean(), w_lens.std(), float(np.percentile(w_lens, 90)),
            len(sents), s_lens.mean(), s_lens.std(), s_lens.min(), s_lens.max(),
            sum(c.isupper() for c in s) / nc, sum(c.isdigit() for c in s) / nc,
            sum(ord(c) > 127 for c in s) / nc, sum(c.isspace() for c in s) / nc,
            len(CONTR_RX.findall(s)) / nw,
            sum(1 for w in tokens if len(w) >= 10) / nw,
            sum(1 for w in tokens if len(w) <= 3) / nw,
            float("," in head_s), float(":" in head_s or "—" in head_s),
            float(any(c in tail_s for c in ("—", ";", "”", "’"))),
            float(head5.lower().startswith(("in ", "the ", "a ", "to ", "when ", "at "))),
            float(len(tail5) > 0 and tail5[-1].isalpha()),
        ]
        punct_rates = [s.count(m) / nw for m in PUNCT_MARKERS]
        func_rates = [lower.count(w) / nw for w in FUNC_WORDS]
        rows.append(np.r_[shape, punct_rates, func_rates])
    return np.nan_to_num(np.asarray(rows, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def unpack_strict_clean_indices():
    raw = zlib.decompress(base64.b64decode(STRICT_CLEAN_INDICES_B64))
    return np.frombuffer(raw, dtype=np.uint32)


def _find_open_pool(pool_path=None):
    if pool_path and os.path.isfile(pool_path):
        return pool_path
    hits = sorted(glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True))
    return hits[0] if hits else None


def load_strict_clean_external(labels, pool_path=None):
    p = _find_open_pool(pool_path)
    if not p:
        print("[sprint85] ntl_open_pool.parquet not found; running on train.csv only", flush=True)
        return [], np.zeros((0,), dtype=np.int64)
    lbl2i = {{l: i for i, l in enumerate(labels)}}
    pool = pd.read_parquet(p, columns=["id", "text", "model", "flag_kb_proxy", "flag_gemini37_routing_risk", "flag_train_prompt_regen", "flag_near_train_prompt"])
    if len(pool) == POOL_EXPECTED_ROWS and str(pool["id"].iat[0]) == POOL_FIRST_ID and str(pool["id"].iat[-1]) == POOL_LAST_ID:
        idx = unpack_strict_clean_indices()
        sub = pool.iloc[idx]
        sub = sub[sub["model"].isin(lbl2i)]
        print(f"[sprint85] loaded {{len(sub)}} embedded strict_clean external rows", flush=True)
        return sub["text"].fillna("").astype(str).tolist(), sub["model"].map(lbl2i).to_numpy(dtype=np.int64)

    # Fallback: flag-clean filtering
    ok = (
        pool["model"].isin(lbl2i)
        & (~pool["flag_kb_proxy"].fillna(False).astype(bool))
        & (~pool["flag_gemini37_routing_risk"].fillna(False).astype(bool))
        & (~pool["flag_train_prompt_regen"].fillna(False).astype(bool))
        & (~pool["flag_near_train_prompt"].fillna(False).astype(bool))
    )
    sub = pool.loc[ok]
    rng = np.random.default_rng(101)
    picks = []
    for m in labels:
        cand = np.where(sub["model"].values == m)[0]
        if len(cand) > 800:
            cand = rng.choice(cand, size=800, replace=False)
        picks.append(sub.iloc[cand])
    cat = pd.concat(picks, ignore_index=True) if picks else sub.iloc[:0]
    print(f"[sprint85] fallback flag-clean external rows: {{len(cat)}}", flush=True)
    return cat["text"].fillna("").astype(str).tolist(), cat["model"].map(lbl2i).to_numpy(dtype=np.int64)


def _reciprocal_capped_clusters(sim_mat, thr, max_cluster=18):
    n = sim_mat.shape[0]
    if n < 2:
        return np.arange(n, dtype=np.int32)
    S = sim_mat.astype(np.float32).copy()
    np.fill_diagonal(S, -1.0)
    k = min(max_cluster, n - 1)
    top_k = np.argpartition(S, -k, axis=1)[:, -k:]
    nbrs = [set() for _ in range(n)]
    for i in range(n):
        for j in top_k[i]:
            if S[i, j] >= thr:
                nbrs[i].add(int(j))
    parent = list(range(n))
    sz = [1] * n

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    edges = [(float(S[i, j]), i, j) for i in range(n) for j in nbrs[i] if i < j and i in nbrs[j]]
    edges.sort(reverse=True)
    for _, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv and sz[ru] + sz[rv] <= max_cluster:
            if sz[ru] < sz[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            sz[ru] += sz[rv]
    roots = {{}}
    cl = np.empty(n, dtype=np.int32)
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        cl[i] = roots[r]
    return cl


def infer_clusters(texts, emb_path="/kaggle/temp/qgroups/group_emb.npy"):
    if emb_path and os.path.isfile(emb_path):
        try:
            E = np.load(emb_path).astype(np.float32)
            if E.shape[0] == len(texts) and np.isfinite(E).all():
                E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
                cl = _reciprocal_capped_clusters(E @ E.T, thr=0.70, max_cluster=18)
                print(f"[sprint85] Qwen-Emb clusters: {{int(cl.max()) + 1}}", flush=True)
                return cl
        except Exception as _e:
            print(f"[sprint85] emb cluster fallback to TF-IDF: {{_e!r}}", flush=True)
    if len(texts) < 10:
        return np.arange(len(texts), dtype=np.int32)
    vec = TfidfVectorizer(stop_words="english", lowercase=True, ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    X = vec.fit_transform(texts)
    n_comp = min(256, max(8, X.shape[0] - 2))
    Z = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X).astype(np.float32)
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    return _reciprocal_capped_clusters(Z @ Z.T, thr=0.40, max_cluster=18)


def soft_cluster_repulsion(probs, clusters, center_w=0.10, repel_w=0.25, steps=3):
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    out = logp.copy()
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        k = len(sub)
        L = logp[sub]
        scale = min(1.0, (k - 1) / 6.0)
        Lc = L - center_w * scale * L.mean(0, keepdims=True)
        q = softmax(Lc, axis=1)
        for _ in range(steps):
            other_mass = q.sum(0, keepdims=True) - q
            adj = Lc - (repel_w * scale) * np.log1p(other_mass)
            q = softmax(adj, axis=1)
        out[sub] = np.log(np.clip(q, 1e-12, 1.0))
    return softmax(out, axis=1)


def apply_sprint85_post(P_in, query_texts, train_df, labels, glm_protect_mask, cfg=None, pool_path=None, emb_path="/kaggle/temp/qgroups/group_emb.npy"):
    c = dict(CFG)
    if cfg:
        c.update(cfg)
    lbl2i = {{l: i for i, l in enumerate(labels)}}
    tr_texts = train_df["text"].fillna("").astype(str).tolist()
    tr_y = train_df["model"].map(lbl2i).to_numpy(dtype=np.int64)
    ext_texts, ext_y = load_strict_clean_external(labels, pool_path=pool_path)

    p = np.asarray(P_in, dtype=np.float64).copy()
    p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
    lp = np.log(np.clip(p, 1e-12, 1.0))
    glm_mask = np.asarray(glm_protect_mask, dtype=bool)

    all_texts = tr_texts + ext_texts
    all_y = np.concatenate([tr_y, ext_y]) if len(ext_y) else tr_y
    sw = np.ones(len(all_y), dtype=np.float32)
    sw[:len(tr_y)] = 4.0

    # 1. Track S: 18-way host-matched TF-IDF + 79 stylometry LR
    w_s = float(c.get("w_s", 0.0))
    if w_s > 0.0 and len(query_texts) > 0:
        wv = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=22000, sublinear_tf=True, dtype=np.float32)
        cv = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=28000, sublinear_tf=True, dtype=np.float32)
        Xw_tr, Xc_tr = wv.fit_transform(all_texts), cv.fit_transform(all_texts)
        Xw_te, Xc_te = wv.transform(query_texts), cv.transform(query_texts)
        sty_tr = extract_stylometry(all_texts)
        sty_te = extract_stylometry(query_texts)
        sc = StandardScaler()
        st_tr = np.clip(sc.fit_transform(sty_tr), -6.0, 6.0)
        st_te = np.clip(sc.transform(sty_te), -6.0, 6.0)
        lr_s = LogisticRegression(C=1.5, class_weight="balanced", max_iter=150, tol=3e-3, random_state=42)
        lr_s.fit(hstack([Xw_tr, Xc_tr, csr_matrix(st_tr * 0.25)], format="csr"), all_y, sample_weight=sw)
        ls = np.log(np.clip(lr_s.predict_proba(hstack([Xw_te, Xc_te, csr_matrix(st_te * 0.25)], format="csr")), 1e-12, 1.0))
        ls -= logsumexp(ls, axis=1, keepdims=True)
        lp[~glm_mask] = (1.0 - w_s) * lp[~glm_mask] + w_s * ls[~glm_mask]
        p = softmax(lp, axis=1)

    # 2. Track E: Clean-data mass-preserving sibling specialists (Gemini Flash & OpenAI Core)
    w_e = float(c.get("w_e", 0.0))
    if w_e > 0.0 and len(query_texts) > 0:
        specs = [
            ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
            ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
        ]
        for members in specs:
            m_idx = [lbl2i[m] for m in members]
            in_pred = np.isin(p.argmax(1), m_idx) & (~glm_mask)
            c_mass = p[:, m_idx].sum(1)
            top2 = np.sort(p[:, m_idx], axis=1)[:, -2:]
            margin = (top2[:, 1] - top2[:, 0]) / np.maximum(c_mass, 1e-8)
            gate = in_pred & (c_mass >= 0.40) & (margin < 0.75)
            if not gate.any():
                continue
            tr_m = np.isin(tr_y, m_idx)
            ext_m = np.isin(ext_y, m_idx) if len(ext_y) else np.zeros((0,), dtype=bool)
            sub_t = [tr_texts[i] for i in np.where(tr_m)[0]] + [ext_texts[j] for j in np.where(ext_m)[0]]
            sub_y = np.array(
                [m_idx.index(int(tr_y[i])) for i in np.where(tr_m)[0]]
                + [m_idx.index(int(ext_y[j])) for j in np.where(ext_m)[0]],
                dtype=np.int64,
            )
            sw_e = np.ones(len(sub_y), dtype=np.float32)
            sw_e[:int(tr_m.sum())] = 3.0
            wv_e = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=16000, sublinear_tf=True, dtype=np.float32)
            cv_e = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=20000, sublinear_tf=True, dtype=np.float32)
            X_e_tr = hstack([wv_e.fit_transform(sub_t), cv_e.fit_transform(sub_t)], format="csr")
            q_sub_t = [query_texts[i] for i in np.where(gate)[0]]
            X_e_te = hstack([wv_e.transform(q_sub_t), cv_e.transform(q_sub_t)], format="csr")
            clf_e = LogisticRegression(C=1.0, class_weight="balanced", max_iter=150, tol=2e-3, random_state=42).fit(X_e_tr, sub_y, sample_weight=sw_e)
            q_spec = np.clip(clf_e.predict_proba(X_e_te), 1e-6, 1.0)
            q_spec /= q_spec.sum(1, keepdims=True)
            p_sub = p[gate][:, m_idx] / np.maximum(c_mass[gate, None], 1e-12)
            mixed = (1.0 - w_e) * p_sub + w_e * q_spec
            for j, col in enumerate(m_idx):
                p[gate, col] = c_mass[gate] * mixed[:, j]

    # 3. Track B: Safe post-GLM inferred-cluster soft repulsion (preserving GLM-protected winners)
    repel_w = float(c.get("repel_w", 0.0))
    center_w = float(c.get("center_w", 0.0))
    if (repel_w > 0.0 or center_w > 0.0) and len(query_texts) >= 2:
        clusters = infer_clusters(query_texts, emb_path=emb_path)
        p_rep = soft_cluster_repulsion(p, clusters, center_w=center_w, repel_w=repel_w, steps=3)
        # Keep GLM-protected rows intact
        p[~glm_mask] = p_rep[~glm_mask]

    p /= np.maximum(p.sum(1, keepdims=True), 1e-12)
    assert np.isfinite(p).all()
    return p


def run_smoke_check(train_df, sample_df, pool_path=None):
    labels = sorted(train_df["model"].unique())
    idx = unpack_strict_clean_indices()
    assert len(idx) == {cv["strict_clean_count"]}, f"Expected {cv['strict_clean_count']} indices, got {{len(idx)}}"
    # Fit on compact slice of train_df + synthetic query check
    tr_sub = train_df.groupby("model", group_keys=False).head(6).reset_index(drop=True)
    rng = np.random.default_rng(7)
    P0 = softmax(rng.normal(size=(len(sample_df), len(labels))), axis=1)
    # Smoke test core pipeline (use pool_path=None on Kaggle commit or real pool if quick)
    sty = extract_stylometry(tr_sub["text"].fillna("").astype(str).tolist())
    assert sty.shape == (len(tr_sub), 79) and np.isfinite(sty).all()
    if pool_path is not None or _find_open_pool() is not None:
        ext_t, ext_y = load_strict_clean_external(labels, pool_path=pool_path)
        assert len(ext_t) > 0
    P1 = soft_cluster_repulsion(P0, np.zeros(len(P0), dtype=np.int32), center_w=CFG["center_w"], repel_w=CFG["repel_w"])
    assert P1.shape == P0.shape and np.isfinite(P1).all()
    print(f"[sprint85] smoke ok: {{len(idx)}} clean indices unpacked, stylo={{sty.shape}}, cfg={{CFG}}", flush=True)
'''


def main():
    assert CV_CHECK.is_file(), f"Missing {CV_CHECK}; run tune_submission_post.py first."
    cv = json.loads(CV_CHECK.read_text(encoding="utf-8"))
    nb = json.loads(BASE_NB.read_text(encoding="utf-8"))
    orig_ds = nb["metadata"]["kaggle"]["dataSources"]
    assert len(orig_ds) == 47, f"Expected 47 dataSources, got {len(orig_ds)}"

    # Cell 1 (markdown)
    nb["cells"][0]["source"] = [
        "# Name That LLM | Sprint-85 v1 (PB212 + Clean Host-Matched Residual + Post-GLM Cluster Repulsion)\n\n"
        "Upgrades the 47-input 0.730 baseline with three 5-fold CV-verified improvements (no new Kaggle inputs required):\n"
        "1. **PB-212 Likelihood Head (`prefix_variant_stage.py`)**: Expands PB-115 with all remaining GLM-vs-Flash token summary diffs (+18) and 79 stylometric/structural features (+79 = 212 dims), fitted with LR + LightGBM + XGBoost.\n"
        "2. **Embedded Host-Matched Clean Pool (`sprint85_post.py`)**: Unpacks 14,400 strict-clean, proxy-free, drift-matched external passages from `ntl_open_pool.parquet` to fit a clean 18-way TF-IDF+stylometry residual and Gemini-Flash / OpenAI-Core sibling specialists.\n"
        "3. **Post-GLM Inferred-Cluster Soft Repulsion**: Applies conservative size-scaled cluster repulsion after GLM scoring while preserving GLM-protected decisions and joint typographic invariants.\n"
    ]

    # Cell 26 (prefix_variant_stage.py) -> index 25
    c26_src = "".join(nb["cells"][25]["source"])
    nb["cells"][25]["source"] = patch_prefix_variant_stage(c26_src).splitlines(keepends=True)

    # Cell 28 (V1 launch & FAST_COMMIT smoke) -> index 27
    c28_src = "".join(nb["cells"][27]["source"])
    old_smoke = "_ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')}, _sids, _pb_tmp / 'flash_scores.npz', _pb_tmp / 'glm53_scores.npz', _mdl['classes'])"
    new_smoke = "_smoke_texts = {sid: f'Sample verification passage number {idx} for PB212.' for idx, sid in enumerate(_sids)}\n        _ll_pb, _m3_pb = _v1s.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': _pf.set_index('id'), 'glm53': _pg.set_index('id')}, _sids, _pb_tmp / 'flash_scores.npz', _pb_tmp / 'glm53_scores.npz', _mdl['classes'], test_texts_map=_smoke_texts)"
    assert old_smoke in c28_src
    c28_src = c28_src.replace(old_smoke, new_smoke, 1)
    c28_src = c28_src.replace("print('PB115 0.719-base end-to-end smoke ok'", "print('PB212 end-to-end smoke ok'", 1)
    nb["cells"][27]["source"] = c28_src.splitlines(keepends=True)

    # Cell 30 (post-processing) -> index 29: insert sprint85 hook right before typographic loop
    c30_src = "".join(nb["cells"][29]["source"])
    anchor = "            _typo_fixed = 0"
    assert anchor in c30_src
    sprint85_hook = """            try:
                import sprint85_post as _s85
                _P_s85 = _s85.apply_sprint85_post(
                    P_final,
                    query_df.text.fillna('').astype(str).tolist(),
                    train_df,
                    labels,
                    _v1_glm_mask,
                )
                _s85_flips = float((np.asarray(labels)[_P_s85.argmax(1)] != current_preds).mean())
                if np.isfinite(_P_s85).all() and _s85_flips <= 0.12:
                    P_final = _P_s85
                    current_preds = np.asarray(labels)[P_final.argmax(1)]
                    print(f'[sprint85] applied cleanly (extra flips={_s85_flips:.2%})', flush=True)
                else:
                    print(f'[sprint85] skipped due to excessive flip rate {_s85_flips:.2%}', flush=True)
            except Exception as _e_s85:
                print(f'[sprint85] skipped safely, keeping 0.730 baseline: {_e_s85!r}', flush=True)

"""
    c30_src = c30_src.replace(anchor, sprint85_hook + anchor, 1)
    nb["cells"][29]["source"] = c30_src.splitlines(keepends=True)

    # Cell 31 (FAST_COMMIT visible sample) -> index 30: add sprint85_post smoke check
    c31_src = "".join(nb["cells"][30]["source"])
    c31_src += "\n    import sprint85_post as _s85\n    _s85.run_smoke_check(_official, _sample)\n"
    nb["cells"][30]["source"] = c31_src.splitlines(keepends=True)

    # Insert new %%writefile /kaggle/working/sprint85_post.py cell right before Cell 30 (at index 29)
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"trusted": True},
        "outputs": [],
        "source": make_sprint85_post_cell(cv).splitlines(keepends=True),
    }
    nb["cells"].insert(29, new_cell)

    # Clear old execution outputs so notebook starts fresh cleanly on Kaggle
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None

    DEST_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {DEST_NB} ({DEST_NB.stat().st_size} bytes, {len(nb['cells'])} cells, {len(nb['metadata']['kaggle']['dataSources'])} dataSources)")

    # --- Verification ---
    print("\n=== Verification 1: Compile every code cell & %%writefile module ===")
    loaded = json.loads(DEST_NB.read_text(encoding="utf-8"))
    assert len(loaded["metadata"]["kaggle"]["dataSources"]) == 47
    for idx, cell in enumerate(loaded["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if src.startswith("%%writefile "):
            body = src.split("\n", 1)[1]
            compile(body, f"cell_{idx}_writefile", "exec")
        else:
            compile(src, f"cell_{idx}", "exec")
    print("All code cells and %%writefile modules compiled cleanly.")

    print("\n=== Verification 2: Dry-run sprint85_post.py & PB212 locally ===")
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        # Write sprint85_post.py from cell 30 (index 29)
        s85_body = "".join(loaded["cells"][29]["source"]).split("\n", 1)[1]
        (tmp / "sprint85_post.py").write_text(s85_body, encoding="utf-8")
        pvs_body = "".join(loaded["cells"][25]["source"]).split("\n", 1)[1]
        (tmp / "prefix_variant_stage.py").write_text(pvs_body, encoding="utf-8")

        sys.path.insert(0, str(tmp))
        import sprint85_post

        tr_df = pd.read_csv("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
        labels = sorted(tr_df["model"].unique())
        # 54-row mock test (3 prompts x 18 models)
        mock_te = tr_df[tr_df["prompt_id"].isin(tr_df["prompt_id"].unique()[:3])].reset_index(drop=True)
        rng = np.random.default_rng(9)
        P0 = np.exp(rng.normal(size=(len(mock_te), 18)))
        P0 /= P0.sum(1, keepdims=True)
        glm_mask = np.zeros(len(mock_te), dtype=bool)

        t_dry = time.time()
        P1 = sprint85_post.apply_sprint85_post(
            P0,
            mock_te["text"].tolist(),
            tr_df,
            labels,
            glm_mask,
            pool_path="I:/llm/workspace/work/original_external_assets/ntl_open_pool.parquet",
            emb_path="",
        )
        assert P1.shape == P0.shape and np.isfinite(P1).all() and np.allclose(P1.sum(1), 1.0)
        sprint85_post.run_smoke_check(tr_df, mock_te.head(3), pool_path="I:/llm/workspace/work/original_external_assets/ntl_open_pool.parquet")
        print(f"sprint85_post dry-run passed in {time.time() - t_dry:.1f}s (P1 shape={P1.shape})")

        # Test PB212 feature builder & stylometry on real pb115_validation files
        import prefix_variant_stage as pvs
        sty_te = pvs.extract_stylometry(mock_te["text"].head(10).tolist())
        assert sty_te.shape == (10, 79) and np.isfinite(sty_te).all()
        print(f"prefix_variant_stage PB212 stylometry check passed: {sty_te.shape}")


if __name__ == "__main__":
    main()
