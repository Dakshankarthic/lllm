"""Phase 1 Multi-Track 5-Fold Benchmark & Realistic Hidden-Test Simulator.

Implements and evaluates 4 non-narrowed tracks on the canonical 5 prompt-disjoint folds:
  - Track 0: Cached components & fold-fitted BaseBlend
  - Track F: Level-2 Meta-Stacker (LR + CUDA XGBoost + CUDA Residual MLP) on base logits,
             inferred-cluster features, all 115 PB115 features, ~65 stylometric features,
             plus joint typographic invariants
  - Track E: Clean-Data vs Raw-External vs Official-Only Hard-Cluster Sibling Specialists
  - Track B: Safe Multi-Passage Joint Inference (Soft Cluster Centering/Repulsion + CUDA
             Set-Transformer trained with variable k=1..18 & Dirichlet imbalance) vs Brittle Hungarian
"""
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.sparse import hstack, csr_matrix
from scipy.special import logsumexp, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

OUT_DIR = Path("I:/llm/sprint_85")
TRAIN_PATH = Path("I:/llm/workspace/work/kaggle_official_train_mirror.csv")
POOL_PATH = Path("I:/llm/workspace/work/original_external_assets/ntl_open_pool.parquet")
MANIFEST_PATH = OUT_DIR / "data/clean_pool_manifest.parquet"
SPLIT_DIR = Path("I:/llm/workspace/work/public_oof/ntl-native-q8-multidepth-fivefold-0679")
WEMM_PATH = Path("I:/llm/workspace/work/public_oof/ntl-native-wemm4-fivefold-0679/oof_reference.npz")
HELD_PATH = Path("I:/llm/workspace/work/calibrator_trial/heldout_scores.npz")
EXT_OFF_PATH = Path("I:/llm/workspace/work/original_external_assets/official_external_oof.npy")
EXT_SVM_PATH = Path("I:/llm/workspace/work/original_external_assets/svm_external_oof.npy")
FLASH_FEAT_PATH = Path("I:/llm/workspace/work/pb115_validation/flash_features.csv")
GLM53_FEAT_PATH = Path("I:/llm/workspace/work/pb115_validation/glm53_features.csv")
PAIRED_FEAT_PATH = Path("I:/llm/workspace/work/pb115_validation/paired_token_features.parquet")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WORDS_RX = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
SENT_RX = re.compile(r"[.!?]+")
CONTR_RX = re.compile(r"\b\w+(?:'|’)(?:s|t|re|ve|ll|d|m)\b", re.I)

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

LAB_OF = {
    "gpt-5.5": "openai", "gpt-5.6-luna": "openai", "gpt-5.6-sol": "openai",
    "gpt-5.6-terra": "openai", "gpt-6-astra": "openai",
    "gemini-3.1-pro-preview": "google", "gemini-3.6-flash": "google",
    "gemini-3.7-flash": "google", "gemini-3.8-flash": "google",
    "claude-fable-5": "anthropic", "claude-opus-4-6": "anthropic",
    "claude-opus-4-8": "anthropic", "claude-opus-5": "anthropic", "claude-sonnet-5": "anthropic",
    "qwen3.8-max": "qwen", "glm-5.3": "zai", "glm-5.3-flash": "zai", "kimi-k3": "moonshot",
}


def seed_all(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_stylometry(texts):
    """Extract ~65 fine-grained stylometric & structural features per passage."""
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
            np.log1p(len(tokens)),
            np.log1p(len(s)),
            nc / nw,
            len(set(lower)) / nw,
            w_lens.mean(),
            w_lens.std(),
            float(np.percentile(w_lens, 90)),
            len(sents),
            s_lens.mean(),
            s_lens.std(),
            s_lens.min(),
            s_lens.max(),
            sum(c.isupper() for c in s) / nc,
            sum(c.isdigit() for c in s) / nc,
            sum(ord(c) > 127 for c in s) / nc,
            sum(c.isspace() for c in s) / nc,
            len(CONTR_RX.findall(s)) / nw,
            sum(1 for w in tokens if len(w) >= 10) / nw,
            sum(1 for w in tokens if len(w) <= 3) / nw,
            float("," in head_s),
            float(":" in head_s or "—" in head_s),
            float(any(c in tail_s for c in ("—", ";", "”", "’"))),
            float(head5.lower().startswith(("in ", "the ", "a ", "to ", "when ", "at "))),
            float(len(tail5) > 0 and tail5[-1].isalpha()),
        ]
        punct_rates = [s.count(m) / nw for m in PUNCT_MARKERS]
        func_rates = [lower.count(w) / nw for w in FUNC_WORDS]
        rows.append(np.r_[shape, punct_rates, func_rates])
    return np.asarray(rows, dtype=np.float32)


def zscore_rows(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)


def infer_prompt_clusters(texts, sim_threshold=0.40, max_cluster=18):
    """Infer prompt clusters without ground-truth prompt_id via TF-IDF + SVD reciprocal cosine graph."""
    vec = TfidfVectorizer(stop_words="english", lowercase=True, ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    X = vec.fit_transform([str(t) for t in texts])
    n_comp = min(256, max(16, X.shape[0] - 2))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    Z = svd.fit_transform(X)
    norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    Zn = Z / norms
    S = Zn @ Zn.T
    np.fill_diagonal(S, -1.0)

    n = len(texts)
    # Reciprocal top-18 similarity edges above threshold
    k = min(max_cluster, n - 1)
    top_k = np.argpartition(S, -k, axis=1)[:, -k:]
    nbrs = [set() for _ in range(n)]
    for i in range(n):
        for j in top_k[i]:
            if S[i, j] >= sim_threshold:
                nbrs[i].add(int(j))

    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in nbrs[i]:
            if i in nbrs[j]:
                adj[i].append((S[i, j], j))

    # Greedy size-capped connected components (prefer strongest edges)
    parent = list(range(n))
    size = [1] * n

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    edges = []
    for i in range(n):
        for sim, j in adj[i]:
            if i < j:
                edges.append((sim, i, j))
    edges.sort(reverse=True)
    for sim, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv and size[ru] + size[rv] <= max_cluster:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]

    roots = {}
    clusters = np.empty(n, dtype=np.int32)
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        clusters[i] = roots[r]
    return clusters, Zn


def cluster_center_scores(mat, clusters):
    """Subtract cluster mean from scores/embeddings for clusters of size >= 2."""
    out = mat.copy()
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        m = clusters == cid
        out[m] = out[m] - out[m].mean(0, keepdims=True)
    return out


def apply_typographic_invariants(probs, texts, labels):
    """Jointly enforce deterministic Unicode invariants without introducing new violations."""
    p_out = np.asarray(probs, dtype=np.float64).copy()
    spaced_allowed = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    spaced_forbidden = np.array([l not in spaced_allowed for l in labels])
    no_curly = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
    no_gemini = np.array([l.startswith("gemini-") for l in labels])

    preds = np.array([labels[i] for i in p_out.argmax(1)])
    for i, t in enumerate(texts):
        s = t if isinstance(t, str) else str(t)
        has_spaced = " — " in s
        has_curly = any(c in s for c in ("’", "‘", "“", "”"))
        has_em = "—" in s
        violates = (
            (has_spaced and preds[i] not in spaced_allowed)
            or (has_curly and (preds[i].startswith("claude-") or preds[i].startswith("glm-")))
            or (has_em and preds[i].startswith("gemini-"))
        )
        if not violates:
            continue
        m = p_out[i].copy()
        if has_spaced:
            m[spaced_forbidden] = 0.0
        if has_curly:
            m[no_curly] = 0.0
        if has_em:
            m[no_gemini] = 0.0
        if m.sum() > 0:
            p_out[i] = m / m.sum()
    return p_out


def calibrate_prior_safe(log_probs, target_mix=0.25):
    """Gentle prior-safe temperature & mild marginal smoothing (never forces uniform quotas)."""
    p = softmax(log_probs, axis=1)
    # Dampened column balance (5 iterations)
    q = p.copy()
    n, k = q.shape
    emp = q.mean(0)
    target = (1.0 - target_mix) * emp + target_mix * (1.0 / k)
    for _ in range(4):
        col = q.mean(0) + 1e-12
        q *= (target / col)[None, :]
        q /= q.sum(1, keepdims=True)
    return q


def build_base_meta_features(q8_p, q8_c_inf, wemm_p, ext_off, ext_svm, labels):
    """Per-row logit/prob/entropy/margin/family-share features from cached backbones."""
    blocks = []
    fam_groups = [
        [i for i, l in enumerate(labels) if l.startswith("claude-")],
        [i for i, l in enumerate(labels) if l.startswith("gpt-")],
        [i for i, l in enumerate(labels) if l.startswith("gemini-")],
        [i for i, l in enumerate(labels) if l.startswith("glm-")],
    ]
    for name, M in [("q8p", q8_p), ("q8c", q8_c_inf), ("wemm", wemm_p), ("eoff", ext_off), ("esvm", ext_svm)]:
        Z = zscore_rows(M)
        P = softmax(M, axis=1)
        ent = -np.sum(P * np.log(np.clip(P, 1e-12, 1.0)), axis=1, keepdims=True)
        top2 = np.sort(P, axis=1)[:, -2:]
        margin = (top2[:, 1] - top2[:, 0])[:, None]
        fam_mass = np.column_stack([P[:, g].sum(1) for g in fam_groups])
        blocks.extend([Z, P, ent, margin, fam_mass])
    return np.hstack(blocks).astype(np.float32)


class ResidualMLP(nn.Module):
    def __init__(self, in_dim, hid=256, n_cls=18, dropout=0.35):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout))
        self.block1 = nn.Sequential(nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(dropout), nn.Linear(hid, hid))
        self.head = nn.Linear(hid, n_cls)

    def forward(self, x):
        h = self.in_proj(x)
        h = h + 0.5 * self.block1(h)
        return self.head(h)


def train_eval_mlp(X_tr, y_tr, X_va, epochs=35, lr=1.5e-3, wd=1.5e-2):
    seed_all(42)
    cls_counts = np.bincount(y_tr, minlength=18).astype(np.float32)
    weights = torch.tensor(len(y_tr) / (18.0 * np.maximum(cls_counts, 1.0)), device=DEVICE)
    model = ResidualMLP(X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
    Xv = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)

    bs = 128
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), device=DEVICE)
        for s in range(0, len(Xt), bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            logits = model(Xt[idx])
            loss = F.cross_entropy(logits, yt[idx], weight=weights, label_smoothing=0.05)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        va_logits = model(Xv).cpu().numpy()
    return va_logits


class CrossPassageSetTransformer(nn.Module):
    """Variable-size prompt-cluster self-attention head over logits + style + topic-residual."""
    def __init__(self, feat_dim, d_model=128, n_heads=4, n_cls=18):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=0.2, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.delta_head = nn.Linear(d_model, n_cls)
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, base_logp, feats, pad_mask=None):
        # base_logp: (B, K, 18), feats: (B, K, D)
        h = self.proj(feats)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        # Subtract mean cluster context explicitly inside representation too
        if pad_mask is not None:
            valid = (~pad_mask).unsqueeze(-1).float()
            h_mean = (h * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp(min=1.0)
        else:
            h_mean = h.mean(1, keepdim=True)
        delta = self.delta_head(torch.cat([h], dim=-1) - 0.5 * h_mean)
        return base_logp + torch.tanh(self.alpha) * delta


def train_eval_set_transformer(logp_tr, feat_tr, y_tr, prompts_tr, logp_va, feat_va, clusters_va, epochs=60):
    """Train SetTransformer with random subset size k in [1..18] & Dirichlet class-imbalance sampling."""
    seed_all(42)
    rng = np.random.default_rng(42)
    n_cls = 18
    # Build feature vector = [centered_logp, z_logp, extra_feats]
    model = CrossPassageSetTransformer(feat_tr.shape[1] + n_cls, d_model=128, n_heads=4, n_cls=n_cls).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Group training indices by prompt_id
    prompt_groups = {}
    for idx, pid in enumerate(prompts_tr):
        prompt_groups.setdefault(pid, []).append(idx)
    prompt_keys = list(prompt_groups.keys())

    def make_batch(batch_pids):
        max_k = 18
        B = len(batch_pids)
        lp_b = np.zeros((B, max_k, n_cls), dtype=np.float32)
        ft_b = np.zeros((B, max_k, feat_tr.shape[1] + n_cls), dtype=np.float32)
        y_b = np.full((B, max_k), -100, dtype=np.int64)
        mask_b = np.ones((B, max_k), dtype=bool)

        for bi, pid in enumerate(batch_pids):
            idxs = np.array(prompt_groups[pid])
            # Sample variable subset size k in [1..len(idxs)] with Dirichlet class weighting
            k_draw = int(rng.integers(1, len(idxs) + 1))
            if k_draw < len(idxs):
                dir_w = rng.dirichlet(np.full(len(idxs), 1.5))
                sub = rng.choice(idxs, size=k_draw, replace=False, p=dir_w)
            else:
                sub = idxs
            k_len = len(sub)
            lp_sub = logp_tr[sub]
            lp_cent = lp_sub - (lp_sub.mean(0, keepdims=True) if k_len >= 2 else 0.0)
            lp_b[bi, :k_len] = lp_sub
            ft_b[bi, :k_len] = np.hstack([lp_cent, feat_tr[sub]])
            y_b[bi, :k_len] = y_tr[sub]
            mask_b[bi, :k_len] = False
        return (
            torch.tensor(lp_b, device=DEVICE),
            torch.tensor(ft_b, device=DEVICE),
            torch.tensor(y_b, device=DEVICE),
            torch.tensor(mask_b, device=DEVICE),
        )

    model.train()
    for ep in range(epochs):
        rng.shuffle(prompt_keys)
        for s in range(0, len(prompt_keys), 24):
            bp = prompt_keys[s:s + 24]
            lp_t, ft_t, y_t, m_t = make_batch(bp)
            opt.zero_grad()
            logits = model(lp_t, ft_t, pad_mask=m_t)
            loss = F.cross_entropy(logits.view(-1, n_cls), y_t.view(-1), ignore_index=-100, label_smoothing=0.05)
            loss.backward()
            opt.step()
        sched.step()

    # Predict on validation clusters
    model.eval()
    out = np.zeros_like(logp_va, dtype=np.float64)
    with torch.no_grad():
        for cid in np.unique(clusters_va):
            sub = np.where(clusters_va == cid)[0]
            lp_sub = logp_va[sub]
            lp_cent = lp_sub - (lp_sub.mean(0, keepdims=True) if len(sub) >= 2 else 0.0)
            ft_sub = np.hstack([lp_cent, feat_va[sub]])
            lp_t = torch.tensor(lp_sub[None, :, :], dtype=torch.float32, device=DEVICE)
            ft_t = torch.tensor(ft_sub[None, :, :], dtype=torch.float32, device=DEVICE)
            pred = model(lp_t, ft_t).squeeze(0).cpu().numpy()
            out[sub] = pred
    return out


def soft_cluster_repulsion(probs, clusters, center_w=0.45, repel_w=0.30, steps=3):
    """Size-safe soft common-mode centering + gentle pairwise peer repulsion (no hard 1-to-1 quotas)."""
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    out = logp.copy()
    counts = np.bincount(clusters)
    for cid in np.where(counts >= 2)[0]:
        sub = np.where(clusters == cid)[0]
        k = len(sub)
        L = logp[sub]
        # Scale strength smoothly with cluster size so tiny pairs don't over-repel
        scale = min(1.0, (k - 1) / 6.0)
        Lc = L - center_w * scale * L.mean(0, keepdims=True)
        q = softmax(Lc, axis=1)
        for _ in range(steps):
            # Expected count of other peers choosing class c
            other_mass = q.sum(0, keepdims=True) - q
            adj = Lc - (repel_w * scale) * np.log1p(other_mass)
            q = softmax(adj, axis=1)
        out[sub] = np.log(np.clip(q, 1e-12, 1.0))
    return softmax(out, axis=1)


def hungarian_cluster_assign(probs, clusters):
    """Hard 1-to-1 linear sum assignment per cluster (for diagnostic comparison)."""
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    preds = probs.argmax(1).copy()
    for cid in np.unique(clusters):
        sub = np.where(clusters == cid)[0]
        if len(sub) >= 2 and len(sub) <= 18:
            r, c = linear_sum_assignment(-logp[sub])
            preds[sub[r]] = c
    return preds


def run_realistic_mc_simulator(y, prompts, probs_dict, texts, labels, n_draws=50):
    """Simulate 50 realistic hidden test draws with Dirichlet unequal priors & partial prompt clusters."""
    rng = np.random.default_rng(1234)
    unique_prompts = np.unique(prompts)
    p_idx_map = {pid: np.where(prompts == pid)[0] for pid in unique_prompts}

    # Pre-infer clusters on a few full passes would leak; instead infer clusters INSIDE each draw!
    scores = {k: [] for k in list(probs_dict.keys()) + ["base_hungarian_inferred", "trackF_hungarian_inferred", "trackF_soft_inferred"]}

    # Precompute light TF-IDF SVD similarity matrix once over all 2699 rows to build fast sub-draw clusters
    vec = TfidfVectorizer(stop_words="english", lowercase=True, ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    X_all = vec.fit_transform([str(t) for t in texts])
    Z_all = TruncatedSVD(n_components=192, random_state=42).fit_transform(X_all)
    Z_all /= (np.linalg.norm(Z_all, axis=1, keepdims=True) + 1e-9)
    sim_full = Z_all @ Z_all.T

    for draw in range(n_draws):
        # Unequal Dirichlet class proportions (alpha=1.5 mimics public vs private mix shift)
        cls_prior = rng.dirichlet(np.full(18, 1.5))
        chosen = []
        for pid in unique_prompts:
            idxs = p_idx_map[pid]
            k_keep = int(rng.integers(1, len(idxs) + 1))
            w = cls_prior[y[idxs]]
            w = w / w.sum()
            sel = rng.choice(idxs, size=k_keep, replace=False, p=w)
            chosen.extend(sel.tolist())
        chosen = np.array(sorted(chosen), dtype=np.int32)
        y_sub = y[chosen]

        # Infer clusters purely within this draw's visible texts
        S = sim_full[np.ix_(chosen, chosen)].copy()
        np.fill_diagonal(S, -1.0)
        n = len(chosen)
        k_top = min(18, n - 1)
        top_k = np.argpartition(S, -k_top, axis=1)[:, -k_top:]
        nbrs = [set() for _ in range(n)]
        for i in range(n):
            for j in top_k[i]:
                if S[i, j] >= 0.40:
                    nbrs[i].add(int(j))
        parent = list(range(n))
        sz = [1] * n
        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u
        edges = []
        for i in range(n):
            for j in nbrs[i]:
                if i < j and i in nbrs[j]:
                    edges.append((S[i, j], i, j))
        edges.sort(reverse=True)
        for _, u, v in edges:
            ru, rv = find(u), find(v)
            if ru != rv and sz[ru] + sz[rv] <= 18:
                if sz[ru] < sz[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                sz[ru] += sz[rv]
        roots = {}
        cl_sub = np.empty(n, dtype=np.int32)
        for i in range(n):
            r = find(i)
            if r not in roots:
                roots[r] = len(roots)
            cl_sub[i] = roots[r]

        for name, P in probs_dict.items():
            scores[name].append(float(balanced_accuracy_score(y_sub, P[chosen].argmax(1))))

        # Evaluate joint inference methods inside the imbalanced draw
        scores["base_hungarian_inferred"].append(
            float(balanced_accuracy_score(y_sub, hungarian_cluster_assign(probs_dict["BaseBlend"][chosen], cl_sub)))
        )
        scores["trackF_hungarian_inferred"].append(
            float(balanced_accuracy_score(y_sub, hungarian_cluster_assign(probs_dict["TrackF_MetaTypo"][chosen], cl_sub)))
        )
        p_soft = soft_cluster_repulsion(probs_dict["TrackF_MetaTypo"][chosen], cl_sub)
        scores["trackF_soft_inferred"].append(float(balanced_accuracy_score(y_sub, p_soft.argmax(1))))

    summary = {}
    for k, vals in scores.items():
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return summary


def run_track_e_specialists(train, y, folds, base_probs, pb_full, stylo, labels):
    """Compare Official-only vs Uncleaned-External vs Strict-Clean External on 4 hard clusters."""
    print("\n--- Track E: Hard-Cluster Sibling Specialists ---")
    manifest = pd.read_parquet(MANIFEST_PATH)
    pool = pd.read_parquet(POOL_PATH, columns=["id", "text", "model"])
    assert (manifest["id"].values == pool["id"].values).all()

    clusters_spec = {
        "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
        "openai_core": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
        "fable_glm": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
        "kimi_gpt": ["kimi-k3", "gpt-5.5"],
    }

    lbl2i = {l: i for i, l in enumerate(labels)}
    rng = np.random.default_rng(77)

    results = {}
    # Store best clean-data specialist predictions per cluster for mass-preserving integration
    best_cluster_oof = {}

    for cname, members in clusters_spec.items():
        m_idx = [lbl2i[m] for m in members]
        in_cluster = np.isin(y, m_idx)
        y_local = np.array([m_idx.index(int(yi)) if yi in m_idx else -1 for yi in y])

        # Pre-sample external texts for this cluster: (a) raw uncleaned, (b) strict_clean
        ext_sub_raw = []
        ext_sub_clean = []
        for li, m in enumerate(members):
            raw_cand = np.where((pool["model"].values == m) & (~manifest["flag_train_prompt_regen"].values) & (~manifest["flag_near_train_prompt"].values))[0]
            cln_cand = np.where((pool["model"].values == m) & manifest["strict_clean"].values)[0]
            cap = 1000
            if len(raw_cand) > cap:
                raw_cand = rng.choice(raw_cand, size=cap, replace=False)
            if len(cln_cand) > cap:
                cln_cand = rng.choice(cln_cand, size=cap, replace=False)
            for idx in raw_cand:
                ext_sub_raw.append((pool["text"].iat[idx], li))
            for idx in cln_cand:
                ext_sub_clean.append((pool["text"].iat[idx], li))

        oof_probs = {mode: np.zeros((len(train), len(members)), dtype=np.float64) for mode in ("official_only", "raw_external", "strict_clean_external")}

        for mode in ("official_only", "raw_external", "strict_clean_external"):
            ext_data = ext_sub_raw if mode == "raw_external" else (ext_sub_clean if mode == "strict_clean_external" else [])
            ext_texts = [t for t, _ in ext_data]
            ext_y = np.array([yy for _, yy in ext_data], dtype=np.int32)
            ext_sty = extract_stylometry(ext_texts) if ext_texts else np.zeros((0, stylo.shape[1]), dtype=np.float32)

            for fold, (tr_rows, va_rows) in enumerate(folds):
                tr_c = [i for i in tr_rows if in_cluster[i]]
                va_c = [i for i in va_rows if in_cluster[i]]

                tr_texts = train["text"].iloc[tr_c].tolist() + ext_texts
                tr_y_loc = np.concatenate([y_local[tr_c], ext_y]) if ext_texts else y_local[tr_c]

                # Sample weights: official rows 3.0x external rows when external present
                sw = np.ones(len(tr_y_loc), dtype=np.float32)
                if ext_texts:
                    sw[:len(tr_c)] = 3.0

                wvec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=20000, sublinear_tf=True, dtype=np.float32)
                cvec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=25000, sublinear_tf=True, dtype=np.float32)
                Xw_tr = wvec.fit_transform(tr_texts)
                Xc_tr = cvec.fit_transform(tr_texts)

                sty_tr = np.vstack([stylo[tr_c], ext_sty]) if ext_texts else stylo[tr_c]
                sc = StandardScaler()
                Xs_tr = csr_matrix(sc.fit_transform(sty_tr) * 0.25)
                X_tr = hstack([Xw_tr, Xc_tr, Xs_tr], format="csr")

                clf_lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=150, tol=2e-3, random_state=42)
                clf_lr.fit(X_tr, tr_y_loc, sample_weight=sw)

                # Also add PB115 + base-logit GBDT trained strictly on official tr_c
                X_va_txt = hstack([
                    wvec.transform(train["text"].iloc[va_c].tolist()),
                    cvec.transform(train["text"].iloc[va_c].tolist()),
                    csr_matrix(sc.transform(stylo[va_c]) * 0.25),
                ], format="csr")
                p_txt = clf_lr.predict_proba(X_va_txt)

                # Blend with official-only PB115+stylo XGB inside the cluster
                X_tab_tr = np.hstack([pb_full[tr_c], stylo[tr_c]])
                X_tab_va = np.hstack([pb_full[va_c], stylo[va_c]])
                xgb = XGBClassifier(
                    n_estimators=180, max_depth=3, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0,
                    tree_method="hist", device="cuda", random_state=42 + fold,
                )
                xgb.fit(X_tab_tr, y_local[tr_c])
                p_tab = xgb.predict_proba(X_tab_va)

                oof_probs[mode][va_c] = 0.60 * p_txt + 0.40 * p_tab

        # Measure within-cluster BA
        base_within = base_probs[in_cluster][:, m_idx]
        base_within_ba = float(balanced_accuracy_score(y_local[in_cluster], base_within.argmax(1)))
        res_c = {"base_trackF_within_ba": base_within_ba, "n_rows": int(in_cluster.sum())}
        for mode in ("official_only", "raw_external", "strict_clean_external"):
            ba = float(balanced_accuracy_score(y_local[in_cluster], oof_probs[mode][in_cluster].argmax(1)))
            res_c[mode] = ba
        results[cname] = res_c
        best_cluster_oof[cname] = (m_idx, oof_probs["strict_clean_external"])
        print(
            f"  {cname:14s}: TrackF={base_within_ba:.4f} | off_only={res_c['official_only']:.4f} "
            f"| raw_ext={res_c['raw_external']:.4f} | strict_clean={res_c['strict_clean_external']:.4f}"
        )

    # Test mass-preserving gated integration onto Track F probabilities
    p_int = base_probs.copy()
    for cname, (m_idx, q_spec) in best_cluster_oof.items():
        # Only redistribute when base argmax is in cluster AND cluster total mass > 0.35
        # and only gently (alpha=0.25) when specialist is more confident or close
        in_pred = np.isin(p_int.argmax(1), m_idx)
        c_mass = p_int[:, m_idx].sum(1)
        gate = in_pred & (c_mass >= 0.35)
        w = 0.25 if cname != "fable_glm" else 0.20
        p_sub = p_int[gate][:, m_idx]
        p_sub = p_sub / np.maximum(p_sub.sum(1, keepdims=True), 1e-12)
        q_sub = np.clip(q_spec[gate], 1e-6, 1.0)
        q_sub = q_sub / q_sub.sum(1, keepdims=True)
        mixed = (1.0 - w) * p_sub + w * q_sub
        p_int[gate][:, :] = p_int[gate]  # keep non-cluster cols intact
        for j, col in enumerate(m_idx):
            p_int[gate, col] = c_mass[gate] * mixed[:, j]

    p_int_ba = float(balanced_accuracy_score(y, p_int.argmax(1)))
    print(f"  Track F + Mass-Preserving Clean Specialists -> Full 18-way BA: {p_int_ba:.5f}")
    results["integrated_18way_ba"] = p_int_ba
    return results, p_int


def run_track_s_from_scratch(train, y, prompts, folds, stylo, val_clusters_inferred, labels):
    """Pure from-scratch first-principles 18-way model (ZERO public OOF checkpoints)."""
    print("\n--- Track S: Pure From-Scratch First-Principles 18-Way Pipeline ---")
    manifest = pd.read_parquet(MANIFEST_PATH)
    pool = pd.read_parquet(POOL_PATH, columns=["id", "text", "model", "prompt_group"])
    assert (manifest["id"].values == pool["id"].values).all()

    lbl2i = {l: i for i, l in enumerate(labels)}
    rng = np.random.default_rng(101)
    ext_indices = []
    for m in labels:
        cand = np.where((pool["model"].values == m) & manifest["strict_clean"].values)[0]
        if len(cand) > 800:
            cand = rng.choice(cand, size=800, replace=False)
        ext_indices.extend(cand.tolist())
    ext_indices = np.array(sorted(ext_indices), dtype=np.int32)
    ext_texts = pool["text"].iloc[ext_indices].tolist()
    ext_y = np.array([lbl2i[m] for m in pool["model"].iloc[ext_indices].values], dtype=np.int64)
    ext_pg = pool["prompt_group"].iloc[ext_indices].astype(str).values
    ext_sty = np.nan_to_num(extract_stylometry(ext_texts), nan=0.0, posinf=0.0, neginf=0.0)
    del pool, manifest
    gc.collect()
    print(f"  Using {len(ext_texts)} strict-clean host-matched external passages across 18 classes")

    oof_lr = np.zeros((len(train), 18), dtype=np.float64)
    oof_xgb = np.zeros((len(train), 18), dtype=np.float64)
    oof_mlp = np.zeros((len(train), 18), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(folds):
        tr_texts = train["text"].iloc[tr_idx].tolist() + ext_texts
        tr_y = np.concatenate([y[tr_idx], ext_y])
        sw = np.ones(len(tr_y), dtype=np.float32)
        sw[:len(tr_idx)] = 4.0

        wvec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=22000, sublinear_tf=True, dtype=np.float32)
        cvec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=28000, sublinear_tf=True, dtype=np.float32)
        Xw_tr = wvec.fit_transform(tr_texts)
        Xc_tr = cvec.fit_transform(tr_texts)
        Xw_va = wvec.transform([train["text"].iat[i] for i in va_idx])
        Xc_va = cvec.transform([train["text"].iat[i] for i in va_idx])

        sty_tr_raw = np.vstack([stylo[tr_idx], ext_sty])
        sc_sty = StandardScaler()
        sty_tr_s = np.clip(sc_sty.fit_transform(sty_tr_raw), -6.0, 6.0)
        sty_va_s = np.clip(sc_sty.transform(stylo[va_idx]), -6.0, 6.0)

        X_sp_tr = hstack([Xw_tr, Xc_tr, csr_matrix(sty_tr_s * 0.25)], format="csr")
        X_sp_va = hstack([Xw_va, Xc_va, csr_matrix(sty_va_s * 0.25)], format="csr")

        clf_lr = LogisticRegression(C=1.5, class_weight="balanced", max_iter=120, tol=3e-3, random_state=42 + fold)
        clf_lr.fit(X_sp_tr, tr_y, sample_weight=sw)
        oof_lr[va_idx] = np.log(np.clip(clf_lr.predict_proba(X_sp_va), 1e-12, 1.0))

        # Prompt-centered SVD + stylometry for dense CUDA XGBoost & Residual MLP
        X_txt_tr = hstack([Xw_tr, Xc_tr], format="csr")
        X_txt_va = hstack([Xw_va, Xc_va], format="csr")
        svd = TruncatedSVD(n_components=128, n_iter=3, random_state=42 + fold)
        Z_tr = svd.fit_transform(X_txt_tr).astype(np.float32)
        Z_va = svd.transform(X_txt_va).astype(np.float32)

        tr_groups = np.concatenate([prompts[tr_idx].astype(str), ext_pg])
        tr_gid = pd.factorize(tr_groups)[0]
        Z_tr_cent = cluster_center_scores(Z_tr, tr_gid)
        Z_va_cent = cluster_center_scores(Z_va, val_clusters_inferred[va_idx])

        X_dense_tr = np.hstack([Z_tr, Z_tr_cent, sty_tr_s]).astype(np.float32)
        X_dense_va = np.hstack([Z_va, Z_va_cent, sty_va_s]).astype(np.float32)
        sc_d = StandardScaler()
        X_dense_tr = np.clip(sc_d.fit_transform(X_dense_tr), -8.0, 8.0)
        X_dense_va = np.clip(sc_d.transform(X_dense_va), -8.0, 8.0)

        xgb = XGBClassifier(
            n_estimators=220, max_depth=4, learning_rate=0.05,
            subsample=0.80, colsample_bytree=0.50, reg_lambda=4.0,
            tree_method="hist", device="cuda", random_state=42 + fold,
        )
        xgb.fit(X_dense_tr, tr_y, sample_weight=sw)
        oof_xgb[va_idx] = np.log(np.clip(xgb.predict_proba(X_dense_va), 1e-12, 1.0))

        # Residual MLP fit on official + balanced strict-clean subset
        oof_mlp[va_idx] = train_eval_mlp(X_dense_tr, tr_y, X_dense_va, epochs=22, lr=1.2e-3)
        oof_mlp[va_idx] -= logsumexp(oof_mlp[va_idx], axis=1, keepdims=True)
        print(f"    Track S fold {fold} done (LR_va={balanced_accuracy_score(y[va_idx], oof_lr[va_idx].argmax(1)):.4f}, XGB_va={balanced_accuracy_score(y[va_idx], oof_xgb[va_idx].argmax(1)):.4f})")

        del Xw_tr, Xc_tr, X_sp_tr, X_txt_tr, Z_tr, X_dense_tr
        gc.collect()

    raw_lp = 0.50 * oof_lr + 0.30 * oof_xgb + 0.20 * oof_mlp
    p_plain = softmax(raw_lp, axis=1)
    p_cal = calibrate_prior_safe(raw_lp, target_mix=0.25)
    p_cluster_typo = apply_typographic_invariants(
        soft_cluster_repulsion(p_cal, val_clusters_inferred),
        train["text"].fillna("").astype(str).tolist(),
        labels,
    )

    res = {
        "from_scratch_lr": float(balanced_accuracy_score(y, oof_lr.argmax(1))),
        "from_scratch_xgb_cuda": float(balanced_accuracy_score(y, oof_xgb.argmax(1))),
        "from_scratch_mlp_cuda": float(balanced_accuracy_score(y, oof_mlp.argmax(1))),
        "TrackS_FromScratch_Plain": float(balanced_accuracy_score(y, p_plain.argmax(1))),
        "TrackS_FromScratch_ClusterTypo": float(balanced_accuracy_score(y, p_cluster_typo.argmax(1))),
    }
    for k, v in res.items():
        print(f"  {k:32s}: {v:.5f}")
    return res, raw_lp, p_plain, p_cluster_typo


def main():
    t0 = time.time()
    seed_all(42)
    print(f"Running Phase 1 Multi-Track Benchmark on device={DEVICE}")

    train = pd.read_csv(TRAIN_PATH)
    held = np.load(HELD_PATH, allow_pickle=True)
    wemm = np.load(WEMM_PATH, allow_pickle=True)
    q8 = np.load(SPLIT_DIR / "oof_reference.npz", allow_pickle=True)
    ext_off = np.load(EXT_OFF_PATH)
    ext_svm = np.load(EXT_SVM_PATH)
    ff = pd.read_csv(FLASH_FEAT_PATH)
    gf = pd.read_csv(GLM53_FEAT_PATH)
    pf_raw = pd.read_parquet(PAIRED_FEAT_PATH)

    # CRITICAL alignment checks
    assert (train["id"].values == held["ids"]).all(), "held IDs mismatch"
    assert (train["id"].values == ff["id"].values).all(), "flash_features IDs mismatch"
    assert (train["id"].values == gf["id"].values).all(), "glm53_features IDs mismatch"
    assert np.allclose(q8["plain"], held["native"]), "q8 plain vs held native mismatch"

    # Reindex paired_token_features by train['id'] (it was sorted by id!)
    pf = pf_raw.loc[train["id"].values].copy()
    assert list(pf.index) == train["id"].tolist(), "paired_token_features alignment failed!"
    pf = pf.reset_index(drop=True)

    labels = list(held["labels"])
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = np.array([lbl2i[m] for m in train["model"].values], dtype=np.int64)
    prompts = train["prompt_id"].values
    texts = train["text"].fillna("").astype(str).tolist()

    # Load canonical 5 prompt-disjoint folds
    folds = []
    seen_va = []
    for k in range(5):
        sp = json.loads((SPLIT_DIR / f"fold{k}/split.json").read_text())
        tr_idx = np.array(sp["training_rows"], dtype=np.int64)
        va_idx = np.array(sp["validation_rows"], dtype=np.int64)
        assert set(prompts[tr_idx]).isdisjoint(set(prompts[va_idx])), f"Prompt leakage in fold {k}"
        folds.append((tr_idx, va_idx))
        seen_va.extend(va_idx.tolist())
    assert sorted(seen_va) == list(range(len(train))), "Folds do not cover all 2699 rows"
    print("Verified 5 prompt-disjoint folds & all ID alignments.")

    # Assemble raw 115 PB115 features + extra summary diffs
    f_cols = [c for c in ff.columns if c != "id"]
    g_cols = [c for c in gf.columns if c != "id"]
    X_ff = ff[f_cols].values.astype(np.float32)
    X_gf = gf[g_cols].values.astype(np.float32)
    X_diff = (X_gf - X_ff).astype(np.float32)
    X_pf = pf.values.astype(np.float32)
    pb_full = np.nan_to_num(np.hstack([X_ff, X_gf, X_diff, X_pf]), nan=0.0, posinf=0.0, neginf=0.0)
    print(f"PB feature matrix shape: {pb_full.shape}")

    # Stylometry
    stylo = np.nan_to_num(extract_stylometry(texts), nan=0.0, posinf=0.0, neginf=0.0)
    print(f"Stylometry matrix shape: {stylo.shape}")

    # Track 0: Cached component scores + fold-fitted BaseBlend
    print("\n--- Track 0: Cached Components & BaseBlend ---")
    track0 = {
        "q8_plain": float(balanced_accuracy_score(y, q8["plain"].argmax(1))),
        "q8_centered": float(balanced_accuracy_score(y, q8["centered"].argmax(1))),
        "wemm_plain": float(balanced_accuracy_score(y, wemm["plain"].argmax(1))),
        "wemm_centered": float(balanced_accuracy_score(y, wemm["centered"].argmax(1))),
        "held_pb115": float(balanced_accuracy_score(y, held["pb115"].argmax(1))),
        "ext_off": float(balanced_accuracy_score(y, ext_off.argmax(1))),
        "ext_svm": float(balanced_accuracy_score(y, ext_svm.argmax(1))),
    }
    base_blend_probs = softmax(
        0.50 * zscore_rows(held["pb115"]) + 0.30 * zscore_rows(wemm["plain"]) + 0.20 * zscore_rows(q8["plain"]),
        axis=1,
    )
    track0["BaseBlend"] = float(balanced_accuracy_score(y, base_blend_probs.argmax(1)))
    for k, v in track0.items():
        print(f"  {k:18s}: {v:.5f}")

    # Infer prompt clusters inside each validation fold (leak-free!)
    val_clusters_inferred = np.zeros(len(train), dtype=np.int32)
    q8_cent_inferred = np.zeros_like(q8["plain"])
    cluster_offset = 0
    for fold, (tr_idx, va_idx) in enumerate(folds):
        cl_va, _ = infer_prompt_clusters([texts[i] for i in va_idx], sim_threshold=0.40, max_cluster=18)
        val_clusters_inferred[va_idx] = cl_va + cluster_offset
        cluster_offset += int(cl_va.max()) + 1
        q8_cent_inferred[va_idx] = cluster_center_scores(q8["plain"][va_idx], cl_va)

    # Track F: Level-2 Meta-Stacker (LR + CUDA XGB + CUDA ResidualMLP) + Stylo + PB115 + Typo Invariants
    print("\n--- Track F: Level-2 Meta-Stacker (LR + CUDA XGB + CUDA ResidualMLP) ---")
    X_meta_base = build_base_meta_features(q8["plain"], q8_cent_inferred, wemm["plain"], ext_off, ext_svm, labels)
    X_all = np.hstack([X_meta_base, pb_full, stylo]).astype(np.float32)
    print(f"Track F total feature dim: {X_all.shape[1]}")

    oof_lr = np.zeros((len(train), 18), dtype=np.float64)
    oof_xgb = np.zeros((len(train), 18), dtype=np.float64)
    oof_mlp = np.zeros((len(train), 18), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(folds):
        scaler = StandardScaler()
        X_tr_s = np.clip(scaler.fit_transform(X_all[tr_idx]), -8.0, 8.0)
        X_va_s = np.clip(scaler.transform(X_all[va_idx]), -8.0, 8.0)

        # 1. Regularized Logistic Regression
        lr = LogisticRegression(C=0.04, class_weight="balanced", max_iter=600, random_state=42 + fold)
        lr.fit(X_tr_s, y[tr_idx])
        oof_lr[va_idx] = np.log(np.clip(lr.predict_proba(X_va_s), 1e-12, 1.0))

        # 2. CUDA XGBoost
        xgb = XGBClassifier(
            n_estimators=320, max_depth=3, learning_rate=0.04,
            subsample=0.80, colsample_bytree=0.55, reg_lambda=4.0, reg_alpha=0.5,
            tree_method="hist", device="cuda", random_state=42 + fold,
        )
        xgb.fit(X_tr_s, y[tr_idx])
        oof_xgb[va_idx] = np.log(np.clip(xgb.predict_proba(X_va_s), 1e-12, 1.0))

        # 3. CUDA Residual MLP
        oof_mlp[va_idx] = train_eval_mlp(X_tr_s, y[tr_idx], X_va_s, epochs=35)
        # Center MLP logits
        oof_mlp[va_idx] = oof_mlp[va_idx] - logsumexp(oof_mlp[va_idx], axis=1, keepdims=True)

    # Combine LR + XGB + MLP in log-prob space (favoring stronger XGB + LR over MLP)
    trackf_raw_lp = 0.25 * oof_lr + 0.60 * oof_xgb + 0.15 * oof_mlp
    trackf_probs_raw = softmax(trackf_raw_lp, axis=1)
    trackf_probs_cal = calibrate_prior_safe(trackf_raw_lp, target_mix=0.25)
    trackf_probs_typo = apply_typographic_invariants(trackf_probs_cal, texts, labels)

    trackf_res = {
        "oof_lr": float(balanced_accuracy_score(y, oof_lr.argmax(1))),
        "oof_xgb_cuda": float(balanced_accuracy_score(y, oof_xgb.argmax(1))),
        "oof_mlp_cuda": float(balanced_accuracy_score(y, oof_mlp.argmax(1))),
        "meta_ensemble_raw": float(balanced_accuracy_score(y, trackf_probs_raw.argmax(1))),
        "meta_ensemble_calibrated": float(balanced_accuracy_score(y, trackf_probs_cal.argmax(1))),
        "TrackF_MetaTypo": float(balanced_accuracy_score(y, trackf_probs_typo.argmax(1))),
    }
    for k, v in trackf_res.items():
        print(f"  {k:26s}: {v:.5f}")

    # Track S: Pure From-Scratch First-Principles 18-Way Model (ZERO public OOF checkpoints)
    tracks_res, tracks_lp, p_tracks_plain, p_tracks_cluster_typo = run_track_s_from_scratch(
        train, y, prompts, folds, stylo, val_clusters_inferred, labels
    )

    # Check Track F + Track S combined fusion
    trackfs_lp = 0.85 * trackf_raw_lp + 0.15 * tracks_lp
    trackfs_probs = apply_typographic_invariants(calibrate_prior_safe(trackfs_lp, target_mix=0.25), texts, labels)
    trackf_res["TrackFS_Combined"] = float(balanced_accuracy_score(y, trackfs_probs.argmax(1)))
    print(f"\n  TrackFS_Combined (Meta + FromScratch): {trackf_res['TrackFS_Combined']:.5f}")

    # Track E: Hard-Cluster Sibling Specialists (Official vs Raw-Ext vs Strict-Clean Ext)
    tracke_res, p_after_tracke = run_track_e_specialists(train, y, folds, trackf_probs_typo, pb_full, stylo, labels)

    # Track B: Safe Multi-Passage Joint Inference (Set-Transformer + Soft Repulsion vs Hungarian)
    print("\n--- Track B: Multi-Passage Joint Inference ---")
    base_lp_for_b = np.log(np.clip(trackfs_probs, 1e-12, 1.0))
    # Node context features: stylometry + pb115 summary standardized inside fold
    X_node = np.hstack([pb_full[:, :54], stylo]).astype(np.float32)

    oof_set_tr = np.zeros_like(base_lp_for_b)
    for fold, (tr_idx, va_idx) in enumerate(folds):
        sc_b = StandardScaler()
        fn_tr = np.clip(sc_b.fit_transform(X_node[tr_idx]), -6.0, 6.0)
        fn_va = np.clip(sc_b.transform(X_node[va_idx]), -6.0, 6.0)
        oof_set_tr[va_idx] = train_eval_set_transformer(
            base_lp_for_b[tr_idx], fn_tr, y[tr_idx], prompts[tr_idx],
            base_lp_for_b[va_idx], fn_va, val_clusters_inferred[va_idx], epochs=65,
        )

    p_set_inferred = apply_typographic_invariants(softmax(oof_set_tr, axis=1), texts, labels)
    p_soft_inferred = apply_typographic_invariants(soft_cluster_repulsion(trackfs_probs, val_clusters_inferred), texts, labels)
    pred_hung_inferred = hungarian_cluster_assign(trackfs_probs, val_clusters_inferred)

    # Also evaluate SetTransformer & Soft Repulsion on TRUE prompts (upper bound diagnostic)
    prompt_int = pd.factorize(prompts)[0]
    p_soft_oracle = apply_typographic_invariants(soft_cluster_repulsion(trackfs_probs, prompt_int), texts, labels)
    pred_hung_oracle = hungarian_cluster_assign(trackfs_probs, prompt_int)

    # Hybrid combining SetTransformer + Soft Repulsion on inferred clusters
    p_trackb_hybrid = apply_typographic_invariants(0.50 * p_set_inferred + 0.50 * p_soft_inferred, texts, labels)

    trackb_res = {
        "inferred_soft_repulsion": float(balanced_accuracy_score(y, p_soft_inferred.argmax(1))),
        "inferred_set_transformer_cuda": float(balanced_accuracy_score(y, p_set_inferred.argmax(1))),
        "inferred_hybrid_set_soft": float(balanced_accuracy_score(y, p_trackb_hybrid.argmax(1))),
        "inferred_hungarian": float(balanced_accuracy_score(y, pred_hung_inferred)),
        "oracle_prompt_soft_repulsion": float(balanced_accuracy_score(y, p_soft_oracle.argmax(1))),
        "oracle_prompt_hungarian": float(balanced_accuracy_score(y, pred_hung_oracle)),
    }
    for k, v in trackb_res.items():
        print(f"  {k:32s}: {v:.5f}")

    # Realistic Hidden-Test Simulator (50 MC draws, Dirichlet alpha=1.5 + partial clusters k=1..18)
    print("\n--- Realistic Hidden-Test Simulator (50 MC draws: Dirichlet imbalance + partial prompts) ---")
    mc_res = run_realistic_mc_simulator(
        y, prompts,
        {
            "BaseBlend": base_blend_probs,
            "TrackS_Plain": p_tracks_plain,
            "TrackS_ClusterTypo": p_tracks_cluster_typo,
            "TrackF_MetaTypo": trackf_probs_typo,
            "TrackFS_Combined": trackfs_probs,
            "TrackFE_WithSpec": p_after_tracke,
            "TrackB_SetTrans_Inf": p_set_inferred,
            "TrackB_Hybrid_Inf": p_trackb_hybrid,
        },
        texts, labels, n_draws=50,
    )
    for k, v in mc_res.items():
        print(f"  {k:28s}: {v['mean']:.5f} +/- {v['std']:.5f}")

    # Per-class recall comparison: BaseBlend vs TrackF vs TrackB_Hybrid_Inf
    cm_base = confusion_matrix(y, base_blend_probs.argmax(1), labels=range(18))
    cm_best = confusion_matrix(y, p_trackb_hybrid.argmax(1), labels=range(18))
    per_class = {}
    print("\nPer-class Recall (BaseBlend -> TrackB_Hybrid_Inf):")
    for i, l in enumerate(labels):
        r0 = float(cm_base[i, i] / cm_base[i].sum())
        r1 = float(cm_best[i, i] / cm_best[i].sum())
        per_class[l] = {"base_blend": r0, "track_f_b": r1, "delta": r1 - r0}
        print(f"  {l:24s}: {r0:.3f} -> {r1:.3f} ({r1 - r0:+.3f})")

    out_json = {
        "device": str(DEVICE),
        "elapsed_s": float(time.time() - t0),
        "track0": track0,
        "trackS": tracks_res,
        "trackF": trackf_res,
        "trackE": tracke_res,
        "trackB": trackb_res,
        "mc_imbalanced_partial_simulator": mc_res,
        "per_class_recall": per_class,
        "fold_scores_trackS": [
            float(balanced_accuracy_score(y[va], p_tracks_cluster_typo[va].argmax(1)))
            for _, va in folds
        ],
        "fold_scores_trackF": [
            float(balanced_accuracy_score(y[va], trackf_probs_typo[va].argmax(1)))
            for _, va in folds
        ],
        "fold_scores_trackB_hybrid": [
            float(balanced_accuracy_score(y[va], p_trackb_hybrid[va].argmax(1)))
            for _, va in folds
        ],
    }
    res_path = OUT_DIR / "results/phase1_results.json"
    res_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 1 results -> {res_path} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
