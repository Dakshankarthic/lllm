"""Modal Phase 3B: Cross-Passage Pairwise Sibling Comparator (DeBERTa-v3-Large 5-Fold LoRA, Low-VRAM)."""
import io
import json
import tarfile
from pathlib import Path

import modal
import numpy as np
import pandas as pd

app = modal.App("sprint85-phase3-pairwise-comparator")
hf_vol = modal.Volume.from_name("sprint85-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("sprint85-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "peft>=0.14.0",
        "accelerate",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "scikit-learn",
        "pandas",
        "pyarrow",
        "numpy",
    )
    .add_local_file("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet", "/root/official_train.parquet")
    .add_local_file("I:/llm/sprint_85/modal_phase2/bundle/strict_clean_35k.parquet", "/root/strict_clean_35k.parquet")
)

REPO = "microsoft/deberta-v3-large"
HARD_GROUPS = [
    {"gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"},
    {"gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"},
    {"kimi-k3", "claude-fable-5", "glm-5.3", "glm-5.3-flash", "gpt-5.5"},
]


def _is_hard_pair(m1: str, m2: str) -> bool:
    return any((m1 in g and m2 in g) for g in HARD_GROUPS)


def _head_tail_clip(tok_seqs, max_tok=192):
    """Preserve opening 128 tokens and closing 64 tokens for stylometric endings."""
    return [(s if len(s) <= max_tok else s[:128] + s[-64:]) for s in tok_seqs]


def _pack_safetensors_tar(tensors_dict, meta_dict):
    from safetensors.torch import save
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        st_bytes = save(tensors_dict)
        ti = tarfile.TarInfo("adapter_and_heads.safetensors")
        ti.size = len(st_bytes)
        tf.addfile(ti, io.BytesIO(st_bytes))
        mb = json.dumps(meta_dict, indent=2).encode("utf-8")
        mi = tarfile.TarInfo("meta.json")
        mi.size = len(mb)
        tf.addfile(mi, io.BytesIO(mb))
    return buf.getvalue()


@app.function(image=image, timeout=60, volumes={"/root/ckpts": ckpt_vol})
def has_warmup() -> bool:
    ckpt_vol.reload()
    return Path("/root/ckpts/deberta_pairwise_sib/warmup.safetensors").is_file()


@app.function(image=image, gpu=["L4", "A10G", "A100-40GB"], timeout=1500, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def pairwise_stage1_warmup() -> tuple[str, float, str]:
    import os
    import time
    os.environ["HF_HOME"] = "/root/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    hf_vol.reload()

    tr = pd.read_parquet("/root/official_train.parquet")
    ext = pd.read_parquet("/root/strict_clean_35k.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(REPO)
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else 1
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else 2
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    base = AutoModel.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(device)
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=["query_proj", "key_proj", "value_proj", "dense"])
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norm = nn.LayerNorm(hid * 2).to(device)
    head_self = nn.Linear(hid * 2, 18).to(device)
    head_diff = nn.Linear(hid * 2, 18).to(device)

    raw_ids = tok(ext["text"].fillna("").astype(str).tolist(), truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
    ext_ids = _head_tail_clip(raw_ids, max_tok=192)
    ext_m = ext["model"].tolist()
    ext_y = ext["model"].map(lbl2i).to_numpy(dtype=np.int64)

    rng = np.random.default_rng(42)
    hard_pairs, rand_pairs = [], []
    for _, grp in ext.groupby("prompt_group"):
        if grp["model"].nunique() < 2:
            continue
        idxs = grp.index.to_numpy().copy()
        rng.shuffle(idxs)
        idxs = idxs[:12]
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                u, v = int(idxs[a_i]), int(idxs[b_i])
                if ext_m[u] == ext_m[v]:
                    continue
                if _is_hard_pair(ext_m[u], ext_m[v]):
                    hard_pairs.append((u, v, 2.5))
                else:
                    rand_pairs.append((u, v, 1.0))

    rng.shuffle(hard_pairs)
    rng.shuffle(rand_pairs)
    pairs = hard_pairs[:1800] + rand_pairs[:1800]
    rng.shuffle(pairs)
    print(f"[pair_warmup] Sampled {len(pairs)} strict_clean pairs (hard={min(1800, len(hard_pairs))})", flush=True)

    def encode_pairs(batch):
        seqs, tts, y1, y2, ws = [], [], [], [], []
        for u, v, w in batch:
            a, b = ext_ids[u], ext_ids[v]
            seqs.append([cls_id] + a + [sep_id] + b + [sep_id])
            tts.append([0] * (len(a) + 2) + [1] * (len(b) + 1))
            y1.append(ext_y[u])
            y2.append(ext_y[v])
            ws.append(w)
        for u, v, _ in batch:
            a, b = ext_ids[v], ext_ids[u]
            seqs.append([cls_id] + a + [sep_id] + b + [sep_id])
            tts.append([0] * (len(a) + 2) + [1] * (len(b) + 1))
        max_w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), max_w), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), max_w), dtype=torch.long, device=device)
        tt = torch.zeros((len(seqs), max_w), dtype=torch.long, device=device)
        for i, (s, t) in enumerate(zip(seqs, tts)):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
            tt[i, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
        return ii, am, tt, torch.tensor(y1, dtype=torch.long, device=device), torch.tensor(y2, dtype=torch.long, device=device), torch.tensor(ws, dtype=torch.float32, device=device)

    def pool(ii, am, tt):
        out = peft_m(input_ids=ii, attention_mask=am, token_type_ids=tt).last_hidden_state.float()
        m = am.unsqueeze(-1).float()
        mp = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        xp = out.masked_fill(m == 0, -1e4).max(1).values
        return norm(torch.cat([mp, xp], dim=-1))

    params = [p for p in peft_m.parameters() if p.requires_grad] + list(norm.parameters()) + list(head_self.parameters()) + list(head_diff.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01)
    peft_m.train()
    bs, grad_accum = 6, 2
    starts = list(range(0, len(pairs), bs))
    opt.zero_grad()
    for step_idx, s in enumerate(starts):
        batch = pairs[s:s + bs]
        b_len = len(batch)
        ii, am, tt, y1, y2, ws = encode_pairs(batch)
        f = pool(ii, am, tt)
        f_ij, f_ji = f[:b_len], f[b_len:]
        lg_i = head_self(f_ij)
        lg_j = head_self(f_ji)
        d_ij = head_diff(f_ij - f_ji)
        li = F.cross_entropy(lg_i + 0.5 * d_ij, y1, label_smoothing=0.04, reduction="none")
        lj = F.cross_entropy(lg_j - 0.5 * d_ij, y2, label_smoothing=0.04, reduction="none")
        loss = (0.5 * (li + lj) * (ws / ws.mean())).mean() / grad_accum
        loss.backward()
        if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(starts)):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()

    out_dir = Path("/root/ckpts/deberta_pairwise_sib")
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
    for prefix, mod in [("norm.", norm), ("head_self.", head_self), ("head_diff.", head_diff)]:
        for k, v in mod.state_dict().items():
            sd[f"{prefix}{k}"] = v.detach().cpu().contiguous()
    save_file(sd, str(out_dir / "warmup.safetensors"))
    ckpt_vol.commit()
    hf_vol.commit()
    dt = float(time.time() - t0)
    print(f"[pair_warmup] Done in {dt:.1f}s on {gpu_name}", flush=True)
    return str(out_dir / "warmup.safetensors"), dt, gpu_name


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1800, max_containers=5, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def train_pairwise_fold(args: tuple[int, list[int]]) -> tuple[int, np.ndarray, np.ndarray, bytes, float, str]:
    import os
    import time
    fold, all_val_clusters = args
    os.environ["HF_HOME"] = "/root/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from sklearn.metrics import balanced_accuracy_score
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_vol.reload()
    hf_vol.reload()

    tr = pd.read_parquet("/root/official_train.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(REPO)
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else 1
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else 2
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    base = AutoModel.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(device)
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", target_modules=["query_proj", "key_proj", "value_proj", "dense"])
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norm = nn.LayerNorm(hid * 2).to(device)
    head_self = nn.Linear(hid * 2, 18).to(device)
    head_diff = nn.Linear(hid * 2, 18).to(device)

    warm = load_file("/root/ckpts/deberta_pairwise_sib/warmup.safetensors")
    sd_p = peft_m.state_dict()
    for k, v in warm.items():
        if k in sd_p:
            sd_p[k].copy_(v.to(device))
    for prefix, mod in [("norm.", norm), ("head_self.", head_self), ("head_diff.", head_diff)]:
        mod.load_state_dict({k.split(prefix, 1)[1]: v.to(device) for k, v in warm.items() if k.startswith(prefix)})

    raw_ids = tok(tr["text"].fillna("").astype(str).tolist(), truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
    ids_all = _head_tail_clip(raw_ids, max_tok=192)
    m_all = tr["model"].tolist()
    y_all = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    folds = tr["fold"].to_numpy(dtype=np.int64)
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    p_map = {}
    for r in tr_idx:
        p_map.setdefault(tr["prompt_id"].iat[r], []).append(int(r))

    va_cl_map = {}
    for pos, r in enumerate(va_idx):
        va_cl_map.setdefault(int(all_val_clusters[r]), []).append((pos, int(r)))

    va_pairs = []
    va_singletons = []
    for cl_items in va_cl_map.values():
        if len(cl_items) < 2:
            va_singletons.append(cl_items[0])
        else:
            for a_i in range(len(cl_items)):
                for b_i in range(a_i + 1, len(cl_items)):
                    va_pairs.append((cl_items[a_i][0], cl_items[a_i][1], cl_items[b_i][0], cl_items[b_i][1]))

    def encode_pairs(pair_uv, with_y=True):
        seqs, tts, y1, y2, ws = [], [], [], [], []
        for item in pair_uv:
            u, v = item[0], item[1]
            a, b = ids_all[u], ids_all[v]
            seqs.append([cls_id] + a + [sep_id] + b + [sep_id])
            tts.append([0] * (len(a) + 2) + [1] * (len(b) + 1))
            if with_y:
                y1.append(y_all[u])
                y2.append(y_all[v])
                ws.append(item[2])
        for item in pair_uv:
            u, v = item[0], item[1]
            a, b = ids_all[v], ids_all[u]
            seqs.append([cls_id] + a + [sep_id] + b + [sep_id])
            tts.append([0] * (len(a) + 2) + [1] * (len(b) + 1))
        max_w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), max_w), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), max_w), dtype=torch.long, device=device)
        tt = torch.zeros((len(seqs), max_w), dtype=torch.long, device=device)
        for i, (s, t) in enumerate(zip(seqs, tts)):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
            tt[i, :len(t)] = torch.tensor(t, dtype=torch.long, device=device)
        if not with_y:
            return ii, am, tt
        return ii, am, tt, torch.tensor(y1, dtype=torch.long, device=device), torch.tensor(y2, dtype=torch.long, device=device), torch.tensor(ws, dtype=torch.float32, device=device)

    def pool(ii, am, tt):
        out = peft_m(input_ids=ii, attention_mask=am, token_type_ids=tt).last_hidden_state.float()
        m = am.unsqueeze(-1).float()
        mp = (out * m).sum(1) / m.sum(1).clamp(min=1.0)
        xp = out.masked_fill(m == 0, -1e4).max(1).values
        return norm(torch.cat([mp, xp], dim=-1))

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(norm.parameters()) + list(head_self.parameters()) + list(head_diff.parameters())
    all_params = lora_params + head_params
    epochs = 3
    bs, grad_accum = 6, 2
    opt_steps_per_ep = max(1, (len(p_map) * 28 + (bs * grad_accum) - 1) // (bs * grad_accum))
    opt = torch.optim.AdamW([{"params": lora_params, "lr": 5e-5}, {"params": head_params, "lr": 2.5e-4}], weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * opt_steps_per_ep)
    rng = np.random.default_rng(42 + fold)

    best_ba = -1.0
    best_va_logits = None
    best_sd = None

    for ep in range(epochs):
        ep_pairs = []
        for rows in p_map.values():
            if len(rows) < 2:
                continue
            hard_l, rand_l = [], []
            for a_i in range(len(rows)):
                for b_i in range(a_i + 1, len(rows)):
                    u, v = rows[a_i], rows[b_i]
                    if _is_hard_pair(m_all[u], m_all[v]):
                        hard_l.append((u, v, 2.0))
                    else:
                        rand_l.append((u, v, 1.0))
            rng.shuffle(hard_l)
            rng.shuffle(rand_l)
            ep_pairs.extend(hard_l[:18] + rand_l[:12])
        rng.shuffle(ep_pairs)

        peft_m.train()
        norm.train()
        head_self.train()
        head_diff.train()
        starts = list(range(0, len(ep_pairs), bs))
        opt.zero_grad()
        for step_idx, s in enumerate(starts):
            batch = ep_pairs[s:s + bs]
            b_len = len(batch)
            ii, am, tt, y1, y2, ws = encode_pairs(batch, with_y=True)
            f = pool(ii, am, tt)
            f_ij, f_ji = f[:b_len], f[b_len:]
            lg_i = head_self(f_ij)
            lg_j = head_self(f_ji)
            d_ij = head_diff(f_ij - f_ji)
            li = F.cross_entropy(lg_i + 0.5 * d_ij, y1, label_smoothing=0.04, reduction="none")
            lj = F.cross_entropy(lg_j - 0.5 * d_ij, y2, label_smoothing=0.04, reduction="none")
            loss = (0.5 * (li + lj) * (ws / ws.mean())).mean() / grad_accum
            loss.backward()
            if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(starts)):
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()
                opt.zero_grad()
                sched.step()

        torch.cuda.empty_cache()
        peft_m.eval()
        norm.eval()
        head_self.eval()
        head_diff.eval()

        va_sum = np.zeros((len(va_idx), 18), dtype=np.float64)
        va_cnt = np.zeros(len(va_idx), dtype=np.int32)
        with torch.inference_mode():
            for s in range(0, len(va_pairs), 12):
                bp = va_pairs[s:s + 12]
                uv = [(x[1], x[3]) for x in bp]
                ii, am, tt = encode_pairs(uv, with_y=False)
                f = pool(ii, am, tt)
                b_len = len(bp)
                f_ij, f_ji = f[:b_len], f[b_len:]
                d_ij = head_diff(f_ij - f_ji)
                lu = (head_self(f_ij) + 0.5 * d_ij).cpu().numpy()
                lv = (head_self(f_ji) - 0.5 * d_ij).cpu().numpy()
                for idx_b, (p_u, _, p_v, _) in enumerate(bp):
                    va_sum[p_u] += lu[idx_b]
                    va_sum[p_v] += lv[idx_b]
                    va_cnt[p_u] += 1
                    va_cnt[p_v] += 1
            for p_u, u in va_singletons:
                ii, am, tt = encode_pairs([(u, u)], with_y=False)
                f = pool(ii, am, tt)
                va_sum[p_u] += head_self(f[:1]).cpu().numpy()[0]
                va_cnt[p_u] += 1

        va_lg = (va_sum / np.maximum(va_cnt[:, None], 1)).astype(np.float32)
        ba = float(balanced_accuracy_score(y_all[va_idx], va_lg.argmax(1)))
        if ba > best_ba:
            best_ba = ba
            best_va_logits = va_lg
            best_sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
            for prefix, mod in [("norm.", norm), ("head_self.", head_self), ("head_diff.", head_diff)]:
                for k, v in mod.state_dict().items():
                    best_sd[f"{prefix}{k}"] = v.detach().cpu().contiguous()

    dt = float(time.time() - t0)
    print(f"[deberta_pairwise_sib fold {fold}] best BA={best_ba:.5f} ({len(va_pairs)} val pairs) in {dt:.1f}s on {gpu_name}", flush=True)
    tar_bytes = _pack_safetensors_tar(
        best_sd,
        {"model": REPO, "fold": fold, "best_ba": best_ba, "labels": labels, "max_pair_tok": 192, "tok_mode": "head128_tail64"},
    )
    return fold, va_idx, best_va_logits, tar_bytes, dt, gpu_name


def _capped_agglo(S, cap=18, thr=0.70):
    n = len(S)
    A = S.astype(np.float32).copy()
    np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new
        A[:, i] = new
        A[i, i] = -np.inf
        A[j] = -np.inf
        A[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return np.unique(lab, return_inverse=True)[1]


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
    from spend_ledger import check_budget, record_job
    from sklearn.metrics import balanced_accuracy_score

    tr = pd.read_parquet("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet")
    labels = sorted(tr["model"].unique())
    y = tr["model"].map({l: i for i, l in enumerate(labels)}).to_numpy(dtype=np.int64)
    emb = np.load("I:/llm/sprint_85/data/qwen3_emb8b_train.npy").astype(np.float32)

    folds = tr["fold"].to_numpy(dtype=np.int64)
    val_clusters = np.zeros(len(tr), dtype=np.int32)
    off = 0
    for f in range(5):
        va_i = np.where(folds == f)[0]
        E_va = emb[va_i]
        cl = _capped_agglo(E_va @ E_va.T, cap=18, thr=0.70)
        val_clusters[va_i] = cl + off
        off += int(cl.max()) + 1
    cl_list = val_clusters.tolist()

    check_budget("deberta_pairwise_sib")
    if not has_warmup.remote():
        _, dt_w, gpu_w = pairwise_stage1_warmup.remote()
        cost, tot = record_job("deberta_pairwise_warmup", gpu_w, dt_w)
        print(f"Pairwise warmup: {dt_w:.1f}s on {gpu_w} (est=${cost:.4f}, total=${tot:.4f})")
    else:
        print("deberta_pairwise_sib warmup: found cached warmup.safetensors, skipping!")

    out_dir = Path("I:/llm/sprint_85/checkpoints/deberta_pairwise_sib")
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_pair = np.zeros((len(tr), 18), dtype=np.float32)

    pending = []
    for f in range(5):
        fdir = out_dir / f"fold{f}"
        fnpz = fdir / "oof_fold.npz"
        if fnpz.is_file() and (fdir / "adapter_and_heads.safetensors").is_file():
            zf = np.load(fnpz)
            oof_pair[zf["va_idx"]] = zf["va_lg"]
            print(f"  reused deberta_pairwise_sib/fold{f} from local disk")
        else:
            pending.append((f, cl_list))

    for fold, va_idx, va_lg, tar_bytes, dt, gpu_name in train_pairwise_fold.map(pending, order_outputs=False):
        oof_pair[va_idx] = va_lg
        fdir = out_dir / f"fold{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(fdir)
        np.savez(fdir / "oof_fold.npz", va_idx=va_idx, va_lg=va_lg)
        cost, tot = record_job(f"deberta_pairwise_fold{fold}", gpu_name, dt)
        print(f"  saved deberta_pairwise_sib/fold{fold} ({dt:.1f}s on {gpu_name}, est=${cost:.4f}, total=${tot:.4f})")

    np.savez(out_dir / "oof.npz", pair_logits=oof_pair, labels=np.array(labels), ids=tr["id"].to_numpy(dtype=str))
    ba = float(balanced_accuracy_score(y, oof_pair.argmax(1)))
    print(f"=== deberta_pairwise_sib Full 5-Fold OOF BA={ba:.5f} -> {out_dir} ===")
