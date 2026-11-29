"""Modal Phase 4: Contrastive Sibling-ATLAS (Qwen3-4B-Base) 5-Fold LoRA + Prefix Control."""
import io
import json
import tarfile
from pathlib import Path

import modal
import numpy as np
import pandas as pd

app = modal.App("sprint85-phase4-sibling-atlas")
hf_vol = modal.Volume.from_name("sprint85-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("sprint85-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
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

REPO = "Qwen/Qwen3-4B-Base"
TEMPERATURES = (1.0, 2.0, 4.0, 8.0)
HEAD_CHUNK_TOKENS = 64
RANK = 16
ALPHA = 32.0

SIBLING_POOLS = [
    {"gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "gemini-3.1-pro-preview"},
    {"gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"},
    {"claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash", "kimi-k3"},
]


def _build_atlas_model(base, labels):
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    class Route:
        labels = None

    class SourceLinear(nn.Module):
        def __init__(self, orig_lin, sources, rank, alpha, route):
            super().__init__()
            self.base = orig_lin
            self.route = route
            self.scaling = float(alpha) / float(rank)
            dev = orig_lin.weight.device
            self.a = nn.Parameter(torch.empty(rank, orig_lin.in_features, device=dev, dtype=torch.float32))
            self.b = nn.Parameter(torch.zeros(sources, orig_lin.out_features, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

        def forward(self, x):
            src = self.route.labels
            out = self.base(x)
            delta = torch.bmm(
                F.linear(x.float(), self.a),
                self.b.index_select(0, src.to(self.b.device)).transpose(1, 2),
            )
            return out + (delta * self.scaling).to(out.dtype)

    class AtlasModel(nn.Module):
        def __init__(self, model_base, label_list):
            super().__init__()
            self.base = model_base
            self.labels = list(label_list)
            self.route = Route()
            self.base.requires_grad_(False)
            self.base.config.use_cache = False
            hit = [
                (n, m)
                for n, m in self.base.named_modules()
                if n.split(".")[-1] in ("q_proj", "k_proj", "v_proj", "o_proj") and isinstance(m, nn.Linear)
            ]
            assert len(hit) > 0
            for name, m in hit:
                parent, leaf = name.rsplit(".", 1)
                setattr(self.base.get_submodule(parent), leaf, SourceLinear(m, len(self.labels), RANK, ALPHA, self.route))
            emb = self.base.get_input_embeddings().weight
            self.control = nn.Parameter(torch.zeros(len(self.labels), 1, emb.shape[1], device=emb.device, dtype=torch.float32))

        def adapter_parameters(self):
            return [p for n, p in self.named_parameters() if n.endswith((".a", ".b")) or n == "control"]

        def adapter_state_dict(self):
            return {
                n: p.detach().cpu().contiguous()
                for n, p in self.named_parameters()
                if n.endswith((".a", ".b")) or n == "control"
            }

        def load_adapter_state(self, state):
            own = {n: p for n, p in self.named_parameters() if n.endswith((".a", ".b")) or n == "control"}
            assert set(own) == set(state), f"Key mismatch: {sorted(set(own) ^ set(state))[:6]}"
            with torch.no_grad():
                for n, p in own.items():
                    p.copy_(state[n].to(device=p.device, dtype=p.dtype))

        def token_logp(self, ids, mask, src_labels, use_ckpt=False):
            self.route.labels = src_labels
            tok_e = self.base.get_input_embeddings()(ids)
            ctrl = self.control.index_select(0, src_labels).to(tok_e.dtype)
            embeds = torch.cat([ctrl, tok_e], dim=1)
            attn = torch.cat([mask.new_ones(len(ids), 1), mask], dim=1)
            hid = self.base.model(inputs_embeds=embeds, attention_mask=attn, use_cache=False).last_hidden_state[:, 1:-1]
            tgt = ids[:, 1:]
            head = self.base.get_output_embeddings()

            def _chunk_lp(h_chunk, y_chunk):
                lg = head(h_chunk.to(head.weight.dtype)).float()
                return -F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y_chunk.reshape(-1), reduction="none").reshape(y_chunk.shape)

            parts = []
            for s in range(0, hid.shape[1], HEAD_CHUNK_TOKENS):
                h_c = hid[:, s:s + HEAD_CHUNK_TOKENS]
                y_c = tgt[:, s:s + HEAD_CHUNK_TOKENS]
                if use_ckpt and self.training:
                    parts.append(checkpoint(_chunk_lp, h_c, y_c, use_reentrant=False))
                else:
                    parts.append(_chunk_lp(h_c, y_c))
            return torch.cat(parts, dim=1)

        @torch.no_grad()
        def score_all_sources(self, enc_list, pad_id, device, batch_size=6, chunk_src=6):
            order = np.argsort([len(x) for x in enc_list], kind="stable")
            out = np.zeros((len(enc_list), len(self.labels), 5), dtype=np.float32)
            for st_i in range(0, len(order), batch_size):
                b = order[st_i:st_i + batch_size]
                mw = max(len(enc_list[j]) for j in b)
                ids = torch.full((len(b), mw), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((len(b), mw), dtype=torch.long, device=device)
                for r, j in enumerate(b):
                    seq = enc_list[j]
                    ids[r, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                    mask[r, :len(seq)] = 1
                valid = mask[:, 1:].float().unsqueeze(1)
                denom = valid.sum(-1).clamp_min(1.0)
                outs = []
                for first in range(0, len(self.labels), chunk_src):
                    last = min(len(self.labels), first + chunk_src)
                    src = torch.arange(first, last, device=device).repeat_interleave(len(b))
                    lp = self.token_logp(ids.repeat(last - first, 1), mask.repeat(last - first, 1), src, use_ckpt=False)
                    outs.append(lp.reshape(last - first, len(b), -1).transpose(0, 1))
                lp_all = torch.cat(outs, dim=1)
                mean_lp = (lp_all * valid).sum(-1) / denom
                gap = (lp_all.unsqueeze(1) - lp_all.unsqueeze(2)).clamp_min(0).sum(2)
                cols = [mean_lp] + [(torch.exp(-gap / t) * valid).sum(-1) / denom for t in TEMPERATURES]
                out[b] = torch.stack(cols, dim=-1).float().cpu().numpy()
            return out

    return AtlasModel(base, labels)


def _pack_tar(state_dict, meta_dict):
    from safetensors.torch import save
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        st_b = save(state_dict)
        ti = tarfile.TarInfo("adapters.safetensors")
        ti.size = len(st_b)
        tf.addfile(ti, io.BytesIO(st_b))
        mb = json.dumps(meta_dict, indent=2).encode("utf-8")
        mi = tarfile.TarInfo("meta.json")
        mi.size = len(mb)
        tf.addfile(mi, io.BytesIO(mb))
    return buf.getvalue()


@app.function(image=image, timeout=60, volumes={"/root/ckpts": ckpt_vol})
def has_warmup() -> bool:
    ckpt_vol.reload()
    return Path("/root/ckpts/qwen3_4b_sibling_atlas/warmup.safetensors").is_file()


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1500, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def atlas_stage1_warmup() -> tuple[str, float, str]:
    import os
    import time
    os.environ["HF_HOME"] = "/root/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    hf_vol.reload()

    tr = pd.read_parquet("/root/official_train.parquet")
    ext = pd.read_parquet("/root/strict_clean_35k.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    sib_map = {}
    for l in labels:
        pool = [lbl2i[m] for g in SIBLING_POOLS if l in g for m in g if m != l and m in lbl2i]
        sib_map[lbl2i[l]] = pool if pool else [i for i in range(len(labels)) if i != lbl2i[l]]
    all_others = {c: [i for i in range(len(labels)) if i != c] for c in range(len(labels))}

    tok = AutoTokenizer.from_pretrained(REPO)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    base = AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(device)
    base.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = _build_atlas_model(base, labels)

    ext_sub = ext.groupby("model", group_keys=False).head(320).reset_index(drop=True)
    raw_ids = tok(ext_sub["text"].fillna("").astype(str).tolist(), truncation=True, max_length=320)["input_ids"]
    ext_ids = [(s if len(s) >= 4 else [pad_id] + s) for s in raw_ids]
    ext_y = ext_sub["model"].map(lbl2i).to_numpy(dtype=np.int64)

    params = model.adapter_parameters()
    opt = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=0.01)
    rng = np.random.default_rng(42)
    ord_i = np.arange(len(ext_ids))
    rng.shuffle(ord_i)

    model.train()
    bs, grad_accum = 8, 2
    steps = list(range(0, len(ord_i), bs))
    opt.zero_grad()
    for step_idx, s in enumerate(steps):
        b = ord_i[s:s + bs]
        seqs = [ext_ids[j] for j in b]
        mw = max(len(x) for x in seqs)
        ii = torch.full((len(b), mw), pad_id, dtype=torch.long, device=device)
        am = torch.zeros((len(b), mw), dtype=torch.long, device=device)
        for r, sq in enumerate(seqs):
            ii[r, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
            am[r, :len(sq)] = 1
        yt = torch.tensor(ext_y[b], dtype=torch.long, device=device)
        yf_list = [int(rng.choice(sib_map[int(c)])) if rng.random() < 0.80 else int(rng.choice(all_others[int(c)])) for c in ext_y[b]]
        yf = torch.tensor(yf_list, dtype=torch.long, device=device)

        ii2 = torch.cat([ii, ii], dim=0)
        am2 = torch.cat([am, am], dim=0)
        yy2 = torch.cat([yt, yf], dim=0)
        lp2 = model.token_logp(ii2, am2, yy2, use_ckpt=True)
        vm = am[:, 1:].float()
        denom = vm.sum(1).clamp_min(1.0)
        lp_t, lp_f = lp2[:len(b)], lp2[len(b):]
        nll = -(lp_t * vm).sum(1) / denom
        adv = (torch.clamp(lp_t - lp_f, -2.5, 2.5) * vm).sum(1) / denom
        loss = (0.35 * nll + 0.65 * F.softplus(-4.0 * (adv - 0.15))).mean() / grad_accum
        loss.backward()
        if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(steps)):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()

    out_dir = Path("/root/ckpts/qwen3_4b_sibling_atlas")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.adapter_state_dict(), str(out_dir / "warmup.safetensors"))
    ckpt_vol.commit()
    hf_vol.commit()
    dt = float(time.time() - t0)
    print(f"[sibling_atlas] Warmup ({len(ext_ids)} strict_clean rows) done in {dt:.1f}s on {gpu_name}", flush=True)
    return str(out_dir / "warmup.safetensors"), dt, gpu_name


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1800, max_containers=5, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def train_atlas_fold(fold: int) -> tuple[int, np.ndarray, np.ndarray, bytes, float, str]:
    import os
    import time
    os.environ["HF_HOME"] = "/root/hf_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from sklearn.metrics import balanced_accuracy_score
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    ckpt_vol.reload()
    hf_vol.reload()

    tr = pd.read_parquet("/root/official_train.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}

    tok = AutoTokenizer.from_pretrained(REPO)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    base = AutoModelForCausalLM.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(device)
    base.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = _build_atlas_model(base, labels)
    model.load_adapter_state(load_file("/root/ckpts/qwen3_4b_sibling_atlas/warmup.safetensors"))

    raw_ids = tok(tr["text"].fillna("").astype(str).tolist(), truncation=True, max_length=320)["input_ids"]
    ids_all = [(s if len(s) >= 4 else [pad_id] + s) for s in raw_ids]
    y_all = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    m_all = tr["model"].tolist()
    folds = tr["fold"].to_numpy(dtype=np.int64)
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    p_map = {}
    for r in tr_idx:
        p_map.setdefault(tr["prompt_id"].iat[r], []).append(int(r))

    def _is_sib(m1, m2):
        return any((m1 in g and m2 in g) for g in SIBLING_POOLS)

    params = model.adapter_parameters()
    epochs = 3
    rng = np.random.default_rng(42 + fold)
    # 4 pairs per batch (16 sequences), ~480 pairs/ep -> 120 opt steps/ep
    est_steps = epochs * max(1, len(p_map) * 4 // 4)
    opt = torch.optim.AdamW(params, lr=1.8e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=est_steps)

    best_ba = -1.0
    best_va_scores = None
    best_sd = None

    for ep in range(epochs):
        ep_pairs = []
        for rows in p_map.values():
            if len(rows) < 2:
                continue
            hard_p, rand_p = [], []
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    u, v = rows[i], rows[j]
                    if y_all[u] == y_all[v]:
                        continue
                    if _is_sib(m_all[u], m_all[v]):
                        hard_p.append((u, v))
                    else:
                        rand_p.append((u, v))
            rng.shuffle(hard_p)
            rng.shuffle(rand_p)
            ep_pairs.extend(hard_p[:3] + rand_p[:1])
        rng.shuffle(ep_pairs)

        model.train()
        bs_pairs = 4
        for st_i in range(0, len(ep_pairs), bs_pairs):
            bp = ep_pairs[st_i:st_i + bs_pairs]
            m_p = len(bp)
            u_idx = [p[0] for p in bp]
            v_idx = [p[1] for p in bp]
            # Batch of 4*m_p sequences: (u|yu), (u|yv), (v|yv), (v|yu)
            all_seqs = [ids_all[u] for u in u_idx] * 2 + [ids_all[v] for v in v_idx] * 2
            mw = max(len(x) for x in all_seqs)
            ii = torch.full((4 * m_p, mw), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((4 * m_p, mw), dtype=torch.long, device=device)
            for r, sq in enumerate(all_seqs):
                ii[r, :len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
                am[r, :len(sq)] = 1
            yu = torch.tensor([y_all[u] for u in u_idx], dtype=torch.long, device=device)
            yv = torch.tensor([y_all[v] for v in v_idx], dtype=torch.long, device=device)
            yy = torch.cat([yu, yv, yv, yu], dim=0)

            opt.zero_grad()
            lp4 = model.token_logp(ii, am, yy, use_ckpt=True)
            lp_uu, lp_uv, lp_vv, lp_vu = lp4[:m_p], lp4[m_p:2 * m_p], lp4[2 * m_p:3 * m_p], lp4[3 * m_p:]
            vm_u = am[:m_p, 1:].float()
            vm_v = am[2 * m_p:3 * m_p, 1:].float()
            du = vm_u.sum(1).clamp_min(1.0)
            dv = vm_v.sum(1).clamp_min(1.0)

            nll = 0.5 * (-(lp_uu * vm_u).sum(1) / du - (lp_vv * vm_v).sum(1) / dv)
            adv_u = (torch.clamp(lp_uu - lp_uv, -2.5, 2.5) * vm_u).sum(1) / du
            adv_v = (torch.clamp(lp_vv - lp_vu, -2.5, 2.5) * vm_v).sum(1) / dv
            swap_det = 0.5 * (adv_u + adv_v)
            loss = (
                0.30 * nll
                + 0.35 * 0.5 * (F.softplus(-4.0 * (adv_u - 0.12)) + F.softplus(-4.0 * (adv_v - 0.12)))
                + 0.35 * F.softplus(-5.0 * (swap_det - 0.15))
            ).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        # Score validation fold at epochs 2 and 3 to save runtime while picking best checkpoint
        if ep >= 1:
            torch.cuda.empty_cache()
            model.eval()
            va_scores = model.score_all_sources([ids_all[r] for r in va_idx], pad_id, device, batch_size=6, chunk_src=6)
            ba = float(balanced_accuracy_score(y_all[va_idx], va_scores[:, :, 2].argmax(1)))
            print(f"  [sibling_atlas fold {fold} ep {ep+1}] val_T2_BA={ba:.5f}", flush=True)
            if ba > best_ba:
                best_ba = ba
                best_va_scores = va_scores
                best_sd = model.adapter_state_dict()

    dt = float(time.time() - t0)
    print(f"[sibling_atlas fold {fold}] best T2_BA={best_ba:.5f} in {dt:.1f}s on {gpu_name}", flush=True)
    tar_bytes = _pack_tar(best_sd, {"model": REPO, "fold": fold, "rank": RANK, "alpha": ALPHA, "max_length": 320, "best_ba": best_ba, "labels": labels})
    return fold, va_idx, best_va_scores, tar_bytes, dt, gpu_name


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
    from spend_ledger import check_budget, record_job
    from sklearn.metrics import balanced_accuracy_score

    tr = pd.read_parquet("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet")
    labels = sorted(tr["model"].unique())
    y = tr["model"].map({l: i for i, l in enumerate(labels)}).to_numpy(dtype=np.int64)

    check_budget("qwen3_4b_sibling_atlas")
    if not has_warmup.remote():
        _, dt_w, gpu_w = atlas_stage1_warmup.remote()
        cost, tot = record_job("sibling_atlas_warmup", gpu_w, dt_w)
        print(f"Sibling-ATLAS warmup: {dt_w:.1f}s on {gpu_w} (est=${cost:.4f}, total=${tot:.4f})")
    else:
        print("Sibling-ATLAS warmup: found cached warmup.safetensors, skipping!")

    out_dir = Path("I:/llm/sprint_85/checkpoints/qwen3_4b_sibling_atlas")
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_scores = np.zeros((len(tr), 18, 5), dtype=np.float32)

    pending = []
    for f in range(5):
        fdir = out_dir / f"fold{f}"
        fnpz = fdir / "oof_fold.npz"
        if fnpz.is_file() and (fdir / "adapters.safetensors").is_file():
            zf = np.load(fnpz)
            oof_scores[zf["va_idx"]] = zf["va_scores"]
            print(f"  reused qwen3_4b_sibling_atlas/fold{f} from local disk")
        else:
            pending.append(f)

    for fold, va_idx, va_scores, tar_bytes, dt, gpu_name in train_atlas_fold.map(pending, order_outputs=False):
        oof_scores[va_idx] = va_scores
        fdir = out_dir / f"fold{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(fdir)
        np.savez(fdir / "oof_fold.npz", va_idx=va_idx, va_scores=va_scores)
        cost, tot = record_job(f"sibling_atlas_fold{fold}", gpu_name, dt)
        print(f"  saved qwen3_4b_sibling_atlas/fold{fold} ({dt:.1f}s on {gpu_name}, est=${cost:.4f}, total=${tot:.4f})")

    np.savez(out_dir / "oof.npz", scores=oof_scores, labels=np.array(labels), ids=tr["id"].to_numpy(dtype=str))
    ba_t2 = float(balanced_accuracy_score(y, oof_scores[:, :, 2].argmax(1)))
    ba_mean = float(balanced_accuracy_score(y, oof_scores[:, :, 0].argmax(1)))
    print(f"=== qwen3_4b_sibling_atlas Full 5-Fold OOF: mean_lp_BA={ba_mean:.5f} | T2_BA={ba_t2:.5f} -> {out_dir} ===")
