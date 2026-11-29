"""Modal Phase 3A: Qwen/Qwen3-8B-Base 5-Fold Multi-View (8 Depths + Head32 + Tail32 + z512) LoRA."""
import io
import json
import tarfile
from pathlib import Path

import modal
import numpy as np
import pandas as pd

app = modal.App("sprint85-phase3-qwen3-8b-multiview")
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

REPO = "Qwen/Qwen3-8B-Base"
TAPS = [4, 9, 14, 18, 23, 27, 32, 36]
N_VIEWS = len(TAPS) + 2  # 8 full-passage depth taps + head32 + tail32 = 10 views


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
    return Path("/root/ckpts/qwen3_8b_multiview/warmup.safetensors").is_file()


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1500, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def qwen8_stage1_warmup() -> tuple[str, float, str]:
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
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModel.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(N_VIEWS)]).to(device)
    proj = nn.Sequential(nn.Linear(hid * N_VIEWS, 512), nn.LayerNorm(512), nn.GELU()).to(device)
    head_plain = nn.Linear(512, 18).to(device)
    head_cent = nn.Linear(512, 18).to(device)

    ext_sub = ext.groupby("model", group_keys=False).head(360).reset_index(drop=True)
    ext_ids = tok(ext_sub["text"].fillna("").astype(str).tolist(), truncation=True, max_length=320)["input_ids"]
    ext_y = ext_sub["model"].map(lbl2i).to_numpy(dtype=np.int64)

    def make_batch(seqs, ys):
        w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), w), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
        return ii, am, torch.tensor(ys, dtype=torch.long, device=device)

    def extract_multiview(ii, am):
        hs = peft_m(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        T = ii.shape[1]
        pos = torch.arange(T, device=device).unsqueeze(0)
        valid = am > 0
        if T > 2:
            valid[:, 0] = False
        lengths = am.sum(1, keepdim=True)
        m = valid.unsqueeze(-1).float()
        denom = m.sum(1).clamp(min=1.0)
        views = [norms[idx]((hs[l].float() * m).sum(1) / denom) for idx, l in enumerate(TAPS)]
        m_head = (valid & (pos <= 32)).unsqueeze(-1).float()
        m_tail = (valid & (pos >= (lengths - 32).clamp(min=1 if T > 2 else 0))).unsqueeze(-1).float()
        h_top = hs[TAPS[-1]].float()
        views.append(norms[len(TAPS)]((h_top * m_head).sum(1) / m_head.sum(1).clamp(min=1.0)))
        views.append(norms[len(TAPS) + 1]((h_top * m_tail).sum(1) / m_tail.sum(1).clamp(min=1.0)))
        return proj(torch.cat(views, dim=-1))

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(norms.parameters()) + list(proj.parameters()) + list(head_plain.parameters()) + list(head_cent.parameters())
    all_params = lora_params + head_params
    opt = torch.optim.AdamW(all_params, lr=1e-4, weight_decay=0.01)

    rng = np.random.default_rng(42)
    ord_i = np.arange(len(ext_ids))
    rng.shuffle(ord_i)
    peft_m.train()
    bs_warm, grad_accum = 8, 2
    steps = list(range(0, len(ord_i), bs_warm))
    opt.zero_grad()
    for step_idx, s in enumerate(steps):
        b = ord_i[s:s + bs_warm]
        ii, am, yy = make_batch([ext_ids[j] for j in b], ext_y[b])
        z512 = extract_multiview(ii, am)
        loss = F.cross_entropy(head_plain(z512), yy, label_smoothing=0.05) / grad_accum
        loss.backward()
        if ((step_idx + 1) % grad_accum == 0) or (step_idx + 1 == len(steps)):
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            opt.zero_grad()

    out_dir = Path("/root/ckpts/qwen3_8b_multiview")
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
    for prefix, mod in [("norms.", norms), ("proj.", proj), ("head_plain.", head_plain), ("head_cent.", head_cent)]:
        for k, v in mod.state_dict().items():
            sd[f"{prefix}{k}"] = v.detach().cpu().contiguous()
    save_file(sd, str(out_dir / "warmup.safetensors"))
    ckpt_vol.commit()
    hf_vol.commit()
    dt = float(time.time() - t0)
    print(f"[qwen3_8b_multiview] Warmup complete in {dt:.1f}s on {gpu_name}", flush=True)
    return str(out_dir / "warmup.safetensors"), dt, gpu_name


@app.function(image=image, gpu=["A100-40GB", "A100-80GB"], timeout=1500, max_containers=5, volumes={"/root/hf_cache": hf_vol, "/root/ckpts": ckpt_vol})
def train_qwen8_fold(fold: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bytes, float, str]:
    import os
    import time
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
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    base = AutoModel.from_pretrained(REPO, torch_dtype=torch.bfloat16).to(device)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_m = get_peft_model(base, lcfg)
    hid = base.config.hidden_size
    norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(N_VIEWS)]).to(device)
    proj = nn.Sequential(nn.Linear(hid * N_VIEWS, 512), nn.LayerNorm(512), nn.GELU()).to(device)
    head_plain = nn.Linear(512, 18).to(device)
    head_cent = nn.Linear(512, 18).to(device)

    warm = load_file("/root/ckpts/qwen3_8b_multiview/warmup.safetensors")
    sd_p = peft_m.state_dict()
    for k, v in warm.items():
        if k in sd_p:
            sd_p[k].copy_(v.to(device))
    for prefix, mod in [("norms.", norms), ("proj.", proj), ("head_plain.", head_plain), ("head_cent.", head_cent)]:
        mod.load_state_dict({k.split(prefix, 1)[1]: v.to(device) for k, v in warm.items() if k.startswith(prefix)})

    tr_ids_all = tok(tr["text"].fillna("").astype(str).tolist(), truncation=True, max_length=320)["input_ids"]
    tr_y_all = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)
    folds = tr["fold"].to_numpy(dtype=np.int64)
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    p_map = {}
    for r, pid in zip(tr_idx, tr["prompt_id"].iloc[tr_idx].values):
        p_map.setdefault(pid, []).append(int(r))
    p_keys = list(p_map.keys())
    vp_map = {}
    for pos, r in enumerate(va_idx):
        vp_map.setdefault(tr["prompt_id"].iat[r], []).append(pos)

    def make_batch(seqs, ys=None):
        w = max(len(s) for s in seqs)
        ii = torch.full((len(seqs), w), tok.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(seqs), w), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            ii[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            am[i, :len(s)] = 1
        if ys is None:
            return ii, am
        return ii, am, torch.tensor(ys, dtype=torch.long, device=device)

    def extract_multiview(ii, am):
        hs = peft_m(input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        T = ii.shape[1]
        pos = torch.arange(T, device=device).unsqueeze(0)
        valid = am > 0
        if T > 2:
            valid[:, 0] = False
        lengths = am.sum(1, keepdim=True)
        m = valid.unsqueeze(-1).float()
        denom = m.sum(1).clamp(min=1.0)
        views = [norms[idx]((hs[l].float() * m).sum(1) / denom) for idx, l in enumerate(TAPS)]
        m_head = (valid & (pos <= 32)).unsqueeze(-1).float()
        m_tail = (valid & (pos >= (lengths - 32).clamp(min=1 if T > 2 else 0))).unsqueeze(-1).float()
        h_top = hs[TAPS[-1]].float()
        views.append(norms[len(TAPS)]((h_top * m_head).sum(1) / m_head.sum(1).clamp(min=1.0)))
        views.append(norms[len(TAPS) + 1]((h_top * m_tail).sum(1) / m_tail.sum(1).clamp(min=1.0)))
        return proj(torch.cat(views, dim=-1))

    lora_params = [p for p in peft_m.parameters() if p.requires_grad]
    head_params = list(norms.parameters()) + list(proj.parameters()) + list(head_plain.parameters()) + list(head_cent.parameters())
    all_params = lora_params + head_params
    epochs = 3
    opt = torch.optim.AdamW([{"params": lora_params, "lr": 4e-5}, {"params": head_params, "lr": 3e-4}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(p_keys))
    rng = np.random.default_rng(42 + fold)

    best_ba = -1.0
    best_plain = None
    best_cent = None
    best_z512 = None
    best_sd = None

    for ep in range(epochs):
        peft_m.train()
        norms.train()
        proj.train()
        head_plain.train()
        head_cent.train()
        rng.shuffle(p_keys)
        for pid in p_keys:
            rows = p_map[pid]
            ii, am, yy = make_batch([tr_ids_all[r] for r in rows], tr_y_all[rows])
            opt.zero_grad()
            z = extract_multiview(ii, am)
            z_c = z - z.mean(0, keepdim=True)
            lg_p = head_plain(z)
            lg_c = head_cent(z_c)
            fn = F.normalize(z_c, dim=-1)
            sim = fn @ fn.T
            eye = torch.eye(len(rows), device=device, dtype=torch.bool)
            loss_sib = torch.clamp(sim[~eye] - 0.10, min=0.0).pow(2).mean() if len(rows) >= 2 else 0.0
            loss = F.cross_entropy(lg_p, yy, label_smoothing=0.05) + 0.5 * F.cross_entropy(lg_c, yy, label_smoothing=0.05) + 0.35 * loss_sib
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            sched.step()

        torch.cuda.empty_cache()
        peft_m.eval()
        norms.eval()
        proj.eval()
        head_plain.eval()
        head_cent.eval()
        va_feats = np.zeros((len(va_idx), 512), dtype=np.float32)
        va_p = np.zeros((len(va_idx), 18), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(va_idx), 16):
                sub = va_idx[s:s + 16]
                ii, am = make_batch([tr_ids_all[r] for r in sub])
                zf = extract_multiview(ii, am)
                va_feats[s:s + len(sub)] = zf.cpu().numpy()
                va_p[s:s + len(sub)] = head_plain(zf).cpu().numpy()
            va_feats_c = va_feats.copy()
            for pos_list in vp_map.values():
                if len(pos_list) >= 2:
                    va_feats_c[pos_list] -= va_feats_c[pos_list].mean(0, keepdims=True)
            va_c = head_cent(torch.tensor(va_feats_c, device=device)).cpu().numpy()

        ba = float(balanced_accuracy_score(tr_y_all[va_idx], (0.65 * va_p + 0.35 * va_c).argmax(1)))
        if ba > best_ba:
            best_ba = ba
            best_plain = va_p
            best_cent = va_c
            best_z512 = va_feats
            best_sd = {k: v.detach().cpu().contiguous() for k, v in peft_m.state_dict().items() if "lora_" in k}
            for prefix, mod in [("norms.", norms), ("proj.", proj), ("head_plain.", head_plain), ("head_cent.", head_cent)]:
                for k, v in mod.state_dict().items():
                    best_sd[f"{prefix}{k}"] = v.detach().cpu().contiguous()

    dt = float(time.time() - t0)
    print(f"[qwen3_8b_multiview fold {fold}] best BA={best_ba:.5f} in {dt:.1f}s on {gpu_name}", flush=True)
    tar_bytes = _pack_safetensors_tar(
        best_sd,
        {"model": REPO, "taps": TAPS, "n_views": N_VIEWS, "z_dim": 512, "fold": fold, "best_ba": best_ba, "labels": labels, "max_len": 320},
    )
    return fold, va_idx, best_plain, best_cent, best_z512, tar_bytes, dt, gpu_name


@app.local_entrypoint()
def main():
    import sys
    sys.path.insert(0, "I:/llm/sprint_85/modal_phase2")
    from spend_ledger import check_budget, record_job
    from sklearn.metrics import balanced_accuracy_score

    tr = pd.read_parquet("I:/llm/sprint_85/modal_phase2/bundle/official_train.parquet")
    labels = sorted(tr["model"].unique())
    lbl2i = {l: i for i, l in enumerate(labels)}
    y = tr["model"].map(lbl2i).to_numpy(dtype=np.int64)

    check_budget("qwen3_8b_multiview")
    if not has_warmup.remote():
        _, dt_w, gpu_w = qwen8_stage1_warmup.remote()
        cost, tot = record_job("qwen3_8b_multiview_warmup", gpu_w, dt_w)
        print(f"Qwen3-8B MultiView warmup: {dt_w:.1f}s on {gpu_w} (est=${cost:.4f}, total=${tot:.4f})")
    else:
        print("qwen3_8b_multiview warmup: found cached warmup.safetensors, skipping!")

    out_dir = Path("I:/llm/sprint_85/checkpoints/qwen3_8b_multiview")
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_p = np.zeros((len(tr), 18), dtype=np.float32)
    oof_c = np.zeros((len(tr), 18), dtype=np.float32)
    oof_z = np.zeros((len(tr), 512), dtype=np.float32)

    pending = []
    for f in range(5):
        fdir = out_dir / f"fold{f}"
        fnpz = fdir / "oof_fold.npz"
        if fnpz.is_file() and (fdir / "adapter_and_heads.safetensors").is_file():
            zf = np.load(fnpz)
            va_idx = zf["va_idx"]
            oof_p[va_idx] = zf["vp"]
            oof_c[va_idx] = zf["vc"]
            oof_z[va_idx] = zf["vz"]
            print(f"  reused qwen3_8b_multiview/fold{f} from local disk")
        else:
            pending.append(f)

    for fold, va_idx, vp, vc, vz, tar_bytes, dt, gpu_name in train_qwen8_fold.map(pending):
        oof_p[va_idx] = vp
        oof_c[va_idx] = vc
        oof_z[va_idx] = vz
        fdir = out_dir / f"fold{fold}"
        fdir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(fdir)
        np.savez(fdir / "oof_fold.npz", va_idx=va_idx, vp=vp, vc=vc, vz=vz)
        cost, tot = record_job(f"qwen3_8b_multiview_fold{fold}", gpu_name, dt)
        print(f"  saved qwen3_8b_multiview/fold{fold} ({dt:.1f}s on {gpu_name}, est=${cost:.4f}, total=${tot:.4f})")

    np.savez(out_dir / "oof.npz", plain=oof_p, centered=oof_c, z512=oof_z, labels=np.array(labels), ids=tr["id"].to_numpy(dtype=str))
    ba_p = float(balanced_accuracy_score(y, oof_p.argmax(1)))
    ba_c = float(balanced_accuracy_score(y, oof_c.argmax(1)))
    ba_mix = float(balanced_accuracy_score(y, (0.65 * oof_p + 0.35 * oof_c).argmax(1)))
    print(f"=== qwen3_8b_multiview Full 5-Fold OOF: plain={ba_p:.5f} | cent={ba_c:.5f} | mix={ba_mix:.5f} -> {out_dir} ===")
