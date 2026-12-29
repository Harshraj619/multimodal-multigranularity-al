#!/usr/bin/env python3
"""
Full 3-Seed Sweep (42, 123, 2026) on GAMMA (ctmedtech/GAMMA) — True Multi-Modal AL.
Fixes applied vs. 1-seed pilot:
  1. Min-max normalize both U_global and D_modal to [0, 1] across current pool.
  2. alpha = 5.0 (calibrated to C_exp = 5.0) for genuine mixed cheap/expensive tier allocation.
  3. min_epochs = 10, epochs_per_round = 30, early_stop_patience = 6, lambda_dense = 0.75
     to eliminate early-round majority collapse and learn Disc/Cup cleanly.
  4. Fast acquisition: skip MC-Dropout on random baselines; cache frozen encoder features
     per round during MC-Dropout scoring for uncertainty/cost-aware strategies.
"""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def ensure_packages(pkgs: Dict[str, str]) -> None:
    missing = [pip_n for mod, pip_n in pkgs.items() if _missing(mod)]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _missing(mod: str) -> bool:
    try:
        __import__(mod)
        return False
    except ImportError:
        return True


ensure_packages({"timm": "timm", "openpyxl": "openpyxl", "huggingface_hub": "huggingface_hub", "sklearn": "scikit-learn"})

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models
from torchvision.transforms import functional as TF

try:
    import timm

    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

GAMMA_SPLITS = {
    "train": [1, 4, 5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 23, 25, 26, 27, 28, 29, 30, 31, 34, 36, 38, 39, 40, 42, 43, 45, 46, 48, 49, 50, 51, 52, 53, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 68, 69, 70, 72, 74, 75, 76, 78, 79, 80, 82, 83, 84, 85, 86, 87, 89, 90, 93, 94, 95, 96, 97, 98],
    "val": [3, 7, 15, 19, 20, 41, 44, 54, 66, 71, 73, 81, 91, 99, 100],
    "test": [2, 10, 11, 21, 22, 24, 32, 33, 35, 37, 47, 67, 77, 88, 92],
}
GAMMA_REPO = "ctmedtech/GAMMA"
OCT_SLICE_INDICES = [16, 48, 80, 112, 144, 176, 208, 240]
IMG_SIZE = 224
SEEDS = [42, 123, 2026]
STRATEGIES = ["random_cheap", "random_exp", "single_tier_uncertainty", "cost_aware_jsd"]
C_CHEAP = 1.0
C_EXP = 5.0
ALPHA = 5.0
MC_PASSES = 10
NUM_ROUNDS = 7
TOTAL_EXTRA_BUDGET = 35.0
ROUND_BUDGET = TOTAL_EXTRA_BUDGET / NUM_ROUNDS
MIN_EPOCHS = 10
EPOCHS_PER_ROUND = 30
EARLY_STOP_PATIENCE = 6
BATCH_SIZE = 8
LR = 1.5e-4
WEIGHT_DECAY = 1e-3
DROPOUT = 0.35
LAMBDA_UNIMODAL = 0.3
LAMBDA_DENSE = 0.75
LAMBDA_CONSISTENCY = 0.25
CE_CLASS_WEIGHTS = [0.25, 2.5, 12.0]
DICE_CLASS_WEIGHTS = [1.0, 3.0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_out_dir() -> Path:
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------- Metrics ----------------
def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    acc = (pred == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, float(len(targets))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def compute_cls_metrics(probs: np.ndarray, targets: np.ndarray) -> Dict:
    preds = probs.argmax(axis=1)
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    acc = float((preds == targets).mean())
    ece = compute_ece(probs, targets, 15)
    try:
        auroc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro", labels=[0, 1, 2]))
    except Exception:
        auroc = float("nan")
    return {"macro_f1": round(f1, 4), "auroc": round(auroc, 4) if not np.isnan(auroc) else None, "accuracy": round(acc, 4), "ece": round(ece, 4)}


def compute_disc_cup_dice(pred_logits: np.ndarray, targets: np.ndarray, eps: float = 1e-6) -> Dict:
    preds = pred_logits.argmax(axis=1)
    p_d, t_d = (preds >= 1).astype(np.float64), (targets >= 1).astype(np.float64)
    p_c, t_c = (preds == 2).astype(np.float64), (targets == 2).astype(np.float64)
    dd = [(2.0 * (p_d[i] * t_d[i]).sum() + eps) / (p_d[i].sum() + t_d[i].sum() + eps) for i in range(len(preds))]
    dc = [(2.0 * (p_c[i] * t_c[i]).sum() + eps) / (p_c[i].sum() + t_c[i].sum() + eps) for i in range(len(preds))]
    md, mc = float(np.mean(dd)), float(np.mean(dc))
    return {"disc_dice": round(md, 4), "cup_dice": round(mc, 4), "mean_disc_cup_dice": round(0.5 * (md + mc), 4)}


def compute_aubc(budgets: Sequence[float], vals: Sequence[float]) -> float:
    b = np.asarray(budgets, dtype=np.float64)
    s = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
    ok = ~np.isnan(s)
    if ok.sum() < 2:
        return float("nan")
    b, s = b[ok], s[ok]
    area = float(np.trapezoid(s, b)) if hasattr(np, "trapezoid") else float(np.trapz(s, b))
    span = b[-1] - b[0]
    return round(area / span, 4) if span > 0 else float("nan")


# ---------------- Losses & Acquisition ----------------
def weighted_soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, w_cls: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.softmax(logits.float(), dim=1)
    oh = F.one_hot(targets, num_classes=3).permute(0, 3, 1, 2).float()
    dims = (1, 2)
    d_r = (2.0 * (probs[:, 1] * oh[:, 1]).sum(dims) + eps) / (probs[:, 1].sum(dims) + oh[:, 1].sum(dims) + eps)
    d_c = (2.0 * (probs[:, 2] * oh[:, 2]).sum(dims) + eps) / (probs[:, 2].sum(dims) + oh[:, 2].sum(dims) + eps)
    w = w_cls / w_cls.sum()
    return 1.0 - (w[0] * d_r.mean() + w[1] * d_c.mean())


def cross_modal_consistency_loss(z_f: torch.Tensor, z_o: torch.Tensor, cheap_mask: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    if not torch.any(cheap_mask):
        return z_f.new_tensor(0.0)
    zf = F.normalize(z_f[cheap_mask].float(), dim=-1)
    zo = F.normalize(z_o[cheap_mask].float(), dim=-1)
    cos = (1.0 - (zf * zo).sum(dim=-1)).mean()
    if zf.shape[0] < 2:
        return cos
    logits = (zf @ zo.T) / temp
    lbls = torch.arange(zf.shape[0], device=zf.device)
    return 0.5 * cos + 0.25 * (F.cross_entropy(logits, lbls) + F.cross_entropy(logits.T, lbls))


def minmax_norm(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo, hi = float(arr.min()), float(arr.max())
    return np.zeros_like(arr) if (hi - lo < eps) else (arr - lo) / (hi - lo)


def _entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pc = p.clamp(min=eps, max=1.0)
    return -(pc * torch.log(pc)).sum(dim=-1)


def compute_bald(probs_mc: torch.Tensor) -> torch.Tensor:
    return (_entropy(probs_mc.mean(0)) - _entropy(probs_mc).mean(0)).clamp(min=0.0)


def compute_jsd(pf: torch.Tensor, po: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pf, po = pf.clamp(min=eps), po.clamp(min=eps)
    m = 0.5 * (pf + po)
    return (0.5 * ((pf * (torch.log(pf) - torch.log(m))).sum(-1) + (po * (torch.log(po) - torch.log(m))).sum(-1))).clamp(min=0.0)


def select_queries(pool_idx: List[int], u_raw: np.ndarray, d_raw: np.ndarray, strategy: str, round_budget: float, rng: np.random.RandomState):
    n = len(pool_idx)
    out, spent = [], 0.0
    if strategy == "random_cheap":
        for i in rng.permutation(n):
            if spent + C_CHEAP > round_budget + 1e-9:
                break
            out.append((int(pool_idx[i]), "cheap", C_CHEAP))
            spent += C_CHEAP
        return out
    if strategy == "random_exp":
        for i in rng.permutation(n):
            if spent + C_EXP > round_budget + 1e-9:
                break
            out.append((int(pool_idx[i]), "expensive", C_EXP))
            spent += C_EXP
        return out
    u_n = minmax_norm(u_raw)
    d_n = minmax_norm(d_raw)
    if strategy == "single_tier_uncertainty":
        for i in np.argsort(-u_n):
            if spent + C_EXP > round_budget + 1e-9:
                break
            out.append((int(pool_idx[i]), "expensive", C_EXP))
            spent += C_EXP
        return out
    if strategy == "cost_aware_jsd":
        sc_c = u_n / C_CHEAP
        sc_e = (u_n + ALPHA * d_n) / C_EXP
        cands = [
            (float(sc_e[i]), i, "expensive", C_EXP) if sc_e[i] >= sc_c[i] else (float(sc_c[i]), i, "cheap", C_CHEAP)
            for i in range(n)
        ]
        cands.sort(key=lambda x: x[0], reverse=True)
        chosen = set()
        for _, i, tier, cost in cands:
            if spent + cost <= round_budget + 1e-9:
                out.append((int(pool_idx[i]), tier, cost))
                chosen.add(i)
                spent += cost
        if round_budget - spent >= C_CHEAP - 1e-9:
            for i in np.argsort(-sc_c):
                if i in chosen:
                    continue
                if spent + C_CHEAP > round_budget + 1e-9:
                    break
                out.append((int(pool_idx[i]), "cheap", C_CHEAP))
                chosen.add(i)
                spent += C_CHEAP
        return out
    raise ValueError(strategy)


# ---------------- Model ----------------
class _ConvEncoder2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.use_timm = False
        if HAS_TIMM:
            try:
                self.net = timm.create_model("resnet18", pretrained=True, in_chans=3, features_only=True)
                self.skip_channels = list(self.net.feature_info.channels())
                self.out_channels = self.skip_channels[-1]
                self.use_timm = True
                return
            except Exception:
                pass
        base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.maxpool, self.l1, self.l2, self.l3, self.l4 = base.maxpool, base.layer1, base.layer2, base.layer3, base.layer4
        self.skip_channels = [64, 64, 128, 256, 512]
        self.out_channels = 512

    def forward_ms(self, x):
        if self.use_timm:
            feats = list(self.net(x))
        else:
            c1 = self.stem(x)
            p = self.maxpool(c1)
            c2 = self.l1(p)
            c3 = self.l2(c2)
            c4 = self.l3(c3)
            c5 = self.l4(c4)
            feats = [c1, c2, c3, c4, c5]
        return feats, F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)

    def forward(self, x):
        feats, pooled = self.forward_ms(x)
        return feats[-1], pooled


class _SliceAttn(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.a = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x):
        return (torch.softmax(self.a(x), dim=1) * x).sum(dim=1)


class _UNetBlock(nn.Module):
    def __init__(self, inc: int, sc: int, outc: int):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(inc + sc, outc, 3, padding=1, bias=False), nn.BatchNorm2d(outc), nn.GELU(),
            nn.Conv2d(outc, outc, 3, padding=1, bias=False), nn.BatchNorm2d(outc), nn.GELU(),
        )

    def forward(self, x, skip):
        return self.c(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], dim=1))


class _UNetFiLM(nn.Module):
    def __init__(self, scs: List[int], cond_dim: int):
        super().__init__()
        c1, c2, c3, c4, c5 = scs[-5:]
        self.g, self.b = nn.Linear(cond_dim, c5), nn.Linear(cond_dim, c5)
        self.u4, self.u3, self.u2, self.u1 = _UNetBlock(c5, c4, 256), _UNetBlock(256, c3, 128), _UNetBlock(128, c2, 64), _UNetBlock(64, c1, 32)
        self.cls = nn.Conv2d(32, 3, 1)

    def forward(self, feats, z_cond, hw):
        c1, c2, c3, c4, c5 = feats[-5:]
        h = c5 * (1.0 + self.g(z_cond).unsqueeze(-1).unsqueeze(-1)) + self.b(z_cond).unsqueeze(-1).unsqueeze(-1)
        h = self.u1(self.u2(self.u3(self.u4(h, c4), c3), c2), c1)
        return self.cls(F.interpolate(h, size=hw, mode="bilinear", align_corners=False))


class DualBranchNet(nn.Module):
    def __init__(self, embed_dim: int = 256, dropout: float = DROPOUT):
        super().__init__()
        self.fe, self.oe = _ConvEncoder2D(), _ConvEncoder2D()
        self.fp = nn.Sequential(nn.Linear(self.fe.out_channels, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.op = nn.Sequential(nn.Linear(self.oe.out_channels, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.sp = _SliceAttn(self.oe.out_channels)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.gh = nn.Linear(embed_dim, 3)
        self.fa = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 3))
        self.oa = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 3))
        self.seg = _UNetFiLM(self.fe.skip_channels, embed_dim)

    def encode_features(self, fx, ox):
        _, fpool = self.fe.forward_ms(fx)
        b, s, c, h, w = ox.shape
        _, opool = self.oe(ox.reshape(b * s, c, h, w))
        return self.fp(fpool), self.op(self.sp(opool.view(b, s, -1)))

    def forward(self, fx, ox):
        ff, fpool = self.fe.forward_ms(fx)
        b, s, c, h, w = ox.shape
        _, opool = self.oe(ox.reshape(b * s, c, h, w))
        zf = self.fp(fpool)
        zo = self.op(self.sp(opool.view(b, s, -1)))
        z = self.fusion(torch.cat([zf, zo], dim=-1))
        return {"global_logits": self.gh(z), "fundus_logits": self.fa(zf), "oct_logits": self.oa(zo), "z_f": zf, "z_o": zo, "seg_logits": self.seg(ff, zo, (fx.shape[-2], fx.shape[-1]))}

    @torch.no_grad()
    def fast_mc_score(self, tr_ds, pool: List[int], device, use_amp: bool):
        """Cache frozen encoder embeddings once, then run MC-Dropout ONLY on fusion & aux MLP heads."""
        self.eval()
        zfs, zos = [], []
        for s_i in range(0, len(pool), BATCH_SIZE):
            chunk = pool[s_i : s_i + BATCH_SIZE]
            fx = torch.stack([tr_ds[i]["fundus"] for i in chunk]).to(device)
            ox = torch.stack([tr_ds[i]["oct"] for i in chunk]).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                zf, zo = self.encode_features(fx, ox)
            zfs.append(zf.float())
            zos.append(zo.float())
        zf_all, zo_all = torch.cat(zfs, 0), torch.cat(zos, 0)
        zcat = torch.cat([zf_all, zo_all], dim=-1)

        # Enable dropout only on MLP heads
        self.fusion.train()
        self.fa.train()
        self.oa.train()
        gs, fs, os_ = [], [], []
        for _ in range(MC_PASSES):
            gs.append(torch.softmax(self.gh(self.fusion(zcat)), -1))
            fs.append(torch.softmax(self.fa(zf_all), -1))
            os_.append(torch.softmax(self.oa(zo_all), -1))
        self.eval()
        u_g = compute_bald(torch.stack(gs, 0)).cpu().numpy()
        d_m = compute_jsd(torch.stack(fs, 0).mean(0), torch.stack(os_, 0).mean(0)).cpu().numpy()
        return u_g, d_m


# ---------------- Data ----------------
def download_gamma(cache_dir: Path):
    gt_p = hf_hub_download(GAMMA_REPO, "grading/Glaucoma_grading/training/glaucoma_grading_training_GT.xlsx", repo_type="dataset", local_dir=str(cache_dir))
    gt_df = pd.read_excel(gt_p)
    gt_df["grade"] = np.argmax(gt_df[["non", "early", "mid_advanced"]].apply(pd.to_numeric, errors="coerce").fillna(0).values, axis=1)
    tasks = []
    for cid in range(1, 101):
        cs = f"{cid:04d}"
        tasks.append((cid, "fundus", f"data/train/{cs}.jpg"))
        tasks.append((cid, "mask", f"mask_DC/train/{cs}.png"))
        for s in OCT_SLICE_INDICES:
            tasks.append((cid, f"oct_{s}", f"grading/Glaucoma_grading/training/multi-modality_images/{cs}/{cs}/{s}_image.jpg"))
    paths = {cid: {"oct": []} for cid in range(1, 101)}
    otmp = {cid: {} for cid in range(1, 101)}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(lambda t: (t[0], t[1], hf_hub_download(GAMMA_REPO, t[2], repo_type="dataset", local_dir=str(cache_dir))), t) for t in tasks]
        for fut in as_completed(futs):
            cid, kind, lp = fut.result()
            if kind.startswith("oct_"):
                otmp[cid][int(kind.split("_")[1])] = lp
            else:
                paths[cid][kind] = lp
    for cid in range(1, 101):
        paths[cid]["oct"] = [otmp[cid][s] for s in sorted(otmp[cid].keys())]
    return {int(r["data"]): int(r["grade"]) for _, r in gt_df.iterrows()}, paths


def map_mask(arr: np.ndarray) -> np.ndarray:
    b = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    out = np.zeros_like(arr, dtype=np.int64)
    if float(np.median(b)) >= 200:
        out[(arr >= 64) & (arr < 200)] = 1
        out[arr < 64] = 2
    else:
        out[(arr >= 64) & (arr < 200)] = 1
        out[arr >= 200] = 2
    return out


class GAMMACachedDS(Dataset):
    def __init__(self, cids: List[int], gmap: Dict[int, int], paths: Dict[int, Dict], augment: bool = False):
        self.cids, self.gmap, self.augment = cids, gmap, augment
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.cache = {}
        for cid in cids:
            fi = Image.open(paths[cid]["fundus"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            ma = map_mask(np.asarray(Image.open(paths[cid]["mask"]).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)))
            oi = [Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR) for p in paths[cid]["oct"]]
            self.cache[cid] = (fi, ma, oi)

    def __len__(self):
        return len(self.cids)

    def __getitem__(self, idx: int):
        cid = self.cids[idx]
        fi, ma, oi = self.cache[cid]
        if self.augment and random.random() < 0.5:
            fi, ma, oi = TF.hflip(fi), np.ascontiguousarray(np.fliplr(ma)), [TF.hflip(x) for x in oi]
        ft = (TF.to_tensor(fi) - self.mean) / self.std
        ot = torch.stack([(TF.to_tensor(x) - self.mean) / self.std for x in oi], dim=0)
        return {"fundus": ft, "oct": ot, "seg_mask": torch.from_numpy(ma).long(), "label": torch.tensor(self.gmap[cid], dtype=torch.long)}


class TierSubset(Dataset):
    def __init__(self, base: GAMMACachedDS, idx_tier: Dict[int, str]):
        self.base, self.idxs, self.tier = base, sorted(idx_tier.keys()), idx_tier

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, pos: int):
        i = self.idxs[pos]
        it = dict(self.base[i])
        it["has_dense"] = torch.tensor(self.tier[i] == "expensive", dtype=torch.bool)
        return it


def stratified_seed(gmap: Dict[int, int], cids: List[int], seed: int, n_seed: int = 4):
    rng = np.random.RandomState(seed)
    by_c: Dict[int, List[int]] = {}
    for pos, cid in enumerate(cids):
        by_c.setdefault(gmap[cid], []).append(pos)
    chosen = [int(rng.permutation(v)[0]) for _, v in sorted(by_c.items())]
    rem = [i for i in rng.permutation(len(cids)) if int(i) not in set(chosen)]
    while len(chosen) < n_seed:
        chosen.append(int(rem.pop(0)))
    chosen_s = set(chosen)
    return {i: "expensive" for i in chosen}, [i for i in range(len(cids)) if i not in chosen_s]


def run_one(strategy: str, seed: int, tr_ds, va_ds, te_ds, gmap, device, use_amp):
    rng = np.random.RandomState(seed)
    idx_tier, pool = stratified_seed(gmap, GAMMA_SPLITS["train"], seed, n_seed=4)
    ce_w = torch.tensor(CE_CLASS_WEIGHTS, device=device)
    dice_w = torch.tensor(DICE_CLASS_WEIGHTS, device=device)
    use_cons = strategy == "cost_aware_jsd"
    history, spent = [], 0.0

    @torch.no_grad()
    def evaluate(model, ds):
        model.eval()
        dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        ps, ys, sls, sms = [], [], [], []
        for b in dl:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                o = model(b["fundus"].to(device), b["oct"].to(device))
            ps.append(torch.softmax(o["global_logits"].float(), -1).cpu().numpy())
            ys.append(b["label"].numpy())
            sls.append(o["seg_logits"].float().cpu().numpy())
            sms.append(b["seg_mask"].numpy())
        return {**compute_cls_metrics(np.concatenate(ps), np.concatenate(ys)), **compute_disc_cup_dice(np.concatenate(sls), np.concatenate(sms))}

    for rnd in range(NUM_ROUNDS + 1):
        set_seed(seed)
        model = DualBranchNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        tl = DataLoader(TierSubset(tr_ds, idx_tier), batch_size=min(BATCH_SIZE, len(idx_tier)), shuffle=True)
        best_f1, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0

        for ep in range(1, EPOCHS_PER_ROUND + 1):
            model.train()
            for b in tl:
                fx, ox = b["fundus"].to(device), b["oct"].to(device)
                y, sm, hd = b["label"].to(device), b["seg_mask"].to(device), b["has_dense"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    o = model(fx, ox)
                    lg = F.cross_entropy(o["global_logits"], y)
                    lu = 0.5 * (F.cross_entropy(o["fundus_logits"], y) + F.cross_entropy(o["oct_logits"], y))
                    ld = (F.cross_entropy(o["seg_logits"][hd], sm[hd], weight=ce_w) + weighted_soft_dice_loss(o["seg_logits"][hd], sm[hd], dice_w)) if torch.any(hd) else lg.new_tensor(0.0)
                    lc = cross_modal_consistency_loss(o["z_f"], o["z_o"], ~hd) if use_cons else lg.new_tensor(0.0)
                    loss = lg + LAMBDA_UNIMODAL * lu + LAMBDA_DENSE * ld + LAMBDA_CONSISTENCY * lc
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            vm = evaluate(model, va_ds)
            if vm["macro_f1"] > best_f1 + 1e-4:
                best_f1, best_state, bad = vm["macro_f1"], copy.deepcopy(model.state_dict()), 0
            elif ep >= MIN_EPOCHS:
                bad += 1
                if bad >= EARLY_STOP_PATIENCE:
                    break

        model.load_state_dict(best_state)
        tm = evaluate(model, te_ds)
        n_c = sum(1 for v in idx_tier.values() if v == "cheap")
        n_e = sum(1 for v in idx_tier.values() if v == "expensive")
        history.append({
            "round": rnd,
            "extra_budget_spent": spent,
            "budget_pct_of_full_cheap": round(100.0 * spent / len(tr_ds), 1),
            "n_labeled": len(idx_tier), "n_cheap": n_c, "n_expensive": n_e, **tm,
        })
        if rnd == NUM_ROUNDS or not pool:
            break

        if strategy in {"random_cheap", "random_exp"}:
            u_g = np.zeros(len(pool))
            d_m = np.zeros(len(pool))
        else:
            u_g, d_m = model.fast_mc_score(tr_ds, pool, device, use_amp)
        picks = select_queries(pool, u_g, d_m, strategy, ROUND_BUDGET, rng)
        bought = set()
        for pi, tier, cost in picks:
            idx_tier[pi] = tier
            spent += cost
            bought.add(pi)
        pool = [i for i in pool if i not in bought]

    bs = [h["extra_budget_spent"] for h in history]
    res = {
        "strategy": strategy, "seed": seed,
        "aubc_macro_f1": compute_aubc(bs, [h["macro_f1"] for h in history]),
        "aubc_auroc": compute_aubc(bs, [h["auroc"] for h in history]),
        "mean_ece": round(float(np.mean([h["ece"] for h in history])), 4),
        "final_f1": history[-1]["macro_f1"],
        "final_auroc": history[-1]["auroc"],
        "final_ece": history[-1]["ece"],
        "final_disc_dice": history[-1]["disc_dice"],
        "final_cup_dice": history[-1]["cup_dice"],
        "final_n_cheap": history[-1]["n_cheap"],
        "final_n_expensive": history[-1]["n_expensive"],
        "history": history,
    }
    print(
        f"  [{strategy:24s} s={seed}] AUBC_F1={res['aubc_macro_f1']:.4f} AUBC_AUROC={res['aubc_auroc']:.4f} "
        f"MeanECE={res['mean_ece']:.4f} | final(c={res['final_n_cheap']},e={res['final_n_expensive']},F1={res['final_f1']},disc={res['final_disc_dice']},cup={res['final_cup_dice']})",
        flush=True,
    )
    return res


def aggregate(runs_by_strat: Dict[str, List[Dict]]) -> Dict:
    agg = {}
    keys = ["aubc_macro_f1", "aubc_auroc", "mean_ece", "final_f1", "final_auroc", "final_ece", "final_disc_dice", "final_cup_dice", "final_n_cheap", "final_n_expensive"]
    for st, rs in runs_by_strat.items():
        d = {}
        for k in keys:
            vals = [float(r[k]) for r in rs if r[k] is not None and not np.isnan(r[k])]
            d[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else None
            d[f"{k}_std"] = round(float(np.std(vals)), 4) if vals else None
        agg[st] = d
    return agg


def save_plot(runs_by_strat: Dict[str, List[Dict]], out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for st, rs in runs_by_strat.items():
        b = [h["budget_pct_of_full_cheap"] for h in rs[0]["history"]]
        for ax_i, metric in enumerate(["macro_f1", "auroc", "ece"]):
            mat = np.array([[h[metric] for h in r["history"]] for r in rs], dtype=np.float64)
            mu, sd = np.nanmean(mat, 0), np.nanstd(mat, 0)
            axes[ax_i].plot(b, mu, marker="o", label=st)
            axes[ax_i].fill_between(b, mu - sd, mu + sd, alpha=0.18)
    axes[0].set_title("GAMMA Macro-F1 (mean ± std, 3 seeds)")
    axes[1].set_title("GAMMA AUROC (mean ± std, 3 seeds)")
    axes[2].set_title("GAMMA ECE (mean ± std, 3 seeds)")
    for ax in axes:
        ax.set_xlabel("Extra Budget (% of full-cheap cost)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.monotonic()
    out_dir = get_out_dir()
    cache = Path("/tmp/gamma_cache")
    cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[GAMMA 3-Seed] device={device} AMP={use_amp} seeds={SEEDS} alpha={ALPHA} min_ep={MIN_EPOCHS} max_ep={EPOCHS_PER_ROUND} pat={EARLY_STOP_PATIENCE} lambda_dense={LAMBDA_DENSE}", flush=True)

    gmap, paths = download_gamma(cache)
    tr_ds = GAMMACachedDS(GAMMA_SPLITS["train"], gmap, paths, augment=True)
    va_ds = GAMMACachedDS(GAMMA_SPLITS["val"], gmap, paths, augment=False)
    te_ds = GAMMACachedDS(GAMMA_SPLITS["test"], gmap, paths, augment=False)

    runs_by_strat: Dict[str, List[Dict]] = {s: [] for s in STRATEGIES}
    for st in STRATEGIES:
        print(f"\n--- Strategy: {st} ---", flush=True)
        for seed in SEEDS:
            runs_by_strat[st].append(run_one(st, seed, tr_ds, va_ds, te_ds, gmap, device, use_amp))

    agg = aggregate(runs_by_strat)
    save_plot(runs_by_strat, out_dir / "al_gamma_3seed_curves.png")
    payload = {
        "dataset": "GAMMA (ctmedtech/GAMMA)",
        "modality": "Paired 2D Color Fundus + 3D OCT (8 slices) + UNet Skip FiLM Disc/Cup",
        "seeds": SEEDS, "c_cheap": C_CHEAP, "c_exp": C_EXP, "alpha": ALPHA,
        "minmax_normalized_scores": True,
        "min_epochs": MIN_EPOCHS, "epochs_per_round": EPOCHS_PER_ROUND, "early_stop_patience": EARLY_STOP_PATIENCE, "lambda_dense": LAMBDA_DENSE,
        "aggregate": agg,
        "runs": runs_by_strat,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "al_gamma_3seed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[GAMMA 3-Seed COMPLETE] elapsed={payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
