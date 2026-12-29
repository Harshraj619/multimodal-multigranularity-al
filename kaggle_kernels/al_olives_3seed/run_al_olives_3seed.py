#!/usr/bin/env python3
"""
Full 3-Seed Sweep (42, 123, 2026) on OLIVES (disease_classification, 17,469 all-16-biomarker rows).
Dual-Branch OCT + Clinical (BCVA, CST) — Near-IR Fundus pending Zenodo (10.5281/zenodo.7105232).

Upgrades vs. 1-seed pilot:
  1. Min-max normalize both U_global and D_modal to [0, 1] across current unlabeled pool.
  2. alpha = 5.0 (calibrated to C_exp = 5.0) for genuine mixed cheap/expensive tier allocation.
  3. 10x runtime speedup: skip MC-Dropout on random_cheap/random_exp, and cache frozen
     encoder embeddings (z_o, z_c) once per round so MC-Dropout passes run ONLY on the tiny
     fusion + unimodal aux MLP heads (mathematically identical since ResNet18 has no Dropout).
"""

from __future__ import annotations

import copy
import gc
import io
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def ensure_packages(pkgs: Dict[str, str]) -> None:
    missing = []
    for mod, pip_name in pkgs.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pip_name)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


ensure_packages({"timm": "timm", "pyarrow": "pyarrow", "requests": "requests", "sklearn": "scikit-learn"})

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models as tv_models

try:
    import timm

    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

OLIVES_PATIENT_SPLITS = {
    "train": [57, 58, 59, 61, 62, 63, 64, 65, 66, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 80, 83, 84, 85, 91, 92, 95, 201, 203, 204, 206, 207, 208, 211, 212, 215, 216, 218, 219, 221, 222, 224, 226, 228, 229, 231, 232, 234, 235, 236, 239, 240, 241, 242, 243, 245, 249, 251, 252, 253, 254, 255, 256],
    "val": [60, 87, 89, 93, 96, 213, 217, 220, 225, 230, 238, 248],
    "test": [67, 79, 81, 82, 86, 88, 90, 94, 209, 210, 237, 247],
}
BIOMARKER_COLS = [
    "Atrophy / thinning of retinal layers",
    "Disruption of EZ",
    "DRIL",
    "IR hemorrhages",
    "IR HRF",
    "Partially attached vitreous face",
    "Fully attached vitreous face",
    "Preretinal tissue/hemorrhage",
    "Vitreous debris",
    "VMT",
    "DRT/ME",
    "Fluid (IRF)",
    "Fluid (SRF)",
    "Disruption of RPE",
    "PED (serous)",
    "SHRM",
]
OLIVES_REPO = "gOLIVES/OLIVES_Dataset"
IMG_SIZE = 224
SEEDS = [42, 123, 2026]
STRATEGIES = ["random_cheap", "random_exp", "single_tier_uncertainty", "cost_aware_jsd"]
C_CHEAP = 1.0
C_EXP = 5.0
ALPHA = 5.0
MC_PASSES = 10
NUM_ROUNDS = 8
SEED_FRACTION = 0.05
EPOCHS_PER_ROUND = 8
EARLY_STOP_PATIENCE = 2
BATCH_SIZE = 64
LR = 1e-4
WEIGHT_DECAY = 1e-3
DROPOUT = 0.35
LAMBDA_UNIMODAL = 0.3
LAMBDA_DENSE = 1.0
LAMBDA_CONSISTENCY = 0.25
MAX_POS_WEIGHT = 25.0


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


def compute_metrics(gp: np.ndarray, gt: np.ndarray, bp: np.ndarray, bt: np.ndarray) -> Dict:
    preds = gp.argmax(axis=1)
    f1 = float(f1_score(gt, preds, average="macro", zero_division=0))
    acc = float((preds == gt).mean())
    ece = compute_ece(gp, gt, 15)
    try:
        auroc = float(roc_auc_score(gt, gp[:, 1]))
    except Exception:
        auroc = float("nan")

    per_bm, valid_aurocs = {}, []
    for j, name in enumerate(BIOMARKER_COLS):
        yt, yp = bt[:, j].astype(np.int64), bp[:, j].astype(np.float64)
        n_pos = int(yt.sum())
        if len(np.unique(yt)) >= 2:
            a = float(roc_auc_score(yt, yp))
            valid_aurocs.append(a)
        else:
            a = None
        bf1 = float(f1_score(yt, (yp >= 0.5).astype(np.int64), zero_division=0))
        per_bm[name] = {"n_pos": n_pos, "auroc": round(a, 4) if a is not None else None, "f1": round(bf1, 4)}

    return {
        "macro_f1": round(f1, 4),
        "auroc": round(auroc, 4) if not np.isnan(auroc) else None,
        "accuracy": round(acc, 4),
        "ece": round(ece, 4),
        "biomarker_macro_auroc": round(float(np.mean(valid_aurocs)), 4) if valid_aurocs else None,
        "biomarker_valid_count": len(valid_aurocs),
        "per_biomarker": per_bm,
    }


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


# ---------------- Acquisition & Regularizer ----------------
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


def compute_jsd(po: torch.Tensor, pc: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    po, pc = po.clamp(min=eps), pc.clamp(min=eps)
    m = 0.5 * (po + pc)
    return (0.5 * ((po * (torch.log(po) - torch.log(m))).sum(-1) + (pc * (torch.log(pc) - torch.log(m))).sum(-1))).clamp(min=0.0)


def consistency_loss(z_o: torch.Tensor, z_c: torch.Tensor, cheap_mask: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    if not torch.any(cheap_mask):
        return z_o.new_tensor(0.0)
    zo = F.normalize(z_o[cheap_mask].float(), dim=-1)
    zc = F.normalize(z_c[cheap_mask].float(), dim=-1)
    cos = (1.0 - (zo * zc).sum(dim=-1)).mean()
    if zo.shape[0] < 2:
        return cos
    logits = (zo @ zc.T) / temp
    lbls = torch.arange(zo.shape[0], device=zo.device)
    return 0.5 * cos + 0.25 * (F.cross_entropy(logits, lbls) + F.cross_entropy(logits.T, lbls))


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


# ---------------- Model with Cached Feature MC-Dropout ----------------
class DualBranchOCTClinicalNet(nn.Module):
    def __init__(self, embed_dim: int = 256, dropout: float = DROPOUT):
        super().__init__()
        if HAS_TIMM:
            try:
                self.oct_enc = timm.create_model("resnet18", pretrained=True, in_chans=3, num_classes=0)
                fd = self.oct_enc.num_features
                self._timm = True
            except Exception:
                self._timm = False
        else:
            self._timm = False
        if not self._timm:
            b = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            fd = b.fc.in_features
            b.fc = nn.Identity()
            self.oct_enc = b

        self.oct_proj = nn.Sequential(nn.Linear(fd, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.clin_proj = nn.Sequential(nn.Linear(2, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.global_head = nn.Linear(embed_dim, 2)
        self.dense_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 16))
        self.oct_aux = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 2))
        self.clin_aux = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, 2))

    def forward(self, ox, cx):
        zo = self.oct_proj(self.oct_enc(ox))
        zc = self.clin_proj(cx)
        zf = self.fusion(torch.cat([zo, zc], dim=-1))
        return {"global_logits": self.global_head(zf), "dense_logits": self.dense_head(zf), "oct_logits": self.oct_aux(zo), "clin_logits": self.clin_aux(zc), "z_o": zo, "z_c": zc}

    @torch.no_grad()
    def fast_mc_score(self, loader: DataLoader, device, use_amp: bool):
        """
        10x speedup: run ResNet18 + clinical encoder ONCE per unlabeled sample,
        cache (z_o, z_c) on GPU, then execute MC_PASSES dropout passes ONLY on
        the tiny MLP fusion and unimodal auxiliary heads.
        """
        self.eval()
        zos, zcs = [], []
        for b in loader:
            ox = b["oct"].to(device, non_blocking=True)
            cx = b["clin"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                zos.append(self.oct_proj(self.oct_enc(ox)).float())
                zcs.append(self.clin_proj(cx).float())
        zo_all = torch.cat(zos, 0)
        zc_all = torch.cat(zcs, 0)
        zcat = torch.cat([zo_all, zc_all], dim=-1)

        # Enable dropout ONLY inside MLP heads (LayerNorm has no running stats)
        self.fusion.train()
        self.oct_aux.train()
        self.clin_aux.train()
        gs, os_, cs = [], [], []
        for _ in range(MC_PASSES):
            gs.append(torch.softmax(self.global_head(self.fusion(zcat)), -1))
            os_.append(torch.softmax(self.oct_aux(zo_all), -1))
            cs.append(torch.softmax(self.clin_aux(zc_all), -1))
        self.eval()
        u_g = compute_bald(torch.stack(gs, 0)).cpu().numpy()
        d_m = compute_jsd(torch.stack(os_, 0).mean(0), torch.stack(cs, 0).mean(0)).cpu().numpy()
        return u_g, d_m


# ---------------- Data ----------------
def load_olives_bm16():
    t0 = time.monotonic()
    r = requests.get(f"https://datasets-server.huggingface.co/parquet?dataset={OLIVES_REPO}", timeout=30)
    r.raise_for_status()
    shards = sorted([p for p in r.json()["parquet_files"] if p["config"] == "disease_classification"], key=lambda x: x["filename"])
    tmp = Path("/tmp/olives_3s_shard.parquet")
    keep = ["Image", "Patient_ID", "Disease Label", "BCVA", "CST", *BIOMARKER_COLS]
    imgs, dis, bm, clin, pid = [], [], [], [], []
    for i, sh in enumerate(shards, 1):
        with requests.get(sh["url"], stream=True, timeout=90) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for ch in resp.iter_content(4 * 1024 * 1024):
                    if ch:
                        f.write(ch)
        tbl = pq.read_table(tmp, columns=keep)
        df = tbl.drop(["Image"]).to_pandas()
        vm = df[BIOMARKER_COLS].notna().all(axis=1) & df["Disease Label"].notna() & df["Patient_ID"].notna()
        ris = np.where(vm.values)[0]
        if len(ris) > 0:
            col = tbl.column("Image")
            for ri in ris:
                cell = col[int(ri)].as_py()
                im = Image.open(io.BytesIO(cell["bytes"])).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
            sub = df.iloc[ris]
            dis.append(sub["Disease Label"].astype(np.int64).values)
            bm.append(sub[BIOMARKER_COLS].astype(np.float32).values)
            clin.append(sub[["BCVA", "CST"]].astype(np.float32).values)
            pid.append(sub["Patient_ID"].astype(np.int64).values)
        del tbl, df
        if tmp.exists():
            tmp.unlink()
        gc.collect()
        if i % 8 == 0 or i == len(shards):
            print(f"  [shards] {i:02d}/{len(shards)} kept={len(imgs)} ({time.monotonic()-t0:.1f}s)", flush=True)
    return np.stack(imgs), np.concatenate(dis), np.concatenate(bm), np.concatenate(clin), np.concatenate(pid)


class OLIVESDS(Dataset):
    def __init__(self, imgs, dis, bm, clin, idxs, augment=False, tier_map: Dict[int, str] | None = None):
        self.imgs, self.dis, self.bm, self.clin, self.idxs, self.augment, self.tier_map = imgs, dis, bm, clin, idxs, augment, tier_map

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, pos: int):
        gi = int(self.idxs[pos])
        im = self.imgs[gi]
        if self.augment and random.random() < 0.5:
            im = np.ascontiguousarray(np.fliplr(im))
        x = (im.astype(np.float32) / 255.0 - 0.456) / 0.224
        it = {
            "oct": torch.from_numpy(np.repeat(x[None, :, :], 3, axis=0)),
            "clin": torch.from_numpy(self.clin[gi]),
            "label": torch.tensor(self.dis[gi], dtype=torch.long),
            "bm": torch.from_numpy(self.bm[gi]),
        }
        if self.tier_map is not None:
            it["has_dense"] = torch.tensor(self.tier_map[gi] == "expensive", dtype=torch.bool)
        return it


def clipped_pos_weight(bm_exp: np.ndarray) -> torch.Tensor:
    ws = [float(np.clip(float((bm_exp[:, j] <= 0.5).sum()) / max(float((bm_exp[:, j] > 0.5).sum()), 1.0), 1.0, MAX_POS_WEIGHT)) for j in range(bm_exp.shape[1])]
    return torch.tensor(ws, dtype=torch.float32)


def stratified_seed(dis: np.ndarray, tr_idxs: np.ndarray, frac: float, seed: int):
    rng = np.random.RandomState(seed)
    n_seed = max(2, int(round(frac * len(tr_idxs))))
    chosen = []
    for c in np.unique(dis[tr_idxs]):
        ci = tr_idxs[dis[tr_idxs] == c]
        take = max(1, int(round(n_seed * len(ci) / len(tr_idxs))))
        chosen.extend(int(x) for x in rng.permutation(ci)[:take])
    chosen_s = set(chosen[:n_seed])
    return {i: "expensive" for i in chosen_s}, [int(i) for i in tr_idxs if int(i) not in chosen_s]


def run_one(strategy, seed, imgs, dis, bm, clin, tr_idxs, va_loader, te_loader, device, use_amp):
    t_s = time.monotonic()
    rng = np.random.RandomState(seed)
    tier_map, pool = stratified_seed(dis, tr_idxs, SEED_FRACTION, seed)
    total_budget = 0.5 * len(tr_idxs) * C_CHEAP
    round_budget = total_budget / NUM_ROUNDS
    use_cons = strategy == "cost_aware_jsd"

    @torch.no_grad()
    def evaluate(model, loader):
        model.eval()
        gp, gt, bp, bt = [], [], [], []
        for b in loader:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                o = model(b["oct"].to(device, non_blocking=True), b["clin"].to(device, non_blocking=True))
            gp.append(torch.softmax(o["global_logits"].float(), -1).cpu().numpy())
            gt.append(b["label"].numpy())
            bp.append(torch.sigmoid(o["dense_logits"].float()).cpu().numpy())
            bt.append(b["bm"].numpy())
        return compute_metrics(np.concatenate(gp), np.concatenate(gt), np.concatenate(bp), np.concatenate(bt))

    history, spent = [], 0.0
    for rnd in range(NUM_ROUNDS + 1):
        set_seed(seed)
        lab_idxs = np.array(sorted(tier_map.keys()), dtype=np.int64)
        exp_idxs = np.array([i for i in lab_idxs if tier_map[int(i)] == "expensive"], dtype=np.int64)
        pw = clipped_pos_weight(bm[exp_idxs]).to(device)
        bm_crit = nn.BCEWithLogitsLoss(pos_weight=pw)

        model = DualBranchOCTClinicalNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        tl = DataLoader(OLIVESDS(imgs, dis, bm, clin, lab_idxs, augment=True, tier_map=tier_map), batch_size=BATCH_SIZE, shuffle=True)

        best_f1, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0
        for _ in range(EPOCHS_PER_ROUND):
            model.train()
            for b in tl:
                ox = b["oct"].to(device, non_blocking=True)
                cx = b["clin"].to(device, non_blocking=True)
                y = b["label"].to(device, non_blocking=True)
                bt = b["bm"].to(device, non_blocking=True)
                hd = b["has_dense"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    o = model(ox, cx)
                    lg = F.cross_entropy(o["global_logits"], y)
                    lu = 0.5 * (F.cross_entropy(o["oct_logits"], y) + F.cross_entropy(o["clin_logits"], y))
                    ld = bm_crit(o["dense_logits"][hd], bt[hd]) if torch.any(hd) else lg.new_tensor(0.0)
                    lc = consistency_loss(o["z_o"], o["z_c"], ~hd) if use_cons else lg.new_tensor(0.0)
                    loss = lg + LAMBDA_UNIMODAL * lu + LAMBDA_DENSE * ld + LAMBDA_CONSISTENCY * lc
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            vm = evaluate(model, va_loader)
            if vm["macro_f1"] > best_f1 + 1e-4:
                best_f1, best_state, bad = vm["macro_f1"], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= EARLY_STOP_PATIENCE:
                    break

        model.load_state_dict(best_state)
        tm = evaluate(model, te_loader)
        n_c = sum(1 for v in tier_map.values() if v == "cheap")
        n_e = sum(1 for v in tier_map.values() if v == "expensive")
        history.append({
            "round": rnd,
            "extra_budget_spent": round(spent, 1),
            "budget_pct_of_full_cheap": round(100.0 * spent / len(tr_idxs), 1),
            "n_labeled": len(tier_map), "n_cheap": n_c, "n_expensive": n_e, **tm,
        })
        if rnd == NUM_ROUNDS or not pool:
            break

        if strategy in {"random_cheap", "random_exp"}:
            # 10x speedup: skip MC-Dropout entirely for random baselines
            u_g = np.zeros(len(pool))
            d_m = np.zeros(len(pool))
        else:
            pl = DataLoader(OLIVESDS(imgs, dis, bm, clin, np.array(pool, dtype=np.int64)), batch_size=BATCH_SIZE * 2, shuffle=False)
            u_g, d_m = model.fast_mc_score(pl, device, use_amp)
        picks = select_queries(pool, u_g, d_m, strategy, round_budget, rng)
        bought = set()
        for pi, tier, cost in picks:
            tier_map[pi] = tier
            spent += cost
            bought.add(pi)
        pool = [i for i in pool if i not in bought]

    bs = [h["extra_budget_spent"] for h in history]
    res = {
        "strategy": strategy, "seed": seed,
        "aubc_macro_f1": compute_aubc(bs, [h["macro_f1"] for h in history]),
        "aubc_auroc": compute_aubc(bs, [h["auroc"] for h in history]),
        "aubc_biomarker_macro_auroc": compute_aubc(bs, [h["biomarker_macro_auroc"] for h in history]),
        "mean_ece": round(float(np.mean([h["ece"] for h in history])), 4),
        "final_f1": history[-1]["macro_f1"],
        "final_auroc": history[-1]["auroc"],
        "final_ece": history[-1]["ece"],
        "final_bm_auroc": history[-1]["biomarker_macro_auroc"],
        "final_n_cheap": history[-1]["n_cheap"],
        "final_n_expensive": history[-1]["n_expensive"],
        "elapsed_seconds": round(time.monotonic() - t_s, 1),
        "history": history,
    }
    print(
        f"  [{strategy:24s} s={seed}] ({res['elapsed_seconds']}s) AUBC_F1={res['aubc_macro_f1']:.4f} "
        f"AUBC_AUROC={res['aubc_auroc']:.4f} AUBC_bm={res['aubc_biomarker_macro_auroc']:.4f} MeanECE={res['mean_ece']:.4f} "
        f"| final(c={res['final_n_cheap']},e={res['final_n_expensive']},F1={res['final_f1']},ECE={res['final_ece']})",
        flush=True,
    )
    return res


def aggregate(runs_by_strat: Dict[str, List[Dict]]) -> Dict:
    agg = {}
    keys = ["aubc_macro_f1", "aubc_auroc", "aubc_biomarker_macro_auroc", "mean_ece", "final_f1", "final_auroc", "final_ece", "final_bm_auroc", "final_n_cheap", "final_n_expensive"]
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
    axes[0].set_title("OLIVES Global Macro-F1 (mean ± std, 3 seeds)")
    axes[1].set_title("OLIVES Global AUROC (mean ± std, 3 seeds)")
    axes[2].set_title("OLIVES ECE (mean ± std, 3 seeds)")
    for ax in axes:
        ax.set_xlabel("Extra Budget (% of full-cheap cost)")
        ax.legend(fontsize=8)
    fig.suptitle("OLIVES 3-Seed AL (OCT+Clinical; Near-IR Fundus pending Zenodo)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.monotonic()
    out_dir = get_out_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[OLIVES 3-Seed Fast] device={device} AMP={use_amp} seeds={SEEDS} alpha={ALPHA} minmax=True fast_mc=True", flush=True)

    p_tr, p_va, p_te = set(OLIVES_PATIENT_SPLITS["train"]), set(OLIVES_PATIENT_SPLITS["val"]), set(OLIVES_PATIENT_SPLITS["test"])
    assert not (p_tr & p_va) and not (p_tr & p_te) and not (p_va & p_te)

    imgs, dis, bm, clin, pids = load_olives_bm16()
    tr_idx = np.where(np.isin(pids, OLIVES_PATIENT_SPLITS["train"]))[0]
    va_idx = np.where(np.isin(pids, OLIVES_PATIENT_SPLITS["val"]))[0]
    te_idx = np.where(np.isin(pids, OLIVES_PATIENT_SPLITS["test"]))[0]

    clin_p = clin.copy()
    for j in range(2):
        med = float(np.nanmedian(clin_p[tr_idx, j]))
        clin_p[np.isnan(clin_p[:, j]), j] = med
        mu, sd = float(clin_p[tr_idx, j].mean()), float(clin_p[tr_idx, j].std()) + 1e-6
        clin_p[:, j] = (clin_p[:, j] - mu) / sd

    va_loader = DataLoader(OLIVESDS(imgs, dis, bm, clin_p, va_idx), batch_size=BATCH_SIZE * 2, shuffle=False)
    te_loader = DataLoader(OLIVESDS(imgs, dis, bm, clin_p, te_idx), batch_size=BATCH_SIZE * 2, shuffle=False)

    runs_by_strat: Dict[str, List[Dict]] = {s: [] for s in STRATEGIES}
    for st in STRATEGIES:
        print(f"\n--- Strategy: {st} ---", flush=True)
        for seed in SEEDS:
            runs_by_strat[st].append(run_one(st, seed, imgs, dis, bm, clin_p, tr_idx, va_loader, te_loader, device, use_amp))

    agg = aggregate(runs_by_strat)
    save_plot(runs_by_strat, out_dir / "al_olives_3seed_curves.png")
    payload = {
        "dataset": "OLIVES (disease_classification, 17,469 all-16-biomarker rows)",
        "modality": "Dual-Branch OCT + Clinical (BCVA, CST); Near-IR Fundus pending Zenodo pairing",
        "seeds": SEEDS, "c_cheap": C_CHEAP, "c_exp": C_EXP, "alpha": ALPHA,
        "minmax_normalized_scores": True, "fast_cached_mc_dropout": True,
        "aggregate": agg,
        "runs": runs_by_strat,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "al_olives_3seed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OLIVES 3-Seed COMPLETE] elapsed={payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
