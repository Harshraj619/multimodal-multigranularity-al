#!/usr/bin/env python3
"""
Self-contained Kaggle GPU Upper-Bound Baselines for OLIVES (gOLIVES/OLIVES_Dataset).

IMPORTANT MODALITY LABEL:
  These runs are explicitly labeled as **OCT-only** and **OCT+Clinical** upper bounds
  on the `disease_classification` config (17,469 fully biomarker-annotated rows).
  Paired Near-IR Fundus images are NOT hosted in gOLIVES/OLIVES_Dataset on Hugging Face
  and remain pending Zenodo (10.5281/zenodo.7105232) integration.

Key features:
  - Exact patient-safe split matching outputs/olives_splits.csv (63 train / 12 val / 12 test)
  - Zero-leakage assertions across patient IDs
  - Streams each parquet shard to /tmp, filters to the 17,469 all-16-biomarker rows,
    caches 224x224 uint8 grayscale OCT B-scans in RAM (~875 MB total), deletes shard immediately
  - Rare biomarkers (VMT, PED (serous), Disruption of RPE, DRIL, etc.) handled with
    clipped pos_weight (max=25.0) computed strictly from the Train split inside BCEWithLogitsLoss
  - Mixed precision (torch.amp autocast fp16 + GradScaler)
  - Logs Global Macro-F1, Global AUROC, Macro-Biomarker AUROC, per-biomarker AUROC/F1, and ECE
    on BOTH Val and Test for BOTH oct_only and oct_plus_clinical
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
from typing import Dict, List, Optional, Tuple


def ensure_packages(pkgs: Dict[str, str]) -> None:
    missing = []
    for mod, pip_name in pkgs.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"[setup] Installing: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


ensure_packages(
    {
        "timm": "timm",
        "pyarrow": "pyarrow",
        "requests": "requests",
        "sklearn": "scikit-learn",
    }
)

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

# Exact patient-safe split matching outputs/olives_splits.csv (63 / 12 / 12 patients)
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
SEED = 42
EPOCHS = 12
BATCH_SIZE = 64
LR = 3e-4
WEIGHT_DECAY = 1e-4
LAMBDA_DENSE = 1.0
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
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(
    global_probs: np.ndarray,
    global_targets: np.ndarray,
    bm_probs: np.ndarray,
    bm_targets: np.ndarray,
) -> Dict:
    g_preds = global_probs.argmax(axis=1)
    g_f1 = float(f1_score(global_targets, g_preds, average="macro", zero_division=0))
    g_acc = float((g_preds == global_targets).mean())
    g_ece = compute_ece(global_probs, global_targets, n_bins=15)
    try:
        g_auroc = float(roc_auc_score(global_targets, global_probs[:, 1]))
    except Exception:
        g_auroc = float("nan")

    per_bm = {}
    valid_aurocs = []
    valid_f1s = []
    for j, name in enumerate(BIOMARKER_COLS):
        yt = bm_targets[:, j].astype(np.int64)
        yp = bm_probs[:, j].astype(np.float64)
        n_pos = int(yt.sum())
        n_tot = int(len(yt))
        if len(np.unique(yt)) >= 2:
            auroc = float(roc_auc_score(yt, yp))
            valid_aurocs.append(auroc)
        else:
            auroc = None
        f1 = float(f1_score(yt, (yp >= 0.5).astype(np.int64), zero_division=0))
        if n_pos > 0:
            valid_f1s.append(f1)
        per_bm[name] = {
            "n_pos": n_pos,
            "n_total": n_tot,
            "auroc": round(auroc, 4) if auroc is not None else None,
            "f1_at_0.5": round(f1, 4),
        }

    return {
        "global_macro_f1": round(g_f1, 4),
        "global_auroc": round(g_auroc, 4) if not np.isnan(g_auroc) else None,
        "global_accuracy": round(g_acc, 4),
        "global_ece": round(g_ece, 4),
        "biomarker_macro_auroc": round(float(np.mean(valid_aurocs)), 4) if valid_aurocs else None,
        "biomarker_macro_auroc_n_classes": len(valid_aurocs),
        "biomarker_macro_f1_present": round(float(np.mean(valid_f1s)), 4) if valid_f1s else None,
        "per_biomarker": per_bm,
    }


# ---------------- Model: OCT-only / OCT+Clinical Dual-Head Baseline ----------------
class OCTUpperBoundNet(nn.Module):
    def __init__(
        self,
        use_clinical: bool = False,
        num_classes: int = 2,
        num_biomarkers: int = 16,
        embed_dim: int = 256,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.use_clinical = use_clinical
        if HAS_TIMM:
            try:
                self.encoder = timm.create_model("resnet18", pretrained=True, in_chans=3, num_classes=0)
                feat_dim = self.encoder.num_features
                self._timm = True
            except Exception:
                self._timm = False
        else:
            self._timm = False

        if not self._timm:
            base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
            feat_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base

        self.oct_proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        if use_clinical:
            self.clin_proj = nn.Sequential(
                nn.Linear(2, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            fuse_in = embed_dim + 64
        else:
            self.clin_proj = None
            fuse_in = embed_dim

        self.fusion = nn.Sequential(
            nn.Linear(fuse_in, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.global_head = nn.Linear(embed_dim, num_classes)
        self.dense_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, num_biomarkers))

    def forward(self, oct_x: torch.Tensor, clin_x: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        z_o = self.oct_proj(self.encoder(oct_x))
        if self.use_clinical and self.clin_proj is not None and clin_x is not None:
            z_c = self.clin_proj(clin_x)
            z = self.fusion(torch.cat([z_o, z_c], dim=-1))
        else:
            z = self.fusion(z_o)
        return {
            "global_logits": self.global_head(z),
            "dense_logits": self.dense_head(z),
        }


# ---------------- Streaming Shard Loader (All 17,469 Biomarker Rows) ----------------
def load_olives_biomarker_subset() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Download each disease_classification parquet shard to /tmp, extract rows where ALL 16
    biomarkers are non-null, resize OCT B-scan to 224x224 uint8 grayscale, and delete shard.
    Returns: (images_u8 [N,224,224], disease_y [N], bm_y [N,16], clin [N,2], patient_ids [N])
    """
    t0 = time.monotonic()
    r = requests.get(
        f"https://datasets-server.huggingface.co/parquet?dataset={OLIVES_REPO}",
        timeout=30,
    )
    r.raise_for_status()
    dc_shards = sorted(
        [p for p in r.json()["parquet_files"] if p["config"] == "disease_classification"],
        key=lambda x: x["filename"],
    )
    print(f"[OLIVES] Found {len(dc_shards)} disease_classification shards. Filtering to all-16-biomarker rows...", flush=True)

    tmp_path = Path("/tmp/olives_tmp_shard.parquet")
    imgs_list: List[np.ndarray] = []
    dis_list: List[np.ndarray] = []
    bm_list: List[np.ndarray] = []
    clin_list: List[np.ndarray] = []
    pat_list: List[np.ndarray] = []

    keep_cols = ["Image", "Patient_ID", "Disease Label", "BCVA", "CST", *BIOMARKER_COLS]

    for idx, shard in enumerate(dc_shards, start=1):
        url = shard["url"]
        with requests.get(url, stream=True, timeout=90) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)

        tbl = pq.read_table(tmp_path, columns=keep_cols)
        df_meta = tbl.drop(["Image"]).to_pandas()
        valid_mask = df_meta[BIOMARKER_COLS].notna().all(axis=1) & df_meta["Disease Label"].notna() & df_meta["Patient_ID"].notna()
        n_keep = int(valid_mask.sum())

        if n_keep > 0:
            row_indices = np.where(valid_mask.values)[0]
            img_col = tbl.column("Image")
            for ri in row_indices:
                cell = img_col[int(ri)].as_py()
                im = Image.open(io.BytesIO(cell["bytes"])).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
                imgs_list.append(np.asarray(im, dtype=np.uint8))

            sub = df_meta.iloc[row_indices]
            dis_list.append(sub["Disease Label"].astype(np.int64).values)
            bm_list.append(sub[BIOMARKER_COLS].astype(np.float32).values)
            clin_list.append(sub[["BCVA", "CST"]].astype(np.float32).values)
            pat_list.append(sub["Patient_ID"].astype(np.int64).values)

        del tbl, df_meta
        if tmp_path.exists():
            tmp_path.unlink()
        gc.collect()

        if idx % 4 == 0 or idx == len(dc_shards):
            print(
                f"  [shards] {idx:02d}/{len(dc_shards)} | kept_total={len(imgs_list)} | "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )

    images = np.stack(imgs_list, axis=0)
    disease_y = np.concatenate(dis_list, axis=0)
    bm_y = np.concatenate(bm_list, axis=0)
    clin = np.concatenate(clin_list, axis=0)
    patient_ids = np.concatenate(pat_list, axis=0)
    print(
        f"[OLIVES] Cached {len(images)} rows in RAM ({images.nbytes/(1024**2):.1f} MB) in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return images, disease_y, bm_y, clin, patient_ids


class OLIVESArrayDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        disease_y: np.ndarray,
        bm_y: np.ndarray,
        clin: np.ndarray,
        augment: bool = False,
    ):
        self.images = images
        self.disease_y = disease_y
        self.bm_y = bm_y
        self.clin = clin
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = self.images[idx]
        if self.augment and random.random() < 0.5:
            img = np.ascontiguousarray(np.fliplr(img))
        x = img.astype(np.float32) / 255.0
        # ImageNet normalization across replicated grayscale channels
        x = (x - 0.456) / 0.224
        x3 = np.repeat(x[None, :, :], 3, axis=0)
        return {
            "oct": torch.from_numpy(x3),
            "clin": torch.from_numpy(self.clin[idx]),
            "label": torch.tensor(self.disease_y[idx], dtype=torch.long),
            "bm": torch.from_numpy(self.bm_y[idx]),
        }


def compute_clipped_pos_weights(bm_train: np.ndarray, max_weight: float = MAX_POS_WEIGHT) -> Tuple[np.ndarray, Dict]:
    """Compute pos_weight = clip(neg / max(pos, 1), 1.0, max_weight) strictly from Train split."""
    weights = []
    info = {}
    for j, name in enumerate(BIOMARKER_COLS):
        y = bm_train[:, j]
        n_pos = int((y > 0.5).sum())
        n_neg = int((y <= 0.5).sum())
        raw_w = float(n_neg) / max(float(n_pos), 1.0)
        clip_w = float(np.clip(raw_w, 1.0, max_weight))
        weights.append(clip_w)
        info[name] = {
            "train_pos": n_pos,
            "train_neg": n_neg,
            "raw_pos_weight": round(raw_w, 2),
            "clipped_pos_weight": round(clip_w, 2),
        }
    return np.asarray(weights, dtype=np.float32), info


def run_variant(
    variant_name: str,
    use_clinical: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    pos_weight_t: torch.Tensor,
    device: torch.device,
    out_dir: Path,
) -> Dict:
    print("\n" + "-" * 72, flush=True)
    print(f"[OLIVES UpperBound] Variant: {variant_name} (OCT-only / OCT+Clinical; Near-IR Fundus pending Zenodo)", flush=True)
    print("-" * 72, flush=True)

    set_seed(SEED)
    model = OCTUpperBoundNet(use_clinical=use_clinical, num_classes=2, num_biomarkers=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    bm_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_t.to(device))

    @torch.no_grad()
    def evaluate(loader: DataLoader) -> Dict:
        model.eval()
        gp, gt, bp, bt = [], [], [], []
        for batch in loader:
            ox = batch["oct"].to(device, non_blocking=True)
            cx = batch["clin"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(ox, cx)
            gp.append(torch.softmax(out["global_logits"].float(), dim=-1).cpu().numpy())
            gt.append(batch["label"].numpy())
            bp.append(torch.sigmoid(out["dense_logits"].float()).cpu().numpy())
            bt.append(batch["bm"].numpy())
        return compute_metrics(
            np.concatenate(gp, axis=0),
            np.concatenate(gt, axis=0),
            np.concatenate(bp, axis=0),
            np.concatenate(bt, axis=0),
        )

    best_key = (-1.0, -1.0)
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            ox = batch["oct"].to(device, non_blocking=True)
            cx = batch["clin"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            bm = batch["bm"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(ox, cx)
                loss_g = F.cross_entropy(out["global_logits"], y)
                loss_bm = bm_criterion(out["dense_logits"], bm)
                loss = loss_g + LAMBDA_DENSE * loss_bm

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item())

        scheduler.step()
        val_m = evaluate(val_loader)
        avg_loss = total_loss / max(len(train_loader), 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_global_macro_f1": val_m["global_macro_f1"],
                "val_global_auroc": val_m["global_auroc"],
                "val_global_ece": val_m["global_ece"],
                "val_biomarker_macro_auroc": val_m["biomarker_macro_auroc"],
            }
        )
        print(
            f"[{variant_name} Ep {epoch:02d}/{EPOCHS}] loss={avg_loss:.4f} | "
            f"val_F1={val_m['global_macro_f1']:.4f} val_AUROC={val_m['global_auroc']} "
            f"val_bmAUROC={val_m['biomarker_macro_auroc']} val_ECE={val_m['global_ece']:.4f}",
            flush=True,
        )
        key = (val_m["global_macro_f1"], val_m["biomarker_macro_auroc"] or 0.0)
        if key >= best_key:
            best_key = key
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_final = evaluate(val_loader)
    test_final = evaluate(test_loader)
    torch.save(best_state, out_dir / f"upper_bound_olives_{variant_name}.pt")

    print(f"[{variant_name} BEST Ep {best_epoch}]", flush=True)
    print(f"  VAL : F1={val_final['global_macro_f1']} AUROC={val_final['global_auroc']} bmAUROC={val_final['biomarker_macro_auroc']} ECE={val_final['global_ece']}", flush=True)
    print(f"  TEST: F1={test_final['global_macro_f1']} AUROC={test_final['global_auroc']} bmAUROC={test_final['biomarker_macro_auroc']} ECE={test_final['global_ece']}", flush=True)

    return {
        "variant": variant_name,
        "modality_label": (
            "OCT+Clinical upper bound (BCVA+CST; Near-IR Fundus pending Zenodo pairing)"
            if use_clinical
            else "OCT-only upper bound (Near-IR Fundus pending Zenodo pairing)"
        ),
        "best_epoch": best_epoch,
        "val_metrics": val_final,
        "test_metrics": test_final,
        "history": history,
    }


def save_plot(res_oct: Dict, res_clin: Dict, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for res, lbl in [(res_oct, "OCT-only"), (res_clin, "OCT+Clinical")]:
            ep = [h["epoch"] for h in res["history"]]
            axes[0].plot(ep, [h["val_global_macro_f1"] for h in res["history"]], label=lbl)
            axes[1].plot(ep, [h["val_biomarker_macro_auroc"] for h in res["history"]], label=lbl)
            axes[2].plot(ep, [h["val_global_ece"] for h in res["history"]], label=lbl)
        axes[0].set_title("OLIVES Val Global Macro-F1")
        axes[1].set_title("OLIVES Val Macro-Biomarker AUROC")
        axes[2].set_title("OLIVES Val ECE")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.legend()
        fig.suptitle("OLIVES Upper Bound (OCT-only / OCT+Clinical; Near-IR Fundus pending Zenodo)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"[plot] Warning: {exc}", flush=True)


def main() -> None:
    t0 = time.monotonic()
    set_seed(SEED)
    out_dir = get_out_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OLIVES UpperBound] Device={device} | AMP={'enabled' if device.type=='cuda' else 'disabled'}", flush=True)
    print("[OLIVES UpperBound] NOTE: Running OCT-only and OCT+Clinical upper bounds (Near-IR Fundus pending Zenodo).", flush=True)

    # Assert exact zero leakage across patient sets
    p_tr = set(OLIVES_PATIENT_SPLITS["train"])
    p_va = set(OLIVES_PATIENT_SPLITS["val"])
    p_te = set(OLIVES_PATIENT_SPLITS["test"])
    assert not (p_tr & p_va) and not (p_tr & p_te) and not (p_va & p_te), "OLIVES patient leakage!"

    images, disease_y, bm_y, clin, patient_ids = load_olives_biomarker_subset()

    tr_mask = np.isin(patient_ids, OLIVES_PATIENT_SPLITS["train"])
    va_mask = np.isin(patient_ids, OLIVES_PATIENT_SPLITS["val"])
    te_mask = np.isin(patient_ids, OLIVES_PATIENT_SPLITS["test"])
    assert not np.any(tr_mask & va_mask) and not np.any(tr_mask & te_mask) and not np.any(va_mask & te_mask)

    split_summary = {
        "train": {"samples": int(tr_mask.sum()), "patients": int(len(np.unique(patient_ids[tr_mask])))},
        "val": {"samples": int(va_mask.sum()), "patients": int(len(np.unique(patient_ids[va_mask])))},
        "test": {"samples": int(te_mask.sum()), "patients": int(len(np.unique(patient_ids[te_mask])))},
    }
    print(f"[OLIVES] Split counts (all-16-biomarker rows): {split_summary}", flush=True)

    # Impute and standardize BCVA/CST using Train split stats ONLY (zero leakage)
    clin_proc = clin.copy()
    clin_stats = {}
    for j, cname in enumerate(["BCVA", "CST"]):
        tr_vals = clin_proc[tr_mask, j]
        med = float(np.nanmedian(tr_vals))
        clin_proc[np.isnan(clin_proc[:, j]), j] = med
        mu = float(clin_proc[tr_mask, j].mean())
        sd = float(clin_proc[tr_mask, j].std()) + 1e-6
        clin_proc[:, j] = (clin_proc[:, j] - mu) / sd
        clin_stats[cname] = {"train_median_impute": round(med, 3), "train_mean": round(mu, 3), "train_std": round(sd, 3)}

    # Clipped pos_weight computed strictly on Train split
    pos_w_np, pos_w_info = compute_clipped_pos_weights(bm_y[tr_mask], max_weight=MAX_POS_WEIGHT)
    pos_w_t = torch.from_numpy(pos_w_np)
    print(f"[OLIVES] Clipped pos_weight (max={MAX_POS_WEIGHT}) computed strictly from Train split:", flush=True)
    for k, v in pos_w_info.items():
        if v["clipped_pos_weight"] >= 5.0:
            print(f"  rare {k:38s}: pos={v['train_pos']:5d} raw_w={v['raw_pos_weight']:6.2f} clipped_w={v['clipped_pos_weight']:5.2f}", flush=True)

    train_loader = DataLoader(
        OLIVESArrayDataset(images[tr_mask], disease_y[tr_mask], bm_y[tr_mask], clin_proc[tr_mask], augment=True),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        OLIVESArrayDataset(images[va_mask], disease_y[va_mask], bm_y[va_mask], clin_proc[va_mask], augment=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True,
    )
    test_loader = DataLoader(
        OLIVESArrayDataset(images[te_mask], disease_y[te_mask], bm_y[te_mask], clin_proc[te_mask], augment=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True,
    )

    res_oct = run_variant("oct_only", False, train_loader, val_loader, test_loader, pos_w_t, device, out_dir)
    res_clin = run_variant("oct_plus_clinical", True, train_loader, val_loader, test_loader, pos_w_t, device, out_dir)

    save_plot(res_oct, res_clin, out_dir / "upper_bound_olives_curves.png")

    payload = {
        "dataset": "OLIVES (gOLIVES/OLIVES_Dataset, config=disease_classification, all-16-biomarker rows)",
        "modality_caveat": "OCT-only / OCT+Clinical upper bounds. Paired Near-IR Fundus images are pending Zenodo (10.5281/zenodo.7105232) integration.",
        "seed": SEED,
        "epochs": EPOCHS,
        "mixed_precision_fp16": device.type == "cuda",
        "max_pos_weight_clip": MAX_POS_WEIGHT,
        "split_summary": split_summary,
        "zero_patient_leakage_verified": True,
        "clinical_norm_stats": clin_stats,
        "pos_weight_info": pos_w_info,
        "variants": {
            "oct_only": res_oct,
            "oct_plus_clinical": res_clin,
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "upper_bound_olives.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[OLIVES UpperBound COMPLETE] Total elapsed={payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
