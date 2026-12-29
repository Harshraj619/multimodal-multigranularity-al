#!/usr/bin/env python3
"""
GAMMA Upper-Bound Baseline v3 — T4 GPU + FP16 AMP + UNet Skip Connections
+ Class-Weighted Dice & CE Loss (fixes tiny Optic Cup collapse).

Exact same stratified 70/15/15 split matching outputs/gamma_splits.csv.
Logs Val/Test Macro-F1, AUROC, ECE, Disc Dice, Cup Dice, Mean Dice,
and unimodal auxiliary head F1s + saves gamma_seg_sample.png overlay.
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
from typing import Dict, List, Tuple


def ensure_packages(pkgs: Dict[str, str]) -> None:
    missing = []
    for mod, pip_name in pkgs.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pip_name)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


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
SEED = 42
EPOCHS = 40
BATCH_SIZE = 8
LR = 1.5e-4
WEIGHT_DECAY = 1e-3
LAMBDA_UNIMODAL = 0.3
LAMBDA_DENSE = 1.5
# Higher weight on Optic Cup (class 2) and Disc ring (class 1) vs Background (class 0)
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


def compute_classification_metrics(probs: np.ndarray, targets: np.ndarray, num_classes: int = 3) -> Dict[str, float]:
    probs = np.asarray(probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    preds = probs.argmax(axis=1)
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    acc = float((preds == targets).mean())
    ece = compute_ece(probs, targets, n_bins=15)
    try:
        auroc = float(roc_auc_score(targets, probs, multi_class="ovr", average="macro", labels=list(range(num_classes))))
    except Exception:
        auroc = float("nan")
    return {"macro_f1": macro_f1, "auroc": auroc, "accuracy": acc, "ece": ece}


def compute_disc_cup_dice(pred_logits: np.ndarray, targets: np.ndarray, eps: float = 1e-6) -> Dict[str, float]:
    preds = pred_logits.argmax(axis=1)
    p_disc = (preds >= 1).astype(np.float64)
    t_disc = (targets >= 1).astype(np.float64)
    p_cup = (preds == 2).astype(np.float64)
    t_cup = (targets == 2).astype(np.float64)
    d_disc, d_cup = [], []
    for i in range(preds.shape[0]):
        d_disc.append((2.0 * (p_disc[i] * t_disc[i]).sum() + eps) / (p_disc[i].sum() + t_disc[i].sum() + eps))
        d_cup.append((2.0 * (p_cup[i] * t_cup[i]).sum() + eps) / (p_cup[i].sum() + t_cup[i].sum() + eps))
    md, mc = float(np.mean(d_disc)), float(np.mean(d_cup))
    return {"disc_dice": md, "cup_dice": mc, "mean_disc_cup_dice": 0.5 * (md + mc)}


def weighted_soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    num_classes: int = 3,
    eps: float = 1e-5,
) -> torch.Tensor:
    probs = torch.softmax(logits.float(), dim=1)
    oh = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    # Per-sample soft Dice on both full Optic Disc (1|2) and Optic Cup (2)
    p_ring = probs[:, 1]
    t_ring = oh[:, 1]
    p_cup = probs[:, 2]
    t_cup = oh[:, 2]
    dims = (1, 2)
    dice_ring = (2.0 * (p_ring * t_ring).sum(dim=dims) + eps) / (p_ring.sum(dim=dims) + t_ring.sum(dim=dims) + eps)
    dice_cup = (2.0 * (p_cup * t_cup).sum(dim=dims) + eps) / (p_cup.sum(dim=dims) + t_cup.sum(dim=dims) + eps)
    w = class_weights / class_weights.sum()
    return 1.0 - (w[0] * dice_ring.mean() + w[1] * dice_cup.mean())


# ---------------- Upgraded Model with FiLM UNet Skip Decoder ----------------
class _ConvEncoder2D(nn.Module):
    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, in_chans: int = 3):
        super().__init__()
        self.use_timm = False
        if HAS_TIMM:
            try:
                self.net = timm.create_model(backbone_name, pretrained=pretrained, in_chans=in_chans, features_only=True)
                self.skip_channels = list(self.net.feature_info.channels())
                self.out_channels = self.skip_channels[-1]
                self.use_timm = True
                return
            except Exception:
                pass
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        base = tv_models.resnet18(weights=weights)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.maxpool = base.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.skip_channels = [64, 64, 128, 256, 512]
        self.out_channels = 512

    def forward_multiscale(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        if self.use_timm:
            feats = list(self.net(x))
        else:
            c1 = self.stem(x)
            p = self.maxpool(c1)
            c2 = self.layer1(p)
            c3 = self.layer2(c2)
            c4 = self.layer3(c3)
            c5 = self.layer4(c4)
            feats = [c1, c2, c3, c4, c5]
        return feats, F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats, pooled = self.forward_multiscale(x)
        return feats[-1], pooled


class _SliceAttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, max(dim // 2, 32)), nn.Tanh(), nn.Linear(max(dim // 2, 32), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (torch.softmax(self.attn(x), dim=1) * x).sum(dim=1)


class _UNetSkipBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class _UNetFiLMDecoder(nn.Module):
    def __init__(self, skip_channels: List[int], cond_dim: int, num_seg_classes: int = 3):
        super().__init__()
        c1, c2, c3, c4, c5 = skip_channels[-5:]
        self.film_gamma = nn.Linear(cond_dim, c5)
        self.film_beta = nn.Linear(cond_dim, c5)
        self.up4 = _UNetSkipBlock(c5, c4, 256)
        self.up3 = _UNetSkipBlock(256, c3, 128)
        self.up2 = _UNetSkipBlock(128, c2, 64)
        self.up1 = _UNetSkipBlock(64, c1, 32)
        self.classifier = nn.Conv2d(32, num_seg_classes, kernel_size=1)

    def forward(self, feats: List[torch.Tensor], z_cond: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        c1, c2, c3, c4, c5 = feats[-5:]
        gamma = self.film_gamma(z_cond).unsqueeze(-1).unsqueeze(-1)
        beta = self.film_beta(z_cond).unsqueeze(-1).unsqueeze(-1)
        h = c5 * (1.0 + gamma) + beta
        h = self.up4(h, c4)
        h = self.up3(h, c3)
        h = self.up2(h, c2)
        h = self.up1(h, c1)
        h = F.interpolate(h, size=target_size, mode="bilinear", align_corners=False)
        return self.classifier(h)


class DualBranchOphthalmicNet(nn.Module):
    def __init__(self, num_classes: int = 3, embed_dim: int = 256, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        self.fundus_encoder = _ConvEncoder2D("resnet18", pretrained=pretrained, in_chans=3)
        self.oct_encoder = _ConvEncoder2D("resnet18", pretrained=pretrained, in_chans=3)
        self.fundus_proj = nn.Sequential(nn.Linear(self.fundus_encoder.out_channels, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.oct_proj = nn.Sequential(nn.Linear(self.oct_encoder.out_channels, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())
        self.slice_pool = _SliceAttentionPool(self.oct_encoder.out_channels)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.global_head = nn.Linear(embed_dim, num_classes)
        self.seg_decoder = _UNetFiLMDecoder(self.fundus_encoder.skip_channels, embed_dim, num_seg_classes=3)
        self.fundus_aux_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))
        self.oct_aux_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))

    def _encode_oct(self, oct_x: torch.Tensor) -> torch.Tensor:
        b, s, c, h, w = oct_x.shape
        _, pooled = self.oct_encoder(oct_x.reshape(b * s, c, h, w))
        return self.oct_proj(self.slice_pool(pooled.view(b, s, -1)))

    def forward(self, fundus_x: torch.Tensor, oct_x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_feats, f_pooled = self.fundus_encoder.forward_multiscale(fundus_x)
        z_f = self.fundus_proj(f_pooled)
        z_o = self._encode_oct(oct_x)
        z_fused = self.fusion(torch.cat([z_f, z_o], dim=-1))
        return {
            "global_logits": self.global_head(z_fused),
            "fundus_logits": self.fundus_aux_head(z_f),
            "oct_logits": self.oct_aux_head(z_o),
            "seg_logits": self.seg_decoder(f_feats, z_o, target_size=(fundus_x.shape[-2], fundus_x.shape[-1])),
        }


# ---------------- Data ----------------
def download_gamma_subset(cache_dir: Path) -> Tuple[pd.DataFrame, Dict[int, Dict]]:
    t0 = time.monotonic()
    gt_path = hf_hub_download(
        repo_id=GAMMA_REPO, filename="grading/Glaucoma_grading/training/glaucoma_grading_training_GT.xlsx",
        repo_type="dataset", local_dir=str(cache_dir),
    )
    gt_df = pd.read_excel(gt_path)
    gt_df["glaucoma_grade"] = np.argmax(
        gt_df[["non", "early", "mid_advanced"]].apply(pd.to_numeric, errors="coerce").fillna(0).values, axis=1
    )
    tasks = []
    for cid in range(1, 101):
        cs = f"{cid:04d}"
        tasks.append((cid, "fundus", f"data/train/{cs}.jpg"))
        tasks.append((cid, "mask", f"mask_DC/train/{cs}.png"))
        for s in OCT_SLICE_INDICES:
            tasks.append((cid, f"oct_{s}", f"grading/Glaucoma_grading/training/multi-modality_images/{cs}/{cs}/{s}_image.jpg"))

    paths: Dict[int, Dict] = {cid: {"oct": []} for cid in range(1, 101)}
    oct_tmp: Dict[int, Dict[int, str]] = {cid: {} for cid in range(1, 101)}

    def _dl(item):
        cid, kind, rel = item
        lp = hf_hub_download(repo_id=GAMMA_REPO, filename=rel, repo_type="dataset", local_dir=str(cache_dir))
        return cid, kind, lp

    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_dl, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), start=1):
            cid, kind, lp = fut.result()
            if kind.startswith("oct_"):
                oct_tmp[cid][int(kind.split("_")[1])] = lp
            else:
                paths[cid][kind] = lp
            if i % 250 == 0 or i == len(tasks):
                print(f"  [dl] {i}/{len(tasks)} ({time.monotonic()-t0:.1f}s)", flush=True)
    for cid in range(1, 101):
        paths[cid]["oct"] = [oct_tmp[cid][s] for s in sorted(oct_tmp[cid].keys())]
    return gt_df, paths


def map_gamma_mask(arr: np.ndarray) -> np.ndarray:
    """GAMMA convention: 255=background, 128=optic disc ring, 0=optic cup."""
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    out = np.zeros_like(arr, dtype=np.int64)
    if float(np.median(border)) >= 200:
        out[(arr >= 64) & (arr < 200)] = 1
        out[arr < 64] = 2
    else:
        out[(arr >= 64) & (arr < 200)] = 1
        out[arr >= 200] = 2
    return out


class GAMMADataset(Dataset):
    def __init__(self, case_ids: List[int], grade_map: Dict[int, int], paths: Dict[int, Dict], augment: bool = False):
        self.case_ids = case_ids
        self.grade_map = grade_map
        self.paths = paths
        self.augment = augment
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self._cache = {}
        for cid in case_ids:
            f_im = Image.open(paths[cid]["fundus"]).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            m_arr = map_gamma_mask(np.asarray(Image.open(paths[cid]["mask"]).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)))
            o_ims = [Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR) for p in paths[cid]["oct"]]
            self._cache[cid] = (f_im, m_arr, o_ims)

    def __len__(self) -> int:
        return len(self.case_ids)

    def _norm(self, im: Image.Image) -> torch.Tensor:
        return (TF.to_tensor(im) - self.mean) / self.std

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cid = self.case_ids[idx]
        f_im, m_arr, o_ims = self._cache[cid]
        if self.augment:
            if random.random() < 0.5:
                f_im = TF.hflip(f_im)
                m_arr = np.ascontiguousarray(np.fliplr(m_arr))
                o_ims = [TF.hflip(o) for o in o_ims]
            if random.random() < 0.5:
                f_im = TF.adjust_brightness(f_im, random.uniform(0.85, 1.15))
                f_im = TF.adjust_contrast(f_im, random.uniform(0.85, 1.15))
        return {
            "fundus": self._norm(f_im),
            "oct": torch.stack([self._norm(o) for o in o_ims], dim=0),
            "seg_mask": torch.from_numpy(m_arr).long(),
            "label": torch.tensor(self.grade_map[cid], dtype=torch.long),
            "case_id": cid,
        }


def save_outputs(history: List[Dict], sample_img: np.ndarray, sample_gt: np.ndarray, sample_pred: np.ndarray, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ep = [h["epoch"] for h in history]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        axes[0].plot(ep, [h["train_loss"] for h in history], label="Train Loss")
        axes[0].set_title("GAMMA v3 (T4 + UNet Skips): Loss")
        axes[1].plot(ep, [h["val_macro_f1"] for h in history], label="Val Macro-F1")
        axes[1].plot(ep, [h["val_auroc"] for h in history], label="Val AUROC")
        axes[1].set_title("Val Classification")
        axes[2].plot(ep, [h["val_disc_dice"] for h in history], label="Val Disc Dice")
        axes[2].plot(ep, [h["val_cup_dice"] for h in history], label="Val Cup Dice")
        axes[2].plot(ep, [h["val_ece"] for h in history], label="Val ECE")
        axes[2].set_title("Val Dice & ECE")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "upper_bound_gamma_curves.png", dpi=150)
        plt.close(fig)

        fig2, ax2 = plt.subplots(1, 3, figsize=(12, 4))
        ax2[0].imshow(sample_img)
        ax2[0].set_title("Test Fundus Sample")
        ax2[1].imshow(sample_gt, vmin=0, vmax=2, cmap="viridis")
        ax2[1].set_title("GT Mask (0=bg,1=disc,2=cup)")
        ax2[2].imshow(sample_pred, vmin=0, vmax=2, cmap="viridis")
        ax2[2].set_title("Predicted Mask (UNet+FiLM)")
        for a in ax2:
            a.axis("off")
        fig2.tight_layout()
        fig2.savefig(out_dir / "gamma_seg_sample.png", dpi=150)
        plt.close(fig2)
    except Exception as exc:
        print(f"[plot] warning: {exc}", flush=True)


def main() -> None:
    t0 = time.monotonic()
    set_seed(SEED)
    out_dir = get_out_dir()
    cache_dir = Path("/tmp/gamma_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[GAMMA v3 T4] Device={device} | AMP={use_amp} | UNet skip decoder | img={IMG_SIZE} | slices={len(OCT_SLICE_INDICES)}", flush=True)

    s_tr, s_va, s_te = set(GAMMA_SPLITS["train"]), set(GAMMA_SPLITS["val"]), set(GAMMA_SPLITS["test"])
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te)

    gt_df, paths = download_gamma_subset(cache_dir)
    grade_map = {int(r["data"]): int(r["glaucoma_grade"]) for _, r in gt_df.iterrows()}

    train_ds = GAMMADataset(GAMMA_SPLITS["train"], grade_map, paths, augment=True)
    val_ds = GAMMADataset(GAMMA_SPLITS["val"], grade_map, paths, augment=False)
    test_ds = GAMMADataset(GAMMA_SPLITS["test"], grade_map, paths, augment=False)

    # Verify exact pixel class proportions across train masks (confirms class 2 == tiny Optic Cup)
    counts = np.zeros(3, dtype=np.int64)
    for cid in GAMMA_SPLITS["train"]:
        _, m, _ = train_ds._cache[cid]
        for c in range(3):
            counts[c] += int((m == c).sum())
    px_fracs = {str(c): round(100.0 * counts[c] / counts.sum(), 3) for c in range(3)}
    print(f"[GAMMA v3] Train mask pixel % -> {px_fracs} (0=bg, 1=disc_ring, 2=cup)", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=use_amp)

    model = DualBranchOphthalmicNet(num_classes=3, embed_dim=256, dropout=0.3, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ce_w = torch.tensor(CE_CLASS_WEIGHTS, dtype=torch.float32, device=device)
    dice_w = torch.tensor(DICE_CLASS_WEIGHTS, dtype=torch.float32, device=device)

    @torch.no_grad()
    def evaluate(loader: DataLoader):
        model.eval()
        gp, fp, op, ys, sls, sms = [], [], [], [], [], []
        for batch in loader:
            fx = batch["fundus"].to(device, non_blocking=True)
            ox = batch["oct"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(fx, ox)
            gp.append(torch.softmax(out["global_logits"].float(), dim=-1).cpu().numpy())
            fp.append(torch.softmax(out["fundus_logits"].float(), dim=-1).cpu().numpy())
            op.append(torch.softmax(out["oct_logits"].float(), dim=-1).cpu().numpy())
            ys.append(batch["label"].numpy())
            sls.append(out["seg_logits"].float().cpu().numpy())
            sms.append(batch["seg_mask"].numpy())
        ya = np.concatenate(ys)
        gm = compute_classification_metrics(np.concatenate(gp), ya, 3)
        fm = compute_classification_metrics(np.concatenate(fp), ya, 3)
        om = compute_classification_metrics(np.concatenate(op), ya, 3)
        sl_arr, sm_arr = np.concatenate(sls), np.concatenate(sms)
        dm = compute_disc_cup_dice(sl_arr, sm_arr)
        return {**gm, **dm, "fundus_aux_macro_f1": fm["macro_f1"], "oct_aux_macro_f1": om["macro_f1"]}, sl_arr, sm_arr

    best_key = (-1.0, -1.0)
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        tot_loss = 0.0
        for batch in train_loader:
            fx = batch["fundus"].to(device, non_blocking=True)
            ox = batch["oct"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            sm = batch["seg_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(fx, ox)
                lg = F.cross_entropy(out["global_logits"], y)
                lu = 0.5 * (F.cross_entropy(out["fundus_logits"], y) + F.cross_entropy(out["oct_logits"], y))
                l_ce = F.cross_entropy(out["seg_logits"], sm, weight=ce_w)
                l_dice = weighted_soft_dice_loss(out["seg_logits"], sm, dice_w, 3)
                loss = lg + LAMBDA_UNIMODAL * lu + LAMBDA_DENSE * (l_ce + l_dice)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            tot_loss += float(loss.item())
        scheduler.step()
        vm, _, _ = evaluate(val_loader)
        avg = tot_loss / max(len(train_loader), 1)
        history.append({"epoch": ep, "train_loss": avg, **{f"val_{k}": v for k, v in vm.items()}})
        print(
            f"[Ep {ep:02d}/{EPOCHS}] loss={avg:.4f} | val_F1={vm['macro_f1']:.4f} val_AUROC={vm['auroc']:.4f} "
            f"val_ECE={vm['ece']:.4f} | discDice={vm['disc_dice']:.4f} cupDice={vm['cup_dice']:.4f}",
            flush=True,
        )
        # Joint checkpoint selection prioritizing Disc/Cup segmentation + Macro-F1
        key = (vm["macro_f1"] + 0.5 * vm["mean_disc_cup_dice"], vm["cup_dice"])
        if key >= best_key:
            best_key = key
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_m, _, _ = evaluate(val_loader)
    test_m, test_sl, test_sm = evaluate(test_loader)

    # Save visual overlay on first test case
    sample_cid = GAMMA_SPLITS["test"][0]
    sample_img = np.asarray(test_ds._cache[sample_cid][0])
    save_outputs(history, sample_img, test_sm[0], test_sl[0].argmax(axis=0), out_dir)
    torch.save(best_state, out_dir / "upper_bound_gamma.pt")

    result = {
        "dataset": "GAMMA (ctmedtech/GAMMA)",
        "version": "v3_t4_unet_skips_weighted_dice_ce",
        "device": str(device),
        "mixed_precision_fp16": use_amp,
        "img_size": IMG_SIZE,
        "oct_slice_indices": OCT_SLICE_INDICES,
        "epochs": EPOCHS,
        "best_epoch": best_ep,
        "ce_class_weights": CE_CLASS_WEIGHTS,
        "dice_class_weights": DICE_CLASS_WEIGHTS,
        "train_mask_pixel_pct": px_fracs,
        "split_counts": {k: len(v) for k, v in GAMMA_SPLITS.items()},
        "val_metrics": val_m,
        "test_metrics": test_m,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "history": history,
    }
    (out_dir / "upper_bound_gamma.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[GAMMA v3 COMPLETE] best_ep={best_ep} | elapsed={result['elapsed_seconds']}s", flush=True)
    print(f"  VAL : {val_m}", flush=True)
    print(f"  TEST: {test_m}", flush=True)


if __name__ == "__main__":
    main()
