#!/usr/bin/env python3
"""
Dual-Branch Upper-Bound Baseline Trainer (100% of global + dense labels).

Logs ceiling Macro-F1, AUROC, ECE (and segmentation Dice for GAMMA) to
outputs/upper_bound_<dataset>.json and saves best checkpoint to outputs/.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from active_learning.metrics import compute_classification_metrics, compute_multiclass_dice
from models.backbone import DualBranchOphthalmicNet
from utils.data import ManifestOphthalmicDataset


def train_upper_bound(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest_df = pd.read_csv(args.manifest)
    uniq_labels = sorted(manifest_df[args.label_col].dropna().unique().tolist())
    label_map = {v: i for i, v in enumerate(uniq_labels)}
    num_classes = len(label_map)
    biomarker_cols = [c.strip() for c in args.biomarker_cols.split(",") if c.strip()] if args.biomarker_cols else []

    train_ds = ManifestOphthalmicDataset(
        manifest_df, "train", args.fundus_col, args.oct_col, args.label_col,
        biomarker_cols=biomarker_cols, mask_col=args.mask_col,
        image_root=Path(args.image_root) if args.image_root else None,
        img_size=(args.img_size, args.img_size), label_map=label_map,
    )
    val_ds = ManifestOphthalmicDataset(
        manifest_df, "val", args.fundus_col, args.oct_col, args.label_col,
        biomarker_cols=biomarker_cols, mask_col=args.mask_col,
        image_root=Path(args.image_root) if args.image_root else None,
        img_size=(args.img_size, args.img_size), label_map=label_map,
    )
    test_ds = ManifestOphthalmicDataset(
        manifest_df, "test", args.fundus_col, args.oct_col, args.label_col,
        biomarker_cols=biomarker_cols, mask_col=args.mask_col,
        image_root=Path(args.image_root) if args.image_root else None,
        img_size=(args.img_size, args.img_size), label_map=label_map,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = DualBranchOphthalmicNet(
        num_classes=num_classes,
        dense_mode=args.dense_mode,
        num_biomarkers=len(biomarker_cols) or 16,
        fundus_backbone=args.backbone,
        oct_backbone=args.backbone,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    @torch.no_grad()
    def evaluate(loader: DataLoader):
        model.eval()
        probs_all, y_all = [], []
        dice_vals = []
        for batch in loader:
            fx = batch["fundus"].to(device)
            ox = batch["oct"].to(device)
            out = model(fx, ox)
            probs_all.append(torch.softmax(out["global_logits"], dim=-1).cpu().numpy())
            y_all.append(batch["label"].numpy())
            if args.dense_mode == "segmentation" and "seg_mask" in batch:
                d = compute_multiclass_dice(
                    out["seg_logits"].cpu().numpy(), batch["seg_mask"].numpy()
                )
                dice_vals.append(d["mean_dice"])
        metrics = compute_classification_metrics(
            np.concatenate(probs_all, axis=0),
            np.concatenate(y_all, axis=0),
            num_classes=num_classes,
        )
        if dice_vals:
            metrics["mean_dice"] = float(np.nanmean(dice_vals))
        return metrics

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            fx = batch["fundus"].to(device)
            ox = batch["oct"].to(device)
            y = batch["label"].to(device).long()

            optimizer.zero_grad()
            out = model(fx, ox)
            loss_g = F.cross_entropy(out["global_logits"], y)
            loss_u = 0.5 * (
                F.cross_entropy(out["fundus_logits"], y) + F.cross_entropy(out["oct_logits"], y)
            )
            loss_d = loss_g.new_tensor(0.0)
            if args.dense_mode == "biomarkers" and "dense_target" in batch:
                dt = batch["dense_target"].to(device).float()
                valid = ~torch.isnan(dt)
                if torch.any(valid):
                    loss_d = F.binary_cross_entropy_with_logits(out["dense_logits"][valid], dt[valid])
            elif args.dense_mode == "segmentation" and "seg_mask" in batch:
                sm = batch["seg_mask"].to(device).long()
                loss_d = F.cross_entropy(out["seg_logits"], sm)

            loss = loss_g + args.lambda_unimodal * loss_u + args.lambda_dense * loss_d
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        val_m = evaluate(val_loader)
        history.append({"epoch": epoch, "train_loss": total_loss / max(len(train_loader), 1), **val_m})
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] loss={total_loss/max(len(train_loader),1):.4f} "
            f"val_f1={val_m['macro_f1']:.4f} val_auroc={val_m['auroc']:.4f} val_ece={val_m['ece']:.4f}",
            flush=True,
        )
        if val_m["macro_f1"] >= best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_m = evaluate(test_loader)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"upper_bound_{args.dataset_name}.pt"
    torch.save(best_state, ckpt_path)

    results = {
        "dataset": args.dataset_name,
        "seed": args.seed,
        "num_classes": num_classes,
        "best_val_macro_f1": best_f1,
        "test_metrics": test_m,
        "history": history,
    }
    res_path = out_dir / f"upper_bound_{args.dataset_name}.json"
    res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[UpperBound] Test ceiling metrics: {test_m} -> saved to {res_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-name", default="olives")
    p.add_argument("--manifest", required=True)
    p.add_argument("--image-root", default="")
    p.add_argument("--fundus-col", default="fundus_path")
    p.add_argument("--oct-col", default="oct_path")
    p.add_argument("--label-col", default="Disease Label")
    p.add_argument("--biomarker-cols", default="")
    p.add_argument("--mask-col", default=None)
    p.add_argument("--dense-mode", choices=["biomarkers", "segmentation"], default="biomarkers")
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--embed-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda-unimodal", type=float, default=0.3)
    p.add_argument("--lambda-dense", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--output-dir", default="./outputs")
    return p.parse_args()


if __name__ == "__main__":
    train_upper_bound(parse_args())
