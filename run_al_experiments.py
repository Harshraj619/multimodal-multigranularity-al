#!/usr/bin/env python3
"""
3-Seed Cost-Aware Multi-Granularity Active Learning Benchmark Runner.

Compares:
  1. random_cheap
  2. random_exp
  3. single_tier_uncertainty
  4. cost_aware_jsd (proposed)

Reports mean +/- std of AUBC (Macro-F1, AUROC) and ECE across seeds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from active_learning.trainer import ALConfig, MultiGranularityALTrainer
from models.backbone import DualBranchOphthalmicNet
from utils.data import ManifestOphthalmicDataset


def run_benchmark(args: argparse.Namespace) -> None:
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

    def model_fn():
        return DualBranchOphthalmicNet(
            num_classes=num_classes,
            dense_mode=args.dense_mode,
            num_biomarkers=len(biomarker_cols) or 16,
            fundus_backbone=args.backbone,
            oct_backbone=args.backbone,
            embed_dim=args.embed_dim,
            dropout=args.dropout,
            pretrained=not args.no_pretrained,
        )

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_runs: List[Dict] = []
    agg: Dict[str, Dict] = {}

    for strat in strategies:
        strat_runs = []
        for seed in seeds:
            cfg = ALConfig(
                seed=seed,
                strategy=strat,
                seed_fraction=args.seed_fraction,
                c_cheap=args.c_cheap,
                c_exp=args.c_exp,
                alpha=args.alpha,
                mc_passes=args.mc_passes,
                num_rounds=args.num_rounds,
                epochs_per_round=args.epochs_per_round,
                batch_size=args.batch_size,
                lr=args.lr,
                lambda_consistency=args.lambda_consistency,
            )
            print(f"\n[AL] Running strategy={strat} seed={seed} c_exp={args.c_exp}", flush=True)
            trainer = MultiGranularityALTrainer(
                model_fn=model_fn,
                train_ds=train_ds,
                val_ds=val_ds,
                test_ds=test_ds,
                num_classes=num_classes,
                dense_mode=args.dense_mode,
                cfg=cfg,
            )
            res = trainer.run()
            strat_runs.append(res)
            all_runs.append(res)
            print(
                f"[AL] Done {strat} (seed={seed}): "
                f"AUBC_F1={res['aubc_macro_f1']:.4f} AUBC_AUROC={res['aubc_auroc']:.4f} "
                f"Mean_ECE={res['mean_ece']:.4f}",
                flush=True,
            )

        agg[strat] = {
            "aubc_macro_f1_mean": float(np.nanmean([r["aubc_macro_f1"] for r in strat_runs])),
            "aubc_macro_f1_std": float(np.nanstd([r["aubc_macro_f1"] for r in strat_runs])),
            "aubc_auroc_mean": float(np.nanmean([r["aubc_auroc"] for r in strat_runs])),
            "aubc_auroc_std": float(np.nanstd([r["aubc_auroc"] for r in strat_runs])),
            "mean_ece_mean": float(np.nanmean([r["mean_ece"] for r in strat_runs])),
            "mean_ece_std": float(np.nanstd([r["mean_ece"] for r in strat_runs])),
        }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"al_benchmark_{args.dataset_name}_cexp{int(args.c_exp)}.json"
    out_file.write_text(json.dumps({"aggregate": agg, "runs": all_runs}, indent=2), encoding="utf-8")
    print(f"\n[AL] Saved full benchmark results to {out_file}", flush=True)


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
    p.add_argument("--strategies", default="random_cheap,random_exp,single_tier_uncertainty,cost_aware_jsd")
    p.add_argument("--seeds", default="42,123,2026")
    p.add_argument("--seed-fraction", type=float, default=0.05)
    p.add_argument("--c-cheap", type=float, default=1.0)
    p.add_argument("--c-exp", type=float, default=5.0)
    p.add_argument("--alpha", type=float, default=5.0)
    p.add_argument("--mc-passes", type=int, default=10)
    p.add_argument("--num-rounds", type=int, default=10)
    p.add_argument("--epochs-per-round", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-consistency", type=float, default=0.25)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--output-dir", default="./outputs")
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
