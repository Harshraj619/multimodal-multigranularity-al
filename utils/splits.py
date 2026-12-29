"""Patient-safe StratifiedGroupKFold 70/15/15 split utilities."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def verify_zero_leakage(split_df: pd.DataFrame, group_col: str) -> Dict[str, Any]:
    """Assert zero patient/group overlap across train, val, and test splits."""
    sets = {
        s: set(split_df.loc[split_df["split"] == s, group_col].astype(str))
        for s in ("train", "val", "test")
    }
    ov_tv = len(sets["train"] & sets["val"])
    ov_tt = len(sets["train"] & sets["test"])
    ov_vt = len(sets["val"] & sets["test"])
    if ov_tv or ov_tt or ov_vt:
        raise AssertionError(
            f"Patient leakage detected! train∩val={ov_tv}, train∩test={ov_tt}, val∩test={ov_vt}"
        )
    return {
        "train_val_overlap": ov_tv,
        "train_test_overlap": ov_tt,
        "val_test_overlap": ov_vt,
        "zero_leakage_verified": True,
    }


def make_patient_safe_splits(
    df: pd.DataFrame,
    group_col: str,
    stratify_col: Optional[str] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Create strict patient-level stratified Train/Val/Test (~70/15/15) splits
    using two-stage StratifiedGroupKFold.
    """
    work = df.copy().reset_index(drop=True)
    groups = work[group_col].fillna("__MISSING_GROUP__").astype(str)
    missing_mask = groups == "__MISSING_GROUP__"
    n_missing = int(missing_mask.sum())
    if n_missing > 0:
        groups.loc[missing_mask] = [f"__UNGROUPED_{i}__" for i in range(n_missing)]

    if stratify_col and stratify_col in work.columns:
        y = work[stratify_col].fillna("__MISSING__").astype(str)
    else:
        y = pd.Series(["__ALL__"] * len(work), index=work.index)

    class_groups = (
        pd.DataFrame({"y": y, "g": groups}).groupby("y")["g"].nunique().to_dict()
    )
    min_g = min(class_groups.values()) if class_groups else 0

    if min_g >= 20:
        n1, k1, n2, k2 = 20, 3, 17, 3
        strategy = "StratifiedGroupKFold_2stage_20_17"
    elif min_g >= 7:
        n1, k1, n2, k2 = 7, 1, 6, 1
        strategy = "StratifiedGroupKFold_2stage_7_6"
    elif min_g >= 5:
        n1, k1, n2, k2 = 5, 1, 4, 1
        strategy = "StratifiedGroupKFold_2stage_5_4"
    else:
        rare = {c for c, cnt in class_groups.items() if cnt < 5}
        y_col = y.where(~y.isin(rare), other="__RARE__")
        rare_g = pd.DataFrame({"y": y_col, "g": groups}).groupby("y")["g"].nunique().min()
        if rare_g >= 5 and y_col.nunique() >= 2:
            y = y_col
            n1, k1, n2, k2 = 5, 1, 4, 1
            strategy = "StratifiedGroupKFold_2stage_5_4_collapsed_rare"
        else:
            rng = np.random.RandomState(seed)
            uniq_g = np.array(sorted(groups.unique()))
            rng.shuffle(uniq_g)
            n_test = max(1, int(round(0.15 * len(uniq_g))))
            n_val = max(1, int(round(0.15 * len(uniq_g))))
            test_g = set(uniq_g[:n_test])
            val_g = set(uniq_g[n_test : n_test + n_val])
            work["split"] = np.where(
                groups.isin(test_g), "test", np.where(groups.isin(val_g), "val", "train")
            )
            work["__group_key__"] = groups
            leak = verify_zero_leakage(work, "__group_key__")
            return work.drop(columns=["__group_key__"]), {
                "strategy": "GroupShuffle_fallback_70_15_15",
                "seed": seed,
                "missing_group_rows_synthesized": n_missing,
                "leakage_check": leak,
            }

    sgkf1 = StratifiedGroupKFold(n_splits=n1, shuffle=True, random_state=seed)
    folds1 = list(sgkf1.split(work, y, groups))
    test_idx = np.concatenate([folds1[i][1] for i in range(k1)])
    tv_mask = np.ones(len(work), dtype=bool)
    tv_mask[test_idx] = False
    tv_idx = np.where(tv_mask)[0]

    sgkf2 = StratifiedGroupKFold(n_splits=n2, shuffle=True, random_state=seed + 1)
    folds2 = list(sgkf2.split(work.iloc[tv_idx], y.iloc[tv_idx], groups.iloc[tv_idx]))
    val_idx = tv_idx[np.concatenate([folds2[i][1] for i in range(k2)])]

    splits = np.full(len(work), "train", dtype=object)
    splits[val_idx] = "val"
    splits[test_idx] = "test"
    work["split"] = splits
    work["__group_key__"] = groups
    leak = verify_zero_leakage(work, "__group_key__")
    work = work.drop(columns=["__group_key__"])

    return work, {
        "strategy": strategy,
        "seed": seed,
        "missing_group_rows_synthesized": n_missing,
        "leakage_check": leak,
    }
