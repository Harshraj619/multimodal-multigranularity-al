#!/usr/bin/env python3
"""
Fast, self-contained EDA & Patient-Safe Stratified Split Generator (v4) for:
  1. OLIVES (gOLIVES/OLIVES_Dataset on Hugging Face)
  2. GAMMA  (ctmedtech/GAMMA on Hugging Face, or attached Kaggle mirror in /kaggle/input)

Key design choices for speed & reliability on Kaggle:
  - Uses Hugging Face Datasets Server API (/size, /splits, /parquet, /first-rows, /statistics)
    and HF Tree API (/api/datasets/.../tree/main) instead of slow files_metadata scans.
  - Uses a strict timeout-bounded HTTP Range seekable file for PyArrow parquet reads,
    reading ONLY non-image tabular columns (never hangs inside fsspec/HfFileSystem).
  - Builds strict patient-level StratifiedGroupKFold 70/15/15 splits with explicit
    zero-leakage assertions.
  - Targets OLIVES `disease_classification` as the primary split (contains Disease Label,
    BCVA, CST, Scan (n/49), Patient_ID, Eye_ID, and all 16 binary OCT biomarkers).
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def ensure_packages(packages: Dict[str, str]) -> None:
    missing = []
    for mod_name, pip_name in packages.items():
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pip_name)
    if missing:
        print(f"[setup] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


ensure_packages(
    {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "pyarrow": "pyarrow",
        "openpyxl": "openpyxl",
        "requests": "requests",
        "huggingface_hub": "huggingface_hub",
        "matplotlib": "matplotlib",
        "duckdb": "duckdb",
    }
)

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
OLIVES_REPO = "gOLIVES/OLIVES_Dataset"
GAMMA_REPO = "ctmedtech/GAMMA"
HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
HF_API_BASE = "https://huggingface.co/api/datasets"

KNOWN_OLIVES_BIOMARKERS = [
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


def get_output_dir() -> Path:
    out = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
    out.mkdir(parents=True, exist_ok=True)
    return out


def make_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (np.isnan(obj) or np.isinf(obj)) else obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]
    return str(obj)


def normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def find_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    norm_map = {normalize_col(c): c for c in columns}
    for cand in candidates:
        nc = normalize_col(cand)
        if nc in norm_map:
            return norm_map[nc]
    for cand in candidates:
        nc = normalize_col(cand)
        for k, orig in norm_map.items():
            if nc in k:
                return orig
    return None


def http_get_json(url: str, params: Optional[Dict[str, Any]] = None, timeout: int = 20) -> Any:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def hf_server_get(endpoint: str, params: Dict[str, Any], timeout: int = 20) -> Dict[str, Any]:
    try:
        return http_get_json(f"{HF_DATASETS_SERVER}/{endpoint}", params=params, timeout=timeout)
    except Exception as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}


def hf_tree_list(repo_id: str, subdir: str = "", timeout: int = 20, max_items: int = 5000) -> List[Dict[str, Any]]:
    """Fast HF tree listing with Link-header pagination cap."""
    path_suffix = f"/{subdir.strip('/')}" if subdir.strip("/") else ""
    url = f"{HF_API_BASE}/{repo_id}/tree/main{path_suffix}"
    items: List[Dict[str, Any]] = []
    next_url: Optional[str] = url
    while next_url and len(items) < max_items:
        r = requests.get(next_url, timeout=timeout)
        if r.status_code != 200:
            break
        batch = r.json()
        if not isinstance(batch, list) or not batch:
            break
        items.extend(batch)
        link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        next_url = m.group(1) if m else None
    return items[:max_items]


class HttpRangeFile(io.RawIOBase):
    """
    Minimal timeout-bounded seekable HTTP Range reader for PyArrow ParquetFile.
    Avoids fsspec/HfFileSystem stalls and skips downloading image byte columns!
    """

    def __init__(self, url: str, total_size: int, timeout: Tuple[int, int] = (10, 25)):
        self.url = url
        self.total_size = int(total_size)
        self.timeout = timeout
        self.pos = 0
        self.session = requests.Session()
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + offset)
        elif whence == io.SEEK_END:
            self.pos = max(0, self.total_size + offset)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.total_size:
            return b""
        if size is None or size < 0:
            end = self.total_size - 1
        else:
            if size == 0:
                return b""
            end = min(self.total_size - 1, self.pos + size - 1)
        headers = {"Range": f"bytes={self.pos}-{end}"}
        resp = self.session.get(self.url, headers=headers, timeout=self.timeout, allow_redirects=True)
        if resp.status_code not in (200, 206):
            raise IOError(f"HTTP {resp.status_code} for range {self.pos}-{end} on {self.url}")
        data = resp.content
        if resp.status_code == 200 and len(data) > (end - self.pos + 1):
            data = data[self.pos : end + 1]
        self.pos += len(data)
        self.bytes_fetched += len(data)
        return data

    def readall(self) -> bytes:
        return self.read(-1)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self.session.close()
        super().close()


def is_binary_or_image_type(arrow_type: pa.DataType) -> bool:
    if pa.types.is_binary(arrow_type) or pa.types.is_large_binary(arrow_type):
        return True
    if pa.types.is_struct(arrow_type):
        fnames = {f.name.lower() for f in arrow_type}
        if "bytes" in fnames and "path" in fnames:
            return True
    return False


def read_parquet_tabular_from_urls(
    parquet_entries: List[Dict[str, Any]],
    max_workers: int = 8,
    max_seconds: int = 180,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Use DuckDB C++ httpfs with native range-request coalescing to read ONLY
    non-image tabular columns from remote Hugging Face parquet shards cleanly and fast.
    """
    t0 = time.monotonic()
    # Group by (config, split) so __hf_split__ is preserved cleanly
    by_split: Dict[str, List[str]] = {}
    for e in parquet_entries:
        sp = str(e.get("split", "train"))
        by_split.setdefault(sp, []).append(e["url"])

    con = duckdb.connect()
    con.execute("SET threads=8;")
    con.execute("SET http_timeout=30;")
    con.execute("SET http_retries=3;")
    try:
        con.execute("INSTALL httpfs; LOAD httpfs;")
    except Exception:
        con.execute("LOAD httpfs;")

    dfs: List[pd.DataFrame] = []
    schema_all: Dict[str, str] = {}
    img_cols_all: List[str] = []
    errors: List[str] = []

    for sp_name, urls in sorted(by_split.items()):
        if time.monotonic() - t0 > max_seconds:
            errors.append(f"Wall-clock cap {max_seconds}s reached before split '{sp_name}'")
            break
        try:
            # Resolve schema from just the first shard
            u0 = urls[0].replace("'", "''")
            desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{u0}')").fetchall()
            tab_cols = []
            for row in desc:
                cname, ctype = str(row[0]), str(row[1])
                schema_all[cname] = ctype
                ct_up = ctype.upper()
                if "BLOB" in ct_up or ("BYTES" in ct_up and "PATH" in ct_up):
                    if cname not in img_cols_all:
                        img_cols_all.append(cname)
                else:
                    tab_cols.append(cname)
            print(
                f"  [duckdb] split='{sp_name}' shards={len(urls)} tab_cols={len(tab_cols)} "
                f"skip_img_cols={img_cols_all}",
                flush=True,
            )
            if not tab_cols:
                continue
            cols_sql = ", ".join('"' + c.replace('"', '""') + '"' for c in tab_cols)
            # Chunk in groups of 10 URLs so progress prints clearly & memory stays tiny
            chunk_size = 10
            for idx in range(0, len(urls), chunk_size):
                if time.monotonic() - t0 > max_seconds:
                    errors.append(f"Wall-clock cap {max_seconds}s reached in split '{sp_name}' at shard {idx}")
                    break
                batch = urls[idx : idx + chunk_size]
                url_list_sql = "[" + ", ".join("'" + u.replace("'", "''") + "'" for u in batch) + "]"
                df_part = con.execute(
                    f"SELECT {cols_sql} FROM read_parquet({url_list_sql})"
                ).df()
                df_part["__hf_split__"] = sp_name
                dfs.append(df_part)
                print(
                    f"  [duckdb] split='{sp_name}' {min(idx+chunk_size, len(urls))}/{len(urls)} shards | "
                    f"rows_batch={len(df_part)} | elapsed={time.monotonic()-t0:.1f}s",
                    flush=True,
                )
        except Exception as exc:
            errors.append(f"split '{sp_name}': {type(exc).__name__}: {exc}")

    con.close()
    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return df, {
        "reader": "duckdb_httpfs",
        "schema_columns": schema_all,
        "image_or_binary_columns": img_cols_all,
        "shards_total": len(parquet_entries),
        "rows_read": int(len(df)),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "errors": errors[:20],
    }


def summarize_dataframe(df: pd.DataFrame, max_cat: int = 20) -> Dict[str, Any]:
    n_rows = len(df)
    missing: Dict[str, Any] = {}
    stats: Dict[str, Any] = {}
    for col in df.columns:
        if col.startswith("__"):
            continue
        ser = df[col]
        nm = int(ser.isna().sum())
        missing[col] = {"count": nm, "pct": round(100.0 * nm / max(n_rows, 1), 2)}
        nu = int(ser.nunique(dropna=True))
        ci: Dict[str, Any] = {"dtype": str(ser.dtype), "nunique": nu}
        if pd.api.types.is_numeric_dtype(ser):
            nn = ser.dropna()
            if len(nn) > 0:
                ci["min"] = float(nn.min())
                ci["max"] = float(nn.max())
                ci["mean"] = round(float(nn.mean()), 4)
                ci["std"] = round(float(nn.std()), 4)
                ci["median"] = float(nn.median())
            if 0 < nu <= max_cat:
                ci["value_counts"] = {str(k): int(v) for k, v in ser.value_counts(dropna=True).sort_index().items()}
        elif 0 < nu <= max_cat:
            ci["value_counts"] = {str(k): int(v) for k, v in ser.value_counts(dropna=True).items()}
        stats[col] = ci
    return {
        "num_rows": int(n_rows),
        "num_columns": int(len([c for c in df.columns if not c.startswith("__")])),
        "columns": [c for c in df.columns if not c.startswith("__")],
        "missing_values": missing,
        "column_stats": stats,
    }


def make_patient_safe_splits(
    df: pd.DataFrame,
    group_col: str,
    stratify_col: Optional[str] = None,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    work = df.copy().reset_index(drop=False).rename(columns={"index": "orig_row_idx"})
    groups = work[group_col].fillna("__MISSING_GROUP__").astype(str)
    miss_mask = groups == "__MISSING_GROUP__"
    n_miss = int(miss_mask.sum())
    if n_miss > 0:
        groups.loc[miss_mask] = [f"__UNGROUPED_{i}__" for i in range(n_miss)]

    if stratify_col and stratify_col in work.columns:
        y = work[stratify_col].fillna("__MISSING__").astype(str)
    else:
        y = pd.Series(["__ALL__"] * len(work), index=work.index)

    # Check group counts per class for clean 70/15/15 split
    cg = pd.DataFrame({"y": y, "g": groups}).groupby("y")["g"].nunique().to_dict()
    min_g = min(cg.values()) if cg else 0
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
        rare = {c for c, cnt in cg.items() if cnt < 5}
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
            work["__strat_key__"] = y
            return work, _verify_splits(work, "__group_key__", "__strat_key__", "GroupShuffle_70_15_15", n_miss)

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
    work["__strat_key__"] = y
    return work, _verify_splits(work, "__group_key__", "__strat_key__", strategy, n_miss)


def _verify_splits(
    df: pd.DataFrame, group_col: str, strat_col: str, strategy: str, n_miss: int
) -> Dict[str, Any]:
    sets = {s: set(df.loc[df["split"] == s, group_col].astype(str)) for s in ("train", "val", "test")}
    ov_tv = len(sets["train"] & sets["val"])
    ov_tt = len(sets["train"] & sets["test"])
    ov_vt = len(sets["val"] & sets["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, (
        f"PATIENT LEAKAGE DETECTED! tv={ov_tv}, tt={ov_tt}, vt={ov_vt}"
    )
    n_tot = len(df)
    split_stats = {}
    for s in ("train", "val", "test"):
        sub = df[df["split"] == s]
        split_stats[s] = {
            "num_samples": int(len(sub)),
            "sample_pct": round(100.0 * len(sub) / max(n_tot, 1), 2),
            "num_patients": int(sub[group_col].nunique()),
            "class_distribution": {
                str(k): int(v) for k, v in sub[strat_col].value_counts(dropna=False).sort_index().items()
            },
        }
    return {
        "strategy": strategy,
        "seed": SEED,
        "missing_group_rows_synthesized": n_miss,
        "leakage_check": {
            "train_val_overlap": ov_tv,
            "train_test_overlap": ov_tt,
            "val_test_overlap": ov_vt,
            "zero_leakage_verified": True,
        },
        "splits": split_stats,
    }


def make_olives_plot(df: pd.DataFrame, bm_cols: List[str], disease_col: Optional[str], out_path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_panels = (1 if disease_col and disease_col in df.columns else 0) + (1 if bm_cols else 0)
        if n_panels == 0:
            return False
        fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5.5), squeeze=False)
        ax_i = 0
        if disease_col and disease_col in df.columns:
            ax = axes[0, ax_i]
            vc = df[disease_col].value_counts(dropna=False).sort_index()
            ax.bar([str(x) for x in vc.index], vc.values, color="#2b6cb0")
            ax.set_title("OLIVES Disease Label Distribution")
            ax.set_xlabel("Disease Label (0=DR/DME class)")
            ax.set_ylabel("OCT Scans")
            ax_i += 1
        if bm_cols:
            ax = axes[0, ax_i]
            rates, labels = [], []
            for c in bm_cols:
                ser = pd.to_numeric(df[c], errors="coerce").dropna()
                if len(ser) > 0:
                    rates.append(100.0 * float((ser > 0).mean()))
                    labels.append(c[:30])
            if rates:
                order = np.argsort(rates)
                ax.barh([labels[i] for i in order], [rates[i] for i in order], color="#38a169")
                ax.set_title("OLIVES 16 Biomarkers Positive Rate (%)")
                ax.set_xlabel("Positive Rate among Labeled Visits (%)")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return True
    except Exception:
        return False


def make_gamma_plot(df: pd.DataFrame, grade_col: Optional[str], out_path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not grade_col or grade_col not in df.columns:
            return False
        fig, ax = plt.subplots(figsize=(6, 4.5))
        vc = df[grade_col].value_counts(dropna=False).sort_index()
        ax.bar([str(x) for x in vc.index], vc.values, color="#d69e2e")
        ax.set_title("GAMMA Glaucoma Grade Distribution")
        ax.set_xlabel("Grade (0=Normal, 1=Early, 2=Moderate/Advanced)")
        ax.set_ylabel("Samples")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return True
    except Exception:
        return False


def process_olives(output_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print(f"[OLIVES] Inspecting {OLIVES_REPO}", flush=True)
    print("=" * 72, flush=True)

    size_info = hf_server_get("size", {"dataset": OLIVES_REPO}, timeout=20)
    parquet_info = hf_server_get("parquet", {"dataset": OLIVES_REPO}, timeout=20)
    all_pq = parquet_info.get("parquet_files", [])

    result: Dict[str, Any] = {
        "dataset": OLIVES_REPO,
        "hf_size_summary": size_info.get("size", size_info),
        "total_parquet_shards": len(all_pq),
        "modality_audit": {
            "has_oct_bscan_images_on_hf": True,
            "has_near_ir_fundus_on_hf": False,
            "note": (
                "gOLIVES/OLIVES_Dataset on Hugging Face hosts OCT B-scans (`Image`) only; "
                "the 1,268 paired Near-IR Fundus images are NOT present in the HF parquet configs "
                "and must be obtained from Zenodo (10.5281/zenodo.7105232) or GitHub (olivesgatech/OLIVES_Dataset)."
            ),
        },
        "known_dataset_notes": [
            "Patient ID #79 has missing BCVA and CST on most visits except first/last.",
            "Patient ID #61 has identical duplicate scans across W8 and W12 — patient-level grouping prevents leakage.",
            "Only `disease_classification` config includes all 16 binary biomarkers + Disease Label; "
            "`biomarker_detection` (VIP Cup 2023) includes only 6 biomarkers (B1..B6) and no Disease Label.",
        ],
        "configs": {},
        "split_manifests": [],
        "plots": [],
    }

    # First-rows probes (instant)
    for cfg, sp in [("disease_classification", "train"), ("biomarker_detection", "train"), ("biomarker_detection", "test")]:
        fr = hf_server_get("first-rows", {"dataset": OLIVES_REPO, "config": cfg, "split": sp}, timeout=20)
        if "_error" not in fr:
            feats = [f["name"] for f in fr.get("features", [])]
            sample0 = {}
            if fr.get("rows"):
                for k, v in fr["rows"][0].get("row", {}).items():
                    sample0[k] = (
                        {"type": "image", "width": v.get("width"), "height": v.get("height")}
                        if isinstance(v, dict)
                        else make_json_safe(v)
                    )
            result["configs"].setdefault(cfg, {})[f"first_rows_{sp}"] = {
                "features": feats,
                "row0": sample0,
            }

    # Group parquet files by config
    by_cfg: Dict[str, List[Dict[str, Any]]] = {}
    for p in all_pq:
        by_cfg.setdefault(p["config"], []).append(p)

    # Read full tabular metadata via timeout-bounded HTTP range requests (skipping embedded images)
    for cfg_name in ["disease_classification", "biomarker_detection"]:
        entries = by_cfg.get(cfg_name, [])
        if not entries:
            continue
        print(f"\n[OLIVES] Range-reading tabular columns for '{cfg_name}' ({len(entries)} shards)...", flush=True)
        df_cfg, meta = read_parquet_tabular_from_urls(entries, max_workers=8, max_seconds=200)
        cfg_res = result["configs"].setdefault(cfg_name, {})
        cfg_res["parquet_read_meta"] = meta

        # Also pull HF server statistics for instant cross-check
        st = hf_server_get("statistics", {"dataset": OLIVES_REPO, "config": cfg_name, "split": "train"}, timeout=20)
        if "_error" not in st:
            cfg_res["hf_server_statistics_sample_rows"] = st.get("num_examples")

        if len(df_cfg) == 0:
            print(f"[OLIVES] WARNING: No tabular rows returned for '{cfg_name}'.", flush=True)
            continue

        cfg_res["dataframe_summary"] = summarize_dataframe(df_cfg)
        cfg_res["original_hf_split_counts"] = {
            str(k): int(v) for k, v in df_cfg["__hf_split__"].value_counts().items()
        }

        pat_col = find_column(df_cfg.columns, ["Patient_ID", "patient_id"])
        eye_col = find_column(df_cfg.columns, ["Eye_ID", "eye_id"])
        dis_col = find_column(df_cfg.columns, ["Disease Label", "disease_label"])
        bm_cols = [c for c in KNOWN_OLIVES_BIOMARKERS if c in df_cfg.columns]
        if not bm_cols:
            bm_cols = [c for c in df_cfg.columns if re.fullmatch(r"B\d+", c.strip())]

        cfg_res["detected_roles"] = {
            "patient_id_col": pat_col,
            "eye_id_col": eye_col,
            "disease_label_col": dis_col,
            "biomarker_cols": bm_cols,
            "num_biomarkers": len(bm_cols),
        }

        if pat_col:
            cfg_res["unique_patients"] = int(df_cfg[pat_col].nunique(dropna=True))
            per_pat = df_cfg.groupby(pat_col).size()
            cfg_res["samples_per_patient"] = {
                "min": int(per_pat.min()),
                "median": float(per_pat.median()),
                "max": int(per_pat.max()),
            }
        if pat_col and eye_col:
            cfg_res["unique_patient_eyes"] = int(
                df_cfg[[pat_col, eye_col]].dropna().drop_duplicates().shape[0]
            )

        if bm_cols:
            bm_stats = {}
            for bc in bm_cols:
                ser = pd.to_numeric(df_cfg[bc], errors="coerce")
                n_val = int(ser.notna().sum())
                n_pos = int((ser > 0).sum())
                bm_stats[bc] = {
                    "valid": n_val,
                    "missing": int(ser.isna().sum()),
                    "positive": n_pos,
                    "positive_pct": round(100.0 * n_pos / max(n_val, 1), 2),
                }
            cfg_res["biomarker_stats"] = bm_stats
            all_bm = int(df_cfg[bm_cols].notna().all(axis=1).sum())
            cfg_res["rows_with_all_biomarkers"] = all_bm
            cfg_res["rows_with_all_biomarkers_pct"] = round(100.0 * all_bm / max(len(df_cfg), 1), 2)

        if pat_col:
            strat_col = dis_col
            if strat_col is None and bm_cols:
                df_cfg["__bm_burden__"] = (
                    df_cfg[bm_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).clip(upper=4).astype(int)
                )
                strat_col = "__bm_burden__"
            split_df, split_rep = make_patient_safe_splits(df_cfg, group_col=pat_col, stratify_col=strat_col, seed=SEED)
            cfg_res["patient_safe_split_70_15_15"] = split_rep

            out_csv = output_dir / f"olives_{cfg_name}_splits.csv"
            keep = [c for c in split_df.columns if c not in {"__group_key__", "__strat_key__"}]
            split_df[keep].to_csv(out_csv, index=False)
            result["split_manifests"].append(out_csv.name)
            print(
                f"[OLIVES] Saved {out_csv.name} ({len(split_df)} rows, "
                f"{cfg_res.get('unique_patients')} patients, zero_leakage=True)",
                flush=True,
            )

            if cfg_name == "disease_classification":
                canon_csv = output_dir / "olives_splits.csv"
                split_df[keep].to_csv(canon_csv, index=False)
                result["split_manifests"].append(canon_csv.name)
                plot_path = output_dir / "olives_overview.png"
                if make_olives_plot(df_cfg, bm_cols, dis_col, plot_path):
                    result["plots"].append(plot_path.name)

    return result


def process_gamma(output_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 72, flush=True)
    print(f"[GAMMA] Inspecting {GAMMA_REPO}", flush=True)
    print("=" * 72, flush=True)

    root_tree = hf_tree_list(GAMMA_REPO, "", max_items=100)
    size_info = hf_server_get("size", {"dataset": GAMMA_REPO}, timeout=15)
    result: Dict[str, Any] = {
        "dataset": GAMMA_REPO,
        "root_entries": [
            {"path": x.get("path"), "type": x.get("type"), "size": x.get("size")}
            for x in root_tree
        ],
        "hf_size_summary": size_info.get("size", size_info),
        "split_manifests": [],
        "plots": [],
    }

    # Check attached Kaggle mirror if any
    k_in = Path("/kaggle/input")
    if k_in.exists():
        mirrors = [p.name for p in k_in.iterdir() if "gamma" in p.name.lower()]
        result["kaggle_input_mirrors"] = mirrors

    # Inspect key subdirectories without scanning 50k individual files
    subdir_counts: Dict[str, Any] = {}
    for sub in ["data/train", "data/val", "grading/Glaucoma_grading/training", "grading/Glaucoma_grading/testing", "mask_DC"]:
        listing = hf_tree_list(GAMMA_REPO, sub, max_items=500)
        subdir_counts[sub] = {
            "count_sampled": len(listing),
            "sample_paths": [x.get("path") for x in listing[:10]],
        }
    result["subdir_inspection"] = subdir_counts

    # Download grading spreadsheets / Excel labels (tiny!)
    grading_files: List[str] = []
    for sub in ["grading/Glaucoma_grading/training", "grading/Glaucoma_grading/testing", ""]:
        for x in hf_tree_list(GAMMA_REPO, sub, max_items=50):
            p = x.get("path", "")
            if p.lower().endswith((".xlsx", ".xls", ".csv")):
                grading_files.append(p)
    grading_files = sorted(set(grading_files))
    result["metadata_files_found"] = grading_files

    parsed_tables: Dict[str, Any] = {}
    best_df: Optional[pd.DataFrame] = None
    best_name: Optional[str] = None
    for rel in grading_files:
        try:
            local = hf_hub_download(repo_id=GAMMA_REPO, filename=rel, repo_type="dataset")
            df_t = pd.read_csv(local) if local.lower().endswith(".csv") else pd.read_excel(local)
            parsed_tables[rel] = summarize_dataframe(df_t)
            print(f"[GAMMA] Loaded {rel}: shape={df_t.shape}, cols={list(df_t.columns)}", flush=True)
            if "glaucoma" in rel.lower() and "train" in rel.lower():
                best_df, best_name = df_t.copy(), rel
            elif best_df is None and any(k in rel.lower() for k in ["glaucoma", "grade", "gt"]):
                best_df, best_name = df_t.copy(), rel
        except Exception as exc:
            parsed_tables[rel] = {"error": f"{type(exc).__name__}: {exc}"}
    result["metadata_tables_summary"] = parsed_tables

    # Build strict patient/case-level 70/15/15 splits
    if best_df is not None and len(best_df) > 0:
        onehot_cols = [
            c for c in best_df.columns
            if normalize_col(c) in {"non", "early", "mid_adv", "mid_advanced", "advanced", "normal"}
        ]
        grade_col = find_column(best_df.columns, ["glaucoma_grade", "grade", "label", "class"])
        if grade_col is None and len(onehot_cols) >= 3:
            best_df["glaucoma_grade"] = np.argmax(
                best_df[onehot_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values,
                axis=1,
            )
            grade_col = "glaucoma_grade"
            result["onehot_grade_cols"] = onehot_cols

        group_col = find_column(best_df.columns, ["patient_id", "patient", "data", "id", "case"])
        if group_col is None:
            best_df["__case_id__"] = [f"case_{i:04d}" for i in range(len(best_df))]
            group_col = "__case_id__"

        if grade_col:
            result["class_balance"] = {
                str(k): int(v) for k, v in best_df[grade_col].value_counts(dropna=False).sort_index().items()
            }
        result["split_source"] = {"file": best_name, "group_col": group_col, "stratify_col": grade_col}

        split_df, split_rep = make_patient_safe_splits(
            best_df, group_col=group_col, stratify_col=grade_col, seed=SEED
        )
        result["patient_safe_split_70_15_15"] = split_rep
        out_csv = output_dir / "gamma_splits.csv"
        split_df.drop(columns=["__group_key__", "__strat_key__"], errors="ignore").to_csv(out_csv, index=False)
        result["split_manifests"].append(out_csv.name)
        print(f"[GAMMA] Saved {out_csv.name} ({len(split_df)} rows, zero_leakage=True)", flush=True)

        plot_path = output_dir / "gamma_overview.png"
        if make_gamma_plot(best_df, grade_col, plot_path):
            result["plots"].append(plot_path.name)

    return result


def write_markdown_report(summary: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# EDA & Patient-Safe Split Report",
        "",
        f"- Generated (UTC): `{summary['generated_at_utc']}`",
        f"- Seed: `{summary['seed']}`",
        "",
        "## 1. OLIVES (`gOLIVES/OLIVES_Dataset`)",
        "",
    ]
    ol = summary.get("olives", {})
    ma = ol.get("modality_audit", {})
    if ma:
        lines.append(f"- **Modality audit**: OCT on HF = `{ma.get('has_oct_bscan_images_on_hf')}`, Near-IR Fundus on HF = `{ma.get('has_near_ir_fundus_on_hf')}`")
        lines.append(f"  - {ma.get('note')}")
    lines.append(f"- Split manifests: `{ol.get('split_manifests', [])}`")
    for cfg, info in ol.get("configs", {}).items():
        lines.append(f"\n### Config: `{cfg}`")
        meta = info.get("parquet_read_meta", {})
        if meta:
            lines.append(f"- Reader: `{meta.get('reader')}` | Shards total: `{meta.get('shards_total')}` | Rows: `{meta.get('rows_read')}` | Elapsed: `{meta.get('elapsed_seconds')}s`")
        if info.get("unique_patients") is not None:
            lines.append(f"- Unique patients: `{info.get('unique_patients')}` | Unique patient-eyes: `{info.get('unique_patient_eyes')}`")
        if info.get("rows_with_all_biomarkers_pct") is not None:
            lines.append(f"- All-biomarker completeness: `{info.get('rows_with_all_biomarkers')}` rows (`{info.get('rows_with_all_biomarkers_pct')}%`)")
        sp = info.get("patient_safe_split_70_15_15")
        if sp:
            lines.append(f"- Split strategy: `{sp['strategy']}` | Zero leakage: `{sp['leakage_check']['zero_leakage_verified']}`")
            for k, v in sp["splits"].items():
                lines.append(f"  - **{k}**: `{v['num_samples']}` ({v['sample_pct']}%), `{v['num_patients']}` patients")

    lines.extend(["", "## 2. GAMMA (`ctmedtech/GAMMA`)", ""])
    gm = summary.get("gamma", {})
    lines.append(f"- Metadata files found: `{gm.get('metadata_files_found', [])}`")
    lines.append(f"- Class balance: `{gm.get('class_balance')}`")
    lines.append(f"- Split manifests: `{gm.get('split_manifests', [])}`")
    gsp = gm.get("patient_safe_split_70_15_15")
    if gsp:
        lines.append(f"- Split strategy: `{gsp['strategy']}` | Zero leakage: `{gsp['leakage_check']['zero_leakage_verified']}`")
        for k, v in gsp["splits"].items():
            lines.append(f"  - **{k}**: `{v['num_samples']}` ({v['sample_pct']}%), `{v['num_patients']}` groups")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t_start = time.monotonic()
    output_dir = get_output_dir()
    print(f"[EDA v4] Output directory: {output_dir}", flush=True)

    summary: Dict[str, Any] = {
        "version": "v5",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "output_dir": str(output_dir),
    }

    try:
        summary["olives"] = process_olives(output_dir)
    except Exception as exc:
        summary["olives"] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(f"[OLIVES] Fatal error: {exc}", flush=True)

    try:
        summary["gamma"] = process_gamma(output_dir)
    except Exception as exc:
        summary["gamma"] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(f"[GAMMA] Fatal error: {exc}", flush=True)

    summary["total_elapsed_seconds"] = round(time.monotonic() - t_start, 2)

    (output_dir / "eda_summary.json").write_text(json.dumps(make_json_safe(summary), indent=2), encoding="utf-8")
    write_markdown_report(summary, output_dir / "eda_report.md")
    print(f"\n[EDA v4] DONE in {summary['total_elapsed_seconds']}s! Files: {sorted(p.name for p in output_dir.iterdir())}", flush=True)


if __name__ == "__main__":
    main()
