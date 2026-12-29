"""
Dataset wrappers for OLIVES and GAMMA backed by patient-safe split manifests.

These classes adapt cleanly to the exact column/modality schema revealed by run_eda.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def _pil_to_tensor(img: Image.Image, size: Tuple[int, int], mode: str = "RGB") -> torch.Tensor:
    im = img.convert(mode).resize((size[1], size[0]), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    arr = np.transpose(arr, (2, 0, 1))
    # ImageNet-style normalization when 3-channel
    if arr.shape[0] == 3:
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        arr = (arr - mean) / std
    return torch.from_numpy(arr)


class ManifestOphthalmicDataset(Dataset):
    """
    Generic manifest-driven paired Fundus + OCT dataset supporting:
      - OLIVES (biomarkers dense target vector of length 16)
      - GAMMA  (segmentation mask target [H, W] with classes 0=bg, 1=disc, 2=cup)
    """

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split: str,
        fundus_col: str,
        oct_col: str,
        label_col: str,
        biomarker_cols: Optional[Sequence[str]] = None,
        mask_col: Optional[str] = None,
        image_root: Optional[Path] = None,
        img_size: Tuple[int, int] = (224, 224),
        label_map: Optional[Dict] = None,
    ):
        self.df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        self.fundus_col = fundus_col
        self.oct_col = oct_col
        self.label_col = label_col
        self.biomarker_cols = list(biomarker_cols) if biomarker_cols else []
        self.mask_col = mask_col
        self.image_root = Path(image_root) if image_root else None
        self.img_size = img_size

        if label_map is not None:
            self.label_map = label_map
        else:
            uniq = sorted(self.df[label_col].dropna().unique().tolist())
            self.label_map = {v: i for i, v in enumerate(uniq)}

    def _load_image(self, val) -> Image.Image:
        if isinstance(val, Image.Image):
            return val
        p = Path(str(val))
        if not p.is_absolute() and self.image_root is not None:
            p = self.image_root / p
        return Image.open(p)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        fundus_im = self._load_image(row[self.fundus_col])
        oct_im = self._load_image(row[self.oct_col])

        item: Dict[str, torch.Tensor] = {
            "fundus": _pil_to_tensor(fundus_im, self.img_size, mode="RGB"),
            "oct": _pil_to_tensor(oct_im, self.img_size, mode="RGB"),
            "label": torch.tensor(self.label_map[row[self.label_col]], dtype=torch.long),
        }

        if self.biomarker_cols:
            vals = [
                float(row[c]) if pd.notna(row[c]) else float("nan")
                for c in self.biomarker_cols
            ]
            item["dense_target"] = torch.tensor(vals, dtype=torch.float32)

        if self.mask_col and self.mask_col in self.df.columns and pd.notna(row[self.mask_col]):
            m_im = self._load_image(row[self.mask_col]).convert("L").resize(
                (self.img_size[1], self.img_size[0]), Image.NEAREST
            )
            m_arr = np.asarray(m_im, dtype=np.int64)
            item["seg_mask"] = torch.from_numpy(m_arr)

        return item
