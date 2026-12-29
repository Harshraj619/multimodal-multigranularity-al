"""
Cross-Modal Feature-Consistency Regularizer for Cheap-Only Batches.

When dense supervision (biomarkers or segmentation masks) is absent for a sample
(i.e. cheap global label only), aligning the shared projection embeddings z_F and z_O
prevents representation drift across the two modality branches.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalConsistencyLoss(nn.Module):
    """
    Combines:
      1. Cosine alignment loss: 1 - cos(z_F, z_O)
      2. Optional symmetric CLIP-style InfoNCE alignment (batch size >= 2)
    Applied selectively to samples with cheap_only_mask == True.
    """

    def __init__(self, temperature: float = 0.1, nce_weight: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.nce_weight = nce_weight

    def forward(
        self,
        z_f: torch.Tensor,
        z_o: torch.Tensor,
        cheap_only_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if cheap_only_mask is not None:
            if not torch.any(cheap_only_mask):
                return z_f.new_tensor(0.0)
            z_f = z_f[cheap_only_mask]
            z_o = z_o[cheap_only_mask]

        zf_n = F.normalize(z_f, dim=-1)
        zo_n = F.normalize(z_o, dim=-1)

        cos_loss = (1.0 - (zf_n * zo_n).sum(dim=-1)).mean()

        if self.nce_weight <= 0.0 or zf_n.shape[0] < 2:
            return cos_loss

        logits = (zf_n @ zo_n.T) / self.temperature
        labels = torch.arange(zf_n.shape[0], device=zf_n.device)
        nce_loss = 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
        )
        return (1.0 - self.nce_weight) * cos_loss + self.nce_weight * nce_loss
