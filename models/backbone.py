"""
Dual-Branch Multi-Modal Ophthalmic Network for Cost-Aware Multi-Granularity AL.

Architecture:
  - Fundus encoder -> spatial feature map (for GAMMA segmentation) + embedding z_F
  - OCT encoder    -> supports 2D B-scans [B, C, H, W] and 3D slice stacks [B, S, C, H, W]
                      -> embedding z_O (via attention pooling over slices when 3D)
  - Fused Global Head: overall diagnosis/severity logits with MC-Dropout
  - Dense Auxiliary Head:
      * mode="biomarkers"   -> 16 binary OCT biomarker logits (OLIVES)
      * mode="segmentation" -> Optic Disc/Cup segmentation decoder on Fundus features,
                               FiLM-modulated by z_O (GAMMA)
  - Unimodal Auxiliary Heads on z_F and z_O to measure cross-modal disagreement (JSD).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm

    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False

from torchvision import models as tv_models


class _ConvEncoder2D(nn.Module):
    """Feature extractor returning multi-scale feature maps (for UNet skips) and pooled vector."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, in_chans: int = 3):
        super().__init__()
        self.backbone_name = backbone_name
        self.use_timm = False

        if HAS_TIMM:
            try:
                self.net = timm.create_model(
                    backbone_name,
                    pretrained=pretrained,
                    in_chans=in_chans,
                    features_only=True,
                )
                self.skip_channels = list(self.net.feature_info.channels())
                self.out_channels = self.skip_channels[-1]
                self.use_timm = True
                return
            except Exception:
                pass

        # Fallback to torchvision resnet18/resnet34
        weights = None
        if pretrained:
            if backbone_name == "resnet34":
                weights = tv_models.ResNet34_Weights.DEFAULT
            else:
                weights = tv_models.ResNet18_Weights.DEFAULT
        base = (
            tv_models.resnet34(weights=weights)
            if backbone_name == "resnet34"
            else tv_models.resnet18(weights=weights)
        )
        if in_chans != 3:
            old_conv = base.conv1
            base.conv1 = nn.Conv2d(
                in_chans,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.skip_channels = [64, 64, 128, 256, 512]
        self.out_channels = 512

    def forward_multiscale(self, x: torch.Tensor) -> Tuple[list, torch.Tensor]:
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
        pooled = F.adaptive_avg_pool2d(feats[-1], 1).flatten(1)
        return feats, pooled

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats, pooled = self.forward_multiscale(x)
        return feats[-1], pooled


class _SliceAttentionPool(nn.Module):
    """Lightweight gated attention pooling over OCT B-scan slices [B, S, D]."""

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, max(dim // 2, 32)),
            nn.Tanh(),
            nn.Linear(max(dim // 2, 32), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=1)
        return (w * x).sum(dim=1)


class _UNetSkipBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class _SegmentationDecoder(nn.Module):
    """
    Lightweight FiLM-conditioned UNet decoder with multi-scale skip connections
    for Optic Disc/Cup masks (prevents tiny Optic Cup collapse).
    """

    def __init__(self, skip_channels: list, cond_dim: int, num_seg_classes: int = 3):
        super().__init__()
        c1, c2, c3, c4, c5 = skip_channels[-5:]
        self.film_gamma = nn.Linear(cond_dim, c5)
        self.film_beta = nn.Linear(cond_dim, c5)
        self.up4 = _UNetSkipBlock(c5, c4, 256)
        self.up3 = _UNetSkipBlock(256, c3, 128)
        self.up2 = _UNetSkipBlock(128, c2, 64)
        self.up1 = _UNetSkipBlock(64, c1, 32)
        self.classifier = nn.Conv2d(32, num_seg_classes, kernel_size=1)

    def forward(
        self,
        feats: list,
        z_cond: torch.Tensor,
        target_size: Tuple[int, int],
    ) -> torch.Tensor:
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
    """
    Dual-branch Fundus + OCT architecture with:
      - Fused global diagnosis head (with MC-Dropout)
      - Dense auxiliary head (16 binary biomarkers OR Disc/Cup segmentation)
      - Unimodal auxiliary heads on z_F and z_O for cross-modal disagreement
    """

    def __init__(
        self,
        num_classes: int,
        dense_mode: str = "biomarkers",
        num_biomarkers: int = 16,
        num_seg_classes: int = 3,
        fundus_backbone: str = "resnet18",
        oct_backbone: str = "resnet18",
        fundus_in_chans: int = 3,
        oct_in_chans: int = 3,
        embed_dim: int = 256,
        dropout: float = 0.25,
        pretrained: bool = True,
    ):
        super().__init__()
        if dense_mode not in {"biomarkers", "segmentation"}:
            raise ValueError(f"dense_mode must be 'biomarkers' or 'segmentation', got {dense_mode}")

        self.num_classes = num_classes
        self.dense_mode = dense_mode
        self.num_biomarkers = num_biomarkers
        self.num_seg_classes = num_seg_classes
        self.embed_dim = embed_dim

        # Encoders
        self.fundus_encoder = _ConvEncoder2D(fundus_backbone, pretrained=pretrained, in_chans=fundus_in_chans)
        self.oct_encoder = _ConvEncoder2D(oct_backbone, pretrained=pretrained, in_chans=oct_in_chans)

        # Projection to shared cross-modal embedding space (z_F, z_O)
        self.fundus_proj = nn.Sequential(
            nn.Linear(self.fundus_encoder.out_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.oct_proj = nn.Sequential(
            nn.Linear(self.oct_encoder.out_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.slice_pool = _SliceAttentionPool(self.oct_encoder.out_channels)

        # Fusion trunk with explicit MC-Dropout layers
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )

        # 1. Fused Global Head
        self.global_head = nn.Linear(embed_dim, num_classes)

        # 2. Dense Auxiliary Head
        if dense_mode == "biomarkers":
            self.dense_head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(embed_dim, num_biomarkers),
            )
            self.seg_decoder = None
        else:
            self.dense_head = None
            self.seg_decoder = _SegmentationDecoder(
                skip_channels=self.fundus_encoder.skip_channels,
                cond_dim=embed_dim,
                num_seg_classes=num_seg_classes,
            )

        # 3. Lightweight Unimodal Auxiliary Heads (on z_F and z_O)
        self.fundus_aux_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, num_classes),
        )
        self.oct_aux_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def _encode_oct(self, oct_x: torch.Tensor) -> torch.Tensor:
        if oct_x.dim() == 4:
            _, pooled = self.oct_encoder(oct_x)
            return self.oct_proj(pooled)
        if oct_x.dim() == 5:
            b, s, c, h, w = oct_x.shape
            _, pooled = self.oct_encoder(oct_x.reshape(b * s, c, h, w))
            pooled = pooled.view(b, s, -1)
            vol_feat = self.slice_pool(pooled)
            return self.oct_proj(vol_feat)
        raise ValueError(f"Expected OCT tensor with 4 or 5 dims, got shape {tuple(oct_x.shape)}")

    def forward(
        self,
        fundus_x: torch.Tensor,
        oct_x: torch.Tensor,
        seg_target_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        f_feats, f_pooled = self.fundus_encoder.forward_multiscale(fundus_x)
        z_f = self.fundus_proj(f_pooled)
        z_o = self._encode_oct(oct_x)

        z_fused = self.fusion(torch.cat([z_f, z_o], dim=-1))
        global_logits = self.global_head(z_fused)
        fundus_logits = self.fundus_aux_head(z_f)
        oct_logits = self.oct_aux_head(z_o)

        out: Dict[str, torch.Tensor] = {
            "global_logits": global_logits,
            "fundus_logits": fundus_logits,
            "oct_logits": oct_logits,
            "z_f": z_f,
            "z_o": z_o,
            "z_fused": z_fused,
        }

        if self.dense_mode == "biomarkers" and self.dense_head is not None:
            out["dense_logits"] = self.dense_head(z_fused)
        elif self.seg_decoder is not None:
            target_hw = seg_target_size or (fundus_x.shape[-2], fundus_x.shape[-1])
            out["seg_logits"] = self.seg_decoder(f_feats, z_o, target_size=target_hw)

        return out

    def enable_mc_dropout(self) -> None:
        """Keep normalization layers frozen in eval mode while enabling Dropout for MC sampling."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.train()

    @torch.no_grad()
    def mc_predict(
        self,
        fundus_x: torch.Tensor,
        oct_x: torch.Tensor,
        mc_passes: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """Run T stochastic MC-Dropout forward passes returning probabilities & disagreement stats."""
        prev_training = self.training
        self.enable_mc_dropout()

        global_probs_list = []
        fundus_probs_list = []
        oct_probs_list = []

        for _ in range(mc_passes):
            out = self.forward(fundus_x, oct_x)
            global_probs_list.append(torch.softmax(out["global_logits"], dim=-1))
            fundus_probs_list.append(torch.softmax(out["fundus_logits"], dim=-1))
            oct_probs_list.append(torch.softmax(out["oct_logits"], dim=-1))

        self.train(prev_training)

        global_stack = torch.stack(global_probs_list, dim=0)  # [T, B, C]
        fundus_mean = torch.stack(fundus_probs_list, dim=0).mean(dim=0)  # [B, C]
        oct_mean = torch.stack(oct_probs_list, dim=0).mean(dim=0)  # [B, C]
        global_mean = global_stack.mean(dim=0)  # [B, C]

        return {
            "global_probs_mc": global_stack,
            "global_probs_mean": global_mean,
            "fundus_probs_mean": fundus_mean,
            "oct_probs_mean": oct_mean,
        }
