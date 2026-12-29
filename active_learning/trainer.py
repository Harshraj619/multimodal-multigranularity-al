"""
Cost-Aware Multi-Granularity Active Learning Loop.

Protocol:
  - Start with a 5% fully labeled seed set (both global & dense labels available).
  - Hide the remaining 95% training labels in the unlabeled pool.
  - Iteratively query batches within a fixed annotation budget using:
      * random_cheap
      * random_exp
      * single_tier_uncertainty
      * cost_aware_jsd (proposed)
  - Track Macro-F1, AUROC, ECE, tier mix (cheap vs expensive), and AUBC.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .acquisition import compute_epistemic_uncertainty, compute_modal_jsd, select_batch
from .metrics import compute_aubc, compute_classification_metrics
from .regularizer import CrossModalConsistencyLoss


@dataclass
class ALConfig:
    seed: int = 42
    strategy: str = "cost_aware_jsd"
    seed_fraction: float = 0.05
    c_cheap: float = 1.0
    c_exp: float = 5.0
    alpha: float = 5.0
    mc_passes: int = 10
    uncertainty_mode: str = "bald"
    single_tier_kind: str = "expensive"
    num_rounds: int = 10
    total_budget: Optional[float] = None
    min_epochs: int = 1
    epochs_per_round: int = 12
    early_stop_patience: int = 3
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-3
    lambda_dense: float = 1.0
    lambda_unimodal: float = 0.3
    lambda_consistency: float = 0.25
    use_amp: bool = True
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


class _LabeledTierDataset(Dataset):
    """Wraps base dataset and exposes dense labels ONLY for samples bought at 'expensive' tier."""

    def __init__(self, base_ds: Dataset, index_to_tier: Dict[int, str]):
        self.base_ds = base_ds
        self.indices = sorted(index_to_tier.keys())
        self.index_to_tier = index_to_tier

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> Dict:
        idx = self.indices[pos]
        item = dict(self.base_ds[idx])
        item["has_dense"] = torch.tensor(
            1 if self.index_to_tier[idx] == "expensive" else 0, dtype=torch.bool
        )
        return item


class MultiGranularityALTrainer:
    """Runs one complete AL trajectory for a given strategy and random seed."""

    def __init__(
        self,
        model_fn: Callable[[], nn.Module],
        train_ds: Dataset,
        val_ds: Dataset,
        test_ds: Dataset,
        num_classes: int,
        dense_mode: str = "biomarkers",
        cfg: Optional[ALConfig] = None,
    ):
        self.model_fn = model_fn
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.test_ds = test_ds
        self.num_classes = num_classes
        self.dense_mode = dense_mode
        self.cfg = cfg or ALConfig()
        self.device = torch.device(self.cfg.device)
        self.consistency_fn = CrossModalConsistencyLoss()

    def _init_seed_pool(self) -> Tuple[Dict[int, str], List[int]]:
        """Stratified seed initialization ensuring every class is represented from Round 0."""
        rng = np.random.RandomState(self.cfg.seed)
        n_total = len(self.train_ds)
        n_seed = max(self.num_classes, int(round(self.cfg.seed_fraction * n_total)))

        by_cls: Dict[int, List[int]] = {}
        for i in range(n_total):
            lbl = int(self.train_ds[i]["label"])
            by_cls.setdefault(lbl, []).append(i)

        seed_set: List[int] = []
        for lbl, idxs in sorted(by_cls.items()):
            perm_c = rng.permutation(idxs)
            take = max(1, int(round(n_seed * len(idxs) / n_total)))
            seed_set.extend(int(x) for x in perm_c[:take])

        # Trim or top up to exact n_seed
        rng.shuffle(seed_set)
        seed_set = seed_set[:n_seed]
        if len(seed_set) < n_seed:
            used = set(seed_set)
            rem = [i for i in rng.permutation(n_total) if int(i) not in used]
            seed_set.extend(int(x) for x in rem[: n_seed - len(seed_set)])

        used_final = set(seed_set)
        pool_indices = [i for i in range(n_total) if i not in used_final]
        index_to_tier = {int(i): "expensive" for i in seed_set}
        return index_to_tier, pool_indices

    def _compute_batch_loss(self, model: nn.Module, batch: Dict) -> torch.Tensor:
        fundus_x = batch["fundus"].to(self.device)
        oct_x = batch["oct"].to(self.device)
        y = batch["label"].to(self.device).long()
        has_dense = batch["has_dense"].to(self.device).bool()

        out = model(fundus_x, oct_x)
        loss_global = F.cross_entropy(out["global_logits"], y)
        loss_uni = 0.5 * (
            F.cross_entropy(out["fundus_logits"], y)
            + F.cross_entropy(out["oct_logits"], y)
        )

        # Dense auxiliary loss ONLY on samples with purchased dense labels
        loss_dense = loss_global.new_tensor(0.0)
        if torch.any(has_dense):
            if self.dense_mode == "biomarkers" and "dense_target" in batch:
                dt = batch["dense_target"].to(self.device).float()[has_dense]
                dl = out["dense_logits"][has_dense]
                # Mask NaN biomarker targets safely
                valid = ~torch.isnan(dt)
                if torch.any(valid):
                    loss_dense = F.binary_cross_entropy_with_logits(dl[valid], dt[valid])
            elif self.dense_mode == "segmentation" and "seg_mask" in batch:
                sm = batch["seg_mask"].to(self.device).long()[has_dense]
                sl = out["seg_logits"][has_dense]
                loss_dense = F.cross_entropy(sl, sm)

        # Cross-modal feature-consistency regularizer on cheap-only samples
        cheap_only_mask = ~has_dense
        loss_cons = self.consistency_fn(out["z_f"], out["z_o"], cheap_only_mask=cheap_only_mask)

        return (
            loss_global
            + self.cfg.lambda_unimodal * loss_uni
            + self.cfg.lambda_dense * loss_dense
            + self.cfg.lambda_consistency * loss_cons
        )

    @torch.no_grad()
    def _evaluate(self, model: nn.Module, ds: Dataset) -> Dict[str, float]:
        model.eval()
        loader = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False)
        probs_all, targets_all = [], []
        for batch in loader:
            fundus_x = batch["fundus"].to(self.device)
            oct_x = batch["oct"].to(self.device)
            y = batch["label"].numpy()
            out = model(fundus_x, oct_x)
            probs = torch.softmax(out["global_logits"], dim=-1).cpu().numpy()
            probs_all.append(probs)
            targets_all.append(y)
        return compute_classification_metrics(
            np.concatenate(probs_all, axis=0),
            np.concatenate(targets_all, axis=0),
            num_classes=self.num_classes,
        )

    @torch.no_grad()
    def _score_pool(self, model: nn.Module, pool_indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        subset = Subset(self.train_ds, list(pool_indices))
        loader = DataLoader(subset, batch_size=self.cfg.batch_size, shuffle=False)
        u_list, d_list = [], []
        for batch in loader:
            fundus_x = batch["fundus"].to(self.device)
            oct_x = batch["oct"].to(self.device)
            mc = model.mc_predict(fundus_x, oct_x, mc_passes=self.cfg.mc_passes)
            u = compute_epistemic_uncertainty(mc["global_probs_mc"], mode=self.cfg.uncertainty_mode)
            d = compute_modal_jsd(mc["fundus_probs_mean"], mc["oct_probs_mean"])
            u_list.append(u.cpu().numpy())
            d_list.append(d.cpu().numpy())
        return np.concatenate(u_list, axis=0), np.concatenate(d_list, axis=0)

    def _fit_round(self, index_to_tier: Dict[int, str]) -> nn.Module:
        torch.manual_seed(self.cfg.seed)
        model = self.model_fn().to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        train_loader = DataLoader(
            _LabeledTierDataset(self.train_ds, index_to_tier),
            batch_size=self.cfg.batch_size,
            shuffle=True,
        )
        use_amp = self.cfg.use_amp and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best_val_f1 = -1.0
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

        for ep_idx in range(1, self.cfg.epochs_per_round + 1):
            model.train()
            for batch in train_loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    loss = self._compute_batch_loss(model, batch)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            val_metrics = self._evaluate(model, self.val_ds)
            if val_metrics["macro_f1"] > best_val_f1 + 1e-4:
                best_val_f1 = val_metrics["macro_f1"]
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                if ep_idx >= self.cfg.min_epochs:
                    no_improve += 1
                    if no_improve >= self.cfg.early_stop_patience:
                        break

        model.load_state_dict(best_state)
        return model

    def run(self) -> Dict:
        rng = np.random.RandomState(self.cfg.seed)
        index_to_tier, pool_indices = self._init_seed_pool()

        seed_cost = len(index_to_tier) * self.cfg.c_exp
        total_budget = (
            self.cfg.total_budget
            if self.cfg.total_budget is not None
            else len(self.train_ds) * self.cfg.c_cheap * 0.5
        )
        round_budget = max(self.cfg.c_cheap, total_budget / max(self.cfg.num_rounds, 1))

        history: List[Dict] = []
        spent_extra = 0.0

        for rnd in range(self.cfg.num_rounds + 1):
            model = self._fit_round(index_to_tier)
            test_metrics = self._evaluate(model, self.test_ds)
            n_cheap = sum(1 for t in index_to_tier.values() if t == "cheap")
            n_exp = sum(1 for t in index_to_tier.values() if t == "expensive")
            history.append(
                {
                    "round": rnd,
                    "budget_spent": seed_cost + spent_extra,
                    "extra_budget_spent": spent_extra,
                    "n_labeled_total": len(index_to_tier),
                    "n_cheap": n_cheap,
                    "n_expensive": n_exp,
                    **test_metrics,
                }
            )
            if rnd == self.cfg.num_rounds or len(pool_indices) == 0:
                break

            if self.cfg.strategy in {"random_cheap", "random_exp"}:
                u_g = np.zeros(len(pool_indices), dtype=np.float64)
                d_m = np.zeros(len(pool_indices), dtype=np.float64)
            else:
                u_g, d_m = self._score_pool(model, pool_indices)
            decisions = select_batch(
                pool_indices=pool_indices,
                u_global=u_g,
                d_modal=d_m,
                strategy=self.cfg.strategy,
                round_budget=round_budget,
                c_cheap=self.cfg.c_cheap,
                c_exp=self.cfg.c_exp,
                alpha=self.cfg.alpha,
                single_tier_kind=self.cfg.single_tier_kind,
                rng=rng,
            )
            if not decisions:
                break
            bought = set()
            for dec in decisions:
                index_to_tier[dec.sample_idx] = dec.tier
                spent_extra += dec.cost
                bought.add(dec.sample_idx)
            pool_indices = [i for i in pool_indices if i not in bought]

        budgets = [h["extra_budget_spent"] for h in history]
        return {
            "strategy": self.cfg.strategy,
            "seed": self.cfg.seed,
            "c_cheap": self.cfg.c_cheap,
            "c_exp": self.cfg.c_exp,
            "alpha": self.cfg.alpha,
            "history": history,
            "aubc_macro_f1": compute_aubc(budgets, [h["macro_f1"] for h in history]),
            "aubc_auroc": compute_aubc(budgets, [h["auroc"] for h in history]),
            "mean_ece": float(np.nanmean([h["ece"] for h in history])),
        }
