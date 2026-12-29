#!/usr/bin/env python3
"""
Merge completed 3-seed alpha ablation JSONs (alpha in {1.0, 2.0, 3.0}) with
existing alpha=5.0 and baseline results (random_cheap, random_exp, single_tier_uncertainty),
print full mean +/- std tables, and generate publication-ready alpha-sensitivity plots:
  - outputs/alpha_sensitivity_gamma.png
  - outputs/alpha_sensitivity_olives.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("./outputs")
ALPHAS = [1.0, 2.0, 3.0, 5.0]
BASELINES = ["random_cheap", "random_exp", "single_tier_uncertainty"]


def fmt(agg: Dict, key: str, digits: int = 4) -> str:
    m = agg.get(f"{key}_mean")
    s = agg.get(f"{key}_std")
    if m is None:
        return "N/A"
    if s is None:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def load_merged(ablation_path: Path, sweep_path: Path) -> Tuple[Dict[str, Dict], Dict[str, List[Dict]]]:
    ab = json.loads(ablation_path.read_text(encoding="utf-8"))
    sw = json.loads(sweep_path.read_text(encoding="utf-8"))

    merged_agg: Dict[str, Dict] = {}
    merged_runs: Dict[str, List[Dict]] = {}

    for b in BASELINES:
        merged_agg[b] = sw["aggregate"][b]
        merged_runs[b] = sw["runs"][b]

    for a in (1.0, 2.0, 3.0):
        k = f"alpha_{a:.1f}"
        merged_agg[f"cost_aware_jsd (alpha={a:.1f})"] = ab["aggregate"][k]
        merged_runs[f"cost_aware_jsd (alpha={a:.1f})"] = ab["runs"][k]

    merged_agg["cost_aware_jsd (alpha=5.0)"] = sw["aggregate"]["cost_aware_jsd"]
    merged_runs["cost_aware_jsd (alpha=5.0)"] = sw["runs"]["cost_aware_jsd"]

    return merged_agg, merged_runs


def print_table(title: str, merged_agg: Dict[str, Dict], is_gamma: bool) -> None:
    print(f"\n{'=' * 110}\n{title}\n{'=' * 110}")
    for name, a in merged_agg.items():
        if is_gamma:
            extra = f"Disc={fmt(a, 'final_disc_dice')} | Cup={fmt(a, 'final_cup_dice')}"
            mix = f"{fmt(a, 'final_n_cheap', 1)} / {fmt(a, 'final_n_expensive', 1)}"
        else:
            extra = f"AUBC_BM={fmt(a, 'aubc_biomarker_macro_auroc')} | Fin_BM={fmt(a, 'final_bm_auroc')}"
            mix = f"{fmt(a, 'final_n_cheap', 1)} / {fmt(a, 'final_n_expensive', 1)}"
        print(
            f"{name:29s} | AUBC_F1={fmt(a, 'aubc_macro_f1')} | AUBC_AUROC={fmt(a, 'aubc_auroc')} | "
            f"MeanECE={fmt(a, 'mean_ece')} | FinF1={fmt(a, 'final_f1')} | FinAUROC={fmt(a, 'final_auroc')} | "
            f"FinECE={fmt(a, 'final_ece')} | c/e={mix} | {extra}"
        )


def make_plot(
    dataset_label: str,
    subtitle: str,
    merged_agg: Dict[str, Dict],
    out_path: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    })

    xs = np.array(ALPHAS, dtype=float)
    f1_m = np.array([merged_agg[f"cost_aware_jsd (alpha={a:.1f})"]["aubc_macro_f1_mean"] for a in ALPHAS])
    f1_s = np.array([merged_agg[f"cost_aware_jsd (alpha={a:.1f})"]["aubc_macro_f1_std"] for a in ALPHAS])
    ece_m = np.array([merged_agg[f"cost_aware_jsd (alpha={a:.1f})"]["mean_ece_mean"] for a in ALPHAS])
    ece_s = np.array([merged_agg[f"cost_aware_jsd (alpha={a:.1f})"]["mean_ece_std"] for a in ALPHAS])

    rc_f1_m = merged_agg["random_cheap"]["aubc_macro_f1_mean"]
    rc_f1_s = merged_agg["random_cheap"]["aubc_macro_f1_std"]
    rc_ece_m = merged_agg["random_cheap"]["mean_ece_mean"]
    rc_ece_s = merged_agg["random_cheap"]["mean_ece_std"]

    # Exp label percentage of extra budget spent for annotations
    seed_e = merged_agg["random_cheap"]["final_n_expensive_mean"]
    exp_pcts = []
    for a in ALPHAS:
        agg_a = merged_agg[f"cost_aware_jsd (alpha={a:.1f})"]
        c_new = agg_a["final_n_cheap_mean"]
        e_new = max(0.0, agg_a["final_n_expensive_mean"] - seed_e)
        exp_budget = 5.0 * e_new
        tot = max(c_new + exp_budget, 1e-9)
        exp_pcts.append(100.0 * exp_budget / tot)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)

    # Panel 1: AUBC Macro-F1
    ax = axes[0]
    ax.axhspan(rc_f1_m - rc_f1_s, rc_f1_m + rc_f1_s, color="#2b6cb0", alpha=0.08, zorder=1)
    ax.axhline(rc_f1_m, color="#2b6cb0", linestyle="--", linewidth=1.6, label=f"random_cheap ({rc_f1_m:.4f})", zorder=2)
    ax.fill_between(xs, f1_m - f1_s, f1_m + f1_s, color="#c53030", alpha=0.16, zorder=2)
    ax.errorbar(
        xs, f1_m, yerr=f1_s, fmt="-o", color="#c53030", linewidth=2.2,
        markersize=7, capsize=4, capthick=1.4, label="cost_aware_jsd (mean ± std)", zorder=4,
    )
    for x, y, s, pct in zip(xs, f1_m, f1_s, exp_pcts):
        va_align = "top" if (dataset_label == "GAMMA" and x <= 3.0) else "bottom"
        y_off = -9 if va_align == "top" else 7
        y_anchor = (y - s) if va_align == "top" else (y + s)
        ax.annotate(
            f"{y:.3f}\n({pct:.0f}% exp)",
            xy=(x, y_anchor), xytext=(0, y_off), textcoords="offset points",
            ha="center", va=va_align, fontsize=8.0, color="#742a2a",
        )
    ax.set_xticks(ALPHAS)
    ax.set_xlabel(r"Cross-modal disagreement weight $\alpha$")
    ax.set_ylabel("AUBC Macro-F1 (higher is better)")
    ax.set_title(f"{dataset_label}: AUBC Macro-F1 vs. α")
    ax.grid(True, linestyle=":", alpha=0.55)
    pad = max(0.03, float(np.ptp(np.concatenate([f1_m - f1_s, f1_m + f1_s, [rc_f1_m]]))) * 0.45)
    ax.set_ylim(min(f1_m - f1_s) - pad * 0.75, max(max(f1_m + f1_s), rc_f1_m + rc_f1_s) + pad * 0.95)
    ax.legend(loc="upper right" if dataset_label == "GAMMA" else "best", fontsize=9)

    # Panel 2: Mean ECE
    ax = axes[1]
    ax.axhspan(rc_ece_m - rc_ece_s, rc_ece_m + rc_ece_s, color="#2b6cb0", alpha=0.08, zorder=1)
    ax.axhline(rc_ece_m, color="#2b6cb0", linestyle="--", linewidth=1.6, label=f"random_cheap ({rc_ece_m:.4f})", zorder=2)
    ax.fill_between(xs, ece_m - ece_s, ece_m + ece_s, color="#2f855a", alpha=0.16, zorder=2)
    ax.errorbar(
        xs, ece_m, yerr=ece_s, fmt="-s", color="#2f855a", linewidth=2.2,
        markersize=6.8, capsize=4, capthick=1.4, label="cost_aware_jsd (mean ± std)", zorder=4,
    )
    for x, y, s, pct in zip(xs, ece_m, ece_s, exp_pcts):
        ax.annotate(
            f"{y:.3f}\n({pct:.0f}% exp)",
            xy=(x, y + s), xytext=(0, 7), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.0, color="#22543d",
        )
    ax.set_xticks(ALPHAS)
    ax.set_xlabel(r"Cross-modal disagreement weight $\alpha$")
    ax.set_ylabel("Mean ECE (lower is better)")
    ax.set_title(f"{dataset_label}: Mean ECE vs. α")
    ax.grid(True, linestyle=":", alpha=0.55)
    pad_e = max(0.015, float(np.ptp(np.concatenate([ece_m - ece_s, ece_m + ece_s, [rc_ece_m]]))) * 0.45)
    ax.set_ylim(max(0.0, min(min(ece_m - ece_s), rc_ece_m - rc_ece_s) - pad_e * 0.45), max(max(ece_m + ece_s), rc_ece_m + rc_ece_s) + pad_e * 1.15)
    ax.legend(loc="upper right" if dataset_label == "GAMMA" else "upper left", fontsize=9)

    fig.suptitle(f"{dataset_label} — α-Sensitivity Ablation (3 seeds: 42, 123, 2026)  |  {subtitle}", fontsize=10.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def main() -> None:
    g_agg, _ = load_merged(OUT_DIR / "al_gamma_alpha_ablation.json", OUT_DIR / "al_gamma_3seed.json")
    o_agg, _ = load_merged(OUT_DIR / "al_olives_alpha_ablation.json", OUT_DIR / "al_olives_3seed.json")

    print_table("GAMMA — Merged Alpha Sensitivity Table (mean ± std, 3 seeds)", g_agg, is_gamma=True)
    print_table("OLIVES — Merged Alpha Sensitivity Table (mean ± std, 3 seeds)", o_agg, is_gamma=False)

    (OUT_DIR / "alpha_sensitivity_summary.json").write_text(
        json.dumps({"gamma": g_agg, "olives": o_agg}, indent=2), encoding="utf-8"
    )
    print(f"\n[saved] {OUT_DIR / 'alpha_sensitivity_summary.json'}")

    make_plot(
        "GAMMA",
        "2D Fundus + 3D OCT (8 slices), C_cheap=1, C_exp=5",
        g_agg,
        OUT_DIR / "alpha_sensitivity_gamma.png",
    )
    make_plot(
        "OLIVES",
        "OCT + Clinical (BCVA, CST), C_cheap=1, C_exp=5",
        o_agg,
        OUT_DIR / "alpha_sensitivity_olives.png",
    )


if __name__ == "__main__":
    main()
