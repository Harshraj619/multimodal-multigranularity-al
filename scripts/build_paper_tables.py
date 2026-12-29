#!/usr/bin/env python3
"""Generate publication-ready LaTeX tables (paper/tables.tex) directly from outputs/alpha_sensitivity_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

SUMMARY_PATH = Path("outputs/alpha_sensitivity_summary.json")
OUT_TEX = Path("paper/tables.tex")

ROW_ORDER = [
    ("random_cheap", r"\texttt{random\_cheap} ($C=1$)"),
    ("random_exp", r"\texttt{random\_exp} ($C=5$)"),
    ("single_tier_uncertainty", r"\texttt{ST-Unc.} ($C=5$)"),
    ("cost_aware_jsd (alpha=1.0)", r"\texttt{CA-JSD} ($\alpha=1.0$)"),
    ("cost_aware_jsd (alpha=2.0)", r"\texttt{CA-JSD} ($\alpha=2.0$)"),
    ("cost_aware_jsd (alpha=3.0)", r"\texttt{CA-JSD} ($\alpha=3.0$)"),
    ("cost_aware_jsd (alpha=5.0)", r"\texttt{CA-JSD} ($\alpha=5.0$)"),
]


def best_row(data: Dict[str, Dict], metric_key: str, lower_is_better: bool = False) -> str:
    vals: List[Tuple[float, str]] = []
    for rk, _ in ROW_ORDER:
        m = data[rk].get(f"{metric_key}_mean")
        if m is not None:
            vals.append((float(m), rk))
    vals.sort(key=lambda x: x[0], reverse=not lower_is_better)
    return vals[0][1]


def fmt_cell(agg: Dict, metric_key: str, is_best: bool, digits: int = 4) -> str:
    m = agg.get(f"{metric_key}_mean")
    s = agg.get(f"{metric_key}_std")
    if m is None:
        return "N/A"
    core = f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"
    return f"\\textbf{{{core}}}" if is_best else core


def fmt_mix(agg: Dict) -> str:
    cm, cs = agg["final_n_cheap_mean"], agg["final_n_cheap_std"]
    em, es = agg["final_n_expensive_mean"], agg["final_n_expensive_std"]
    if cs == 0.0 and es == 0.0:
        return f"\\mbox{{{cm:.1f}\\,/\\,{em:.1f}}}"
    return f"\\mbox{{{cm:.1f}$\\pm${cs:.1f}\\,/\\,{em:.1f}$\\pm${es:.1f}}}"


def build_table(
    data: Dict[str, Dict],
    caption: str,
    label: str,
    extra_cols: List[Tuple[str, str, bool]],
) -> str:
    cols = [
        ("aubc_macro_f1", r"AUBC F1 $\uparrow$", False),
        ("aubc_auroc", r"AUBC AUROC $\uparrow$", False),
        ("mean_ece", r"Mean ECE $\downarrow$", True),
        ("final_f1", r"Final F1 $\uparrow$", False),
        ("final_auroc", r"Final AUROC $\uparrow$", False),
        ("final_ece", r"Final ECE $\downarrow$", True),
        *extra_cols,
    ]
    bests = {ck: best_row(data, ck, low) for ck, _, low in cols}
    col_spec = "l" + "c" * (len(cols) + 1)
    header = " & ".join([r"Strategy / $\alpha$", *[hdr for _, hdr, _ in cols], r"Tier Mix ($c / e$)"]) + r" \\"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5.5pt}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for i, (rk, rlabel) in enumerate(ROW_ORDER):
        if i == 3:
            lines.append(r"\midrule")
        agg = data[rk]
        cells = [rlabel, *[fmt_cell(agg, ck, rk == bests[ck]) for ck, _, _ in cols], fmt_mix(agg)]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    return "\n".join(lines)


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    olives_tex = build_table(
        summary["olives"],
        caption=(
            r"OLIVES (\texttt{disease\_classification}, 17{,}469 all-16-biomarker OCT B-scans, "
            r"63/12/12 patient-safe split; OCT+Clinical dual-branch, Near-IR Fundus pending Zenodo) "
            r"3-seed active learning results (mean $\pm$ std, seeds $\{42, 123, 2026\}$) at 50\% extra "
            r"budget ($C_{\mathrm{cheap}}=1, C_{\mathrm{exp}}=5$, simulated costs; seed cost excluded). "
            r"Tier Mix ($c / e$) reports final cumulative labeled B-scans \emph{including} the 643 expensive "
            r"seed rows (e.g., $6424.0/643.0$ = 643 seed + 6{,}424 queried cheap = 6{,}424 extra units; "
            r"$0.0/1923.0$ = 643 seed + 1{,}280 queried expensive = 6{,}400 extra units). "
            r"\texttt{ST-Unc.}~=~\texttt{single\_tier\_uncertainty}; "
            r"\texttt{CA-JSD}~=~\texttt{cost\_aware\_jsd}. Best mean per column is \textbf{bolded}."
        ),
        label="tab:olives_al",
        extra_cols=[
            ("aubc_biomarker_macro_auroc", r"AUBC BM-AUROC $\uparrow$", False),
            ("final_bm_auroc", r"Final BM-AUROC $\uparrow$", False),
        ],
    )
    gamma_tex = build_table(
        summary["gamma"],
        caption=(
            r"GAMMA (paired 2D Color Fundus + 3D OCT, 8 slices, U-Net-skip FiLM Disc/Cup decoder; "
            r"70/15/15 stratified split) 3-seed active learning results (mean $\pm$ std, "
            r"seeds $\{42, 123, 2026\}$) at 50\% extra budget ($C_{\mathrm{cheap}}=1, C_{\mathrm{exp}}=5$, "
            r"simulated costs; seed cost excluded). Tier Mix ($c / e$) reports final cumulative labeled cases "
            r"\emph{including} the 4 expensive seed cases (e.g., $35.0/4.0$ = 4 seed + 35 queried cheap = "
            r"35 extra units; $0.0/11.0$ = 4 seed + 7 queried expensive = 35 extra units). "
            r"\texttt{ST-Unc.}~=~\texttt{single\_tier\_uncertainty}; \texttt{CA-JSD}~=~\texttt{cost\_aware\_jsd}. "
            r"Best mean per column is \textbf{bolded}."
        ),
        label="tab:gamma_al",
        extra_cols=[
            ("final_disc_dice", r"Disc Dice $\uparrow$", False),
            ("final_cup_dice", r"Cup Dice $\uparrow$", False),
        ],
    )

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "% Auto-generated from outputs/alpha_sensitivity_summary.json by scripts/build_paper_tables.py\n"
        "% Required LaTeX packages: \\usepackage{booktabs,graphicx,amsmath}\n\n"
    )
    OUT_TEX.write_text(header + olives_tex + "\n\n" + gamma_tex + "\n", encoding="utf-8")
    print(f"[saved] {OUT_TEX}")


if __name__ == "__main__":
    main()
