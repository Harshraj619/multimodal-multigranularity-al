# Cost-Aware Multi-Granularity Active Learning for Multi-Modal Ophthalmic Diagnosis

[![Paper PDF](https://img.shields.io/badge/Paper-main.pdf-b31b1b)](paper/main.pdf)
[![GitHub Repo](https://img.shields.io/badge/GitHub-multimodal--multigranularity--al-181717)](https://github.com/Harshraj619/multimodal-multigranularity-al)
[![Kaggle Hardware](https://img.shields.io/badge/Kaggle-Nvidia%20Tesla%20T4%20FP16-20beff)](https://www.kaggle.com/harshtruth)

A reproducible multi-modal active learning (AL) research project studying fixed-budget annotation under asymmetric clinical labeling costs: **cheap global diagnosis** ($C_{\text{cheap}}=1$) vs. **expensive dense supervision** ($C_{\text{exp}}=5$: 16 binary OCT biomarkers on OLIVES; optic disc/cup segmentation masks on GAMMA).

At each AL round, we min-max normalize MC-Dropout epistemic uncertainty ($U_{\text{global}}$, BALD) and cross-modal disagreement ($D_{\text{modal}} = \mathrm{JSD}(p(y\mid z_1)\,\|\,p(y\mid z_2))$) across the unlabelled pool, selecting expensive dense queries whenever $(U_{\text{norm}} + \alpha D_{\text{norm}})/C_{\text{exp}} \ge U_{\text{norm}}/C_{\text{cheap}}$, while regularizing cheap-only batches with a cross-modal cosine + symmetric InfoNCE consistency loss.

---

## Headline Results (`mean ± std`, 3 seeds: `42, 123, 2026`, 50% Extra Budget)

### 1. OLIVES (`disease_classification`, 17,469 all-16-biomarker rows; OCT + Clinical)
*Strict patient-safe split: `63` train (`12,863`) / `12` val (`2,450`) / `12` test (`2,156`). Full-label `OCT+Clinical` Test ceiling: Macro-F1 `0.9074`, AUROC `0.9761`, ECE `0.0322`, BM-AUROC `0.7628`. Paired Near-IR Fundus pending Zenodo (`10.5281/zenodo.7105232`).*

| Strategy / $\alpha$ | AUBC F1 ↑ | AUBC AUROC ↑ | Mean ECE ↓ | Final F1 ↑ | Final AUROC ↑ | Final ECE ↓ | AUBC BM-AUROC ↑ | Final BM-AUROC ↑ | Tier Mix (`c / e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_cheap` ($C=1$) | 0.8572 ± 0.0172 | **0.9644 ± 0.0073** | 0.0720 ± 0.0085 | 0.8758 ± 0.0411 | 0.9714 ± 0.0061 | 0.0486 ± 0.0072 | 0.6334 ± 0.0150 | 0.6491 ± 0.0394 | 6424.0 / 643.0 |
| `random_exp` ($C=5$) | 0.8408 ± 0.0219 | 0.9552 ± 0.0110 | 0.0934 ± 0.0103 | 0.8737 ± 0.0187 | 0.9654 ± 0.0117 | 0.0947 ± 0.0417 | 0.6203 ± 0.0229 | 0.6444 ± 0.0077 | 0.0 / 1923.0 |
| `single_tier_unc.` ($C=5$) | 0.8507 ± 0.0117 | 0.9590 ± 0.0068 | 0.1047 ± 0.0116 | 0.8513 ± 0.0193 | 0.9598 ± 0.0103 | 0.0870 ± 0.0826 | 0.6017 ± 0.0137 | 0.6077 ± 0.0100 | 0.0 / 1923.0 |
| `cost_aware_jsd` ($\alpha=1.0$) | 0.8600 ± 0.0124 | 0.9643 ± 0.0072 | 0.0734 ± 0.0092 | 0.8631 ± 0.0236 | 0.9733 ± 0.0085 | 0.0496 ± 0.0066 | 0.6362 ± 0.0147 | **0.6517 ± 0.0203** | 5695.7±167.8 / 788.7±33.6 |
| **`cost_aware_jsd` ($\alpha=2.0$)** | 0.8538 ± 0.0109 | 0.9643 ± 0.0026 | **0.0659 ± 0.0124** | **0.8804 ± 0.0058** | **0.9740 ± 0.0035** | 0.0537 ± 0.0257 | **0.6430 ± 0.0199** | 0.6459 ± 0.0482 | 5199.0±54.9 / 888.0±11.0 |
| **`cost_aware_jsd` ($\alpha=3.0$)** | **0.8619 ± 0.0114** | 0.9633 ± 0.0026 | 0.0794 ± 0.0089 | 0.8759 ± 0.0420 | 0.9668 ± 0.0095 | **0.0477 ± 0.0076** | 0.6120 ± 0.0246 | 0.6231 ± 0.0377 | 4284.0±300.5 / 1071.0±60.1 |
| `cost_aware_jsd` ($\alpha=5.0$) | 0.8491 ± 0.0244 | 0.9604 ± 0.0094 | 0.1004 ± 0.0073 | 0.8473 ± 0.0042 | 0.9622 ± 0.0026 | 0.0516 ± 0.0114 | 0.6051 ± 0.0215 | 0.6261 ± 0.0313 | 1177.3±113.5 / 1692.3±22.7 |

![OLIVES Alpha Sensitivity](outputs/alpha_sensitivity_olives.png)

### 2. GAMMA (Paired 2D Color Fundus + 3D OCT, 8 Slices; UNet-Skip FiLM OD/OC)
*Stratified split: `70` train / `15` val / `15` test (high variance noted due to $n=15$ test split). Full-label `v3` Test ceiling: Disc Dice `0.7935`, Cup Dice `0.7925`, Macro-F1 `0.4861`, AUROC `0.7700`, ECE `0.3853`.*

| Strategy / $\alpha$ | AUBC F1 ↑ | AUBC AUROC ↑ | Mean ECE ↓ | Final F1 ↑ | Final AUROC ↑ | Final ECE ↓ | Disc Dice ↑ | Cup Dice ↑ | Tier Mix (`c / e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_cheap` ($C=1$) | **0.4432 ± 0.0414** | **0.7614 ± 0.0268** | 0.2620 ± 0.0180 | 0.5027 ± 0.0359 | 0.7217 ± 0.0792 | 0.3718 ± 0.0727 | 0.0876 ± 0.0965 | 0.0609 ± 0.0762 | 35.0 / 4.0 |
| `random_exp` ($C=5$) | 0.3021 ± 0.0330 | 0.6913 ± 0.0510 | 0.1960 ± 0.0379 | 0.3392 ± 0.0973 | 0.7392 ± 0.0661 | 0.1989 ± 0.0927 | 0.0794 ± 0.0414 | 0.0416 ± 0.0133 | 0.0 / 11.0 |
| `single_tier_unc.` ($C=5$) | 0.3787 ± 0.0302 | 0.6798 ± 0.0165 | 0.2242 ± 0.0253 | 0.4573 ± 0.0339 | 0.7352 ± 0.0633 | 0.2766 ± 0.0099 | **0.2777 ± 0.2266** | **0.2251 ± 0.2417** | 0.0 / 11.0 |
| `cost_aware_jsd` ($\alpha=1.0$) | 0.4094 ± 0.0234 | 0.6979 ± 0.0166 | 0.2510 ± 0.0281 | 0.5094 ± 0.1340 | 0.7839 ± 0.0399 | 0.2875 ± 0.1025 | 0.1324 ± 0.0607 | 0.0940 ± 0.0672 | 35.0 / 4.0 |
| **`cost_aware_jsd` ($\alpha=2.0$)** | 0.4249 ± 0.0087 | 0.7089 ± 0.0296 | 0.2455 ± 0.0315 | **0.6002 ± 0.0906** | 0.8104 ± 0.0399 | 0.3140 ± 0.0663 | 0.1107 ± 0.0640 | 0.0949 ± 0.0624 | 35.0 / 4.0 |
| `cost_aware_jsd` ($\alpha=3.0$) | 0.4191 ± 0.0191 | 0.7157 ± 0.0199 | 0.2448 ± 0.0177 | 0.5384 ± 0.0808 | **0.8115 ± 0.0080** | 0.2607 ± 0.0956 | 0.0447 ± 0.0070 | 0.0167 ± 0.0043 | 35.0 / 4.0 |
| `cost_aware_jsd` ($\alpha=5.0$) | 0.3602 ± 0.0483 | 0.6320 ± 0.0579 | **0.1597 ± 0.0539** | 0.3694 ± 0.1649 | 0.5594 ± 0.1041 | **0.1139 ± 0.0715** | 0.0915 ± 0.0905 | 0.0395 ± 0.0335 | 0.0 / 11.0 |

![GAMMA Alpha Sensitivity](outputs/alpha_sensitivity_gamma.png)

---

## Repository Structure

```text
├── paper/
│   ├── main.tex                  # Full two-column LaTeX manuscript
│   ├── main.pdf                  # Compiled PDF (8 pages, Tectonic 0.17.0)
│   ├── main.md                   # Readable Markdown version
│   ├── tables.tex                # Auto-generated LaTeX result tables
│   ├── references.bib            # Verified BibTeX references (12 entries)
│   └── results_and_discussion.md # Standalone results/ablation/limitations draft
├── models/backbone.py            # Dual-branch ResNet-18 + FiLM UNet-skip OD/OC decoder
├── active_learning/              # acquisition.py, regularizer.py, metrics.py, trainer.py
├── utils/                        # splits.py (StratifiedGroupKFold), data.py
├── kaggle_kernels/               # Self-contained Kaggle GPU scripts for every milestone
│   ├── upper_bound_gamma/
│   ├── upper_bound_olives/
│   ├── al_gamma_s42/
│   ├── al_olives_s42/
│   ├── al_gamma_3seed/
│   ├── al_olives_3seed/
│   ├── alpha_ablation_gamma/
│   └── alpha_ablation_olives/
├── scripts/
│   ├── kaggle_workflow.sh        # Push/status/pull helper
│   ├── plot_alpha_sensitivity.py # Merges JSONs & generates sensitivity plots
│   └── build_paper_tables.py     # Generates paper/tables.tex from summary JSON
├── outputs/                      # Verified JSON metrics & publication figures (.pt/.csv/.log gitignored)
├── run_eda.py                    # Self-contained DuckDB-based EDA & split generator
├── train_upper_bound.py          # Modular upper-bound trainer
├── run_al_experiments.py         # Modular multi-seed AL runner
└── requirements.txt
```

---

## Archived Kaggle Kernels

| Milestone | Kernel URL |
| :--- | :--- |
| EDA & Patient-Safe Splits | https://www.kaggle.com/code/harshtruth/mm-multi-granularity-al-eda |
| GAMMA Upper Bound (`v3`, UNet-skip) | https://www.kaggle.com/code/harshtruth/mm-al-upper-bound-gamma |
| OLIVES Upper Bound (`OCT-only` / `OCT+Clin.`) | https://www.kaggle.com/code/harshtruth/mm-al-upper-bound-olives |
| GAMMA 3-Seed AL ($\alpha=5.0$ + baselines) | https://www.kaggle.com/code/harshtruth/mm-al-gamma-3seed |
| OLIVES 3-Seed AL ($\alpha=5.0$ + baselines) | https://www.kaggle.com/code/harshtruth/mm-al-olives-3seed |
| GAMMA $\alpha$-Ablation ($\{1.0, 2.0, 3.0\}$) | https://www.kaggle.com/code/harshtruth/mm-al-gamma-alpha-ablation |
| OLIVES $\alpha$-Ablation ($\{1.0, 2.0, 3.0\}$) | https://www.kaggle.com/code/harshtruth/mm-al-olives-alpha-ablation |

---

## Reproducing All Experiments via Kaggle CLI

Configure `~/.kaggle/kaggle.json` (excluded by `.gitignore`), then run:

```bash
# 1. EDA & patient-safe split manifests (olives_disease_classification_splits.csv, gamma_splits.csv)
kaggle kernels push -p .
kaggle kernels output harshtruth/mm-multi-granularity-al-eda -p ./outputs

# 2. Full-label upper-bound baselines (Nvidia Tesla T4, FP16 AMP)
kaggle kernels push -p kaggle_kernels/upper_bound_gamma --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle_kernels/upper_bound_olives --accelerator NvidiaTeslaT4
kaggle kernels output harshtruth/mm-al-upper-bound-gamma -p ./outputs
kaggle kernels output harshtruth/mm-al-upper-bound-olives -p ./outputs

# 3. 3-seed AL sweeps (seeds 42, 123, 2026; alpha=5.0 + 3 baselines)
kaggle kernels push -p kaggle_kernels/al_gamma_3seed --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle_kernels/al_olives_3seed --accelerator NvidiaTeslaT4
kaggle kernels output harshtruth/mm-al-gamma-3seed -p ./outputs
kaggle kernels output harshtruth/mm-al-olives-3seed -p ./outputs

# 4. 3-seed alpha-sensitivity ablations (alpha in {1.0, 2.0, 3.0})
kaggle kernels push -p kaggle_kernels/alpha_ablation_gamma --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle_kernels/alpha_ablation_olives --accelerator NvidiaTeslaT4
kaggle kernels output harshtruth/mm-al-gamma-alpha-ablation -p ./outputs
kaggle kernels output harshtruth/mm-al-olives-alpha-ablation -p ./outputs

# 5. Regenerate merged figures, LaTeX tables, and compiled paper PDF
python scripts/plot_alpha_sensitivity.py
python scripts/build_paper_tables.py
tectonic -X compile paper/main.tex --outdir paper
```

*(Seeds: `42, 123, 2026`. Hardware: Kaggle `Nvidia Tesla T4`, FP16 mixed precision.)*
