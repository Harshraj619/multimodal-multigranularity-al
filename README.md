# Cost-Aware Multi-Granularity Active Learning for Multi-Modal Ophthalmic Diagnosis

Paper: [`paper/main.pdf`](paper/main.pdf) | Source: [`paper/main.tex`](paper/main.tex) | Repository: https://github.com/Harshraj619/multimodal-multigranularity-al

This repository implements cost-aware multi-granularity active learning (AL) for dual-branch ophthalmic diagnosis under asymmetric simulated annotation costs: a cheap global label (`C_cheap = 1`) versus an expensive dense annotation (`C_exp = 5`: 16 binary OCT biomarkers on OLIVES, or optic disc/cup segmentation masks on GAMMA).

At each AL round, MC-Dropout epistemic uncertainty (BALD, `U_global`) and cross-modal disagreement (`D_modal = JSD(p(y|z_1) || p(y|z_2))` between unimodal auxiliary heads) are min-max normalized over the current unlabeled pool. An expensive dense label is preferred over a cheap label when `(u_norm + alpha * d_norm) / C_exp >= u_norm / C_cheap`. Cheap-only samples in each batch are regularized with a cosine + symmetric InfoNCE consistency loss on `(z_1, z_2)`.

## Datasets and Splits

- **OLIVES (`gOLIVES/OLIVES_Dataset`, `disease_classification`):** 87 unique patients, 96 patient-eyes, and 78,822 OCT B-scans. The Hugging Face release omits the 1,268 paired Near-IR Fundus images (Zenodo `10.5281/zenodo.7105232`), so runs use an **OCT + Clinical (`BCVA`, `CST`)** dual-branch setup. Missing `BCVA`/`CST` values (637 of 78,822 rows, 0.81%) are filled with train-split medians and z-score standardized using train-split statistics. On the 17,469 B-scans with all 16 biomarkers annotated, two-stage `StratifiedGroupKFold` grouped by `Patient_ID` produces zero-overlap splits: 12,863 train (63 patients) / 2,450 val (12 patients) / 2,156 test (12 patients). Initial seed: 643 expensive B-scans (5%), excluded from the 50% extra query budget (up to 6,424 units over 8 rounds).
- **GAMMA (`ctmedtech/GAMMA`):** 100 labeled paired 2D Color Fundus + 3D OCT cases (8 evenly spaced slices `[16, 48, 80, 112, 144, 176, 208, 240]`, optic disc/cup masks). Stratified split: 70 train / 15 val / 15 test. Initial seed: 4 expensive cases, excluded from the 50% extra query budget (35 units over 7 rounds).

## Results (3 Seeds: `42, 123, 2026`, `mean ± std`, 50% Extra Budget)

`ST-Unc.` = `single_tier_uncertainty`; `CA-JSD` = `cost_aware_jsd`. `Tier Mix (c / e)` reports final cumulative labeled counts **including** the initial expensive seed set (seed cost excluded from the extra budget). Standard deviations use `numpy.std` (`ddof=0`). Note that `alpha` was swept directly on test metrics as an exploratory sensitivity analysis, and no formal significance tests were run with `n=3` seeds.

### OLIVES (OCT + Clinical, 17,469 All-16-Biomarker B-Scans)

Full-supervision reference (`oct_plus_clinical`, 100% train, `best_epoch=2`): Test Macro-F1 `0.9074`, AUROC `0.9761`, ECE `0.0322`, BM-AUROC `0.7628` (14/16 valid classes).

| Strategy / alpha | AUBC F1 | AUBC AUROC | Mean ECE | Final F1 | Final AUROC | Final ECE | AUBC BM-AUROC | Final BM-AUROC | Tier Mix (`c / e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_cheap` (`C=1`) | 0.8572 ± 0.0172 | **0.9644 ± 0.0073** | 0.0720 ± 0.0085 | 0.8758 ± 0.0411 | 0.9714 ± 0.0061 | 0.0486 ± 0.0072 | 0.6334 ± 0.0150 | 0.6491 ± 0.0394 | 6424.0 / 643.0 |
| `random_exp` (`C=5`) | 0.8408 ± 0.0219 | 0.9552 ± 0.0110 | 0.0934 ± 0.0103 | 0.8737 ± 0.0187 | 0.9654 ± 0.0117 | 0.0947 ± 0.0417 | 0.6203 ± 0.0229 | 0.6444 ± 0.0077 | 0.0 / 1923.0 |
| `ST-Unc.` (`C=5`) | 0.8507 ± 0.0117 | 0.9590 ± 0.0068 | 0.1047 ± 0.0116 | 0.8513 ± 0.0193 | 0.9598 ± 0.0103 | 0.0870 ± 0.0826 | 0.6017 ± 0.0137 | 0.6077 ± 0.0100 | 0.0 / 1923.0 |
| `CA-JSD` (`alpha=1.0`) | 0.8600 ± 0.0124 | 0.9643 ± 0.0072 | 0.0734 ± 0.0092 | 0.8631 ± 0.0236 | 0.9733 ± 0.0085 | 0.0496 ± 0.0066 | 0.6362 ± 0.0147 | **0.6517 ± 0.0203** | 5695.7±167.8 / 788.7±33.6 |
| `CA-JSD` (`alpha=2.0`) | 0.8538 ± 0.0109 | 0.9643 ± 0.0026 | **0.0659 ± 0.0124** | **0.8804 ± 0.0058** | **0.9740 ± 0.0035** | 0.0537 ± 0.0257 | **0.6430 ± 0.0199** | 0.6459 ± 0.0482 | 5199.0±54.9 / 888.0±11.0 |
| `CA-JSD` (`alpha=3.0`) | **0.8619 ± 0.0114** | 0.9633 ± 0.0026 | 0.0794 ± 0.0089 | 0.8759 ± 0.0420 | 0.9668 ± 0.0095 | **0.0477 ± 0.0076** | 0.6120 ± 0.0246 | 0.6231 ± 0.0377 | 4284.0±300.5 / 1071.0±60.1 |
| `CA-JSD` (`alpha=5.0`) | 0.8491 ± 0.0244 | 0.9604 ± 0.0094 | 0.1004 ± 0.0073 | 0.8473 ± 0.0042 | 0.9622 ± 0.0026 | 0.0516 ± 0.0114 | 0.6051 ± 0.0215 | 0.6261 ± 0.0313 | 1177.3±113.5 / 1692.3±22.7 |

Note: `random_exp` and `ST-Unc.` spend 6,400 extra units (49.8%, 160 expensive/round, no cheap backfill); `random_cheap` and `CA-JSD` spend 6,424 extra units (49.9%).

Plot: [`outputs/alpha_sensitivity_olives.png`](outputs/alpha_sensitivity_olives.png)

### GAMMA (2D Color Fundus + 3D OCT, 8 Slices, `n=15` Test Split)

Full-supervision reference (`v3`, U-Net-skip FiLM decoder, `lambda_dense=1.5`, 40 epochs): Test Disc Dice `0.7935`, Cup Dice `0.7925`, Macro-F1 `0.4861`, AUROC `0.7700`, ECE `0.3853`.

| Strategy / alpha | AUBC F1 | AUBC AUROC | Mean ECE | Final F1 | Final AUROC | Final ECE | Disc Dice | Cup Dice | Tier Mix (`c / e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_cheap` (`C=1`) | **0.4432 ± 0.0414** | **0.7614 ± 0.0268** | 0.2620 ± 0.0180 | 0.5027 ± 0.0359 | 0.7217 ± 0.0792 | 0.3718 ± 0.0727 | 0.0876 ± 0.0965 | 0.0609 ± 0.0762 | 35.0 / 4.0 |
| `random_exp` (`C=5`) | 0.3021 ± 0.0330 | 0.6913 ± 0.0510 | 0.1960 ± 0.0379 | 0.3392 ± 0.0973 | 0.7392 ± 0.0661 | 0.1989 ± 0.0927 | 0.0794 ± 0.0414 | 0.0416 ± 0.0133 | 0.0 / 11.0 |
| `ST-Unc.` (`C=5`) | 0.3787 ± 0.0302 | 0.6798 ± 0.0165 | 0.2242 ± 0.0253 | 0.4573 ± 0.0339 | 0.7352 ± 0.0633 | 0.2766 ± 0.0099 | **0.2777 ± 0.2266** | **0.2251 ± 0.2417** | 0.0 / 11.0 |
| `CA-JSD` (`alpha=1.0`) | 0.4094 ± 0.0234 | 0.6979 ± 0.0166 | 0.2510 ± 0.0281 | 0.5094 ± 0.1340 | 0.7839 ± 0.0399 | 0.2875 ± 0.1025 | 0.1324 ± 0.0607 | 0.0940 ± 0.0672 | 35.0 / 4.0 |
| `CA-JSD` (`alpha=2.0`) | 0.4249 ± 0.0087 | 0.7089 ± 0.0296 | 0.2455 ± 0.0315 | **0.6002 ± 0.0906** | 0.8104 ± 0.0399 | 0.3140 ± 0.0663 | 0.1107 ± 0.0640 | 0.0949 ± 0.0624 | 35.0 / 4.0 |
| `CA-JSD` (`alpha=3.0`) | 0.4191 ± 0.0191 | 0.7157 ± 0.0199 | 0.2448 ± 0.0177 | 0.5384 ± 0.0808 | **0.8115 ± 0.0080** | 0.2607 ± 0.0956 | 0.0447 ± 0.0070 | 0.0167 ± 0.0043 | 35.0 / 4.0 |
| `CA-JSD` (`alpha=5.0`) | 0.3602 ± 0.0483 | 0.6320 ± 0.0579 | **0.1597 ± 0.0539** | 0.3694 ± 0.1649 | 0.5594 ± 0.1041 | **0.1139 ± 0.0715** | 0.0915 ± 0.0905 | 0.0395 ± 0.0335 | 0.0 / 11.0 |

Note: `35.0 / 4.0` = 4 seed + 35 queried cheap (35 extra units); `0.0 / 11.0` = 4 seed + 7 queried expensive (35 extra units). Because `alpha=2.0` uses `lambda_dense=0.75` and checkpoints purely on `val_macro_f1` (vs. `lambda_dense=1.5` weighted toward OD/OC Dice in `v3`), its Final F1 exceeds the `v3` reference baseline while Dice is much lower.

Plot: [`outputs/alpha_sensitivity_gamma.png`](outputs/alpha_sensitivity_gamma.png)

## Repository Structure

```text
paper/
  main.tex              LaTeX manuscript
  main.pdf              Compiled PDF (9 pages, Tectonic 0.17.0)
  tables.tex            Generated LaTeX result tables
  references.bib        Verified BibTeX references (13 entries)
models/
  backbone.py           Dual-branch ResNet-18 + FiLM U-Net-skip decoder
active_learning/
  acquisition.py        BALD, JSD, min-max norm, cost-normalized selection
  regularizer.py        Cosine + symmetric InfoNCE consistency loss
  metrics.py            Macro-F1, AUROC, ECE, Dice, AUBC
  trainer.py            Modular AL trainer loop
utils/
  splits.py             Two-stage StratifiedGroupKFold split and leakage check
  data.py               Manifest-backed PyTorch dataset wrapper
kaggle_kernels/         Self-contained scripts executed on Kaggle T4 GPUs
  upper_bound_gamma/
  upper_bound_olives/
  al_gamma_s42/
  al_olives_s42/
  al_gamma_3seed/
  al_olives_3seed/
  alpha_ablation_gamma/
  alpha_ablation_olives/
scripts/
  kaggle_workflow.sh    Push/status/pull helper for the EDA kernel
  plot_alpha_sensitivity.py  Merges JSON outputs and writes sensitivity plots
  build_paper_tables.py      Writes paper/tables.tex from summary JSON
outputs/                Committed JSON metrics and PNG plots (.pt/.csv/.log ignored)
run_eda.py              DuckDB-based EDA and split generator
train_upper_bound.py    Modular full-supervision reference trainer
run_al_experiments.py   Modular multi-seed AL runner
requirements.txt        Python dependencies
```

The reported JSON outputs were generated by the self-contained scripts in `kaggle_kernels/` (which stream Hugging Face data into `/tmp`, use clipped `pos_weight` on OLIVES and class-weighted CE + soft Dice on GAMMA, and cache frozen encoder features during MC-Dropout scoring).

## Setup and Reproduction

Install local dependencies (for table generation, plotting, and compiling LaTeX):

```bash
pip install -r requirements.txt
# run_eda.py installs duckdb automatically when executed on Kaggle
```

Configure `~/.kaggle/kaggle.json` (gitignored), then run the Kaggle T4 (`FP16 AMP`) kernels:

```bash
# 1. EDA and split manifests
kaggle kernels push -p .
kaggle kernels output harshtruth/mm-multi-granularity-al-eda -p ./outputs

# 2. Full-supervision reference baselines
kaggle kernels push -p kaggle_kernels/upper_bound_gamma --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle_kernels/upper_bound_olives --accelerator NvidiaTeslaT4
kaggle kernels output harshtruth/mm-al-upper-bound-gamma -p ./outputs
kaggle kernels output harshtruth/mm-al-upper-bound-olives -p ./outputs

# 3. 3-seed AL sweeps (seeds 42, 123, 2026; alpha=5.0 and baselines)
kaggle kernels push -p kaggle_kernels/al_gamma_3seed --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle_kernels/al_olives_3seed --accelerator NvidiaTeslaT4
kaggle kernels output harshtruth/mm-al-gamma-3seed -p ./outputs
kaggle kernels output harshtruth/mm-al-olives-3seed -p ./outputs

# 4. 3-seed alpha ablations (alpha in {1.0, 2.0, 3.0})
kaggle kernels push -p kaggle_kernels/alpha_ablation_gamma --accelerator NvidiaTeslaT4
kaggle kernels push -p kaggle_kernels/alpha_ablation_olives --accelerator NvidiaTeslaT4
kaggle kernels output harshtruth/mm-al-gamma-alpha-ablation -p ./outputs
kaggle kernels output harshtruth/mm-al-olives-alpha-ablation -p ./outputs

# 5. Regenerate summary JSON, plots, LaTeX tables, and PDF
python scripts/plot_alpha_sensitivity.py
python scripts/build_paper_tables.py
tectonic -X compile paper/main.tex --outdir paper
```

## Kaggle Kernels

| Milestone | URL |
| :--- | :--- |
| EDA & splits | https://www.kaggle.com/code/harshtruth/mm-multi-granularity-al-eda |
| GAMMA reference (`v3`, U-Net skips) | https://www.kaggle.com/code/harshtruth/mm-al-upper-bound-gamma |
| OLIVES reference (`oct_only`, `oct_plus_clinical`) | https://www.kaggle.com/code/harshtruth/mm-al-upper-bound-olives |
| GAMMA 3-seed AL (`alpha=5.0` + baselines) | https://www.kaggle.com/code/harshtruth/mm-al-gamma-3seed |
| OLIVES 3-seed AL (`alpha=5.0` + baselines) | https://www.kaggle.com/code/harshtruth/mm-al-olives-3seed |
| GAMMA alpha ablation (`{1.0, 2.0, 3.0}`) | https://www.kaggle.com/code/harshtruth/mm-al-gamma-alpha-ablation |
| OLIVES alpha ablation (`{1.0, 2.0, 3.0}`) | https://www.kaggle.com/code/harshtruth/mm-al-olives-alpha-ablation |
