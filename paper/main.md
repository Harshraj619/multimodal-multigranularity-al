# Cost-Aware Multi-Granularity Active Learning for Multi-Modal Ophthalmic Diagnosis

**Author:** Harsh Raj  
**Affiliation:** Department of Computer Science, NITK Surathkal  
**Repository:** [multimodal-multigranularity-al](https://github.com/Harshraj619/multimodal-multigranularity-al)  
**Date:** December 2026  
**LaTeX Source:** [`paper/main.tex`](main.tex) | **Tables:** [`paper/tables.tex`](tables.tex) | **BibTeX:** [`paper/references.bib`](references.bib)

---

## Abstract

Annotation budgets in clinical ophthalmology are sharply asymmetric: obtaining a global patient-level diagnosis ($C_{\mathrm{cheap}}=1$) is far cheaper than annotating dense fine-grained retinal biomarkers or pixel-level optic disc/cup segmentation masks ($C_{\mathrm{exp}}=k$; here $k=5$, using assumed simulated costs). Building on instance-wise supervision-level optimization (Matsuo et al., CVPR 2025), we propose a cost-aware multi-granularity active learning (AL) framework for dual-branch multi-modal ophthalmic diagnosis that jointly selects both *which* unlabelled units to query and *at what granularity*. At each round, we min-max normalize MC-Dropout epistemic uncertainty ($U_{\text{global}}$, BALD) and cross-modal disagreement ($D_{\text{modal}} = \mathrm{JSD}(p(y\mid z_1)\,\|\,p(y\mid z_2))$) across the unlabelled pool, selecting expensive dense queries when $(U_{\text{norm}} + \alpha D_{\text{norm}})/C_{\text{exp}} \ge U_{\text{norm}}/C_{\text{cheap}}$, while regularizing cheap-only batches via cross-modal feature consistency. Across three random seeds (`42, 123, 2026`) at 50% extra budget (excluding seed cost), results reveal a nuanced accuracy–calibration–cost trade-off rather than uniform dominance:
- **OLIVES** (`disease_classification`, 17,469 all-16-biomarker OCT B-scans from 87 patients / 96 patient-eyes under zero-leakage 63/12/12 patient grouping; OCT+Clinical dual-branch): $\alpha=3.0$ attains the highest **AUBC Macro-F1 (`0.8619 ± 0.0114`)** and lowest **Final ECE (`0.0477 ± 0.0076`)**; $\alpha=2.0$ achieves the lowest **Mean ECE (`0.0659 ± 0.0124`)** and highest **Final Macro-F1 (`0.8804 ± 0.0058`)**, **Final AUROC (`0.9740 ± 0.0035`)**, and **AUBC Biomarker Macro-AUROC (`0.6430 ± 0.0199`)**; `random_cheap` narrowly retains the highest **AUBC AUROC (`0.9644 ± 0.0073`)**.
- **GAMMA** (paired 2D Color Fundus + 3D OCT, 8 slices, U-Net-skip FiLM Disc/Cup decoder; $n=15$ test split): `CA-JSD` trails `random_cheap` on **AUBC Macro-F1 (`0.4432 ± 0.0414`)** and **AUBC AUROC (`0.7614 ± 0.0268`)**, improving only selected final-round metrics ($\alpha=2.0$ **Final Macro-F1 `0.6002 ± 0.0906`**, $\alpha=3.0$ **Final AUROC `0.8115 ± 0.0080`**) or calibration under dense querying ($\alpha=5.0$ **Final ECE `0.1139 ± 0.0715`** vs. `random_cheap`'s `0.3718 ± 0.0727`).

---

## 1. Introduction

Deep learning systems for retinal disease diagnosis increasingly integrate complementary clinical modalities—such as optical coherence tomography (OCT), fundus photography, and quantitative clinical measurements—to diagnose diabetic retinopathy (DR), diabetic macular edema (DME), and glaucoma (Prabhushankar et al., 2022; Wu et al., 2023). However, training well-calibrated models (Guo et al., 2017) requires substantial expert supervision, and expert annotation cost is sharply asymmetric: a global case label ($C_{\mathrm{cheap}}=1$) takes seconds, while grading 16 OCT biomarkers per B-scan (Prabhushankar et al., 2022) or manually delineating optic disc/cup (OD/OC) boundaries (Wu et al., 2023; Ronneberger et al., 2015) ($C_{\mathrm{exp}}=k$, e.g., $k \in \{3,5,10\}$) demands substantially more specialist time.

Pool-based active learning (AL) reduces labeling effort by prioritizing informative unlabelled cases (Houlsby et al., 2011; Gal & Ghahramani, 2016; Sener & Savarese, 2018), yet standard single-tier AL selects every queried sample at the same fixed granularity.

**Core Research Question:** Under a fixed annotation budget with assumed asymmetric label costs ($C_{\text{cheap}}=1$ vs. $C_{\text{exp}}=5$), how does dynamically allocating budget between global and dense annotations via fused epistemic uncertainty and cross-modal disagreement affect the trade-off among diagnostic accuracy (Macro-F1, AUROC), dense performance, and calibration (ECE) relative to single-tier AL baselines?

**Contributions:**
1. **Cross-Modal Extension of Instance-Wise Supervision Selection:** Extending instance-wise supervision-level optimization (Matsuo et al., CVPR 2025) from unimodal classification to multi-modal ophthalmic diagnosis, we combine pool-normalized MC-Dropout BALD ($U_{\text{global}}$) with cross-modal JSD ($D_{\text{modal}}$) between lightweight unimodal auxiliary heads, normalized by simulated tier cost.
2. **Dual-Branch Architecture + Consistency Regularization:** Modular ResNet-18 encoders supporting 2D Fundus + 3D OCT (gated slice attention + FiLM U-Net-skip OD/OC decoder) and OCT + Clinical inputs, with cosine + symmetric InfoNCE consistency loss on cheap-only batches.
3. **Leak-Free Multi-Seed Evaluation & Exploratory $\alpha$-Sensitivity Analysis:** Strict patient-grouped OLIVES (63/12/12 patients) and stratified 70/15/15 GAMMA splits across 3 seeds (`42, 123, 2026`), characterizing monotonic allocation on OLIVES vs. a step-threshold transition on GAMMA.

---

## 2. Related Work

- **Active Learning in Medical Imaging:** Deep pool-based AL methods commonly rank unlabelled scans using Bayesian epistemic uncertainty via MC-Dropout (Gal & Ghahramani, 2016) and BALD (Houlsby et al., 2011), predictive entropy, or geometric diversity/core-set sampling (Sener & Savarese, 2018). Standard formulations evaluate acquisition under uniform unit query cost rather than jointly choosing annotation granularity.
- **Multi-Modal Ophthalmic Diagnosis:** Public benchmarks such as OLIVES (Prabhushankar et al., 2022) and GAMMA (Wu et al., 2023) pair OCT, fundus photography, clinical labels, and dense biomarkers/OD-OC masks, enabling multi-modal ResNet-based fusion models (He et al., 2016). Feature-wise conditioning (Perez et al., 2018) and contrastive representation alignment (van den Oord et al., 2018) couple heterogeneous modalities during training.
- **Multi-Granularity & Cost-Aware Supervision:** Most directly related, **Matsuo et al. (CVPR 2025)** introduced *Instance-wise Supervision-level Optimization (ISO)* for unimodal classification, using a Value-to-Cost Ratio to jointly decide which instances to label and whether to request weak or full supervision under a fixed budget. Rather than proposing instance-wise supervision selection itself, we extend this paradigm to *multi-modal* ophthalmic diagnosis using inter-modality predictive disagreement—measured via Jensen-Shannon Divergence (Lin, 1991) between unimodal auxiliary heads—normalized by tier cost to trigger expensive dense queries.

---

## 3. Methodology

- **Dual-branch ResNet-18 network** producing projected embeddings $z_1, z_2 \in \mathbb{R}^{256}$ (LayerNorm + GELU):
  - **GAMMA:** 2D Fundus (multi-scale skip maps) + 3D OCT (8 slices, gated attention pooling) + FiLM U-Net-skip 3-class OD/OC decoder conditioned on $z_2$.
  - **OLIVES:** 2D OCT B-scan + Clinical MLP (`BCVA, CST` $\rightarrow 128 \rightarrow 256$) + 16-biomarker dense head.
  - **Fused Global Head:** 2-layer MLP on $[z_1; z_2]$ with Dropout ($p=0.35$).
  - **Unimodal Auxiliary Heads:** independent dropout-enabled linear heads predicting $p(y\mid z_1)$ and $p(y\mid z_2)$.
- **Acquisition ($T=10$ MC-Dropout passes, cached encoder embeddings for ~10× speedup):**
  - Epistemic uncertainty (BALD): $U_{\text{global}}(x) = H[\frac{1}{T}\sum_t p_t(y\mid x)] - \frac{1}{T}\sum_t H[p_t(y\mid x)]$.
  - Cross-modal disagreement: $D_{\text{modal}}(x) = \mathrm{JSD}(p_1 \,\|\, p_2)$.
  - Min-max normalized across current unlabelled pool $\mathcal{U}$ to $\tilde{u}, \tilde{d} \in [0,1]$ (note sensitivity to single-sample outliers and small-pool variance shrinkage).
  - Cost-normalized scores: $S_{\text{cheap}} = \tilde{u}/C_{\text{cheap}}$ vs. $S_{\text{exp}} = (\tilde{u} + \alpha \tilde{d})/C_{\text{exp}}$.
  - Threshold for $C_{\text{cheap}}=1, C_{\text{exp}}=5$: expensive wins iff $\tilde{d} \ge \frac{4}{\alpha}\tilde{u}$.
- **Objective:** $\mathcal{L} = \mathcal{L}_{\text{global}} + 0.3\mathcal{L}_{\text{uni}} + \lambda_d \mathcal{L}_{\text{dense}}(\mathcal{B}_{\text{exp}}) + 0.25 \mathcal{L}_{\text{cons}}(\mathcal{B}_{\text{cheap}})$, where $\mathcal{L}_{\text{cons}}$ combines cosine alignment and symmetric InfoNCE ($\tau=0.1$).

---

## 4. Experimental Setup

- **OLIVES (`gOLIVES/OLIVES_Dataset`, `disease_classification`):** Three distinct granularity levels: **87 unique patients**, **96 patient-eyes**, and **78,822 individual OCT B-scans** (each B-scan serves as the AL query unit; binary Disease Label: `0`: 36,894; `1`: 41,928). Clinical features `BCVA`/`CST` are missing on 637 of 78,822 rows (`0.81%`) and handled via **train-split median imputation followed by train-split z-score standardization**. HF hosts OCT B-scans only (Near-IR Fundus pending Zenodo). 17,469 B-scans (`22.16%`) have all 16 biomarkers labeled. Zero-leakage `StratifiedGroupKFold` (`n_splits=20,17`, seed 42) grouped strictly by `Patient_ID`: **12,863 train (63 patients) / 2,450 val (12 patients) / 2,156 test (12 patients)** on the all-16-biomarker subset. Clipped `pos_weight` ($\max=25.0$) computed strictly from labeled expensive samples each round.
- **GAMMA (`ctmedtech/GAMMA`):** 100 labeled paired 2D Color Fundus + 3D OCT cases (`0`: 50, `1`: 26, `2`: 24), 8 evenly spaced B-scans (`[16,48,80,112,144,176,208,240]`), stratified **70 / 15 / 15** split. Train mask pixels: bg `99.000%`, disc ring `0.682%`, cup `0.318%`; CE weights `[0.25, 2.5, 12.0]` + weighted soft Dice `[1.0, 3.0]`.
- **Compute, Simulated Costs & Budget Accounting:** Kaggle `NvidiaTeslaT4` GPU, FP16 AMP, seeds `{42, 123, 2026}`, **assumed simulated costs** $C_{\mathrm{cheap}}=1, C_{\mathrm{exp}}=5$ (not measured clinician time). **Initial seed cost is excluded from the 50% extra budget** (`extra_budget_spent = 0` at round 0):
  - **OLIVES:** 643 expensive seed B-scans + 8 rounds × 803 units/round = up to **6,424 extra units** (`49.9%` of 12,863). Reported cumulative `Tier Mix (c / e)` *includes* the 643 seed rows (e.g., `6424.0 / 643.0` = 643 seed + 6,424 queried cheap = 6,424 extra units; `0.0 / 1923.0` = 643 seed + 1,280 queried expensive = 6,400 extra units / `49.8%`, with 3 unspent units/round without cheap backfill).
  - **GAMMA:** 4 expensive seed cases + 7 rounds × 5 units/round = **35 extra units** (`50.0%` of 70). Reported cumulative `Tier Mix (c / e)` *includes* the 4 seed cases (`35.0 / 4.0` = 4 seed + 35 queried cheap = 35 extra units; `0.0 / 11.0` = 4 seed + 7 queried expensive = 35 extra units).
  - Strategies compared: `random_cheap`, `random_exp`, `ST-Unc.` (`single_tier_uncertainty`), and `CA-JSD` (`cost_aware_jsd`, $\alpha \in \{1.0, 2.0, 3.0, 5.0\}$).

---

## 5. Results & Ablation Analysis

### 5.1 Full-Supervision Reference Baselines

These 100%-label runs serve as *reference baselines rather than strict theoretical ceilings* for AL: GAMMA AL at $\alpha=2.0$ (`0.6002` Final Macro-F1) exceeds the full-supervision reference (`0.4861` Test Macro-F1) because the two setups use different training schedules and multi-task loss weights ($\lambda_d=0.75$ with cross-modal consistency regularization and early-stopped per-round retraining in AL vs. $\lambda_d=1.5$ over 40 epochs weighted toward OD/OC segmentation in the reference run), compounded by high variance on the $n=15$ test split.

| Dataset / Variant | Split | Macro-F1 | AUROC | ECE | Dense Metric |
| :--- | :--- | :---: | :---: | :---: | :---: |
| OLIVES `oct_only` | Val | 0.7304 | 0.8403 | 0.1996 | BM: 0.8003 |
| OLIVES `oct_only` | Test | 0.8806 | 0.9273 | 0.0669 | BM: 0.7644 |
| OLIVES `oct+clin.` | Val | **0.7591** | **0.8747** | **0.1557** | BM: 0.7677 |
| OLIVES `oct+clin.` | Test | **0.9074** | **0.9761** | **0.0322** | BM: 0.7628 |
| GAMMA `v3` (U-Net) | Val | 0.6683 | 0.8063 | 0.3041 | D/C: 0.8112 / 0.8306 |
| GAMMA `v3` (U-Net) | Test | 0.4861 | 0.7700 | 0.3853 | D/C: 0.7935 / 0.7925 |

### 5.2 OLIVES 3-Seed $\alpha$-Sensitivity (`mean ± std`)
*`ST-Unc.` = `single_tier_uncertainty`; `CA-JSD` = `cost_aware_jsd`. `Tier Mix (c / e)` shows final cumulative labeled B-scans including the 643 expensive seed rows (seed cost excluded from extra budget). No single strategy leads every column: `random_cheap` narrowly leads AUBC AUROC (`0.9644`), $\alpha=3.0$ leads AUBC F1 (`0.8619`) and Final ECE (`0.0477`), $\alpha=2.0$ leads Mean ECE (`0.0659`), Final F1 (`0.8804`), Final AUROC (`0.9740`), and AUBC BM-AUROC (`0.6430`), and $\alpha=1.0$ leads Final BM-AUROC (`0.6517`).*

| Strategy / $\alpha$ | AUBC F1 ↑ | AUBC AUROC ↑ | Mean ECE ↓ | Final F1 ↑ | Final AUROC ↑ | Final ECE ↓ | AUBC BM-AUROC ↑ | Final BM-AUROC ↑ | Tier Mix (`c / e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_cheap` ($C=1$) | 0.8572 ± 0.0172 | **0.9644 ± 0.0073** | 0.0720 ± 0.0085 | 0.8758 ± 0.0411 | 0.9714 ± 0.0061 | 0.0486 ± 0.0072 | 0.6334 ± 0.0150 | 0.6491 ± 0.0394 | 6424.0 / 643.0 |
| `random_exp` ($C=5$) | 0.8408 ± 0.0219 | 0.9552 ± 0.0110 | 0.0934 ± 0.0103 | 0.8737 ± 0.0187 | 0.9654 ± 0.0117 | 0.0947 ± 0.0417 | 0.6203 ± 0.0229 | 0.6444 ± 0.0077 | 0.0 / 1923.0 |
| `ST-Unc.` ($C=5$) | 0.8507 ± 0.0117 | 0.9590 ± 0.0068 | 0.1047 ± 0.0116 | 0.8513 ± 0.0193 | 0.9598 ± 0.0103 | 0.0870 ± 0.0826 | 0.6017 ± 0.0137 | 0.6077 ± 0.0100 | 0.0 / 1923.0 |
| `CA-JSD` ($\alpha=1.0$) | 0.8600 ± 0.0124 | 0.9643 ± 0.0072 | 0.0734 ± 0.0092 | 0.8631 ± 0.0236 | 0.9733 ± 0.0085 | 0.0496 ± 0.0066 | 0.6362 ± 0.0147 | **0.6517 ± 0.0203** | 5695.7±167.8 / 788.7±33.6 |
| `CA-JSD` ($\alpha=2.0$) | 0.8538 ± 0.0109 | 0.9643 ± 0.0026 | **0.0659 ± 0.0124** | **0.8804 ± 0.0058** | **0.9740 ± 0.0035** | 0.0537 ± 0.0257 | **0.6430 ± 0.0199** | 0.6459 ± 0.0482 | 5199.0±54.9 / 888.0±11.0 |
| `CA-JSD` ($\alpha=3.0$) | **0.8619 ± 0.0114** | 0.9633 ± 0.0026 | 0.0794 ± 0.0089 | 0.8759 ± 0.0420 | 0.9668 ± 0.0095 | **0.0477 ± 0.0076** | 0.6120 ± 0.0246 | 0.6231 ± 0.0377 | 4284.0±300.5 / 1071.0±60.1 |
| `CA-JSD` ($\alpha=5.0$) | 0.8491 ± 0.0244 | 0.9604 ± 0.0094 | 0.1004 ± 0.0073 | 0.8473 ± 0.0042 | 0.9622 ± 0.0026 | 0.0516 ± 0.0114 | 0.6051 ± 0.0215 | 0.6261 ± 0.0313 | 1177.3±113.5 / 1692.3±22.7 |

![OLIVES Alpha Sensitivity](../outputs/alpha_sensitivity_olives.png)

### 5.3 GAMMA 3-Seed $\alpha$-Sensitivity (`mean ± std`)
*`Tier Mix (c / e)` shows final cumulative labeled cases including the 4 expensive seed cases (`35.0 / 4.0` = 4 seed + 35 queried cheap = 35 extra units; `0.0 / 11.0` = 4 seed + 7 queried expensive = 35 extra units).*

| Strategy / $\alpha$ | AUBC F1 ↑ | AUBC AUROC ↑ | Mean ECE ↓ | Final F1 ↑ | Final AUROC ↑ | Final ECE ↓ | Disc Dice ↑ | Cup Dice ↑ | Tier Mix (`c / e`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_cheap` ($C=1$) | **0.4432 ± 0.0414** | **0.7614 ± 0.0268** | 0.2620 ± 0.0180 | 0.5027 ± 0.0359 | 0.7217 ± 0.0792 | 0.3718 ± 0.0727 | 0.0876 ± 0.0965 | 0.0609 ± 0.0762 | 35.0 / 4.0 |
| `random_exp` ($C=5$) | 0.3021 ± 0.0330 | 0.6913 ± 0.0510 | 0.1960 ± 0.0379 | 0.3392 ± 0.0973 | 0.7392 ± 0.0661 | 0.1989 ± 0.0927 | 0.0794 ± 0.0414 | 0.0416 ± 0.0133 | 0.0 / 11.0 |
| `ST-Unc.` ($C=5$) | 0.3787 ± 0.0302 | 0.6798 ± 0.0165 | 0.2242 ± 0.0253 | 0.4573 ± 0.0339 | 0.7352 ± 0.0633 | 0.2766 ± 0.0099 | **0.2777 ± 0.2266** | **0.2251 ± 0.2417** | 0.0 / 11.0 |
| `CA-JSD` ($\alpha=1.0$) | 0.4094 ± 0.0234 | 0.6979 ± 0.0166 | 0.2510 ± 0.0281 | 0.5094 ± 0.1340 | 0.7839 ± 0.0399 | 0.2875 ± 0.1025 | 0.1324 ± 0.0607 | 0.0940 ± 0.0672 | 35.0 / 4.0 |
| `CA-JSD` ($\alpha=2.0$) | 0.4249 ± 0.0087 | 0.7089 ± 0.0296 | 0.2455 ± 0.0315 | **0.6002 ± 0.0906** | 0.8104 ± 0.0399 | 0.3140 ± 0.0663 | 0.1107 ± 0.0640 | 0.0949 ± 0.0624 | 35.0 / 4.0 |
| `CA-JSD` ($\alpha=3.0$) | 0.4191 ± 0.0191 | 0.7157 ± 0.0199 | 0.2448 ± 0.0177 | 0.5384 ± 0.0808 | **0.8115 ± 0.0080** | 0.2607 ± 0.0956 | 0.0447 ± 0.0070 | 0.0167 ± 0.0043 | 35.0 / 4.0 |
| `CA-JSD` ($\alpha=5.0$) | 0.3602 ± 0.0483 | 0.6320 ± 0.0579 | **0.1597 ± 0.0539** | 0.3694 ± 0.1649 | 0.5594 ± 0.1041 | **0.1139 ± 0.0715** | 0.0915 ± 0.0905 | 0.0395 ± 0.0335 | 0.0 / 11.0 |

![GAMMA Alpha Sensitivity](../outputs/alpha_sensitivity_gamma.png)

### 5.4 Monotonic Allocation vs. Step-Threshold Transition
- **OLIVES:** Expensive share of the 6,424 extra budget progresses smoothly (`11% → 19% → 33% → 82%`) across $\alpha \in \{1, 2, 3, 5\}$, peaking in the balanced `19%–33%` range.
- **GAMMA:** Because $\tilde{d}/\tilde{u}$ clusters near a single ratio across only 66 unlabelled cases, $\alpha \in \{1, 2, 3\}$ route `0%` of extra budget to expensive masks (`35.0/4.0`) while $\alpha=5.0$ jumps to `100%` (`0.0/11.0`). On small cohorts, quantile/budget-ratio routing prevents bang-bang switching.

---

## 6. Discussion & Limitations

- **Sample quantity vs. granularity:** Spending $C_{\text{exp}}=5$ displaces 5 cheap labels; over-spending ($\alpha=5.0$) degrades AUBC F1, whereas targeted dense allocation (`19%–33%` of extra budget on OLIVES) improves sample efficiency and tightens final-round variance (Final F1 std `±0.0058` vs. `±0.0411`).
- **Calibration advantage:** Dense supervision improves ECE across both benchmarks (`0.1139` Final ECE on GAMMA $\alpha=5.0$, >3× lower than `random_cheap`; `0.0659` Mean ECE / `0.0477` Final ECE on OLIVES $\alpha=2.0/3.0$).
- **Limitations:**
  1. **OLIVES Near-IR Fundus Pairing Pending:** HF lacks the 1,268 paired Near-IR Fundus images (currently OCT+Clinical; Zenodo `10.5281/zenodo.7105232` integration pending).
  2. **Small GAMMA Test Cohort ($n=15$):** One test error changes accuracy by 6.7%, driving high seed variance.
  3. **Rare OLIVES Biomarkers:** Three ultra-rare classes have zero-count splits under strict patient grouping (`PED (serous)`: 0 train / 10 test; `DRIL`: 64 train / 0 test; `Disruption of RPE`: 14 train / 0 test).
  4. **Simulated Costs & Single Cost Ratio:** $C_{\mathrm{cheap}}=1, C_{\mathrm{exp}}=5$ are assumed simulated costs (not empirically timed clinician measurements); sweeping $C_{\text{exp}} \in \{3,10\}$ remains future work.
  5. **Exploratory $\alpha$ Selection (Model-Selection Bias):** $\alpha$ was swept directly on test metrics as an exploratory sensitivity analysis; confirmatory evaluation requires nested validation-only selection.
  6. **No Formal Statistical Significance Testing:** With only 3 seeds (`42, 123, 2026`), overlapping mean ± std intervals should be interpreted descriptively.
  7. **Min-Max Normalization Sensitivity:** Pool-wise min-max scaling is sensitive to single-sample outliers and small-pool variance shrinkage.

---

## 7. Code & Reproducibility

- **GitHub Repository:** https://github.com/Harshraj619/multimodal-multigranularity-al
- **Hardware & Precision:** Kaggle `Nvidia Tesla T4` GPU, FP16 mixed precision (`torch.amp.autocast` + `GradScaler`)
- **Fixed Seeds:** `42, 123, 2026`
- **Split Manifests:** `olives_disease_classification_splits.csv` (strict 63/12/12 patient-safe split) and `gamma_splits.csv` (stratified 70/15/15 split)
- **Archived Kaggle Kernels:**
  - GAMMA full-supervision reference (`v3`): https://www.kaggle.com/code/harshtruth/mm-al-upper-bound-gamma
  - OLIVES full-supervision reference: https://www.kaggle.com/code/harshtruth/mm-al-upper-bound-olives
  - GAMMA 3-seed AL ($\alpha=5.0$ + baselines): https://www.kaggle.com/code/harshtruth/mm-al-gamma-3seed
  - OLIVES 3-seed AL ($\alpha=5.0$ + baselines): https://www.kaggle.com/code/harshtruth/mm-al-olives-3seed
  - GAMMA $\alpha$-ablation ($\{1.0, 2.0, 3.0\}$): https://www.kaggle.com/code/harshtruth/mm-al-gamma-alpha-ablation
  - OLIVES $\alpha$-ablation ($\{1.0, 2.0, 3.0\}$): https://www.kaggle.com/code/harshtruth/mm-al-olives-alpha-ablation
- **BibTeX References:** [`paper/references.bib`](references.bib)

---

## 8. Conclusion

Extending instance-wise supervision-level optimization (Matsuo et al., CVPR 2025) to multi-modal ophthalmic diagnosis via cross-modal JSD reveals a nuanced accuracy–calibration–cost trade-off rather than uniform dominance. On strictly patient-grouped OLIVES (OCT+Clinical), balanced allocation ($\alpha \in [2.0,3.0]$, `19%–33%` of extra budget on dense labels) improves sample efficiency and calibration—reaching `0.8619 ± 0.0114` AUBC F1 and `0.0477 ± 0.0076` Final ECE ($\alpha=3.0$), and `0.8804 ± 0.0058` Final F1, `0.9740 ± 0.0035` Final AUROC, and `0.0659 ± 0.0124` Mean ECE ($\alpha=2.0$)—while `random_cheap` narrowly retains top AUBC AUROC (`0.9644 ± 0.0073`). On GAMMA (paired Fundus+OCT, $n=15$ test split), `CA-JSD` trails `random_cheap` on AUBC F1/AUROC and only improves selected final-round metrics ($\alpha \in \{2.0,3.0\}$) or calibration under dense supervision ($\alpha=5.0$). Confirmatory claims require measured clinician annotation costs, validation-only $\alpha$ selection, paired Near-IR Fundus integration on OLIVES, and larger multi-seed evaluation with formal significance testing.

---

## Data Availability

Both datasets are publicly available: OLIVES (`gOLIVES/OLIVES_Dataset` on Hugging Face; paired Near-IR Fundus archive at Zenodo `10.5281/zenodo.7105232`) and GAMMA (`ctmedtech/GAMMA` on Hugging Face). All split manifests, JSON logs, LaTeX tables, and reproducible scripts are archived at https://github.com/Harshraj619/multimodal-multigranularity-al.

## Ethics Statement

This research relies exclusively on publicly released, de-identified ophthalmic imaging benchmarks (OLIVES and GAMMA). No new human subjects data were collected, and no additional IRB approval was required. All experiments are retrospective methodological evaluations not intended for direct clinical deployment without prospective validation.
