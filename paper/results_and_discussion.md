# Results and Discussion

All results below report mean $\pm$ std across three random seeds (`42, 123, 2026`) under a fixed annotation budget (5% stratified fully labeled seed set plus up to 50% of the full-cheap training cost in additional queries, with $C_{\text{cheap}} = 1$ and $C_{\text{exp}} = 5$). Complete LaTeX tables are in [`paper/tables.tex`](tables.tex), and sensitivity plots are saved in [`outputs/alpha_sensitivity_olives.png`](../outputs/alpha_sensitivity_olives.png) and [`outputs/alpha_sensitivity_gamma.png`](../outputs/alpha_sensitivity_gamma.png).

---

## 1. Results

### OLIVES (`disease_classification`, Dual-Branch OCT + Clinical)
Using strictly patient-safe splits (`63` train = `12,863`, `12` val = `2,450`, `12` test = `2,156` all-16-biomarker rows; zero patient overlap), the 100%-label `OCT+Clinical` upper bound reaches Test Macro-F1 `0.9074`, AUROC `0.9761`, ECE `0.0322`, and Biomarker Macro-AUROC `0.7628`.

Under the 50% annotation budget, our proposed `cost_aware_jsd` selector outperforms all three single-tier baselines in the intermediate $\alpha$ regime:
- **$\alpha = 3.0$ (`4,284.0 ± 300.5` cheap / `1,071.0 ± 60.1` exp, ~33% expensive budget):** achieves the highest **AUBC Macro-F1 (`0.8619 ± 0.0114`)**, outperforming `random_cheap` (`0.8572 ± 0.0172`), `single_tier_uncertainty` (`0.8507 ± 0.0117`), and `random_exp` (`0.8408 ± 0.0219`). It also delivers the best **Final ECE (`0.0477 ± 0.0076`)**.
- **$\alpha = 2.0$ (`5,199.0 ± 54.9` cheap / `888.0 ± 11.0` exp, ~19% expensive budget):** achieves the strongest overall balance across accuracy, calibration, and dense biomarker learning—winning **Mean ECE (`0.0659 ± 0.0124`)**, **Final Macro-F1 (`0.8804 ± 0.0058`, vs. `0.8758 ± 0.0411` for `random_cheap`)**, **Final AUROC (`0.9740 ± 0.0035`, matching 99.8% of the `0.9761` full-label ceiling)**, and **AUBC Biomarker Macro-AUROC (`0.6430 ± 0.0199`)**.
- **$\alpha = 1.0$ (`5,695.7 ± 167.8` cheap / `788.7 ± 33.6` exp, ~11% expensive budget):** achieves the best **Final Biomarker Macro-AUROC (`0.6517 ± 0.0203`)** while still exceeding `random_cheap` on AUBC Macro-F1 (`0.8600 ± 0.0124`).
- **$\alpha = 5.0$ (`1,177.3 ± 113.5` cheap / `1,692.3 ± 22.7` exp, ~82% expensive budget):** over-allocates budget to expensive labels, dropping AUBC Macro-F1 to `0.8491 ± 0.0244` and worsening Mean ECE to `0.1004 ± 0.0073`.

### GAMMA (Paired 2D Color Fundus + 3D OCT, UNet-Skip FiLM Decoder)
On GAMMA (`70` train / `15` val / `15` test, `8` evenly spaced OCT B-scans per volume), fixing the decoder with multi-scale UNet skip connections and class-weighted Dice + CE lifted full-label Test Disc Dice from `0.4030` to `0.7935` and Cup Dice from `0.0000` to `0.7925` (`v3` upper bound: Macro-F1 `0.4861`, AUROC `0.7700`, ECE `0.3853`; earlier `v2` classification-dominant upper bound: Macro-F1 `0.6162`, AUROC `0.8139`, ECE `0.3212`).

In the 3-seed AL benchmark (`4` stratified seed cases + `35` extra budget units):
- **Late-budget diagnostic gains ($\alpha = 2.0, 3.0$):** `cost_aware_jsd` at **$\alpha = 2.0$** reaches the highest **Final Macro-F1 (`0.6002 ± 0.0906`)**—a `+0.0975` gain over `random_cheap` (`0.5027 ± 0.0359`) and `+0.1429` over `single_tier_uncertainty` (`0.4573 ± 0.0339`)—with low AUBC variance (`0.4249 ± 0.0087`). At **$\alpha = 3.0$**, it achieves the highest **Final AUROC (`0.8115 ± 0.0080`)**. Because `alpha ∈ {1.0, 2.0, 3.0}` all selected cheap queries under this budget (`35.0 / 4.0`), these late-budget gains isolate the value of uncertainty ranking combined with cross-modal feature-consistency regularization on cheap-only batches.
- **Calibration gain ($\alpha = 5.0$):** When $\alpha = 5.0$ switches queries to the expensive segmentation tier (`0.0 / 11.0`), accuracy drops due to 5× fewer labeled cases (`AUBC F1 = 0.3602 ± 0.0483`), but calibration improves dramatically—achieving the best **Mean ECE (`0.1597 ± 0.0539`)** and **Final ECE (`0.1139 ± 0.0715`)**, over `3×` lower than `random_cheap` (`0.3718 ± 0.0727`).
- **Segmentation performance:** `single_tier_uncertainty` (all-expensive, `0.0 / 11.0`) achieved the highest Final Disc (`0.2777 ± 0.2266`) and Cup Dice (`0.2251 ± 0.2417`) under the tiny `11`-mask total budget, highlighting the gap relative to the 70-mask upper bound (`0.7935 / 0.7925`).

---

## 2. Ablation Analysis: Monotonic Allocation vs. Step-Threshold Transition

With both $U_{\text{global}}$ and $D_{\text{modal}}$ min-max normalized to $[0, 1]$ across the unlabeled pool and $C_{\text{cheap}} = 1, C_{\text{exp}} = 5$, the selector purchases an expensive dense label whenever:

$$\frac{U_{\text{norm}} + \alpha D_{\text{norm}}}{5} \ge U_{\text{norm}} \iff D_{\text{norm}} \ge \frac{4}{\alpha} U_{\text{norm}}.$$

This simple inequality explains the starkly different behaviors across the two benchmarks:

1. **Smooth, monotonic budget allocation on OLIVES:** Across `12,220` unlabeled samples spanning diverse clinical states (`BCVA, CST`) and OCT morphologies, the joint $(U_{\text{norm}}, D_{\text{norm}})$ distribution spans the full unit square smoothly. Increasing $\alpha$ shifts the linear boundary $D_{\text{norm}} = \frac{4}{\alpha} U_{\text{norm}}$ continuously, yielding a smooth progression in expensive-budget share: **`11%`** ($\alpha=1.0$) $\rightarrow$ **`19%`** ($\alpha=2.0$) $\rightarrow$ **`33%`** ($\alpha=3.0$) $\rightarrow$ **`82%`** ($\alpha=5.0$). Downstream performance peaks in the balanced **`19%–33%`** expensive regime ($\alpha \in [2.0, 3.0]$), where dense biomarker supervision complements broad global coverage without starving the model of labeled examples.
2. **Sharp step-threshold transition on GAMMA:** With only `66` unlabeled cases and tightly coupled 2D Fundus + 3D OCT embeddings, normalized disagreement $D_{\text{norm}}$ relative to $U_{\text{norm}}$ crosses the decision boundary nearly uniformly across the pool. Consequently, $\alpha \in \{1.0, 2.0, 3.0\}$ all allocate **`0%`** of extra budget to expensive masks (`35 / 4`), while $\alpha = 5.0$ jumps sharply to **`100%`** expensive (`0 / 11`). This reveals a practical design insight for future work: on small datasets, a **fixed linear weight $\alpha$** can cause bang-bang switching, whereas a **quantile/budget-ratio constraint** (e.g., routing the top-$q\%$ highest-$D_{\text{norm}}$ samples per round to expensive) would smoothly enforce mixed-granularity querying at any dataset size.

---

## 3. Limitations

1. **Pending Zenodo Near-IR Fundus Pairing on OLIVES:** The Hugging Face release (`gOLIVES/OLIVES_Dataset`) contains OCT B-scans and tabular clinical/biomarker labels only; the `1,268` paired Near-IR Fundus images must be obtained from the official Zenodo archive (`10.5281/zenodo.7105232`). Accordingly, all OLIVES experiments reported here use a **dual-branch OCT + Clinical (`BCVA, CST`)** setup rather than Fundus + OCT. Re-running OLIVES with true paired Near-IR Fundus + OCT is expected to provide richer visual cross-modal disagreement and remains the primary next validation step.
2. **Small Test Split & Variance on GAMMA ($n = 15$):** While GAMMA validates true paired 2D Color Fundus + 3D OCT + Disc/Cup segmentation end-to-end, its `100` publicly labeled training cases yield a `70 / 15 / 15` split. Each test case represents `6.7%` of test accuracy, driving elevated standard deviations (e.g., Final F1 std up to `±0.1649` and Disc/Cup Dice std up to `±0.2417`) and preventing fine-grained separation between strategies at small seed sizes (`4` samples).
3. **Extreme Biomarker Imbalance Under Patient-Safe Grouping on OLIVES:** Enforcing strict zero-leakage patient-level splits (`63 / 12 / 12` patients) avoids the visit/duplicate leakage documented in the dataset card (e.g., Patient `#61` W8/W12 duplicates), but concentrates ultra-rare biomarkers into single patients: `PED (serous)` has `0 / 12,863` train positives (`10` test positives), while `DRIL` and `Disruption of RPE` have `0 / 2,156` test positives. Biomarker Macro-AUROC therefore averages over the `13/16` (Val) and `14/16` (Test) classes with both labels present.
4. **Single Cost Ratio Evaluated ($C_{\text{exp}} = 5$):** Experiments focus on $C_{\text{cheap}} = 1, C_{\text{exp}} = 5$. Evaluating additional cost ratios ($C_{\text{exp}} \in \{3, 10\}$) and adaptive budget-ratio routing will further characterize the Pareto frontier between accuracy, dense biomarker/segmentation fidelity, and calibration.
