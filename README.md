# RCSPS

Numerical experiments for **Relativistic Conformal Symplectic Proximal Splitting (RCSPS)** for composite convex optimization.

This repository contains five self-contained Python scripts for the performance benchmarks and structural ablation experiments in Section 6 of the accompanying manuscript. The scripts implement the proposed method and the relevant comparison methods. No external optimization-code checkout is required to invoke them.

## 1. Repository contents and manuscript mapping

| Manuscript section | Experiment | Script | Default output directory |
| --- | --- | --- | --- |
| 6.1 | Stiff quadratic LASSO | `lasso_stiff_csps_paper.py` | `results_lasso_paper/` |
| 6.2 | Synthetic group-LASSO condition-number sweep | `relcsps_group_sparse_paper.py` | `results_group_lasso_paper/` |
| 6.3 | High-dimensional row-group sparse logistic classification | `relcsps_real_logistic_group_sparse_paper.py` | `results_news20_paper/` |
| 6.4.1 | Local linear model comparison | `analyze_relativistic_csps_structure_paper.py` | `results_local_structure_paper/` |
| 6.4.2 | Full nonlinear trajectory ablation | `relativistic_csps_structure_ablation_paper.py` | `results_structure_ablation_paper/` |

The legacy section numbers and internal method names in some scripts and result files are retained for compatibility. `CSPS` or `Relativistic-CSPS` denotes RCSPS in this repository; `CSPS-NS` denotes RCSPS-NS.

## 2. Installation

Download or clone this repository, open a terminal in its root directory, and create an isolated Python environment. Python 3.13 is used in the example below.

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, either activate the environment or replace `python` in the commands below with `.\.venv\Scripts\python.exe`. The four direct third-party dependencies are NumPy, SciPy, Matplotlib and scikit-learn. The versions in `requirements.txt` specify a reference environment in which all five scripts' command-line help entry points were checked; they are not a record of the hardware or software used for the manuscript's original runs. The full numerical benchmarks still require verification in the intended release environment.

## 3. Dataset

The synthetic and local-model experiments generate their inputs internally.

The real-data experiment uses `news20.binary` from the [LIBSVM binary classification datasets](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html).

Download [`news20.binary.bz2`](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/news20.binary.bz2) and place the **compressed file, without extracting or renaming it**, at the following path relative to the repository root:

```text
data_real_group_sparse/
    libsvm_text/
        news20.binary.bz2
```

The script does not download datasets automatically. An alternative data root can be supplied with `--data-home`; its `libsvm_text/` subdirectory must contain the same file. The dataset is not distributed with these scripts.

## 4. Running the experiments

Run the commands from the repository root. These commands use the supplied scripts' full default configurations (not reduced diagnostic mode).

```bash
python lasso_stiff_csps_paper.py
python relcsps_group_sparse_paper.py
python relcsps_real_logistic_group_sparse_paper.py --experiments news20bin
python analyze_relativistic_csps_structure_paper.py
python relativistic_csps_structure_ablation_paper.py
```

Full grid searches, particularly the real-data experiment, may be computationally expensive. Each script accepts `--help`. Use fresh output directories when comparing configurations; the default output directories are separate.

### 4.1. Diagnostic runs (not manuscript results)

```bash
python lasso_stiff_csps_paper.py --quick --out-dir smoke_lasso
python relcsps_group_sparse_paper.py --quick --out-root smoke_group
python relcsps_real_logistic_group_sparse_paper.py --experiments news20bin --quick --out-root smoke_news20
python relativistic_csps_structure_ablation_paper.py --quick --out-dir smoke_ablation
```

The real-data diagnostic still requires the dataset. The local-model script does not provide `--quick`; its default experiment can be run separately. Diagnostic outputs must not be used for manuscript figures or tables.

## 5. Experimental protocol and parameters

### 5.1. Performance benchmarks

| Setting | LASSO | Group-LASSO | news20.binary |
| --- | --- | --- | --- |
| Fixed seed | 7 | 1 | 0 |
| Outer iterations | 600 | 700 | 500 |
| Tuning iterations per candidate | 180 | 180 | 200 |
| Timing repetitions | 5 | 5 | 5 |
| Problem dimensions | 1,200 variables | 800 variables; 100 groups of size 8 | Up to 12,000 samples and 30,000 features |
| Condition number | Approximately 10^4 | Nominal 30, 10^3, 10^4, 10^6 | Real sparse data |
| Regularization | 10^-3 | 0.09 | Ridge 10^-4; group penalty 10^-3 times the critical regularization |

The real-data experiment uses a stratified 70/30 train/test split, row normalization and feature selection using training-set document frequencies. An independent training-objective reference is computed with a maximum of 5,000 iterations and tolerance 10^-10 by default. Test metrics are not used for tuning.

The comparison methods include FISTA, FISTA-BT (adaptive-backtracking implementation), ADLR-FISTA, Free-FISTA and ADMM. The synthetic ADMM solves its quadratic subproblem exactly. The real-data baseline is Inexact-ADMM with 12 accelerated-gradient inner steps and relaxation 1.3, not a one-step linearized ADMM.

RCSPS uses a proximal scale of 1 and an initial time of 10^-3. The step is `tau = tau_mult / sqrt(2*L)`, and the relativistic parameter is `delta_rel = d / v_bar^2` (zero denotes the classical limit). The legacy damping variable `mu_damp` is the square of the manuscript's damping parameter `mu`: `mu = sqrt(mu_damp)`. At zero, the implementation uses the limiting damping law `gamma(t) = 3/t`.

The three supplied performance scripts declare the following RCSPS candidate grids:

- `tau_mult`: 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20.
- `mu_damp`: 0, 10^-5, 10^-4, 10^-3, 10^-2, 0.1, 0.3, 1.
- `delta_rel` (LASSO): 10^-10, 10^-8, 10^-6, 10^-2, 1, 100, 10^4.
- `delta_rel` (group-LASSO and real data): the LASSO grid plus 3*10^4, 10^5, 3*10^5.

The full default Cartesian grids therefore contain 728, 1,040 and 1,040 candidates, respectively. These counts describe the **supplied code defaults**, not an assertion about which grids generated a particular manuscript version. If the manuscript reports positive damping only, its grid, the release scripts, and archived tuning records must be reconciled before citing the release.

Synthetic tuning uses a mean log10 normalized true objective gap; real-data tuning uses a fixed-horizon trapezoidal log10 normalized reference-gap AUC. Performance tuning uses a gap floor of 10^-12; objective-gap plots use a display floor of 10^-14. Plotted gap values are not best-so-far envelopes. See the source constants and emitted parameter audits for the complete baseline search grids and scoring details.

### 5.2. Local linear model comparison

The default finite family contains one polyhedral model (`S = 0`) and two positive-semidefinite noncommuting curved models (`S != 0`, `GS != SG`) for each of the condition numbers 10^3, 10^4 and 10^6. The tangent dimension is 4, and the ambient dimension is 1,200. The curved models retain two representative normal modes; the polyhedral models use the tangent block.

All models use the common reference step `tau_ref = 1/sqrt(2)` and `L_ref = 1`. The asymptotic half-damping is `exp(-3*tau/(2*sqrt(kappa)))`. The script computes spectral radii and discrete-time induced input-output gains from gradient error to tangential KKT residual, at the reference step. The reported worst values are maxima across the models in each family, condition number and method; they are not maxima over all possible step sizes or all admissible problems. The default frequency grid has 8,193 points, with peak refinement and numerical checks. Additional stability-boundary diagnostics are retained in the numerical outputs.

A custom model JSON can be provided with `--config`. The default experiment requires no external configuration file.

### 5.3. Full trajectory structural ablation

The ablation compares RCSPS and its matched RCSPS-NS variant on diagonal quadratic LASSO problems with condition numbers 10^3, 10^4 and 10^6. The default dimension is 1,200, sparsity is 50, regularization is 10^-3, the seed is 7, the formal iteration budget is 600, and each tuning candidate is run for 200 iterations. Timing uses 11 repetitions by default.

The paired protocol tunes RCSPS and applies its parameters directly to RCSPS-NS. The independent protocol uses the same candidate grid and tuning budget for both variants. The default step multipliers are 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8; the damping grid is the eight-value performance grid plus 3; and the speed grid is 0, 10^-8, 10^-6, 10^-2, 1, 100, 10^4, 3*10^4, 10^5, 3*10^5. This gives 900 default candidates per variant (800 if the zero damping value alone is excluded). The score is the mean log10 normalized true gap, with a 10^-14 floor and stability exclusions.

The reported diagnostics include the first iterations reaching 10^-8 and 10^-10, the proximal-gradient residual, and momentum norms. A threshold not reached within the 600-iteration budget is reported as `>600`; the corresponding boundary point is not a successful threshold crossing.

## 6. Figures, tables and numerical outputs

The asset filenames are inherited from the manuscript's LaTeX includes and are not in numerical figure order.

| Manuscript item | Generated relative path |
| --- | --- |
| Figure 1 | `results_lasso_paper/assets/figure-01.pdf` |
| Figure 2 (group-LASSO iterations) | `results_group_lasso_paper/assets/figure-06.pdf` |
| Figure 3 (group-LASSO time) | `results_group_lasso_paper/assets/figure-05.pdf` |
| Figure 4 | `results_news20_paper/assets/figure-04.pdf` |
| Table 2 (local models) | `results_local_structure_paper/assets/table-01.tex` |
| Figure 5 (representative ablation) | `results_structure_ablation_paper/assets/figure-03.pdf` |
| Figure 6 (condition sweep) | `results_structure_ablation_paper/assets/figure-02.pdf` |
| Table 3 (trajectory ablation) | `results_structure_ablation_paper/assets/table-02.tex` |

Figure scripts also export PNG previews. The generated result folders contain raw trajectories (`raw_trajectories.npz`), JSON/CSV summaries, selected parameters, and available boundary/validation audits. The local-model script produces `section_4_8_table.csv`, `section_4_8_per_model_metrics.csv`, and `general_structure_analysis.json` rather than trajectory NPZ files. The original numeric results are not bundled with this initial source package; they can be added to a release after verifying their correspondence with the manuscript.

### Re-exporting existing numerical results

If complete original result directories are available, figures/tables can be regenerated without rerunning solvers, using the following commands. Each command writes to a separate directory.

```bash
python lasso_stiff_csps_paper.py --replot-from results_lasso_paper --out-dir replot_lasso
python relcsps_group_sparse_paper.py --replot-from results_group_lasso_paper --out-root replot_group
python relcsps_real_logistic_group_sparse_paper.py --replot-from results_news20_paper --out-root replot_news20
python analyze_relativistic_csps_structure_paper.py --replot-from results_local_structure_paper --out-dir replot_local
python relativistic_csps_structure_ablation_paper.py --replot-from results_structure_ablation_paper --out-dir replot_ablation
```

Keep the original subdirectory hierarchy and accompanying summary files. The real-data replot command does not require the dataset.

## 7. Reproducibility and interpretation

Fixed seeds control benchmark construction and data splitting. Elapsed times depend on the processor, operating system, numerical libraries and threading configuration. They should not be expected to match bit-for-bit across computers. Retain the original result archives and record the actual hardware/software environment for the manuscript release. Check any parameter-boundary warnings and the local-model audit before interpreting results. The structural ablation supports comparisons for the declared finite models and tested trajectories, not a universal ordering.

## 8. References and citation

The baseline implementations refer to Beck and Teboulle (2009), Aujol et al. (2024, Free-FISTA and adaptive backtracking), Aujol et al. (ADLR-FISTA), and Boyd et al. (2011, ADMM). See the algorithm references in the scripts and the accompanying manuscript. Please cite the accompanying RCSPS paper when its bibliographic details become available and the exact repository release used for reproduction.

Before public distribution, verify the redistribution terms and attribution of any adapted third-party implementations. A repository-wide license should only be added after the authors and relevant rights holders approve it.
