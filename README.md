# Replication code: inverse optimal taxation and relative-gain welfare weights

**Paper:** *What can marginal tax schedules reveal about a vote-maximising designer? Relative-gain welfare weights and the limits of inverse optimal taxation*

This archive contains the minimum code and fixed public-data extracts needed to rerun the paper's empirical inverse-optimum analysis, stylised forward vote-maximisation model, and vote-slope scenario calculation. The analysis scripts are byte-for-byte copies of the authors' supplementary code. Precomputed results, manuscript files, figures, plotting code, and submission material are omitted. Theoretical propositions are analytical and are not computationally reproduced here.

## Contents

```text
README.md                     This guide
LICENSE                       MIT license for the authors' code and documentation only
requirements.txt              Python dependencies
data_checksums.sha256         SHA-256 hashes of the seven fixed input extracts
code/iot2_core.py             Earnings distributions, welfare weights, inverse estimators
code/iot2_run.py              Empirical analysis and robustness checks
code/iot2_forward.py          Stylised forward model and challenger search
code/iot2_calibration.py      Vote-slope scenario calculation from tax-rate changes
code/build_numbers2.py       Derives paper statistics from newly generated outputs
data/*.csv                    Seven input extracts read by the analysis scripts
tests/test_core.py            Numerical unit checks for the core estimators
```

The seven data files are `tw_schedule_2025.csv`, `earn_moments.csv`, `pit_mr_panel.csv`, `pit_top_panel.csv`, `idd_gini.csv`, `vdem_oecd.csv`, and `tw_comp_panel.csv`. The first six feed the empirical analysis; `tw_comp_panel.csv` feeds the vote-slope scenario calculation. The forward model takes its representative earnings shape from the empirical run's generated `representative_distribution.json`.

## Environment and installation

The reported analysis used **Python 3.11.10**, **NumPy 1.26.3**, **SciPy 1.15.3**, and **pandas 2.1.4** on Linux. These versions are fixed in `requirements.txt`; `statsmodels` is required by the paper-statistics script. The original supplementary archive did not record its `statsmodels` version, so `requirements.txt` specifies a compatible 0.14 release rather than claiming it was the exact version used by the authors. Use Python 3.11 for the closest reproduction. The original research run used a 192-core Linux server; multiprocessing is supported on a workstation but the full forward search can take considerably longer.

From the extracted archive's root directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create and activate the environment with `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then run the same `python -m pip install -r requirements.txt` command.

## Reproduce the analysis

Run the following commands **from the archive root**, in this order. The scripts create their output directories. Set the three BLAS/OpenMP thread limits to one when running the multiprocessing steps; on Linux/macOS use `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`, or set the corresponding `$env:` variables in PowerShell. `NPROC` controls the number of worker processes (default 32); choose a value suitable for your machine. For the reported analysis, leave `NBOOT=500`, `NPERM=9999`, and `NBOOT_POOL=2000` at their script defaults, and leave the forward elasticity `ELAST=0.25` at its default.

```bash
python tests/test_core.py
python code/iot2_run.py data results/empirical
python code/iot2_forward.py results/empirical/representative_distribution.json results/forward
python code/iot2_calibration.py data results/calibration
python code/build_numbers2.py results results/numbers.json
```

For a quick code check, run only the first command. The empirical run includes 10 specifications, held-out earnings bands, uncertainty calculations, placebo comparisons, panel checks, and regressions. The forward run searches across vote slopes, rival schedules, constraints, and tax-rate bounds; it is the most expensive step. The paper reports about 4 minutes for the empirical pipeline with 64 workers and about 35 minutes for the forward search with 80 workers on its server. These are reference timings, not workstation estimates. Reducing bootstrap or permutation counts is useful for a smoke test but does **not** reproduce the reported inference.

## Generated outputs and checks

No generated results are included in this archive. `results/empirical/` contains the fitted models, hold-out predictions, diagnostics, regressions, and the representative distribution; `results/forward/` contains the stationary schedule and challenger-search results; `results/calibration/` contains the vote-slope scenarios. `results/numbers.json` collects the paper's reported statistics from those outputs. The existing manuscript's key empirical figures correspond to 37 informative countries, a median relative-gain rate-space error of about 4.9 percentage points, a median constant-rate error of about 4.3 points, and a median rationalising elasticity of about 0.23. Small numerical variation can arise across platforms or library versions, especially in the global search.

The input extracts are frozen to make the analysis independent of later revisions to public databases. On a Unix-like system, verify them with `sha256sum -c data_checksums.sha256` from the archive root. The checksums were compared with every source data file when this archive was assembled.

The main finite-slope forward searches impose non-negative consumption for every simulated type through the penalty implemented in `code/iot2_forward.py`; the reported constrained solutions satisfy the condition numerically. Unconstrained and non-negative-demogrant variants are generated for robustness. Because the challenger search is numerical, a run that finds no improving challenger establishes only that none was found for the stated policy class, vote slope, constraints, search budget, and numerical tolerance.

## Data provenance and rights

The OECD extracts were retrieved from the [OECD Data Explorer](https://data-explorer.oecd.org/) on **28 September 2026**, except the 2025 Taxing Wages decomposition schedule, retrieved on **3 October 2026**. The latter contains the tax-year-2025 observations at 50–250% of average wages.

| File | Public source |
| --- | --- |
| `tw_schedule_2025.csv` | OECD Taxing Wages decomposition, 2025 tax year |
| `tw_comp_panel.csv` | OECD Taxing Wages comparative indicators |
| `earn_moments.csv` | OECD Earnings Database |
| `pit_mr_panel.csv` | OECD Personal Income Tax marginal-rate panel |
| `pit_top_panel.csv` | OECD Personal Income Tax top rates and thresholds |
| `idd_gini.csv` | OECD Income Distribution Database |
| `vdem_oecd.csv` | V-Dem Country-Year Dataset v16, OECD-country subset |

OECD data are reused under the [OECD data terms](https://www.oecd.org/en/about/terms-conditions.html), subject to source attribution and any dataset-specific or third-party restrictions. The `vdem_oecd.csv` subset comes from the [V-Dem Country-Year Dataset v16](https://doi.org/10.23696/vdemds26), pinned in the source archive to `vdemdata` commit `f4dd26922e658442524dfd954bf14f7ebe622d5d`; V-Dem identifies its dataset license as [CC BY-SA 4.0](https://v-dem.net/about/faq/). Cite the OECD datasets and V-Dem in any reuse of these extracts.

**License scope:** `LICENSE` grants MIT rights only to the authors' original code and this documentation. It does not relicense the OECD or V-Dem inputs. Because the archive contains material with different rights, do not apply a project-wide MIT license to the entire OSF project.
