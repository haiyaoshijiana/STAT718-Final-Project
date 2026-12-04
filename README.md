# SGD-to-SVRG Switching Experiments

Reproducible Ridge and L2-regularized Logistic regression experiments for STAT 718. Five methods are compared: SGD, SVRG, Tuned Fixed, Grid Oracle, and Corrected NSR.

## Files

| File | Purpose |
| --- | --- |
| [ridge_regression.py](ridge_regression.py) | Complete Ridge experiment: simulation, calibration, evaluation, and plots |
| [ridge_regression.md](ridge_regression.md) | Ridge methodology, result tables, figures, and conclusions |
| [logistic_regression.py](logistic_regression.py) | Complete Logistic experiment, including the reference optimizer and supporting summary |
| [logistic_regression.md](logistic_regression.md) | Logistic methodology, result tables, figures, and conclusions |
| [_outputs.py](_outputs.py) | Shared CSV/PNG export, progress messages, and run summaries |
| `figures/` | Experiment figures included in the Markdown reports |
| [requirements.txt](requirements.txt) | Python dependencies and package versions |

This project contains two standalone experiment scripts and their reports. Each script generates its simulated datasets, calibrates the methods, evaluates all scenarios, and exports its results. Run both scripts to reproduce the complete study.

## Setup and execution

Python 3.12 or newer is recommended. From this directory:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python ridge_regression.py
python logistic_regression.py
```

These commands run the full calibration and evaluation, which can take several minutes or longer depending on hardware. For a different output location:

```bash
python ridge_regression.py --output-dir path/to/ridge_results
python logistic_regression.py --output-dir path/to/logistic_results
```

Default output paths are relative to the scripts, regardless of the working directory. Importing either module defines its functions without running the experiment. `run_experiment(output_dir=None)` runs the complete study and returns a dictionary of DataFrames.

Both scripts automatically overwrite existing figures. Each PNG is rendered in memory, written to a temporary file, and then replaces the destination in one operation. If Windows blocks replacement (for example, an image viewer holds the old file open), the new figure is saved with a unique suffix and a warning reports its actual filename. `run_summary.json` lists the saved names under `figure_files`. No PDF files are generated.

## Outputs

Both experiments use the same directory layout and file naming:

```text
results/
  ridge/                      # logistic/ uses the same structure
    tables/
      settings.csv
      tuning_table.csv
      calibration_table.csv
      results.csv
      summary.csv
      paired.csv
      cost_table.csv
      hit_table.csv
      profile_table.csv
      display_settings.csv
      display_tuning.csv
      display_cost.csv
      display_hits.csv
      ...                     # experiment-specific tables
    figures/
      figure_01.png
      figure_02.png
      figure_03.png
    run_summary.json
```

Both scripts print the same four stages: data generation, calibration, evaluation, and figure/export generation. Calibration and evaluation report each completed scenario. Displayed tables use descriptive labels that match their exported filenames.

| Common table | Contents |
| --- | --- |
| `results.csv` | All 320 evaluation records: 8 scenarios × 8 seeds × 5 methods |
| `settings.csv` | Simulated scenario characteristics |
| `tuning_table.csv`, `calibration_table.csv` | Selected parameters and calibration scores |
| `summary.csv`, `paired.csv` | Method summaries and paired cost differences |
| `cost_table.csv`, `hit_table.csv` | Budget-truncated costs and target hit counts |
| `profile_table.csv` | Corrected and full-data NSR trajectories for seed 601 |

Data tables store unrounded values where available. `display_*.csv` files contain the rounded tables printed to the terminal, including their indices. The `scenario` index is included when exporting named cost/hit/support tables.

Ridge additionally exports `data_preview.csv` and `threshold_costs.csv`, plus their displayed versions. Logistic additionally exports `support_table.csv` and its displayed version; its complete threshold calibration display is `display_calibration.csv`. These additional outputs describe features specific to each experiment.

`figure_01.png`, `figure_02.png`, and `figure_03.png` show paired cost differences, NSR diagnostics, and convergence curves, respectively. Only PNG is exported. `run_summary.json` records the experiment name, evaluation row count, and table/figure paths. It serves as an index of the files produced by the run. The Markdown reports are not rewritten by a run.

## Reproducibility

Both scripts define the data-generating process, random seeds, hyperparameter grids, stopping rules, calibration tie breaking, and gradient accounting. Each provides a command-line entry point and exports CSV tables and PNG figures using a noninteractive plotting backend.

Common settings are batch size 64, diagnostic sample size 256, a three-check window, regularization `1e-3`, target gap `1e-4`, and a 50-pass budget. Data generation uses seed 42. Learning-rate calibration uses seeds 901–902, switching calibration 401–405, and evaluation 601–608. Each scenario uses one simulated dataset; evaluation seeds change optimization/diagnostic sampling.

The Grid Oracle is a retrospective benchmark over a finite candidate set. Calibration, reference optimization, objective scoring, and offline diagnostics are excluded from per-run gradient cost. Failed runs contribute 50 passes to the budget-truncated mean. See the companion reports for the complete definitions and limitations.

BLAS thread environment variables are set to one before NumPy is imported. Run each script in a fresh process for this setting to take effect. The pinned dependency versions and fixed random seeds support reproducibility. Numerical libraries and BLAS implementations can still cause small floating-point or image-rendering differences across platforms. The reports include the experiment settings, result tables, and figures for reviewing the study.

## GitHub submission

Commit this directory's Python scripts, Markdown reports, requirements, `.gitignore`, `figures/`, and `results/`. The `results/` directory contains the exported CSV tables, PNG figures, and run summaries and is included in version control. Virtual environments, caches, and logs are excluded by `.gitignore`.
