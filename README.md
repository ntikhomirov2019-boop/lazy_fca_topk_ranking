# Project "Lazy FCA top-k ranking"

Binary classification using Lazy Formal Concept Analysis (FCA) with top-k candidate pattern ranking. Educational project.

## Authors

Nikita Tikhomirov - dataset selection, EDA, baselines, report, presentation

Roman Kuznetsov - dataset selection, algorithm implementation, experiments, statistics

## Task

Binary classification of tabular data using the lazy FCA method. For each test object, candidate patterns are generated "on the fly" using the meet operation, ranked by metrics (precision, support, self-designed pvalue), and the top-k patterns vote to determine the class.

This project uses data from UCI Machine learning repository.
**Main dataset**: German Credit Data (https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)

**Secondary dataset**: Tic-Tac-Toe Endgame
(https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame) - used as a sanity check on fully categorical, deterministic data.

## Data

The datasets have been placed in /src:

- `german_data.csv` — [German Credit](https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip)
  (1000 instances, 20 features: 7 numeric + 13 categorical, 70/30 class imbalance)
- `tic-tac-toe_data.csv` — [Tic-Tac-Toe Endgame](https://archive.ics.uci.edu/static/public/101/tic-tac-toe+endgame.zip)
  (958 instances, 9 categorical features, 65/35 class imbalance)

## Repository structure:

```
├── reports/
│   ├──final_lazy_fca_topk_ranking_pres.pptx
│   └── lazy_fca_report.pdf
├── notebooks/
│   ├── 01_eda_german_credit.ipynb
│   ├── 02_eda_tic_tac_toe.ipynb
│   ├── 03_baselines.ipynb    # kNN, LogReg, RF
│   └── 04_topk_lazy_fca.ipynb # deprecated
├── src/
│   ├── __init__.py
│   ├── data.py               # Dataset loaders
│   ├── descriptions.py       # Description space
│   ├── plots_for_eda.py      # Visualization helpers
│   ├── Lazy_FCA_class.py
│   ├── Lazy_FCA_experiment.py
│   ├── Lazy_FCA_validation.py
|   ├── tic-tac-toe_data.csv
│   ├── german_data.csv
│   ├── experiment_results.txt
│   ├── best_tic_tac_toe_params.json
│   └── best_german_credit_params.json
├── .gitignore
├── README.md
└── requirements.txt
