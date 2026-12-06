# Project "Lazy FCA top-k ranking"

Binary classification using Lazy Formal Concept Analysis (FCA) with top-k candidate pattern ranking. Educational project.

## Authors

Nikita Tikhomirov (responsible for dataset selection, EDA, descriptions, presentation and report)
Roman Kuznetsov (responsible for technical implementation)

## Task

Binary classification of tabular data using the lazy FCA method. For each test object, candidate patterns are generated "on the fly" (generalizations with training objects), ranked by metrics (precision, support, lift, locality, hybrid), and the top-k patterns vote to determine the class.

This project uses data from UCI Machine learning repository.
**Main dataset**: German Credit Data (https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)

**Secondary dataset**: Tic-Tac-Toe Endgame
(https://archive.ics.uci.edu/dataset/101/tic+tac+toe+endgame) - used as a sanity check on fully categorical, deterministic data.

## Data

Download the datasets manually and place them in `data/raw/`:

- `german.data` — [German Credit](https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip)
  (1000 instances, 20 features: 7 numeric + 13 categorical, 70/30 class imbalance)
- `tic-tac-toe.data` — [Tic-Tac-Toe Endgame](https://archive.ics.uci.edu/static/public/101/tic-tac-toe+endgame.zip)
  (958 instances, 9 categorical features, 65/35 class imbalance)

Files in `data/raw/` are **not committed** to Git (see `.gitignore`).

## Repository structure:

lazy_fca_topk_ranking/

├── notebooks/

│   ├── .gitkeep

│   ├── 01_eda_german_credit.ipynb

│   ├── 02_eda_tic_tac_toe.ipynb

│   └── 04_topk_lazy_fca.ipynb

├── reports/

│   └── .gitkeep

├── src/

│   ├── __init__.py

│   ├── data.py

│   ├── descriptions.py

│   └── plots_for_eda.py

├── .gitignore

├── README.md

├── description.gitkeep

└── requirements.txt