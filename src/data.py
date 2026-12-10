"""Загрузка датасета German Credit (Statlog, UCI).

Файл german.data: 1000 строк, 21 колонка (20 признаков + target).
Целевая переменная в исходнике: 1 = good, 2 = bad.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


COLUMNS = [
    "checking_status",        # 1  категориальный
    "duration",               # 2  числовой
    "credit_history",         # 3  категориальный
    "purpose",                # 4  категориальный
    "credit_amount",          # 5  числовой
    "savings_status",         # 6  категориальный
    "employment",             # 7  категориальный
    "installment_commitment", # 8  числовой
    "personal_status",        # 9  категориальный
    "other_parties",          # 10 категориальный
    "residence_since",        # 11 числовой
    "property_magnitude",     # 12 категориальный
    "age",                    # 13 числовой
    "other_payment_plans",    # 14 категориальный
    "housing",                # 15 категориальный
    "existing_credits",       # 16 числовой
    "job",                    # 17 категориальный
    "num_dependents",         # 18 числовой
    "own_telephone",          # 19 категориальный
    "foreign_worker",         # 20 категориальный
    "class",                  # 21 target: 1=good, 2=bad
]

NUMERIC_COLUMNS = [
    "duration", "credit_amount", "installment_commitment",
    "residence_since", "age", "existing_credits", "num_dependents",
]

CATEGORICAL_COLUMNS = [c for c in COLUMNS if c not in NUMERIC_COLUMNS + ["class"]]


def load_german_credit(path = "german_data.csv"):
    """Загружает German Credit

    Returns
    -------
    pd.DataFrame
        Таблица 1000 × 21:
        - колонки переименованы в читаемые имена;
        - числовые признаки приведены к int;
        - категориальные оставлены как str (коды A11, A12, ...);
        - `class` закодирован как int: 1 = good, 0 = bad.
    """

    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)

    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].astype(int)
    df[CATEGORICAL_COLUMNS] = df[CATEGORICAL_COLUMNS].astype(str)

    if not df["class"].isin([1, 2]).all():
        raise ValueError(
            f"Ожидались значения target 1/2, найдены: {sorted(df['class'].unique())}"
        )
    df["class"] = df["class"].map({1: 1, 2: 0}).astype(int)
    cat_c = [0, 2, 3, 5, 6, 8, 9, 11, 13, 14, 16, 18, 19]
    num_c = [1, 4, 7, 10, 12, 15, 17]
    return df, cat_c, num_c

COLUMNS_TTT = [
    "top_left", "top_middle", "top_right",
    "middle_left", "middle_middle", "middle_right",
    "bottom_left", "bottom_middle", "bottom_right",
    "class",
]
def load_tic_tac_toe(path = "tic-tac-toe_data.csv"):
    df = pd.read_csv(path, header=None, names=COLUMNS_TTT)
    df["class"] = df["class"].map({"positive": 1, "negative": 0})
    cat_c = list(range(df.shape[1])) 
    num_c = []
    return df, cat_c, num_c