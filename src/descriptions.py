"""Description space for German Credit: heterogeneous pattern structure.

- Categorical features  -> frozenset of levels;   meet = set intersection.
- Numeric features      -> closed interval (lo, hi); meet = convex hull.

Objects start as degenerate descriptions: categorical = {level},
numeric = (x, x). Meet of a set of objects = generalization (pattern).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


CATEGORICAL = [
    "checking_status", "credit_history", "purpose", "savings_status",
    "employment", "personal_status", "other_parties", "property_magnitude",
    "other_payment_plans", "housing", "job", "own_telephone", "foreign_worker",
]

DISCRETE_NUMERIC = [
    "installment_commitment", "residence_since",
    "existing_credits", "num_dependents",
]

CONTINUOUS_NUMERIC = ["duration", "credit_amount", "age"]


@dataclass
class DescriptionSpace:
    """Minimal spec: which features are categorical vs numeric.

    For Path A (no discretization) this is all we need.
    """
    categorical: list = field(default_factory=lambda: list(CATEGORICAL))
    numeric: list = field(default_factory=lambda: list(DISCRETE_NUMERIC + CONTINUOUS_NUMERIC))

def fit_description_space(df_train: pd.DataFrame) -> DescriptionSpace:
    """Nothing to fit for Path A, but kept for symmetry / future Path B."""
    return DescriptionSpace()

def transform_description(row: pd.Series, spec: DescriptionSpace) -> dict:
    """One object -> description dict.

    Categorical / discrete numeric: frozenset({value})
    Continuous numeric:             (value, value)  # degenerate interval
    """
    desc: dict = {}
    for col in spec.categorical:
        desc[col] = frozenset([row[col]])
    for col in spec.numeric:
        v = float(row[col])
        desc[col] = (v, v)
    return desc