import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from Lazy_FCA_class import Lazy_FCA
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from Lazy_FCA_class import Lazy_FCA
from data import load_german_credit, load_tic_tac_toe
import json

def scoring(model, X, y):
    pred = np.array([model.predict(q) for q in X], dtype=object)
    mask = pred != None
    if not mask.any():
        return 0.0
    
    return f1_score(np.asarray(y)[mask], pred[mask].astype(int), zero_division=0)


def validation(loader, k_list, min_precision_list, policy='shared'):
    df, cat_c, num_c = loader()
    X = np.array(df.drop(columns="class"))
    y = np.array(df["class"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(Lazy_FCA(), {'k': k_list, 'min_precision': min_precision_list, 'policy': [policy]},
        scoring=scoring, cv=cv, n_jobs=-1)

    grid.fit(X_train, y_train, categorical_cols = cat_c, numeric_cols = num_c)


    model = grid.best_estimator_
    print("Best params: ", grid.best_params_)
    print('F1 on validation: ', grid.best_score_)

    pred = np.array([model.predict(q) for q in X_test], dtype=object)
    mask = pred != None

    if not mask.any():
        print("Все предсказания — отказы")
        return grid.best_params_
    
    print(f"Did not pass inspection : {(~mask).sum()} из {len(pred)} ({(~mask).mean():.2%})")

    y_true = np.asarray(y_test)[mask]
    y_pred = pred[mask].astype(int)

    print("Accuracy on test: ", accuracy_score(y_true, y_pred))
    print("Balanced accuracy on test: ", balanced_accuracy_score(y_true, y_pred))
    print("F1 on test:", f1_score(y_true, y_pred, zero_division=0))

    return grid.best_params_

print('Experiment on tic_tac_toe dataset:')
best_tic_tac_toe_params = validation (loader = load_tic_tac_toe, k_list = [1, 3, 5, 10, 15, 20], min_precision_list = [0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995], policy = 'shared')
print('Experiment on german_credit dataset:')
best_german_credit_params = validation(loader = load_german_credit, k_list = [1, 3, 5, 10, 15, 20], min_precision_list = [0.7, 0.75, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995], policy = 'shared')

with open("best_tic_tac_toe_params.json", "w", encoding="utf-8") as f:
        json.dump(best_tic_tac_toe_params, f, indent=4)

with open("best_german_credit_params.json", "w", encoding="utf-8") as f:
        json.dump(best_german_credit_params, f, indent=4)