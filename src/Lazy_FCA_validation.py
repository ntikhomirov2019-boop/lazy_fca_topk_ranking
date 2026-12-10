import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from Lazy_FCA_class import Lazy_FCA
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.model_selection import StratifiedKFold

def scoring(model, X, y):
    pred = np.array([model.predict(q) for q in X], dtype=object)
    mask = pred != None
    return f1_score(np.asarray(y)[mask], pred[mask].astype(int), zero_division=0)


def validation(loader, k_list, min_precision_list):
    df, cat_c, num_c = loader()
    X = np.array(df.drop(columns="class"))
    y = np.array(df["class"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = GridSearchCV(Lazy_FCA(), {'k': k_list, 'min_precision': min_precision_list},
        scoring=scoring, cv=cv, n_jobs=-1)

    grid.fit(X_train, y_train, categorical_cols = cat_c, numeric_cols = num_c)


    model = grid.best_estimator_
    print(grid.best_params_)
    print(grid.best_score_)


    pred = np.array([model.predict(q) for q in X_test], dtype=object)
    mask = pred != None
    print(f"Не прошли контроль: {(~mask).sum()} из {len(pred)} ({(~mask).mean():.2%})")

    y_true = np.asarray(y_test)[mask]
    y_pred = pred[mask].astype(int)

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Balanced accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("F1:", f1_score(y_true, y_pred, zero_division=0))

    results = pd.DataFrame(grid.cv_results_)

    print(
    results[
        ['param_k', 'param_min_precision',
         'mean_test_score', 'std_test_score']
    ].sort_values('mean_test_score', ascending=False).to_string(index=False)
    )
    print("Категориальные:", cat_c)
    print("Числовые:", num_c)
    print("Первая строка:", X_train[0])

