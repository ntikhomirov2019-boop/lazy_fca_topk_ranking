from Lazy_FCA_class import Lazy_FCA
import json
import numpy as np
from data import load_german_credit, load_tic_tac_toe
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from contextlib import redirect_stdout

def show_metric(model, X_test, y_test, p=True):
    pred = np.array([model.predict(q) for q in X_test], dtype=object)
    mask = pred != None

    if p:
        print(
            f"Отказы: {(~mask).sum()} из {len(pred)} "
            f"({(~mask).mean():.2%})"
        )

    if not mask.any():
        if p:
            print("Все предсказания — отказы.\n")
        return np.nan

    y_true = np.asarray(y_test)[mask]
    y_pred = pred[mask].astype(int)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    if p:
        print("Accuracy:", accuracy_score(y_true, y_pred))
        print("Balanced accuracy:", balanced_accuracy_score(y_true, y_pred))
        print("F1:", f1, "\n")

    return f1


def experiment(loader, params_file, name):
    print(f"\n========== {name} ==========\n")

    df, cat_c, num_c = loader()
    X = np.array(df.drop(columns="class"))
    y = np.array(df["class"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Lazy_FCA()
    model.fit(
        X_train, y_train,
        categorical_cols=cat_c,
        numeric_cols=num_c,
    )

    # 1. Best params на shared
    with open(params_file, encoding="utf-8") as f:
        params = json.load(f)

    params["policy"] = "shared"
    model.set_parameters(**params)

    print("Результат с best_params:", params)
    print(
        "Основная политика — shared: "
        "кандидаты обоих классов конкурируют в общем top-k.\n"
    )
    show_metric(model, X_test, y_test)

    # 2. Пять разных разбиений с best_params
    print("\nShared с best_params на 5 разных разбиениях:")
    f1_list = []

    for seed in range(5):
        X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )

        model.fit(
            X_train_i, y_train_i,
            categorical_cols=cat_c,
            numeric_cols=num_c,
        )

        print(f"\nrandom_state={seed}")
        f1_list.append(show_metric(model, X_test_i, y_test_i))

    valid_f1 = np.array(f1_list)
    valid_f1 = valid_f1[~np.isnan(valid_f1)]

    if len(valid_f1):
        print("Mean F1:", np.mean(valid_f1))
        print("Std F1:", np.std(valid_f1))
        print(f"Разбиений с определённым F1: {len(valid_f1)}/5\n")

    # Восстанавливаем исходное обучение
    model.fit(
        X_train, y_train,
        categorical_cols=cat_c,
        numeric_cols=num_c,
    )

    # 3. Shared при разных k
    print("\nShared: влияние k при min_precision=0.9")

    for k in [1, 3, 5, 7, 10, 15, 20, 25]:
        model.set_parameters(
            k=k, min_precision=0.9, policy="shared"
        )

        print(f"\nk={k}")
        show_metric(model, X_test, y_test)

    # 4. Сравнение политик
    print("\nСравнение политик: k=10, min_precision=0.9")

    for policy in ["shared", "per_class", "random"]:
        model.set_parameters(
            k=10, min_precision=0.9, policy=policy
        )

        print(f"\nPolicy: {policy}")
        show_metric(model, X_test, y_test)

    # 5. Кандидаты для трёх объектов
    model.set_parameters(
        k=5, min_precision=0.9, policy="shared"
    )

    print("\nInformation about candidates:")

    for i in range(3):
        print(f"\nObject {i + 1} | True class: {y_test[i]}")
        top = model.show_top_k(X_test[i])

        if not top:
            print("Нет кандидатов после фильтрации.")


with open("experiment_results.txt", "w", encoding="utf-8") as output:
    with redirect_stdout(output):
        experiment(
            load_tic_tac_toe,
            "best_tic_tac_toe_params.json",
            "Tic-Tac-Toe",
        )

        experiment(
            load_german_credit,
            "best_german_credit_params.json",
            "German Credit",
        )

print("Результаты сохранены в experiment_results.txt")