import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from Lazy_FCA_class import Lazy_FCA
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

df = pd.read_csv("tic-tac-toe_data.csv", header = None, names = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "class"])

feature_cols = df.columns.drop("class")

X = np.array(df.drop(columns="class"))
y = np.array(df["class"].map({"negative": 0, "positive": 1}))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = Lazy_FCA()
model.fit(X_train, y_train)

model.set_parameters(k = 10, min_precision = 0.9)

prediction = np.array(
    [model.predict(test) for test in X_test],
    dtype=object)

answered = prediction != None

#print("Доля правильных среди всех:", np.mean(prediction == y_test))
#print("Доля отказов:", np.mean(~answered))

#if answered.any():
#    print("F1 без отказов:", f1_score(
#        y_test[answered],
#        prediction[answered].astype(int),
#        zero_division=0,
#    ))


def scoring(model, X, y):
    pred = np.array([model.predict(q) for q in X], dtype=object)
    answered = pred != None

    if not answered.any():
        return 0.0

    return f1_score(
        np.asarray(y)[answered],
        pred[answered].astype(int),
        zero_division=0,
    )



def scoring_accuracy(model, X, y):
    pred = np.array([model.predict(q) for q in X], dtype=object)
    answered = pred != None

    if not answered.any():
        return 0.0

    return accuracy_score(
        np.asarray(y)[answered],
        pred[answered].astype(int),
    )

grid = GridSearchCV(
    Lazy_FCA(),
    param_grid={
        'k': [1, 3, 5, 7, 10, 15, 20, 25],
        'min_precision': [0.9, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99],
    },
    scoring=scoring_accuracy,
    cv=5,
    n_jobs=-1,
)

grid.fit(X_train, y_train)

print(grid.best_params_)
print(grid.best_score_)

model = grid.best_estimator_
print("f1: ", scoring(model, X_test, y_test))
print("accuracy: ", scoring_accuracy(model, X_test, y_test))