"""Проверка дерева решений на задаче выживания пассажиров Titanic."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Путь к train.csv соревнования Titanic")
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    numeric = ["Age", "Fare", "SibSp", "Parch"]
    categorical = ["Pclass", "Sex", "Embarked"]
    X = data[numeric + categorical]
    y = data["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=17
    )

    preparation = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("categorical", make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore"),
            ), categorical),
        ]
    )
    tree = Pipeline(
        [("preprocess", preparation), ("model", DecisionTreeClassifier(random_state=17))]
    )
    search = GridSearchCV(
        tree,
        {"model__max_depth": [2, 4, 6, 8], "model__min_samples_leaf": [1, 5, 10]},
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=17),
        scoring="accuracy",
    )
    search.fit(X_train, y_train)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    print(f"Строки: train={len(X_train)}, holdout={len(X_test)}")
    print(f"Настройки дерева: {search.best_params_}")
    print(f"Accuracy на CV: {search.best_score_:.4f}")
    print(f"Accuracy на holdout — частый класс: {baseline.score(X_test, y_test):.4f}")
    print(f"Accuracy на holdout — дерево: {search.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
