"""Оценка риска просрочки кредита на учебной выборке mlcourse.ai."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Путь к credit_scoring_sample.csv")
    args = parser.parse_args()

    data = pd.read_csv(args.csv, sep=";")
    X = data.drop(columns="SeriousDlqin2yrs")
    y = data["SeriousDlqin2yrs"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=5
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)

    logistic = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )
    search = GridSearchCV(
        logistic,
        {"model__C": [0.001, 0.01, 0.1, 1, 10]},
        cv=cv,
        scoring="roc_auc",
    )
    search.fit(X_train, y_train)

    forest = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    )
    forest_cv = cross_val_score(
        forest, X_train, y_train, cv=cv, scoring="roc_auc"
    ).mean()
    forest.fit(X_train, y_train)

    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    print(f"Строки: train={len(X_train)}, holdout={len(X_test)}")
    print(f"Доля просрочек в holdout: {y_test.mean():.1%}")
    print(f"C логистической регрессии: {search.best_params_['model__C']}")
    print(f"ROC AUC на CV: логистическая регрессия {search.best_score_:.4f}, "
          f"случайный лес {forest_cv:.4f}")
    for name, model in [
        ("константный прогноз", baseline),
        ("логистическая регрессия", search),
        ("случайный лес", forest),
    ]:
        score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        print(f"ROC AUC на holdout — {name}: {score:.4f}")


if __name__ == "__main__":
    main()
