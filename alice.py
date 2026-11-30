"""Хронологическая проверка модели для идентификации сессий Alice."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Путь к train_sessions.csv")
    args = parser.parse_args()

    site_columns = [f"site{position}" for position in range(1, 11)]
    sessions = pd.read_csv(
        args.csv, usecols=[*site_columns, "time1", "target"], parse_dates=["time1"]
    )
    sessions = sessions.sort_values("time1", kind="stable")
    split_at = int(len(sessions) * 0.9)
    y_train = sessions["target"].iloc[:split_at]
    y_valid = sessions["target"].iloc[split_at:]

    site_ids = sessions[site_columns].fillna(0).astype(int)
    site_text = [
        " ".join(str(site) for site in row if site)
        for row in site_ids.itertuples(index=False, name=None)
    ]
    counts = CountVectorizer(analyzer=str.split)
    sites_train = counts.fit_transform(site_text[:split_at])
    sites_valid = counts.transform(site_text[split_at:])

    hours = sessions["time1"].dt.hour.to_frame("start_hour")
    hour_encoder = OneHotEncoder(handle_unknown="ignore")
    hours_train = hour_encoder.fit_transform(hours.iloc[:split_at])
    hours_valid = hour_encoder.transform(hours.iloc[split_at:])

    print(f"Сессии: train={len(y_train)}, validation={len(y_valid)}")
    for features, X_train, X_valid in [
        ("сайты", sites_train, sites_valid),
        (
            "сайты и час начала",
            hstack([sites_train, hours_train], format="csr"),
            hstack([sites_valid, hours_valid], format="csr"),
        ),
    ]:
        model = LogisticRegression(solver="liblinear", random_state=17)
        model.fit(X_train, y_train)
        score = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
        print(f"ROC AUC на хронологической валидации — {features}: {score:.4f}")


if __name__ == "__main__":
    main()
