import argparse
import json
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from src.airbnb_common import FEATURES, RANDOM_STATE, build_pipeline


def read_s3_csv():
    required = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET", "S3_KEY"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError("Заполните переменные: " + ", ".join(missing))

    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        config=Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2}),
    )

    response = client.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    with response["Body"] as body:
        return pd.read_csv(
            body,
            dtype={"listing_id": "string"},
            parse_dates=["snapshot_date"],
        )


def prepare_data(data):
    required = FEATURES + ["listing_id", "snapshot_date", "price"]
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError("В CSV отсутствуют колонки: " + ", ".join(missing))

    data = data.drop_duplicates().reset_index(drop=True)
    if data.empty:
        raise ValueError("После очистки нет данных")
    if data[["listing_id", "snapshot_date", "price"]].isna().any().any():
        raise ValueError("В идентификаторе, дате или целевой переменной есть пропуски")
    if not np.isfinite(data["price"]).all() or (data["price"] <= 0).any():
        raise ValueError("Цена должна быть положительным конечным числом")
    if data.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("Найдены разные строки одного жилья на одну дату")

    return data


def split_data(data):
    X = data[FEATURES].copy()
    y = data["price"].copy()
    groups = data["listing_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_index, test_index = next(splitter.split(X, y, groups=groups))

    train_ids = set(groups.iloc[train_index])
    test_ids = set(groups.iloc[test_index])
    if not train_ids.isdisjoint(test_ids):
        raise ValueError("Объекты жилья пересекаются между train и test")

    return (
        X.iloc[train_index].copy(),
        X.iloc[test_index].copy(),
        y.iloc[train_index].copy(),
        y.iloc[test_index].copy(),
    )


def main():
    parser = argparse.ArgumentParser(description="Обучение модели цены Airbnb на данных из S3")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    raw_data = read_s3_csv()
    data = prepare_data(raw_data)
    X_train, X_test, y_train, y_test = split_data(data)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    if len(predictions) != len(y_test) or not np.isfinite(predictions).all():
        raise ValueError("Модель вернула некорректные предсказания")

    report = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(root_mean_squared_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "source_rows": len(raw_data),
        "duplicates_removed": len(raw_data) - len(data),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "random_state": RANDOM_STATE,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    report_text = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(report_text + "\n", encoding="utf-8")

    print(report_text)
    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()
