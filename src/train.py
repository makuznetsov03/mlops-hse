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
    train = data.loc[data["snapshot_date"] == pd.Timestamp("2026-03-21")]
    validation = data.loc[data["snapshot_date"] == pd.Timestamp("2026-06-19")]
    test = data.loc[data["snapshot_date"] == pd.Timestamp("2026-09-17")]

    if train.empty or validation.empty or test.empty:
        raise ValueError("Нужны непустые снимки за март, июнь и сентябрь 2026 года")
    if len(train) + len(validation) + len(test) != len(data):
        raise ValueError("В CSV есть неожиданные даты снимков")

    return (
        train[FEATURES].copy(),
        validation[FEATURES].copy(),
        test[FEATURES].copy(),
        train["price"].copy(),
        validation["price"].copy(),
        test["price"].copy(),
    )


def calculate_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def main():
    parser = argparse.ArgumentParser(description="Обучение модели цены Airbnb на данных из S3")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    raw_data = read_s3_csv()
    data = prepare_data(raw_data)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(data)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    validation_predictions = pipeline.predict(X_val)
    predictions = pipeline.predict(X_test)

    for actual, predicted in [(y_val, validation_predictions), (y_test, predictions)]:
        if len(predicted) != len(actual) or not np.isfinite(predicted).all():
            raise ValueError("Модель вернула некорректные предсказания")

    report = {
        "validation": calculate_metrics(y_val, validation_predictions),
        "test": calculate_metrics(y_test, predictions),
        "source_rows": len(raw_data),
        "duplicates_removed": len(raw_data) - len(data),
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "test_rows": len(X_test),
        "train_date": "2026-03-21",
        "validation_date": "2026-06-19",
        "test_date": "2026-09-17",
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
