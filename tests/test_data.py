from io import BytesIO
from unittest.mock import Mock
import pandas as pd
from src import train


def test_read_and_prepare_s3_csv(monkeypatch, listing):
    first = {**listing, "listing_id": "001", "snapshot_date": "2026-03-21", "price": 110}
    second = {**first, "listing_id": "002", "price": 140}
    csv = pd.DataFrame([first, first, second]).to_csv(index=False).encode("utf-8")
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(csv)}
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=client))
    for name, value in {
        "AWS_ACCESS_KEY_ID": "test-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "listings.csv",
    }.items():
        monkeypatch.setenv(name, value)

    raw_data = train.read_s3_csv()
    data = train.prepare_data(raw_data)

    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")
    assert len(raw_data) == 3
    assert data["listing_id"].tolist() == ["001", "002"]
    assert data["snapshot_date"].tolist() == [pd.Timestamp("2026-03-21")] * 2
    assert data["price"].tolist() == [110, 140]
