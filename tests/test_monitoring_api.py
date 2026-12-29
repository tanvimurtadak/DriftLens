
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api.main import create_app


def make_record(index):
    return {
        "age": 25 + index,
        "job": "admin." if index % 2 == 0 else "student",
        "marital": "married" if index % 2 == 0 else "single",
        "education": "tertiary" if index % 2 == 0 else "secondary",
        "default": "no",
        "balance": 100 + index * 20,
        "housing": "yes" if index % 2 == 0 else "no",
        "loan": "no",
        "contact": "cellular" if index % 2 == 0 else "telephone",
        "day": 1 + index % 28,
        "month": "may" if index % 2 == 0 else "jun",
        "campaign": 1 + index % 4,
        "pdays": -1 if index % 2 == 0 else 10,
        "previous": index % 3,
        "poutcome": "unknown" if index % 2 == 0 else "success",
        "y": "yes" if index % 2 == 0 else "no",
    }


@pytest.fixture
def client(tmp_path):
    records = [make_record(i) for i in range(60)]

    reference_path = tmp_path / "reference.csv"

    pd.DataFrame(records).to_csv(
        reference_path,
        sep=";",
        index=False,
    )

    database_path = tmp_path / "test.db"

    app = create_app(
        db_path=database_path,
        reference_path=reference_path,
    )

    return TestClient(app)


def test_monitor_stored_batch(client):
    records = [make_record(i) for i in range(60)]

    # First store the batch.
    store_response = client.post(
        "/batches",
        json={
            "batch_id": "monitor_test_001",
            "records": records,
        },
    )

    assert store_response.status_code == 201

    # Then monitor it.
    monitor_response = client.post(
        "/batches/monitor_test_001/monitor"
    )

    assert monitor_response.status_code == 200, monitor_response.text

    result = monitor_response.json()["monitoring_result"]

    assert "features" in result
    assert "age" in result["features"]
    assert "job" in result["features"]
    assert "alerts" in result


def test_monitor_batch_not_found(client):
    response = client.post(
        "/batches/unknown_batch/monitor"
    )

    assert response.status_code == 404


def test_monitor_batch_too_small(client):
    records = [make_record(i) for i in range(10)]

    store_response = client.post(
        "/batches",
        json={
            "batch_id": "small_batch",
            "records": records,
        },
    )

    assert store_response.status_code == 201

    monitor_response = client.post(
        "/batches/small_batch/monitor"
    )

    assert monitor_response.status_code == 422
    assert "At least 30 records" in monitor_response.json()["detail"]
