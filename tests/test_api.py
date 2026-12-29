
import pytest

from fastapi.testclient import TestClient

from api.main import create_app


@pytest.fixture
def client(tmp_path):
    """Create an isolated test database for each test."""

    database_path = tmp_path / "test_driftlens.db"

    app = create_app(database_path)

    return TestClient(app)


def valid_record():
    return {
        "age": 35,
        "job": "admin.",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 1200,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "may",
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
        "y": "yes",
    }


def test_home_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_batch_is_accepted(client):
    response = client.post(
        "/batches",
        json={
            "batch_id": "test_batch_001",
            "records": [valid_record()],
        },
    )

    assert response.status_code == 201
    assert response.json()["record_count"] == 1
    assert response.json()["status"] == "stored"


def test_missing_column_is_rejected(client):
    record = valid_record()
    del record["age"]

    response = client.post(
        "/batches",
        json={"records": [record]},
    )

    assert response.status_code == 422
    assert "Missing columns" in response.json()["detail"]


def test_unexpected_column_is_rejected(client):
    record = valid_record()
    record["unexpected_feature"] = 100

    response = client.post(
        "/batches",
        json={"records": [record]},
    )

    assert response.status_code == 422
    assert "Unexpected columns" in response.json()["detail"]


def test_duration_column_is_rejected(client):
    record = valid_record()
    record["duration"] = 200

    response = client.post(
        "/batches",
        json={"records": [record]},
    )

    assert response.status_code == 422


def test_invalid_numeric_value_is_rejected(client):
    record = valid_record()
    record["age"] = "thirty-five"

    response = client.post(
        "/batches",
        json={"records": [record]},
    )

    assert response.status_code == 422
    assert "must be numeric" in response.json()["detail"]


def test_empty_batch_is_rejected(client):
    response = client.post(
        "/batches",
        json={"records": []},
    )

    assert response.status_code == 422


def test_duplicate_batch_id_is_rejected(client):
    payload = {
        "batch_id": "duplicate_batch",
        "records": [valid_record()],
    }

    first_response = client.post("/batches", json=payload)
    second_response = client.post("/batches", json=payload)

    assert first_response.status_code == 201
    assert second_response.status_code == 409
