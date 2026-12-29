import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.driftlens.monitoring.monitoring_service import monitor_batch
from src.driftlens.evaluation.performance import evaluate_model_performance

from src.driftlens.monitoring.alert_manager import (
    process_monitoring_result,
    get_active_alerts,
    get_alert_history,
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "processed" / "driftlens.db"
DEFAULT_REFERENCE_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "baseline_model.joblib"

REQUIRED_COLUMNS = {
    "age", "job", "marital", "education", "default",
    "balance", "housing", "loan", "contact", "day",
    "month", "campaign", "pdays", "previous", "poutcome",
}

NUMERIC_COLUMNS = {
    "age", "balance", "day", "campaign", "pdays", "previous"
}

CATEGORICAL_COLUMNS = REQUIRED_COLUMNS - NUMERIC_COLUMNS


# =====================================================
# 2. REQUEST MODELS
# =====================================================

class BatchRequest(BaseModel):
    batch_id: str | None = None
    records: list[dict[str, Any]] = Field(min_length=1)


class LabelItem(BaseModel):
    record_index: int = Field(ge=0)
    actual_label: Literal["yes", "no"]


class LabelRequest(BaseModel):
    labels: list[LabelItem] = Field(min_length=1)


# =====================================================
# 3. DATABASE INITIALIZATION
# =====================================================

def initialize_database(db_path):

    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                received_at TEXT NOT NULL,
                record_count INTEGER NOT NULL,
                records_json TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                monitored_at TEXT NOT NULL,
                alert_count INTEGER NOT NULL,
                result_json TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                record_index INTEGER NOT NULL,
                predicted_label INTEGER NOT NULL,
                probability REAL NOT NULL,
                actual_label INTEGER,
                created_at TEXT NOT NULL,
                labeled_at TEXT,
                UNIQUE(batch_id, record_index)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS performance_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                evaluated_at TEXT NOT NULL,
                labeled_records INTEGER NOT NULL,
                metrics_json TEXT NOT NULL
            )
        """)

        connection.commit()


# =====================================================
# 4. DATA VALIDATION
# =====================================================

def validate_records(records):

    for index, record in enumerate(records):

        actual_columns = set(record.keys())

        missing = REQUIRED_COLUMNS - actual_columns
        unexpected = actual_columns - REQUIRED_COLUMNS - {"y"}

        if missing:
            raise ValueError(
                f"Record {index}: Missing columns: {sorted(missing)}"
            )

        if unexpected:
            raise ValueError(
                f"Record {index}: Unexpected columns: {sorted(unexpected)}"
            )

        for column in NUMERIC_COLUMNS:

            value = record[column]

            if value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Record {index}: '{column}' must be numeric."
                )

        for column in CATEGORICAL_COLUMNS:

            value = record[column]

            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f"Record {index}: '{column}' must be text."
                )

        if "y" in record:
            if record["y"] not in ("yes", "no", None):
                raise ValueError(
                    f"Record {index}: 'y' must be yes, no, or null."
                )

    return True


# =====================================================
# 5. BATCH STORAGE
# =====================================================

def save_batch(db_path, batch_id, records):

    received_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as connection:

        connection.execute(
            """
            INSERT INTO batches (
                batch_id, received_at, record_count, records_json
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                batch_id,
                received_at,
                len(records),
                json.dumps(records),
            ),
        )

        connection.commit()

    return received_at


# =====================================================
# 6. PREDICTION GENERATION
# =====================================================

def generate_predictions(records, model_path):

    if not model_path.exists():
        return None

    model = joblib.load(model_path)

    features = pd.DataFrame(records).drop(
        columns=["y", "duration"],
        errors="ignore",
    )

    expected_features = list(model.feature_names_in_)
    features = features[expected_features]

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    results = []

    for index in range(len(predictions)):

        results.append({
            "prediction_id": str(uuid.uuid4()),
            "record_index": index,
            "predicted_label": int(predictions[index]),
            "probability": float(probabilities[index]),
        })

    return results


def save_predictions(db_path, batch_id, predictions):

    if predictions is None:
        return 0

    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as connection:

        for item in predictions:

            connection.execute(
                """
                INSERT INTO predictions (
                    prediction_id,
                    batch_id,
                    record_index,
                    predicted_label,
                    probability,
                    actual_label,
                    created_at,
                    labeled_at
                )
                VALUES (?, ?, ?, ?, ?, NULL, ?, NULL)
                """,
                (
                    item["prediction_id"],
                    batch_id,
                    item["record_index"],
                    item["predicted_label"],
                    item["probability"],
                    created_at,
                ),
            )

        connection.commit()

    return len(predictions)


# =====================================================
# 7. PERFORMANCE EVALUATION
# =====================================================

def get_batch_performance(db_path, batch_id):

    with sqlite3.connect(db_path) as connection:

        rows = connection.execute(
            """
            SELECT predicted_label, probability, actual_label
            FROM predictions
            WHERE batch_id = ?
            AND actual_label IS NOT NULL
            ORDER BY record_index
            """,
            (batch_id,),
        ).fetchall()

    if not rows:

        return {
            "status": "waiting_for_labels",
            "labeled_records": 0,
            "metrics": None,
        }

    y_pred = [row[0] for row in rows]
    probabilities = [row[1] for row in rows]
    y_true = [row[2] for row in rows]

    metrics = evaluate_model_performance(
        y_true=y_true,
        y_pred=y_pred,
        y_probability=probabilities,
    )

    return {
        "status": "evaluated",
        "labeled_records": len(rows),
        "metrics": metrics,
    }


def save_performance_snapshot(db_path, batch_id, performance):

    if performance["status"] != "evaluated":
        return None

    evaluated_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as connection:

        cursor = connection.execute(
            """
            INSERT INTO performance_history (
                batch_id,
                evaluated_at,
                labeled_records,
                metrics_json
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                batch_id,
                evaluated_at,
                performance["labeled_records"],
                json.dumps(performance["metrics"]),
            ),
        )

        connection.commit()

        snapshot_id = cursor.lastrowid

    return {
        "snapshot_id": snapshot_id,
        "evaluated_at": evaluated_at,
    }


# =====================================================
# 8. APPLICATION FACTORY
# =====================================================

def create_app(
    db_path=DEFAULT_DB_PATH,
    reference_path=DEFAULT_REFERENCE_PATH,
    model_path=DEFAULT_MODEL_PATH,
):

    db_path = Path(db_path)
    reference_path = Path(reference_path)
    model_path = Path(model_path)

    initialize_database(db_path)

    application = FastAPI(
        title="DriftLens API",
        description="ML Data Monitoring and Reliability Platform",
        version="1.2.0",
    )

    # -------------------------------------------------
    # HOME
    # -------------------------------------------------

    @application.get("/")
    def home():

        return {
            "message": "Welcome to DriftLens API",
            "status": "running",
        }

    # -------------------------------------------------
    # HEALTH
    # -------------------------------------------------

    @application.get("/health")
    def health():

        return {
            "status": "healthy",
            "service": "DriftLens",
        }

    # -------------------------------------------------
    # SUBMIT BATCH
    # -------------------------------------------------

    @application.post("/batches", status_code=201)
    def receive_batch(request: BatchRequest):

        try:
            validate_records(request.records)

        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error))

        batch_id = request.batch_id or str(uuid.uuid4())

        try:

            received_at = save_batch(
                db_path,
                batch_id,
                request.records,
            )

        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="A batch with this ID already exists.",
            )

        try:

            predictions = generate_predictions(
                request.records,
                model_path,
            )

            prediction_count = save_predictions(
                db_path,
                batch_id,
                predictions,
            )

        except Exception as error:

            raise HTTPException(
                status_code=500,
                detail=f"Prediction generation failed: {str(error)}",
            )

        return {
            "message": "Batch received successfully",
            "batch_id": batch_id,
            "record_count": len(request.records),
            "received_at": received_at,
            "status": "stored",
            "prediction_count": prediction_count,
            "prediction_status": (
                "generated"
                if predictions is not None
                else "model_not_found"
            ),
        }

    # -------------------------------------------------
    # GET BATCH PREDICTIONS
    # -------------------------------------------------

    @application.get("/batches/{batch_id}/predictions")
    def get_batch_predictions(batch_id: str):

        with sqlite3.connect(db_path) as connection:

            batch = connection.execute(
                "SELECT batch_id FROM batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()

            if batch is None:
                raise HTTPException(
                    status_code=404,
                    detail="Batch not found.",
                )

            rows = connection.execute(
                """
                SELECT
                    prediction_id,
                    record_index,
                    predicted_label,
                    probability,
                    actual_label,
                    created_at,
                    labeled_at
                FROM predictions
                WHERE batch_id = ?
                ORDER BY record_index
                """,
                (batch_id,),
            ).fetchall()

        return {
            "batch_id": batch_id,
            "total_predictions": len(rows),
            "predictions": [
                {
                    "prediction_id": row[0],
                    "record_index": row[1],
                    "predicted_label": (
                        "yes" if row[2] == 1 else "no"
                    ),
                    "probability": row[3],
                    "actual_label": (
                        "yes" if row[4] == 1
                        else "no" if row[4] == 0
                        else None
                    ),
                    "created_at": row[5],
                    "labeled_at": row[6],
                }
                for row in rows
            ],
        }

    # -------------------------------------------------
    # SUBMIT DELAYED ACTUAL LABELS
    # -------------------------------------------------

    @application.post("/batches/{batch_id}/labels")
    def submit_actual_labels(
        batch_id: str,
        request: LabelRequest,
    ):

        with sqlite3.connect(db_path) as connection:

            batch = connection.execute(
                "SELECT batch_id FROM batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()

            if batch is None:
                raise HTTPException(
                    status_code=404,
                    detail="Batch not found.",
                )

            indices = [
                item.record_index for item in request.labels
            ]

            if len(indices) != len(set(indices)):
                raise HTTPException(
                    status_code=422,
                    detail="Duplicate record indexes are not allowed.",
                )

            for item in request.labels:

                existing = connection.execute(
                    """
                    SELECT actual_label
                    FROM predictions
                    WHERE batch_id = ?
                    AND record_index = ?
                    """,
                    (batch_id, item.record_index),
                ).fetchone()

                if existing is None:
                    raise HTTPException(
                        status_code=404,
                        detail=(
                            "No prediction found for record index "
                            f"{item.record_index}."
                        ),
                    )

                if existing[0] is not None:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Record index {item.record_index} "
                            "already has an actual label."
                        ),
                    )

            labeled_at = datetime.now(timezone.utc).isoformat()

            for item in request.labels:

                actual_value = (
                    1 if item.actual_label == "yes" else 0
                )

                connection.execute(
                    """
                    UPDATE predictions
                    SET actual_label = ?, labeled_at = ?
                    WHERE batch_id = ? AND record_index = ?
                    """,
                    (
                        actual_value,
                        labeled_at,
                        batch_id,
                        item.record_index,
                    ),
                )

            connection.commit()

        performance = get_batch_performance(db_path, batch_id)

        snapshot = save_performance_snapshot(
            db_path,
            batch_id,
            performance,
        )

        return {
            "message": "Actual labels saved successfully",
            "batch_id": batch_id,
            "labels_received": len(request.labels),
            "performance": performance,
            "performance_snapshot": snapshot,
        }

    # -------------------------------------------------
    # GET BATCH PERFORMANCE
    # -------------------------------------------------

    @application.get("/batches/{batch_id}/performance")
    def batch_performance(batch_id: str):

        with sqlite3.connect(db_path) as connection:

            batch = connection.execute(
                "SELECT batch_id FROM batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()

        if batch is None:
            raise HTTPException(
                status_code=404,
                detail="Batch not found.",
            )

        return {
            "batch_id": batch_id,
            **get_batch_performance(db_path, batch_id),
        }

    # -------------------------------------------------
    # MONITOR BATCH
    # -------------------------------------------------

    @application.post("/batches/{batch_id}/monitor")
    def monitor_stored_batch(batch_id: str):

        with sqlite3.connect(db_path) as connection:

            row = connection.execute(
                """
                SELECT records_json
                FROM batches
                WHERE batch_id = ?
                """,
                (batch_id,),
            ).fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail="Batch not found.",
            )

        try:

            if not reference_path.exists():
                raise HTTPException(
                    status_code=500,
                    detail="Reference dataset not found.",
                )

            reference = pd.read_csv(
                reference_path,
                sep=";",
            )

            current = pd.DataFrame(json.loads(row[0]))

            reference = reference.drop(
                columns=["y", "duration"],
                errors="ignore",
            )

            current = current.drop(
                columns=["y", "duration"],
                errors="ignore",
            )

            result = monitor_batch(
                reference=reference,
                current=current,
                minimum_records=30,
            )

            # Update persistent feature-level alert states.
            alert_summary = process_monitoring_result(
                db_path=db_path,
                batch_id=batch_id,
                monitoring_result=result,
            )

        except HTTPException:
            raise

        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            )

        except Exception as error:
            raise HTTPException(
                status_code=500,
                detail=f"Monitoring failed: {str(error)}",
            )

        monitored_at = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(db_path) as connection:

            connection.execute(
                """
                INSERT INTO monitoring_results (
                    batch_id,
                    monitored_at,
                    alert_count,
                    result_json
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    batch_id,
                    monitored_at,
                    result["alert_count"],
                    json.dumps(result),
                ),
            )

            connection.commit()

        return {
            "batch_id": batch_id,
            "monitored_at": monitored_at,
            "monitoring_result": result,
            "alert_summary": alert_summary,
        }

    # -------------------------------------------------
    # ACTIVE ALERTS
    # -------------------------------------------------

    @application.get("/alerts")
    def active_alerts():

        alerts = get_active_alerts(db_path)

        return {
            "count": len(alerts),
            "alerts": alerts,
        }

    # -------------------------------------------------
    # ALERT EVENT HISTORY
    # -------------------------------------------------

    @application.get("/alerts/history")
    def alert_history(
        limit: int = Query(default=100, ge=1, le=1000)
    ):

        history = get_alert_history(
            db_path,
            limit=limit,
        )

        return {
            "count": len(history),
            "history": history,
        }

    # -------------------------------------------------
    # PERFORMANCE HISTORY
    # -------------------------------------------------

    @application.get("/performance/history")
    def get_performance_history(
        batch_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ):

        with sqlite3.connect(db_path) as connection:

            if batch_id is None:

                rows = connection.execute(
                    """
                    SELECT
                        id,
                        batch_id,
                        evaluated_at,
                        labeled_records,
                        metrics_json
                    FROM performance_history
                    ORDER BY evaluated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

            else:

                rows = connection.execute(
                    """
                    SELECT
                        id,
                        batch_id,
                        evaluated_at,
                        labeled_records,
                        metrics_json
                    FROM performance_history
                    WHERE batch_id = ?
                    ORDER BY evaluated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (batch_id, limit),
                ).fetchall()

        return {
            "total_results": len(rows),
            "history": [
                {
                    "snapshot_id": row[0],
                    "batch_id": row[1],
                    "evaluated_at": row[2],
                    "labeled_records": row[3],
                    "metrics": json.loads(row[4]),
                }
                for row in rows
            ],
        }

    # -------------------------------------------------
    # GET ALL BATCHES
    # -------------------------------------------------

    @application.get("/batches")
    def get_batches():

        with sqlite3.connect(db_path) as connection:

            rows = connection.execute(
                """
                SELECT
                    batch_id,
                    received_at,
                    record_count
                FROM batches
                ORDER BY received_at DESC
                """
            ).fetchall()

        return {
            "total_batches": len(rows),
            "batches": [
                {
                    "batch_id": row[0],
                    "received_at": row[1],
                    "record_count": row[2],
                }
                for row in rows
            ],
        }

    # -------------------------------------------------
    # MONITORING HISTORY
    # -------------------------------------------------

    @application.get("/monitoring/history")
    def get_monitoring_history(
        limit: int = Query(default=100, ge=1, le=500)
    ):

        with sqlite3.connect(db_path) as connection:

            rows = connection.execute(
                """
                SELECT
                    id,
                    batch_id,
                    monitored_at,
                    alert_count,
                    result_json
                FROM monitoring_results
                ORDER BY monitored_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        history = []

        for row in rows:

            history.append({
                "monitoring_id": row[0],
                "batch_id": row[1],
                "monitored_at": row[2],
                "alert_count": row[3],
                "monitoring_result": json.loads(row[4]),
            })

        return {
            "total_results": len(history),
            "history": history,
        }

    return application


# =====================================================
# 9. APPLICATION ENTRY POINT
# =====================================================

app = create_app()