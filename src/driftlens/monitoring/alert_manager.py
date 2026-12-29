
import json
import sqlite3

from datetime import datetime, timezone
from pathlib import Path


PERSISTENCE_THRESHOLD = 2


def initialize_alert_tables(db_path):
    """Create persistent alert state and event-history tables."""

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS feature_alert_state (
                feature TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                consecutive_batches INTEGER NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                last_batch_id TEXT NOT NULL,
                latest_psi REAL,
                latest_reason TEXT,
                updated_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS alert_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                feature TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_time TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
        """)

        connection.commit()


def process_monitoring_result(
    db_path,
    batch_id,
    monitoring_result,
    persistence_threshold=PERSISTENCE_THRESHOLD,
):
    """
    Update feature alert states after a batch is monitored.

    Re-monitoring the same batch does not increase the
    consecutive-batch count.
    """

    if persistence_threshold < 1:
        raise ValueError("Persistence threshold must be at least 1.")

    features = monitoring_result.get("features", {})
    alerts = monitoring_result.get("alerts", [])

    if not isinstance(features, dict):
        raise ValueError("'features' must be a dictionary.")

    if not isinstance(alerts, list):
        raise ValueError("'alerts' must be a list.")

    monitored_features = set(features.keys())

    alert_by_feature = {}

    for alert in alerts:
        feature = alert.get("feature")

        if feature in monitored_features:
            alert_by_feature[feature] = alert

    now = datetime.now(timezone.utc).isoformat()

    initialize_alert_tables(db_path)

    created_count = 0
    repeated_count = 0
    resolved_count = 0

    with sqlite3.connect(db_path) as connection:

        for feature in monitored_features:

            feature_result = features[feature]
            alert = alert_by_feature.get(feature)

            existing = connection.execute(
                """
                SELECT
                    status,
                    consecutive_batches,
                    first_seen,
                    last_batch_id
                FROM feature_alert_state
                WHERE feature = ?
                """,
                (feature,),
            ).fetchone()

            # --------------------------------------
            # CASE 1: FEATURE HAS A DRIFT ALERT
            # --------------------------------------

            if alert is not None:

                psi = alert.get("psi")

                reason = alert.get(
                    "reason",
                    "Drift detected",
                )

                if existing is None:

                    # First observation of this alert.
                    consecutive = 1
                    first_seen = now
                    event_type = "created"

                    created_count += 1

                else:

                    status, previous_count, previous_first_seen, last_batch = existing

                    first_seen = previous_first_seen

                    if status == "resolved":

                        # A previously resolved alert has returned.
                        consecutive = 1
                        event_type = "reopened"
                        created_count += 1

                    elif last_batch == batch_id:

                        # Same batch was monitored again.
                        # Do not increase persistence count.
                        consecutive = previous_count
                        event_type = None

                    else:

                        consecutive = previous_count + 1
                        event_type = "repeated"
                        repeated_count += 1

                if existing is None or existing[0] == "resolved":
                    status = "active"
                else:
                    status = "active"

                connection.execute(
                    """
                    INSERT INTO feature_alert_state (
                        feature,
                        status,
                        consecutive_batches,
                        first_seen,
                        last_seen,
                        last_batch_id,
                        latest_psi,
                        latest_reason,
                        updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

                    ON CONFLICT(feature) DO UPDATE SET
                        status = excluded.status,
                        consecutive_batches = excluded.consecutive_batches,
                        first_seen = excluded.first_seen,
                        last_seen = excluded.last_seen,
                        last_batch_id = excluded.last_batch_id,
                        latest_psi = excluded.latest_psi,
                        latest_reason = excluded.latest_reason,
                        updated_at = excluded.updated_at
                    """,
                    (
                        feature,
                        status,
                        consecutive,
                        first_seen,
                        now,
                        batch_id,
                        psi,
                        reason,
                        now,
                    ),
                )

                if event_type is not None:

                    connection.execute(
                        """
                        INSERT INTO alert_history (
                            batch_id,
                            feature,
                            event_type,
                            event_time,
                            details_json
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            batch_id,
                            feature,
                            event_type,
                            now,
                            json.dumps({
                                "psi": psi,
                                "reason": reason,
                                "consecutive_batches": consecutive,
                                "persistence_threshold": persistence_threshold,
                                "persistent": (
                                    consecutive >= persistence_threshold
                                ),
                            }),
                        ),
                    )

            # --------------------------------------
            # CASE 2: FEATURE HAS NO DRIFT ALERT
            # --------------------------------------

            elif existing is not None:

                status, previous_count, first_seen, last_batch = existing

                if status == "active":

                    # Only resolve when this feature was
                    # actually included in this monitoring result.
                    connection.execute(
                        """
                        UPDATE feature_alert_state
                        SET
                            status = 'resolved',
                            consecutive_batches = 0,
                            updated_at = ?
                        WHERE feature = ?
                        """,
                        (now, feature),
                    )

                    connection.execute(
                        """
                        INSERT INTO alert_history (
                            batch_id,
                            feature,
                            event_type,
                            event_time,
                            details_json
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            batch_id,
                            feature,
                            "resolved",
                            now,
                            json.dumps({
                                "message": "Feature no longer triggered an alert.",
                                "previous_consecutive_batches": previous_count,
                            }),
                        ),
                    )

                    resolved_count += 1

        connection.commit()

    return {
        "batch_id": batch_id,
        "created_alerts": created_count,
        "repeated_alerts": repeated_count,
        "resolved_alerts": resolved_count,
        "persistence_threshold": persistence_threshold,
    }


def get_active_alerts(db_path):

    initialize_alert_tables(db_path)

    with sqlite3.connect(db_path) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            """
            SELECT *
            FROM feature_alert_state
            WHERE status = 'active'
            ORDER BY consecutive_batches DESC, feature
            """
        ).fetchall()

    results = []

    for row in rows:

        item = dict(row)

        item["persistent"] = (
            item["consecutive_batches"] >= PERSISTENCE_THRESHOLD
        )

        results.append(item)

    return results


def get_alert_history(db_path, limit=100):

    if limit < 1 or limit > 1000:
        raise ValueError("Limit must be between 1 and 1000.")

    initialize_alert_tables(db_path)

    with sqlite3.connect(db_path) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            """
            SELECT *
            FROM alert_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    results = []

    for row in rows:

        item = dict(row)
        item["details"] = json.loads(item.pop("details_json"))
        results.append(item)

    return results
