
import pytest

from src.driftlens.monitoring.alert_manager import (
    process_monitoring_result,
    get_active_alerts,
    get_alert_history,
)


def make_result(alerting_features, monitored_features=None):

    if monitored_features is None:
        monitored_features = ["age", "balance"]

    features = {
        feature: {
            "psi": 0.30 if feature in alerting_features else 0.02,
            "psi_severity": (
                "HIGH" if feature in alerting_features else "LOW"
            ),
        }
        for feature in monitored_features
    }

    alerts = [
        {
            "feature": feature,
            "reason": "Distribution change detected",
            "psi": 0.30,
        }
        for feature in alerting_features
    ]

    return {
        "features": features,
        "alerts": alerts,
        "alert_count": len(alerts),
    }


def test_first_alert_is_created(tmp_path):

    db_path = tmp_path / "alerts.db"

    result = process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    assert result["created_alerts"] == 1

    active = get_active_alerts(db_path)

    assert len(active) == 1
    assert active[0]["feature"] == "age"
    assert active[0]["consecutive_batches"] == 1


def test_repeated_alert_across_batches(tmp_path):

    db_path = tmp_path / "alerts.db"

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    result = process_monitoring_result(
        db_path,
        "batch_002",
        make_result(["age"]),
    )

    assert result["repeated_alerts"] == 1

    active = get_active_alerts(db_path)

    assert active[0]["consecutive_batches"] == 2
    assert active[0]["persistent"] is True


def test_same_batch_does_not_increase_count(tmp_path):

    db_path = tmp_path / "alerts.db"

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    active = get_active_alerts(db_path)

    assert active[0]["consecutive_batches"] == 1


def test_alert_is_resolved(tmp_path):

    db_path = tmp_path / "alerts.db"

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    result = process_monitoring_result(
        db_path,
        "batch_002",
        make_result([]),
    )

    assert result["resolved_alerts"] == 1
    assert get_active_alerts(db_path) == []


def test_resolved_alert_can_reopen(tmp_path):

    db_path = tmp_path / "alerts.db"

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    process_monitoring_result(
        db_path,
        "batch_002",
        make_result([]),
    )

    process_monitoring_result(
        db_path,
        "batch_003",
        make_result(["age"]),
    )

    active = get_active_alerts(db_path)

    assert len(active) == 1
    assert active[0]["status"] == "active"
    assert active[0]["consecutive_batches"] == 1


def test_unmonitored_feature_is_not_resolved(tmp_path):

    db_path = tmp_path / "alerts.db"

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    # This monitoring result contains only balance.
    process_monitoring_result(
        db_path,
        "batch_002",
        make_result([], monitored_features=["balance"]),
    )

    active = get_active_alerts(db_path)

    assert len(active) == 1
    assert active[0]["feature"] == "age"


def test_alert_history_records_events(tmp_path):

    db_path = tmp_path / "alerts.db"

    process_monitoring_result(
        db_path,
        "batch_001",
        make_result(["age"]),
    )

    process_monitoring_result(
        db_path,
        "batch_002",
        make_result(["age"]),
    )

    process_monitoring_result(
        db_path,
        "batch_003",
        make_result([]),
    )

    history = get_alert_history(db_path)

    event_types = [item["event_type"] for item in history]

    assert "created" in event_types
    assert "repeated" in event_types
    assert "resolved" in event_types


def test_invalid_persistence_threshold(tmp_path):

    with pytest.raises(ValueError):

        process_monitoring_result(
            tmp_path / "alerts.db",
            "batch_001",
            make_result(["age"]),
            persistence_threshold=0,
        )


def test_history_limit_validation(tmp_path):

    with pytest.raises(ValueError):
        get_alert_history(
            tmp_path / "alerts.db",
            limit=0,
        )
