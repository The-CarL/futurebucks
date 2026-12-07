from datetime import date

import pytest

from futurebucks.models import Scenario
from futurebucks.scenarios import save_scenario
from tests.test_planner_api import client_for


def test_fixed_forecast_keeps_original_plan_and_dated_observations(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
    year = date.today().year
    scenario = Scenario.model_validate({
        "name": "Balance check", "start_year": year, "projection_end_age": 51,
        "person": {"name": "A", "birth_year": year - 50},
        "assets": [{"name": "Bank", "balance": 5000, "type": "taxable", "expected_return": 0}],
    })
    save_scenario(scenario, "fixed.yaml")
    ref = {"source": "saved", "filename": "fixed.yaml"}
    db = tmp_path / "history.sqlite3"
    with client_for(db) as client:
        preview = client.get("/api/preview", params=ref).json()
        freeze = ref | {"revision": preview["revision"]}
        record = ref | {"as_of": date.today().isoformat(), "assets": 5400, "liabilities": 1200}
        assert client.post("/api/progress/observations", json=record).status_code == 409
        assert client.post("/api/progress/freeze", json=freeze | {"revision": "old"}).status_code == 409
        result = client.post("/api/progress/freeze", json=freeze)
        assert result.status_code == 201, result.text
        captured = result.json()["forecast"]
        assert captured["projection"][0]["net_worth"] == 5000
        assert client.post("/api/progress/freeze", json=freeze).status_code == 409
        assert client.post("/api/progress/observations", json=record).status_code == 201
        assert client.post("/api/progress/observations", json=record).status_code == 409
        adjusted = record | {"previous_assets": 5400, "previous_liabilities": 1200, "assets": 5500}
        assert client.post("/api/progress/corrections", json=adjusted).status_code == 200
        assert client.post("/api/progress/corrections", json=adjusted).status_code == 409
    scenario.assets[0].balance = 7000
    save_scenario(scenario, "fixed.yaml")
    with client_for(db) as reopened:
        review = reopened.get("/api/progress", params=ref).json()
        assert review["forecast"] == captured
        assert review["observations"] == [record | {"assets": 5500}]
        assert reopened.get("/api/preview", params=ref).json()["years"][0]["nominal"] == 7000


def test_cash_flow_breakdown_matches_budget_in_each_year(tmp_path):
    with client_for(tmp_path / "history.sqlite3") as client:
        preview = client.get("/api/preview", params={"source": "sample", "filename": "starter_household.yaml"}).json()
    assert preview["years"]
    for row, health in zip(preview["years"], preview["health"]["years"], strict=True):
        cash = row["cash_flow"]
        loans = sum(x["principal_paid"] + x["interest_paid"] for x in cash["loans"].values())
        spending = sum(cash["spending"].values()) + cash["healthcare"] + loans
        assert sum(cash["income"].values()) == pytest.approx(health["nominal"]["income"])
        assert spending == pytest.approx(health["nominal"]["spending"])
        assert sum(cash["taxes"].values()) == pytest.approx(health["nominal"]["taxes"])
        assert sum(cash["withdrawals"].values()) == pytest.approx(health["nominal"]["withdrawals"])


def test_correct_observation_date_preserves_other_balances_and_rejects_stale_updates(tmp_path, monkeypatch):
    class BalanceDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 6, 30)

    monkeypatch.setattr("futurebucks.planner_progress.date", BalanceDate)
    ref = {"source": "sample", "filename": "starter_household.yaml"}
    with client_for(tmp_path / "history.sqlite3") as client:
        revision = client.get("/api/preview", params=ref).json()["revision"]
        assert client.post("/api/progress/freeze", json=ref | {"revision": revision}).status_code == 201
        record = ref | {"as_of": "2026-01-30", "assets": 23000, "liabilities": 750}
        other = record | {"as_of": "2026-02-28"}
        for observation in [record, other]:
            assert client.post("/api/progress/observations", json=observation).status_code == 201
        request = record | {"as_of": "2026-01-31", "previous_as_of": record["as_of"],
                            "previous_assets": 23000, "previous_liabilities": 750}
        correction = "/api/progress/corrections"
        assert client.post(correction, json=request | {"as_of": other["as_of"]}).status_code == 409
        assert client.post(correction, json=request | {"as_of": "2026-07-01"}).status_code == 422
        assert client.post(correction, json=request | {"as_of": "2025-12-31"}).status_code == 422
        saved = client.post(correction, json=request)
        assert saved.status_code == 200
        assert saved.json()["observations"] == [record | {"as_of": "2026-01-31"}, other]
        assert client.post(correction, json=request).status_code == 409
