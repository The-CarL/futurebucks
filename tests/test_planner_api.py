"""Exercise the local API through the real spawned worker and persisted history."""

from pathlib import Path
import json
import sqlite3
from time import monotonic, sleep

from fastapi.testclient import TestClient
import pytest

from futurebucks.models import MonteCarloConfig, Scenario
from futurebucks.monte_carlo import run_monte_carlo
from futurebucks.planner_api import create_app
from futurebucks.planner_store import RunRequest, RunStore
from futurebucks.scenarios import save_scenario, yaml_to_scenario


@pytest.fixture
def household(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
    return Scenario.model_validate({
        "name": "Example household", "start_year": 2026, "projection_end_age": 42,
        "person": {"name": "A", "birth_year": 1986},
        "assets": [{"name": "Cash", "balance": 5000, "type": "taxable", "expected_return": 0,
                    "market_exposed": False}],
        "assumptions": {"market_return_stddev": 0, "state_tax_rate": 0},
    })


def client_for(db: Path):
    return TestClient(create_app(db_path=db), base_url="http://127.0.0.1")


def finished(client, run_id):
    end = monotonic() + 20
    while monotonic() < end:
        response = client.get(f"/api/runs/{run_id}")
        assert response.status_code == 200
        run = response.json()
        if run["status"] not in {"queued", "running"}:
            assert run["status"] == "completed", run["error"]
            return run
        sleep(.05)
    pytest.fail("worker did not complete its test simulation")


def test_ready_preview_run_and_reopen_exact_snapshot(tmp_path, household):
    path = save_scenario(household, "house.yaml")
    db = tmp_path / "history.sqlite3"
    with client_for(db) as client:
        scenarios = client.get("/api/scenarios").json()
        assert {s["source"] for s in scenarios} == {"sample", "saved"}
        scenario = next(s for s in scenarios if s["source"] == "saved")
        preview = client.get("/api/preview", params={"source": "saved", "filename": "house.yaml"}).json()
        assert [p["year"] for p in preview["years"]] == [2026, 2027, 2028]
        assert preview["failure"] is None and preview["revision"] == scenario["revision"]
        payload = {"filename": "house.yaml", "source": "saved", "paths": 10, "seed": 123,
                   "revision": scenario["revision"]}
        assert client.post("/api/runs", json=payload | {"revision": "stale"}).status_code == 409
        response = client.post("/api/runs", json=payload)
        assert response.status_code == 202, response.text
        run_id = response.json()["id"]
        before = path.read_text()
        path.write_text("invalid yaml: [")
        run = finished(client, run_id)
        reference = run_monte_carlo(household, MonteCarloConfig(num_simulations=10, seed=123))
        assert [p["nominal"]["p50"] for p in run["result"]["baseline"]["years"]] == [
            p.net_worth_p50 for p in reference.snapshots
        ]
        assert run["progress"] == run["total"] == 10
        assert client.get(f"/api/runs/{run_id}/scenario").text == before
        assert client.get("/api/scenarios").json()[0]["error"]
    with client_for(db) as reopened:
        assert reopened.get(f"/api/runs/{run_id}").json() == run
        [entry] = reopened.get("/api/runs").json()
        assert entry["id"] == run_id and entry["engine_revision"] and "result" not in entry


def test_purchase_fork_uses_saved_parent_and_tracks_result(tmp_path, household):
    data = household.model_dump()
    data["life_events"] = [{
        "name": "RV", "type": "asset_purchase", "year": 2026, "month": 12,
        "details": {"source_asset": "Cash", "asset_name": "RV", "cost": 7500},
    }]
    scenario_path = save_scenario(Scenario.model_validate(data), "purchase.yaml")
    with client_for(tmp_path / "runs.db") as client:
        params = {"source": "saved", "filename": "purchase.yaml"}
        preview = client.get("/api/preview", params=params).json()
        assert not preview["years"]
        assert preview["failure"]["median_funding_gap"] == 2500
        parent = finished(client, client.post("/api/runs", json=params | {"paths": 10, "seed": 7}).json()["id"])
        assert parent["result"]["baseline"]["stopped"] == 10
        scenario_path.unlink()
        route = f"/api/runs/{parent['id']}/purchase-decisions"
        assert client.post(route, json={"event_index": 1, "action": "remove"}).status_code == 409
        decision = {"event_index": 0, "action": "finance", "loan_name": "RV gap",
                    "annual_rate": .03, "term_months": 18}
        response = client.post(route, json=decision)
        assert response.status_code == 202, response.text
        child = finished(client, response.json()["id"])
        assert child["parent_id"] == parent["id"]
        assert child["seed"] == parent["seed"] and child["purchase_decision"] == decision
        assert child["revision"] != parent["revision"]
        assert child["result"]["baseline"]["completed"] == 10
        finding = child["result"]["baseline"]["funding_findings"][0]
        assert finding["action"] == "financed" and finding["loan_name"] == "RV gap"
        assert yaml_to_scenario(client.get(f"/api/runs/{child['id']}/scenario").text).life_events[
            0].details["on_shortfall"] == "finance"
        assert finished(client, parent["id"]) == parent


def test_replay_preserves_inputs_after_source_deletion(tmp_path, household):
    path = save_scenario(household, "saved.yaml")
    with client_for(tmp_path / "runs.db") as client:
        request = {"source": "saved", "filename": path.name, "paths": 10, "seed": 0,
                   "comparison": {"kind": "asset_return", "asset_name": "Cash", "mean": 0.03}}
        original = finished(client, client.post("/api/runs", json=request).json()["id"])
        path.unlink()
        # Earlier saved runs contain the band but no health series. Preserve
        # that historical result and calculate new fields in a separate run.
        historical = json.loads(json.dumps(original["result"]))
        for arm in ("baseline", "comparison"):
            del historical[arm]["health"]
        with sqlite3.connect(tmp_path / "runs.db") as db:
            db.execute("UPDATE runs SET result=? WHERE id=?", (json.dumps(historical), original["id"]))
        old = client.get(f"/api/runs/{original['id']}").json()
        assert old["result"]["baseline"]["health"] is None
        response = client.post(f"/api/runs/{original['id']}/replay", json={})
        assert response.status_code == 202, response.text
        child = finished(client, response.json()["id"])
        assert child["id"] != original["id"] and child["parent_id"] == original["id"]
        assert child["revision"] == original["revision"]
        assert child["seed"] == 0 and child["comparison"] == original["comparison"]
        assert child["result"] == original["result"]
        assert client.get(f"/api/runs/{original['id']}").json() == old


@pytest.mark.parametrize("opening,first_fire,funded", [(36_000, None, False), (336_000, 2026, True)])
def test_fixed_cash_projection_matches_hand_calculation(tmp_path, opening, first_fire, funded):
    # Five year ends, fixed spending, no income, returns, inflation, taxes or borrowing.
    # Once the balance reaches zero, remaining expenses become unfunded spending.
    scenario = Scenario.model_validate({
        "name": "Cash-only projection", "start_year": 2026, "projection_end_age": 69,
        "person": {"name": "Primary", "birth_year": 1961, "retirement_age": 67, "life_expectancy": 90},
        "assets": [{"name": "Checking", "type": "taxable", "balance": opening, "tax_basis": opening,
                    "expected_return": 0, "market_exposed": False, "liquid": True}],
        "expenses": [{"name": "Living costs", "amount": 12_000, "inflation_adjusted": False}],
        "assumptions": {"state_tax_rate": 0, "market_return_stddev": 0, "inflation_rate": 0,
                        "fire_expense_basis": "current"},
    })
    with pytest.MonkeyPatch.context() as env:
        env.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
        save_scenario(scenario, "benchmark.yaml")
        params = {"filename": "benchmark.yaml", "source": "saved"}
        with client_for(tmp_path / "history.db") as client:
            preview = client.get("/api/preview", params=params).json()
            saved = finished(client, client.post("/api/runs", json=params | {"paths": 10, "seed": 11}).json()["id"])
    baseline = saved["result"]["baseline"]
    for t, (det, mc) in enumerate(zip(preview["years"], baseline["years"], strict=True), start=1):
        wealth = opening - 12_000 * t
        assert det["nominal"] == det["real"] == wealth
        assert det["reconciliation"] == dict(opening=wealth + 12_000, external_income=0,
                                              investment_growth=0, event_change=0,
                                              spending=12_000, taxes=0, closing=wealth)
        assert mc["real"] == mc["nominal"] == {"p10": wealth, "p50": wealth, "p90": wealth}
        assert mc["shortfall_paths"] == (10 if wealth < 0 else 0)
    for health, paths in [(preview["health"], 1), (baseline["health"], 10)]:
        assert health["primary_retirement_year"] == 2028 and health["lifetime_year"] == 2051
        assert health["fire_year"] == first_fire and health["funded_paths"] == paths * funded
        assert len(health["years"]) == 5
        for t, point in enumerate(health["years"]):
            for basis in ["nominal", "real"]:
                amounts = point[basis]
                assert amounts["withdrawals"] == min(12_000, max(0, opening - t * 12_000))
                assert amounts["income"] == amounts["taxes"] == amounts["retirement_withdrawals"] == 0
                assert amounts["fire_target"] == 300_000
                assert amounts["spending"] == 12_000


def test_history_recovery_and_only_one_active_owner(tmp_path):
    db = tmp_path / "history.sqlite3"
    store = RunStore(db)
    with store.own_history():
        abandoned = store.insert(RunRequest(filename="starter_household.yaml", source="sample", paths=10,
                                            seed=42), "Example", "backup YAML", "old-worker")
        with pytest.raises(RuntimeError, match="Another FutureBucks"):
            with client_for(db):
                pass
    with client_for(db) as restarted:
        record = restarted.get(f"/api/runs/{abandoned.id}").json()
        assert record["status"] == "interrupted" and record["result"] is None


def test_unexpected_worker_exit_recovers_queued_job(tmp_path, household):
    save_scenario(household, "house.yaml")
    with client_for(tmp_path / "history.sqlite3") as client:
        settings = {"source": "saved", "filename": "house.yaml", "seed": 42}
        first = client.post("/api/runs", json=settings | {"paths": 30_000}).json()
        next_run = client.post("/api/runs", json=settings | {"paths": 10}).json()
        end = monotonic() + 10
        while monotonic() < end and client.get(f"/api/runs/{first['id']}").json()["status"] == "queued":
            sleep(.01)
        assert client.get(f"/api/runs/{first['id']}").json()["status"] == "running"
        process = client.app.state.worker.process
        process.kill()
        process.join(5)
        assert not process.is_alive()
        interrupted = client.get(f"/api/runs/{first['id']}").json()
        assert interrupted["status"] == "interrupted" and interrupted["result"] is None
        assert finished(client, next_run["id"])["result"]["baseline"]["completed"] == 10


def test_loopback_boundary_and_invalid_input(tmp_path, household):
    with client_for(tmp_path / "history.sqlite3") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/runs", headers={"Host": "untrusted.example"}).status_code == 403
        assert client.post("/api/runs", json={}, headers={"Origin": "http://other.example"}).status_code == 403
        assert client.post("/api/runs", data={"filename": "starter.yaml"}).status_code == 415
        payload = {"filename": "starter_household.yaml", "source": "sample", "seed": 0, "paths": 10}
        assert client.post("/api/runs", json=payload | {"filename": "../test.yaml"}).status_code == 422
        assert client.post("/api/runs", json=payload | {"filename": "absent.yaml"}).status_code == 404
        assert client.post("/api/runs", json=payload | {"paths": 0}).status_code == 422
        comparison = {"kind": "asset_return", "asset_name": "Absent account", "mean": 0.05}
        assert client.post("/api/runs", json=payload | {"comparison": comparison}).status_code == 422
        assert client.get("/api/runs").json() == []


def test_preview_retains_each_purchase_gap_including_before_a_later_stop(tmp_path, household):
    data = household.model_dump()
    data["life_events"] = [
        {"name": "First purchase", "type": "asset_purchase", "year": 2026, "month": 5,
         "details": {"source_asset": "Cash", "asset_name": "First", "cost": 7000,
                     "on_shortfall": "finance", "shortfall_loan": {"name": "First gap", "annual_rate": 0.03,
                                                                   "term_months": 48}}},
        {"name": "Later purchase", "type": "asset_purchase", "year": 2026, "month": 6,
         "details": {"source_asset": "Cash", "asset_name": "Later", "cost": 3000}},
    ]
    ref = {"source": "saved", "filename": "sequence.yaml"}
    with client_for(tmp_path / "runs.db") as client:
        for choice in ("stop", "skip"):
            data["life_events"][1]["details"]["on_shortfall"] = choice
            save_scenario(Scenario.model_validate(data), ref["filename"])
            response = client.get("/api/preview", params=ref)
            assert response.status_code == 200, response.text
            result = response.json()
            first, later = result["purchase_findings"]
            assert first["action"] == "financed" and first["loan_name"] == "First gap"
            assert first["required"] == 7000 and first["median_funding_gap"] == 2000
            assert later["action"] == ("stop" if choice == "stop" else "skipped")
            assert later["median_funding_gap"] == 3000
            assert bool(result["failure"]) == (choice == "stop")
