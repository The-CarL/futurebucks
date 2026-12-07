"""Check planning experiments against a household whose outcomes can be calculated by hand."""

import pytest

from futurebucks.models import MarketStress
from futurebucks.planner_analysis import run_planner_analysis
from futurebucks.scenarios import load_scenario, save_scenario
from futurebucks.simulation import run_simulation
from tests.test_loan_health_ledger import household, purchase
from tests.test_analysis_outcomes import purchase_plan
from tests.test_planner_api import client_for


def investment_plan():
    return household(
        person={"name": "A", "birth_year": 1986, "retirement_age": 41},
        assets=[
            {"name": "Index fund", "balance": 1000, "type": "roth_ira", "expected_return": 0.1},
            {"name": "Savings", "balance": 500, "type": "taxable", "expected_return": 0},
        ],
        assumptions={"market_return_stddev": 0, "inflation_rate": 0, "state_tax_rate": 0.0},
    )


def test_stress_only_changes_exposed_returns_in_scheduled_years_and_mc_uses_same_rule():
    plan = investment_plan()
    baseline = run_simulation(plan)
    assert [s.assets["Index fund"] for s in baseline.snapshots] == pytest.approx([1100, 1210, 1331])
    plan.assumptions.market_stress = MarketStress(kind="retirement_drop", magnitude=0.2)
    stressed = run_simulation(plan)
    assert [s.assets["Index fund"] for s in stressed.snapshots] == pytest.approx([1100, 880, 968])
    assert [s.assets["Savings"] for s in stressed.snapshots] == pytest.approx([500]*3)
    run = run_planner_analysis(plan, 10, 3)
    assert [y.nominal.p50 for y in run.baseline.years] == pytest.approx([s.net_worth for s in stressed.snapshots])
    assert run.baseline.risk.affected == 0
    assert run.baseline.risk.median_peak_debt_real is None
    assert run.baseline.risk.assumptions.exposed_accounts == ["Index fund"]
    plan.assumptions.market_stress = MarketStress(kind="persistent_drag", magnitude=0.05)
    assert [s.assets["Index fund"] for s in run_simulation(plan).snapshots] == pytest.approx([1050, 1102.5, 1157.625])


def test_shortfall_risk_excludes_purchase_stops_and_quantifies_debt():
    plan = household(expenses=[{"name": "Food", "amount": 10000, "inflation_adjusted": False}],
                     life_events=[purchase() | {"probability": 0.5}])
    run = run_planner_analysis(plan, 30, 15).baseline
    risk = run.risk
    assert 0 < run.stopped < run.attempted
    assert risk.affected == run.completed and risk.first_year == risk.median_first_year == 2026
    assert risk.median_peak_debt_nominal == pytest.approx(25000)
    assert risk.median_peak_debt_real < risk.median_peak_debt_nominal


def test_purchase_stopped_baseline_can_be_explored_without_changing_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
    plan = purchase_plan(0)
    save_scenario(plan, "unfunded.yaml")
    with client_for(tmp_path / "history.sqlite") as client:
        selected = {"source": "saved", "filename": "unfunded.yaml"}
        revision = client.get("/api/plans/document", params=selected).json()["revision"]
        selected["revision"] = revision
        ranked = client.post("/api/experiments/ranking", json=selected | {"variation": .5})
        assert ranked.status_code == 200, ranked.text
        report = ranked.json()
        assert report["base_value"] is None and "underfunded" in report["base_reason"]
        balance = next(row for row in report["unranked"] if "Starting Balance" in row["variable_label"])
        assert balance["low"]["status"] == "infeasible" and balance["high"]["status"] == "computed"
        grid = client.post("/api/experiments/grid", json=selected | {
            "x": {"path": "assets[0].balance", "low": 5000, "high": 9000, "count": 2},
            "y": {"path": "person.retirement_age", "low": 60, "high": 65, "count": 2},
        }).json()
        assert grid["base_result"] is None and "underfunded" in grid["base_reason"]
        assert [c["status"] for c in grid["cells"]] == ["infeasible"] * 2 + ["computed"] * 2
        assert client.get("/api/plans/document", params=selected).json()["revision"] == revision


def test_api_ranking_grid_stress_and_reopen_custom_scenario(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
    plan = investment_plan()
    save_scenario(plan, "plan.yaml")
    with client_for(tmp_path / "history.sqlite") as client:
        meta = client.get("/api/plans/document", params={"filename": "plan.yaml", "source": "saved"}).json()
        selected = {"source": "saved", "filename": "plan.yaml", "revision": meta["revision"]}
        options = client.get("/api/experiments/options", params=selected).json()
        variables = {v["path"]: v for v in options["variables"]}
        assert variables["person.retirement_age"]["unit"] == "years"
        assert options["retirement_year"] == 2027 and options["assumptions"]["exposed_accounts"] == ["Index fund"]
        ranked = client.post("/api/experiments/ranking", json=selected | {"variation": 0.1}).json()
        assert ranked["metric_name"] == "final_real_net_worth"
        assert ranked["base_value"] == pytest.approx(1831)
        assert any(r["variable_path"] == "assets[0].expected_return" for r in ranked["sensitivities"])
        grid = selected | {"x": {"path": "assets[0].expected_return", "low": 0, "high": 0.1, "count": 2},
                           "y": {"path": "assets[0].balance", "low": 800, "high": 1000, "count": 2}}
        data = client.post("/api/experiments/grid", json=grid).json()
        assert [c["result"] for c in data["cells"]] == pytest.approx([1300, 1500, 1564.8, 1831])
        assert client.post("/api/experiments/grid", json=grid | {"x": grid["y"]}).status_code == 422
        assert client.post("/api/experiments/grid", json=grid | {"revision": "stale"}).status_code == 409
        request = selected | {"stress": {"kind": "retirement_drop", "magnitude": 0.2}}
        data = client.post("/api/experiments/stress", json=request).json()
        assert [y["net_worth"] for y in data["alternative"]["years"]] == pytest.approx([1600,1380,1468])
        request.update(name="Earlier market decline", new_filename="earlier-market.yaml")
        assert client.post("/api/experiments/stress/save", json=request).status_code == 200
        assert client.post("/api/experiments/stress/save", json=request).status_code == 409
        assert load_scenario("plan.yaml").assumptions.market_stress is None
        assert load_scenario("earlier-market.yaml").assumptions.market_stress.magnitude == 0.2
