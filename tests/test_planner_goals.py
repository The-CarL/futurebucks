"""Goal-level cash attribution, deliberate borrowing and independent purchase decisions."""

import pytest
from pydantic import ValidationError

from futurebucks.planner_store import revision_of
from futurebucks.scenarios import load_scenario, save_scenario
from futurebucks.simulation import run_simulation
from tests.test_loan_health_ledger import household, purchase, reconcile
from tests.test_planner_api import client_for


def test_goal_sale_uses_specific_account_basis_and_household_covers_source_gap():
    case = household(
        projection_end_age=40,
        assets=[
            {"name": "Cash", "type": "taxable", "balance": 8000, "expected_return": 0},
            {
                "name": "College brokerage",
                "type": "taxable",
                "balance": 1000,
                "expected_return": 0,
                "tax_basis": 0,
            },
        ],
        expenses=[
            {
                "name": "Tuition",
                "amount": 2000,
                "goal_name": "College",
                "funding_account": "College brokerage",
            }
        ],
    )
    point = run_simulation(case).snapshots[0]
    (goal,) = point.ledger.goal_funding
    assert (
        goal.name,
        goal.cost,
        goal.from_account,
        goal.source_gap,
        goal.from_household,
        goal.unfunded,
    ) == ("College", 2000, 850, 1150, 1150, 0)
    assert point.capital_gains_tax == pytest.approx(150)
    assert (
        point.assets_sold
        == sum(point.ledger.withdrawals_by_account.values())
        == pytest.approx(2150)
    )
    reconcile(point)


def test_legacy_tuition_and_household_priority_have_visible_unfunded_amount():
    case = household(
        projection_end_age=40,
        expenses=[{"name": "Rent", "amount": 4000}],
        life_events=[
            {
                "name": "Starts college",
                "type": "expense_change",
                "year": 2026,
                "month": 7,
                "details": {
                    "new_amount": 6000,
                    "expense_name": "Tuition",
                    "inflation_category": "education",
                },
            },
            {
                "name": "Graduates",
                "type": "expense_change",
                "year": 2026,
                "month": 11,
                "details": {
                    "new_amount": 0,
                    "expense_name": "Tuition",
                    "inflation_category": "education",
                },
            },
        ],
    )
    point = run_simulation(case).snapshots[0]
    (goal,) = point.ledger.goal_funding
    assert (goal.name, goal.cost, goal.from_household, goal.unfunded, goal.source_account) == (
        "Tuition",
        2000,
        1000,
        1000,
        None,
    )
    assert point.new_shortfall_debt == 1000
    reconcile(point)


def test_intended_account_draw_is_effective_during_income_surplus():
    case = household(
        projection_end_age=40,
        expenses=[{"name": "Tuition", "amount": 1000, "funding_account": "Cash"}],
        income_sources=[{"name": "Gift", "amount": 4000, "income_type": "non_taxable"}],
    )
    point = run_simulation(case).snapshots[0]
    (goal,) = point.ledger.goal_funding
    assert goal.from_account == 1000 and goal.from_household == 0
    assert point.ledger.withdrawals_by_account == {"Cash": 1000}
    assert sum(point.ledger.contributions_by_account.values()) == 4000
    reconcile(point)


def test_spending_goal_rejects_locked_or_missing_source():
    with pytest.raises(ValidationError, match="goal funding account"):
        household(expenses=[{"name": "Goal", "amount": 5000, "funding_account": "Missing"}])


def test_loan_for_planned_purchase_and_extra_gap_appear_separately():
    event = purchase(
        cost=20000,
        asset_value=12000,
        financing={"principal": 10000, "annual_rate": 0.03, "term_months": 24},
        on_shortfall="finance",
        shortfall_loan={"name": "Gap loan", "annual_rate": 0.05, "term_months": 12},
    )
    point = run_simulation(household(life_events=[event])).snapshots[0]
    (goal,) = point.ledger.goal_funding
    assert (
        goal.from_account,
        goal.planned_financing,
        goal.gap_financing,
        goal.source_gap,
        goal.unfunded,
    ) == (5000, 10000, 5000, 5000, 0)
    assert {"Gap loan", "Vehicle financing"} == set(point.loan_activity)
    reconcile(point)


def test_api_revises_only_the_deterministic_decision_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "scenarios"))
    path = save_scenario(household(life_events=[purchase()]), "plan.yaml")
    original = path.read_text()
    with client_for(tmp_path / "history.sqlite") as client:
        args = {"filename": "plan.yaml", "source": "saved"}
        report = client.get("/api/plans/goals", params=args).json()
        assert report["stopped_at"] == "Car (2026)"
        draft = {
            **args,
            "revision": revision_of(original),
            "decision": {
                "event_index": 0,
                "action": "finance",
                "loan_name": "Car gap",
                "annual_rate": 0.03,
                "term_months": 60,
            },
        }
        assert (
            client.post(
                "/api/plans/purchase-decisions", json={**draft, "revision": "stale"}
            ).status_code
            == 409
        )
        for action in ["finance", "remove"]:
            if action == "remove":
                draft["decision"] = {"event_index": 0, "action": "remove"}
            response = client.post("/api/plans/purchase-decisions", json=draft)
            assert response.status_code == 200, response.text
            saved = response.json()
            assert saved["filename"] != path.name and action in saved["filename"]
            new = load_scenario(saved["filename"])
            first = run_simulation(new).snapshots[0]
            if action == "finance":
                assert first.loan_activity["Car gap"].borrowed == 2500
                projected = client.get(
                    "/api/plans/goals", params={**args, "filename": saved["filename"]}
                ).json()
                assert projected["years"][0]["goals"][0]["gap_financing"] == 2500
            else:
                assert not first.ledger.goal_funding
        assert path.read_text() == original


def test_one_time_goal_spends_the_full_amount_in_one_partial_year_only():
    case = household(
        life_events=[
            {
                "name": "Study abroad",
                "year": 2026,
                "month": 11,
                "type": "expense_change",
                "details": {"new_amount": 4800, "expense_name": "Study abroad", "one_time": True},
            }
        ]
    )
    points = run_simulation(case).snapshots
    assert points[0].total_expenses == 4800
    assert points[0].ledger.goal_funding[0].cost == 4800
    assert all(not p.ledger.goal_funding and p.total_expenses == 0 for p in points[1:])
    reconcile(points[0])
