import pytest
from pydantic import ValidationError

from futurebucks.models import Scenario
from futurebucks.planner_purchases import PurchaseDecision, apply_purchase_decision
from futurebucks.scenarios import load_scenario


def test_purchase_fork_preserves_indices_and_source():
    raw = load_scenario("starter_household.yaml", from_samples=True).model_dump(exclude_unset=True)
    raw["life_events"] = [
        {"type": "asset_purchase", "year": 2026, "name": "Camper",
         "details": {"cost": 90_000, "source_asset": "Cash savings", "on_shortfall": "stop"}},
        {"type": "windfall", "year": 2029, "name": "Equity sale", "details": {"amount": 1000}},
    ]
    scenario = Scenario.model_validate(raw)
    removed = apply_purchase_decision(scenario, PurchaseDecision(event_index=0, action="remove"))
    assert removed.life_events[0].probability == 0
    assert removed.life_events[1] == scenario.life_events[1]
    financed = apply_purchase_decision(scenario, PurchaseDecision(
        event_index=0, action="finance", loan_name="Camper gap", annual_rate=0, term_months=12,
    ))
    assert financed.life_events[0].details["shortfall_loan"] == {
        "name": "Camper gap", "annual_rate": 0, "term_months": 12,
    }
    assert scenario.life_events[0].probability == 1
    assert scenario.life_events[0].details["on_shortfall"] == "stop"
    with pytest.raises(ValueError, match="purchase event"):
        apply_purchase_decision(scenario, PurchaseDecision(event_index=1, action="remove"))


def test_gap_loan_requires_explicit_terms():
    with pytest.raises(ValidationError, match="annual rate"):
        PurchaseDecision(event_index=0, action="finance", loan_name="Gap loan")
