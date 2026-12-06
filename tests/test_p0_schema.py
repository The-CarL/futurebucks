"""P0 validation tests for scenario configuration schema and identities."""

import pytest
from pydantic import ValidationError

from futurebucks.models import (
    Asset,
    Assumptions,
    CategoryInflationRates,
    Distribution,
    Expense,
    HealthcareConfig,
    IncomeSource,
    LifeEvent,
    MonteCarloConfig,
    PersonConfig,
    Scenario,
)


def _scenario(**overrides):
    values = {
        "name": "Plan",
        "person": {"name": "Alex", "birth_year": 1990},
    }
    values.update(overrides)
    return Scenario(**values)


def test_schema_version_defaults_to_one():
    scenario = _scenario()

    assert scenario.schema_version == 1
    assert scenario.model_dump()["schema_version"] == 1


def test_unknown_schema_version_is_rejected():
    with pytest.raises(ValidationError):
        _scenario(schema_version=2)
    with pytest.raises(ValidationError):
        _scenario(schema_version=True)


def test_life_event_rejects_unknown_detail_keys():
    with pytest.raises(ValidationError, match="Unsupported windfall detail keys"):
        LifeEvent(
            name="Typo",
            year=2030,
            type="windfall",
            details={"ammount": 1_000},
        )


@pytest.mark.parametrize("amount", [float("inf"), float("nan"), True, "not-money"])
def test_life_event_rejects_invalid_monetary_details(amount):
    with pytest.raises(ValidationError):
        LifeEvent(
            name="Invalid windfall",
            year=2030,
            type="windfall",
            details={"amount": amount},
        )


def test_negative_windfall_requires_a_target_asset():
    with pytest.raises(ValidationError, match="require target_asset"):
        LifeEvent(
            name="Outflow",
            year=2030,
            type="windfall",
            details={"amount": -1_000},
        )

    event = LifeEvent(
        name="Outflow",
        year=2030,
        type="windfall",
        details={"amount": -1_000, "target_asset": "Cash"},
    )
    assert event.details["amount"] == -1_000


def test_scenario_inputs_reject_nonfinite_numbers():
    with pytest.raises(ValidationError):
        Asset(name="Brokerage", type="taxable", balance=float("inf"))


@pytest.mark.parametrize(
    ("model", "values"),
    [
        (Distribution, {"mean": 0.05}),
        (PersonConfig, {"name": "Alex", "birth_year": 1990}),
        (IncomeSource, {"name": "Salary", "amount": 100_000}),
        (Asset, {"name": "Brokerage", "type": "taxable", "balance": 10_000}),
        (Expense, {"name": "Housing", "amount": 24_000}),
        (LifeEvent, {"name": "Move", "year": 2030, "type": "expense_change"}),
        (CategoryInflationRates, {}),
        (Assumptions, {}),
        (HealthcareConfig, {}),
        (MonteCarloConfig, {}),
        (Scenario, {"name": "Plan", "person": {"name": "Alex", "birth_year": 1990}}),
    ],
)
def test_scenario_config_models_forbid_unknown_inputs(model, values):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model(**values, unexpected_field=True)


LEGACY_ASSUMPTION_OVERRIDES = (
    "federal_standard_deduction",
    "contribution_401k_limit",
    "contribution_401k_catchup",
    "contribution_ira_limit",
    "contribution_ira_catchup",
    "contribution_hsa_limit",
)


@pytest.mark.parametrize("field_name", LEGACY_ASSUMPTION_OVERRIDES)
def test_legacy_assumption_overrides_are_optional_and_preserved(field_name):
    assumptions = Assumptions(**{field_name: 12_345})

    assert getattr(assumptions, field_name) == 12_345
    assert getattr(Assumptions(), field_name) is None


@pytest.mark.parametrize("field_name", LEGACY_ASSUMPTION_OVERRIDES)
def test_legacy_assumption_overrides_reject_negative_values(field_name):
    with pytest.raises(ValidationError):
        Assumptions(**{field_name: -1})


@pytest.mark.parametrize(
    ("field_name", "items"),
    [
        (
            "income_sources",
            [
                {"name": "Salary", "amount": 100_000},
                {"name": "Salary", "amount": 20_000},
            ],
        ),
        (
            "assets",
            [
                {"name": "Brokerage", "type": "taxable", "balance": 1_000},
                {"name": "Brokerage", "type": "taxable", "balance": 2_000},
            ],
        ),
        (
            "expenses",
            [
                {"name": "Housing", "amount": 24_000},
                {"name": "Housing", "amount": 12_000},
            ],
        ),
    ],
)
def test_scenario_rejects_duplicate_item_names(field_name, items):
    with pytest.raises(ValidationError, match=rf"{field_name} names must be unique"):
        _scenario(**{field_name: items})


@pytest.mark.parametrize(
    ("model", "values"),
    [
        (IncomeSource, {"name": "Salary", "amount": -1}),
        (Asset, {"name": "Brokerage", "type": "taxable", "balance": -1}),
        (
            Asset,
            {
                "name": "401k",
                "type": "401k",
                "balance": 0,
                "contribution_limit": -1,
            },
        ),
        (Expense, {"name": "Housing", "amount": -1}),
        (Assumptions, {"fire_target_expenses": -1}),
        (HealthcareConfig, {"employer_monthly_cost": -1}),
        (HealthcareConfig, {"monthly_premium": -1}),
        (HealthcareConfig, {"annual_deductible": -1}),
        (HealthcareConfig, {"annual_out_of_pocket_max": -1}),
    ],
)
def test_starting_monetary_values_reject_negatives(model, values):
    with pytest.raises(ValidationError):
        model(**values)
