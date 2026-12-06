"""Schema coverage for lifetime, household, and intra-year planning inputs."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from futurebucks.models import (
    Asset,
    Assumptions,
    Expense,
    HealthcareConfig,
    IncomeSource,
    LifeEvent,
    PersonConfig,
    Scenario,
)


SCENARIO_FILES = sorted(
    (Path(__file__).parents[1] / "scenarios").glob("*.yaml")
)


def _scenario(**overrides):
    values = {
        "name": "Lifetime plan",
        "person": {"name": "Alex", "birth_year": 1990},
        "start_year": 2026,
    }
    values.update(overrides)
    return Scenario(**values)


def test_new_fields_have_backward_compatible_record_defaults():
    person = PersonConfig(name="Alex", birth_year=1990)
    income = IncomeSource(name="Salary", amount=100_000)
    asset = Asset(name="Brokerage", type="taxable", balance=25_000)
    expense = Expense(name="Housing", amount=24_000)
    event = LifeEvent(name="Raise", year=2030, type="income_change")

    assert person.social_security_start_age == 67
    assert person.social_security_annual_benefit == 0
    assert (income.owner, income.income_type) == (None, "wages")
    assert (income.start_month, income.end_month) == (1, 12)
    assert income.continues_after_retirement is False
    assert asset.owner is None
    assert asset.is_primary_residence is False
    assert asset.include_in_fire is True
    assert asset.liquid is True
    assert asset.market_exposed is None
    assert asset.tax_basis is None
    assert (expense.start_month, expense.end_month) == (1, 12)
    assert (event.month, event.probability) == (1, 1.0)


def test_corrected_assumption_defaults_and_bounds():
    assumptions = Assumptions()

    assert assumptions.asset_return_correlation == pytest.approx(0.75)
    assert assumptions.retirement_withdrawal_tax_rate == pytest.approx(0.20)
    assert assumptions.social_security_taxable_fraction == pytest.approx(0.85)
    assert assumptions.irs_retirement_age_increase_per_decade == 0
    assert assumptions.fire_expense_basis == "max"

    for field_name in (
        "asset_return_correlation",
        "retirement_withdrawal_tax_rate",
        "social_security_taxable_fraction",
    ):
        for invalid_value in (-0.01, 1.01):
            with pytest.raises(ValidationError):
                Assumptions(**{field_name: invalid_value})

    with pytest.raises(ValidationError):
        Assumptions(market_return_stddev=-0.01)


@pytest.mark.parametrize("start_age", [62, 70])
def test_social_security_start_age_accepts_legal_boundaries(start_age):
    person = PersonConfig(
        name="Alex",
        birth_year=1990,
        social_security_start_age=start_age,
    )

    assert person.social_security_start_age == start_age


@pytest.mark.parametrize("start_age", [61, 71])
def test_social_security_start_age_rejects_out_of_range_values(start_age):
    with pytest.raises(ValidationError):
        PersonConfig(
            name="Alex",
            birth_year=1990,
            social_security_start_age=start_age,
        )


def test_social_security_benefit_rejects_negative_values():
    with pytest.raises(ValidationError):
        PersonConfig(
            name="Alex",
            birth_year=1990,
            social_security_annual_benefit=-1,
        )


@pytest.mark.parametrize("month", [0, 13])
def test_month_fields_reject_values_outside_calendar(month):
    invalid_constructors = (
        lambda: IncomeSource(name="Salary", amount=1, start_month=month),
        lambda: IncomeSource(name="Salary", amount=1, end_month=month),
        lambda: Expense(name="Housing", amount=1, start_month=month),
        lambda: Expense(name="Housing", amount=1, end_month=month),
        lambda: LifeEvent(name="Event", year=2030, month=month, type="retirement"),
    )

    for construct in invalid_constructors:
        with pytest.raises(ValidationError):
            construct()


@pytest.mark.parametrize(
    "construct",
    [
        lambda: IncomeSource(
            name="Salary",
            amount=1,
            start_year=2030,
            start_month=6,
            end_year=2030,
            end_month=5,
        ),
        lambda: IncomeSource(
            name="Salary",
            amount=1,
            start_year=2031,
            end_year=2030,
        ),
        lambda: Expense(
            name="Tuition",
            amount=1,
            start_year=2030,
            start_month=6,
            end_year=2030,
            end_month=5,
        ),
        lambda: Expense(
            name="Tuition",
            amount=1,
            start_year=2031,
            end_year=2030,
        ),
    ],
)
def test_income_and_expense_end_dates_cannot_precede_start_dates(construct):
    with pytest.raises(ValidationError, match="end date must not precede"):
        construct()


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_life_event_probability_must_be_between_zero_and_one(probability):
    with pytest.raises(ValidationError):
        LifeEvent(
            name="Possible event",
            year=2030,
            probability=probability,
            type="windfall",
        )


def test_extended_income_asset_and_expense_fields_round_trip():
    income = IncomeSource(
        name="Consulting",
        owner="Sam",
        income_type="self_employment",
        amount=80_000,
        start_year=2027,
        start_month=3,
        end_year=2030,
        end_month=8,
        continues_after_retirement=True,
    )
    asset = Asset(
        name="Home",
        owner="Sam",
        type="real_estate",
        balance=500_000,
        is_primary_residence=True,
        include_in_fire=False,
        liquid=False,
        market_exposed=False,
        tax_basis=350_000,
    )
    expense = Expense(
        name="Tuition",
        amount=20_000,
        start_year=2031,
        start_month=8,
        end_year=2035,
        end_month=5,
    )

    assert income.model_dump()["income_type"] == "self_employment"
    assert asset.model_dump()["tax_basis"] == 350_000
    assert expense.model_dump()["end_month"] == 5


def test_extended_income_and_asset_fields_reject_invalid_values():
    with pytest.raises(ValidationError):
        IncomeSource(name="Income", amount=1, income_type="other")
    with pytest.raises(ValidationError):
        Asset(name="Home", type="real_estate", balance=1, tax_basis=-1)


@pytest.mark.parametrize(
    ("event_type", "details"),
    [
        (
            "income_change",
            {
                "source_name": "New job",
                "end_source_name": "Old job",
                "new_amount": 150_000,
                "growth_rate": 0.03,
                "owner": "Sam",
                "income_type": "wages",
                "start_month": 4,
                "end_month": 11,
            },
        ),
        (
            "expense_change",
            {
                "expense_name": "Childcare",
                "new_amount": 18_000,
                "inflation_adjusted": True,
                "inflation_category": "education",
                "end_year": 2035,
                "start_month": 2,
                "end_month": 9,
            },
        ),
        (
            "windfall",
            {
                "amount": 100_000,
                "target_asset": "Brokerage",
                "tax_treatment": "capital_gains",
                "liquidity_year": 2031,
                "owner": "Sam",
            },
        ),
        (
            "child",
            {
                "name": "Baby",
                "annual_cost": 15_000,
                "end_year": 2048,
                "inflation_category": "education",
            },
        ),
        ("retirement", {"owner": "Sam"}),
    ],
)
def test_life_event_accepts_extended_detail_contract(event_type, details):
    event = LifeEvent(
        name="Detailed event",
        year=2030,
        type=event_type,
        details=details,
    )

    assert event.details == details


def test_life_event_owner_null_is_treated_as_omitted():
    event = LifeEvent(
        name="Household retirement",
        year=2050,
        type="retirement",
        details={"owner": None},
    )

    assert event.details["owner"] is None


@pytest.mark.parametrize(
    ("event_type", "details", "message"),
    [
        ("income_change", {"income_type": "bonus"}, "income_type"),
        ("income_change", {"start_month": 0}, "start_month"),
        ("expense_change", {"inflation_category": ""}, "inflation_category"),
        ("expense_change", {"end_year": 2029}, "end_year"),
        ("windfall", {"tax_treatment": "gift"}, "tax_treatment"),
        ("windfall", {"liquidity_year": 2029}, "liquidity_year"),
        ("windfall", {"withholding_rate": 1.01}, "withholding_rate"),
        ("windfall", {"withholding_rate": True}, "withholding_rate"),
        ("retirement", {"owner": ""}, "owner"),
    ],
)
def test_life_event_rejects_invalid_extended_details(event_type, details, message):
    with pytest.raises(ValidationError, match=message):
        LifeEvent(
            name="Invalid event",
            year=2030,
            type=event_type,
            details=details,
        )


def test_household_names_and_owner_references_are_validated():
    scenario = _scenario(
        household_members=[{"name": "Sam", "birth_year": 1992}],
        income_sources=[{"name": "Salary", "owner": "Sam", "amount": 100_000}],
        assets=[
            {"name": "Brokerage", "owner": "Alex", "type": "taxable", "balance": 1}
        ],
        life_events=[
            {
                "name": "Sam retires",
                "year": 2050,
                "type": "retirement",
                "details": {"owner": "Sam"},
            }
        ],
    )

    assert scenario.household_members[0].name == "Sam"
    assert scenario.income_sources[0].owner == "Sam"

    with pytest.raises(ValidationError, match="names must be unique"):
        _scenario(household_members=[{"name": "Alex", "birth_year": 1992}])


@pytest.mark.parametrize("owner_location", ["income", "asset", "event"])
def test_unknown_owner_references_are_rejected(owner_location):
    overrides = {}
    if owner_location == "income":
        overrides["income_sources"] = [
            {"name": "Salary", "owner": "Unknown", "amount": 100_000}
        ]
    elif owner_location == "asset":
        overrides["assets"] = [
            {
                "name": "Brokerage",
                "owner": "Unknown",
                "type": "taxable",
                "balance": 1,
            }
        ]
    else:
        overrides["life_events"] = [
            {
                "name": "Retire",
                "year": 2050,
                "type": "retirement",
                "details": {"owner": "Unknown"},
            }
        ]

    with pytest.raises(ValidationError, match="must match a household member name"):
        _scenario(**overrides)


def test_projection_horizon_uses_latest_household_lifespan_or_explicit_end_age():
    default_horizon = _scenario(
        person={"name": "Alex", "birth_year": 1990, "life_expectancy": 95},
        household_members=[
            {"name": "Sam", "birth_year": 1992, "life_expectancy": 110}
        ],
    )
    explicit_horizon = _scenario(
        person={"name": "Alex", "birth_year": 1990, "life_expectancy": 95},
        projection_end_age=80,
    )

    assert default_horizon.simulation_years == 76
    assert explicit_horizon.simulation_years == 44


def test_projection_end_age_cannot_precede_starting_age():
    with pytest.raises(ValidationError, match="projection end age must not precede"):
        _scenario(projection_end_age=35)


def test_medicare_and_long_term_care_costs_are_modeled():
    default_config = HealthcareConfig()
    configured = HealthcareConfig(
        medicare_start_age=65,
        medicare_monthly_premium=200,
        medicare_annual_out_of_pocket=1_500,
        long_term_care_start_age=80,
        long_term_care_annual_cost=60_000,
    )

    assert default_config.calculate_annual_cost(2025, 1960) == 0
    assert configured.calculate_annual_cost(2055, 1990) == 3_900
    assert configured.calculate_annual_cost(2070, 1990) == 63_900


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("medicare_start_age", -1),
        ("medicare_monthly_premium", -1),
        ("medicare_annual_out_of_pocket", -1),
        ("long_term_care_start_age", -1),
        ("long_term_care_annual_cost", -1),
    ],
)
def test_healthcare_lifetime_fields_reject_negative_values(field_name, value):
    with pytest.raises(ValidationError):
        HealthcareConfig(**{field_name: value})


def test_long_term_care_cost_requires_a_start_age():
    with pytest.raises(ValidationError, match="long_term_care_start_age is required"):
        HealthcareConfig(long_term_care_annual_cost=60_000)


@pytest.mark.parametrize("scenario_path", SCENARIO_FILES, ids=lambda path: path.stem)
def test_migrated_scenario_yaml_uses_lifetime_household_contract(scenario_path):
    with scenario_path.open() as scenario_file:
        data = yaml.safe_load(scenario_file)

    scenario = Scenario.model_validate(data)

    assert scenario.name == data["name"]
    assert len(scenario.household_members) == len(data.get("household_members", []))
    assert scenario.simulation_years == scenario.person.life_expectancy - (
        scenario.start_year - scenario.person.birth_year
    )
