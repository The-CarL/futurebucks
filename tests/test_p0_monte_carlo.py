"""P0 regression tests for Monte Carlo activation and life-event amounts."""

import pytest

from futurebucks.models import (
    Asset,
    Assumptions,
    Expense,
    IncomeSource,
    LifeEvent,
    PersonConfig,
    Scenario,
)
from futurebucks.monte_carlo import run_simulation_with_samples
from futurebucks.simulation import run_simulation


class FixedSamples:
    """Small deterministic sample provider for lifecycle boundary tests."""

    def __init__(self, *, income_growth: float = 0.10, inflation: float = 0.20):
        self.income_growth = income_growth
        self.inflation = inflation

    def get_inflation_rate(self, year_index: int, category: str = "general") -> float:
        return self.inflation

    def get_income_growth(self, source_name: str, year_index: int) -> float:
        return self.income_growth

    def get_asset_return(self, asset_name: str, year_index: int) -> float:
        return 0.0


def _scenario(
    *,
    income_sources: list[IncomeSource] | None = None,
    expenses: list[Expense] | None = None,
    life_events: list[LifeEvent] | None = None,
) -> Scenario:
    return Scenario(
        name="MC lifecycle parity",
        person=PersonConfig(
            name="Test Person",
            birth_year=1980,
            retirement_age=80,
        ),
        income_sources=income_sources or [],
        expenses=expenses or [],
        assets=[
            Asset(
                name="Taxable Brokerage",
                type="taxable",
                balance=0,
                expected_return=0,
            )
        ],
        life_events=life_events or [],
        start_year=2026,
    )


def _snapshot(result, year: int):
    return next(snapshot for snapshot in result.snapshots if snapshot.year == year)


def test_future_dated_amounts_start_at_configured_base_then_compound():
    scenario = _scenario(
        income_sources=[
            IncomeSource(
                name="Future Job",
                amount=100_000,
                growth_rate=0.10,
                start_year=2028,
            )
        ],
        expenses=[
            Expense(
                name="Future Rent",
                amount=20_000,
                inflation_adjusted=True,
                start_year=2028,
            )
        ],
    )

    result = run_simulation_with_samples(scenario, FixedSamples())

    assert _snapshot(result, 2026).gross_income == 0
    assert _snapshot(result, 2027).gross_income == 0
    assert _snapshot(result, 2026).total_expenses == 0
    assert _snapshot(result, 2027).total_expenses == 0
    assert _snapshot(result, 2028).gross_income == pytest.approx(100_000)
    assert _snapshot(result, 2028).total_expenses == pytest.approx(20_000)
    assert _snapshot(result, 2029).gross_income == pytest.approx(110_000)
    assert _snapshot(result, 2029).total_expenses == pytest.approx(24_000)


def test_items_started_before_projection_are_brought_forward_to_start_year():
    scenario = _scenario(
        income_sources=[
            IncomeSource(
                name="Existing Job",
                amount=100,
                growth_rate=0.10,
                start_year=2024,
            )
        ],
        expenses=[
            Expense(
                name="Existing Rent",
                amount=100,
                inflation_adjusted=True,
                start_year=2024,
            )
        ],
    )
    scenario.assumptions = Assumptions(inflation_rate=0.20)

    result = run_simulation_with_samples(scenario, FixedSamples())
    deterministic = run_simulation(scenario)

    assert _snapshot(result, 2026).gross_income == pytest.approx(121)
    assert _snapshot(result, 2026).total_expenses == pytest.approx(144)
    assert _snapshot(result, 2026).gross_income == pytest.approx(
        _snapshot(deterministic, 2026).gross_income
    )
    assert _snapshot(result, 2026).total_expenses == pytest.approx(
        _snapshot(deterministic, 2026).total_expenses
    )


def test_life_event_changes_reset_cached_amounts_before_later_growth():
    scenario = _scenario(
        income_sources=[
            IncomeSource(name="Job", amount=100_000, growth_rate=0.10)
        ],
        expenses=[
            Expense(name="Housing", amount=20_000, inflation_adjusted=True)
        ],
        life_events=[
            LifeEvent(
                name="Promotion",
                year=2028,
                type="income_change",
                details={
                    "source_name": "Job",
                    "new_amount": 250_000,
                    "growth_rate": 0.10,
                },
            ),
            LifeEvent(
                name="Move",
                year=2028,
                type="expense_change",
                details={
                    "expense_name": "Housing",
                    "new_amount": 50_000,
                    "inflation_adjusted": True,
                },
            ),
        ],
    )

    result = run_simulation_with_samples(scenario, FixedSamples())

    assert _snapshot(result, 2027).gross_income == pytest.approx(110_000)
    assert _snapshot(result, 2027).total_expenses == pytest.approx(24_000)
    assert _snapshot(result, 2028).gross_income == pytest.approx(250_000)
    assert _snapshot(result, 2028).total_expenses == pytest.approx(50_000)
    assert _snapshot(result, 2029).gross_income == pytest.approx(275_000)
    assert _snapshot(result, 2029).total_expenses == pytest.approx(60_000)


def test_child_and_new_expense_start_exactly_then_inflate():
    scenario = _scenario(
        life_events=[
            LifeEvent(
                name="Child arrives",
                year=2028,
                type="child",
                details={"name": "Childcare", "annual_cost": 12_000},
            ),
            LifeEvent(
                name="New commute",
                year=2028,
                type="expense_change",
                details={
                    "expense_name": "Commute",
                    "new_amount": 8_000,
                    "inflation_adjusted": True,
                },
            ),
        ]
    )

    result = run_simulation_with_samples(scenario, FixedSamples())

    assert _snapshot(result, 2027).total_expenses == 0
    assert _snapshot(result, 2028).total_expenses == pytest.approx(20_000)
    assert _snapshot(result, 2029).total_expenses == pytest.approx(24_000)
