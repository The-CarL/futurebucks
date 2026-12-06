"""P0 regression coverage for financial conservation and policy overrides."""

import numpy as np
import pytest

from futurebucks.models import (
    Asset,
    Assumptions,
    Expense,
    IncomeSource,
    LifeEvent,
    MonteCarloConfig,
    PersonConfig,
    Scenario,
)
from futurebucks.monte_carlo import (
    SampledScenario,
    run_monte_carlo,
    run_simulation_with_samples,
)
from futurebucks.simulation import _apply_returns, run_simulation


class ZeroSamples:
    """Deterministic sample provider for simulation parity tests."""

    def __init__(
        self,
        asset_return: float = 0.0,
        inflation: float = 0.0,
        income_growth: float = 0.0,
    ):
        self.asset_return = asset_return
        self.inflation = inflation
        self.income_growth = income_growth

    def get_inflation_rate(self, year_index: int, category: str = "general") -> float:
        return self.inflation

    def get_income_growth(self, source_name: str, year_index: int) -> float:
        return self.income_growth

    def get_asset_return(self, asset_name: str, year_index: int) -> float:
        return self.asset_return


def _assumptions(**overrides: object) -> Assumptions:
    values: dict[str, object] = {
        "inflation_rate": 0.0,
        "market_return_mean": 0.0,
        "market_return_stddev": 0.0,
        "state_tax_rate": 0.0,
        "cash_buffer_months": 0.0,
        "irs_retirement_age_increase_per_decade": 0.0,
    }
    values.update(overrides)
    return Assumptions(**values)


def _scenario(
    *,
    current_age: int = 60,
    assumptions: Assumptions | None = None,
    income_sources: list[IncomeSource] | None = None,
    assets: list[Asset] | None = None,
    expenses: list[Expense] | None = None,
    life_events: list[LifeEvent] | None = None,
) -> Scenario:
    effective_assumptions = assumptions or _assumptions(irs_retirement_age=current_age)
    # Accounting probes intentionally use the old short horizon explicitly;
    # production scenarios now default to a lifetime projection.
    projection_years = int(
        effective_assumptions.get_years_until_irs_access(float(current_age))
    )
    return Scenario(
        name="P0 accounting",
        person=PersonConfig(
            name="Test Person",
            birth_year=2026 - current_age,
            retirement_age=90,
        ),
        income_sources=income_sources or [],
        assets=assets or [],
        expenses=expenses or [],
        life_events=life_events or [],
        assumptions=effective_assumptions,
        start_year=2026,
        projection_end_age=current_age + projection_years,
    )


def test_unfunded_spending_becomes_a_liability_instead_of_disappearing():
    scenario = _scenario(
        assumptions=_assumptions(irs_retirement_age=61.5),
        assets=[
            Asset(
                name="Taxable Brokerage",
                type="taxable",
                balance=100,
                expected_return=0,
            )
        ],
        expenses=[Expense(name="Living", amount=1_000, inflation_adjusted=False)],
    )

    result = run_simulation(scenario)
    first, second = result.snapshots

    assert first.assets_sold == pytest.approx(100)
    assert first.capital_gains_tax == pytest.approx(7.5)
    assert first.new_shortfall_debt == pytest.approx(907.5)
    assert first.shortfall_debt == pytest.approx(907.5)
    assert first.savings == pytest.approx(first.net_income - first.total_expenses)
    assert first.savings == pytest.approx(-1_007.5)
    assert first.net_worth == pytest.approx(-907.5)
    assert first.accessible_net_worth == pytest.approx(-907.5)

    assert second.assets_sold == 0
    assert second.new_shortfall_debt == pytest.approx(1_000)
    assert second.shortfall_debt == pytest.approx(1_907.5)
    assert second.net_worth == pytest.approx(-1_907.5)


def test_future_surplus_repays_shortfall_before_creating_assets():
    scenario = _scenario(
        assumptions=_assumptions(irs_retirement_age=61.5),
        assets=[
            Asset(
                name="Taxable Brokerage",
                type="taxable",
                balance=0,
                expected_return=0,
            )
        ],
        expenses=[Expense(name="Living", amount=100, inflation_adjusted=False)],
        life_events=[
            LifeEvent(
                name="Recovery",
                year=2027,
                type="windfall",
                details={"amount": 200},
            )
        ],
    )

    first, second = run_simulation(scenario).snapshots

    assert first.shortfall_debt == pytest.approx(100)
    assert second.savings == pytest.approx(100)
    assert second.debt_repaid == pytest.approx(100)
    assert second.shortfall_debt == 0
    assert second.assets["Taxable Brokerage"] == 0
    assert second.net_worth == 0


def test_engine_created_taxable_savings_are_liquidated_before_new_debt():
    scenario = _scenario(
        assumptions=_assumptions(
            irs_retirement_age=61.5,
            federal_standard_deduction=1_000_000,
        ),
        income_sources=[
            IncomeSource(
                name="One-year income",
                amount=1_000,
                growth_rate=0,
                end_year=2026,
            )
        ],
        expenses=[
            Expense(
                name="Later expense",
                amount=100,
                inflation_adjusted=False,
                start_year=2027,
            )
        ],
    )

    deterministic = run_simulation(scenario)
    sampled = run_simulation_with_samples(scenario, ZeroSamples())

    assert deterministic.snapshots[0].assets["Taxable Brokerage"] > 100
    assert deterministic.snapshots[1].assets_sold == pytest.approx(100)
    assert deterministic.snapshots[1].capital_gains_tax == pytest.approx(0)
    assert deterministic.snapshots[1].new_shortfall_debt == 0
    assert deterministic.snapshots[1].shortfall_debt == 0
    assert sampled.snapshots[1].new_shortfall_debt == 0
    assert sampled.snapshots[1].shortfall_debt == 0


def test_sampled_simulation_uses_the_same_shortfall_accounting():
    scenario = _scenario(
        assets=[
            Asset(
                name="Taxable Brokerage",
                type="taxable",
                balance=100,
                expected_return=0,
            )
        ],
        expenses=[Expense(name="Living", amount=1_000, inflation_adjusted=False)],
    )

    deterministic = run_simulation(scenario).snapshots[0]
    sampled = run_simulation_with_samples(scenario, ZeroSamples()).snapshots[0]

    assert sampled.shortfall_debt == pytest.approx(deterministic.shortfall_debt)
    assert sampled.new_shortfall_debt == pytest.approx(deterministic.new_shortfall_debt)
    assert sampled.net_worth == pytest.approx(deterministic.net_worth)
    assert sampled.savings == pytest.approx(deterministic.savings)


def test_monte_carlo_results_surface_shortfall_probability_and_amount():
    scenario = _scenario(
        assets=[
            Asset(
                name="Taxable Brokerage",
                type="taxable",
                balance=100,
                expected_return=0,
            )
        ],
        expenses=[Expense(name="Living", amount=1_000, inflation_adjusted=False)],
    )

    result = run_monte_carlo(
        scenario,
        MonteCarloConfig(num_simulations=10, seed=42),
    )

    assert result.snapshots[0].shortfall_debt_median == pytest.approx(907.5)
    assert result.snapshots[0].probability_of_shortfall == 1.0


@pytest.mark.parametrize(
    "details",
    [
        {"asset_name": "Home", "cost": 1_000, "asset_value": 1_000},
        {
            "asset_name": "Home",
            "source_asset": "Missing",
            "cost": 100,
            "asset_value": 100,
        },
        {"asset_name": "Home", "cost": 100, "asset_value": 1_000},
        {
            "asset_name": "Taxable Brokerage",
            "cost": 100,
            "asset_value": 100,
        },
    ],
)
def test_invalid_asset_purchases_fail_instead_of_creating_value(details):
    with pytest.raises(ValueError):
        scenario = _scenario(
            assets=[
                Asset(
                    name="Taxable Brokerage",
                    type="taxable",
                    balance=100,
                    expected_return=0,
                    market_exposed=False,
                )
            ],
            life_events=[
                LifeEvent(
                    name="Purchase",
                    year=2026,
                    type="asset_purchase",
                    details=details,
                )
            ],
        )
        run_simulation(scenario)


def test_fully_funded_asset_purchase_conserves_net_worth():
    scenario = _scenario(
        assets=[
            Asset(
                name="Cash",
                type="taxable",
                balance=100,
                expected_return=0,
                market_exposed=False,
            )
        ],
        life_events=[
            LifeEvent(
                name="Purchase",
                year=2026,
                type="asset_purchase",
                details={
                    "asset_name": "Equipment",
                    "source_asset": "Cash",
                    "cost": 100,
                    "asset_value": 100,
                },
            )
        ],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets == {"Cash": 0.0, "Equipment": 100.0}
    assert snapshot.net_worth == pytest.approx(100)


def test_returns_below_minus_one_hundred_percent_stop_at_zero():
    asset = Asset(name="Brokerage", type="taxable", balance=100, expected_return=0)

    balances = _apply_returns(
        {asset.name: asset.balance},
        [asset],
        default_return=0,
        return_overrides={asset.name: -2.18},
    )

    assert balances[asset.name] == 0

    scenario = _scenario(assets=[asset])
    snapshot = run_simulation_with_samples(
        scenario,
        ZeroSamples(asset_return=-2.18),
    ).snapshots[0]
    assert snapshot.assets[asset.name] == 0
    assert snapshot.net_worth == 0


def test_growth_and_inflation_below_minus_one_hundred_percent_stop_at_zero():
    scenario = _scenario(
        assumptions=_assumptions(inflation_rate=-2.0, irs_retirement_age=61.5),
        income_sources=[IncomeSource(name="Job", amount=100, growth_rate=-2.0)],
        expenses=[Expense(name="Living", amount=100, inflation_adjusted=True)],
    )

    deterministic = run_simulation(scenario)
    sampled = run_simulation_with_samples(
        scenario,
        ZeroSamples(inflation=-2.0, income_growth=-2.0),
    )

    assert deterministic.snapshots[1].gross_income == 0
    assert deterministic.snapshots[1].total_expenses == 0
    assert sampled.snapshots[1].gross_income == 0
    assert sampled.snapshots[1].total_expenses == 0


def test_fire_projection_uses_bounded_market_return_for_fractional_bridge_years():
    scenario = _scenario(
        current_age=58,
        assumptions=_assumptions(
            irs_retirement_age=59.5,
            market_return_mean=-2.0,
        ),
        assets=[Asset(name="401k", type="401k", balance=100, expected_return=0)],
        expenses=[Expense(name="Living", amount=1, inflation_adjusted=False)],
    )

    deterministic = run_simulation(scenario)
    sampled = run_simulation_with_samples(scenario, ZeroSamples())

    assert len(deterministic.snapshots) == len(sampled.snapshots) == 2


def test_duplicate_names_are_rejected_even_after_scenario_mutation():
    scenario = _scenario(
        assets=[Asset(name="Brokerage", type="taxable", balance=100, expected_return=0)]
    )
    scenario.assets.append(
        Asset(name="Brokerage", type="taxable", balance=200, expected_return=0)
    )

    with pytest.raises(ValueError, match="assets names must be unique"):
        run_simulation(scenario)
    with pytest.raises(ValueError, match="assets names must be unique"):
        run_simulation_with_samples(scenario, ZeroSamples())


@pytest.mark.parametrize(
    ("asset_type", "override", "companion_override"),
    [
        ("401k", "contribution_401k_limit", {}),
        (
            "401k",
            "contribution_401k_catchup",
            {"contribution_401k_limit": 0},
        ),
        ("roth_ira", "contribution_ira_limit", {}),
        (
            "roth_ira",
            "contribution_ira_catchup",
            {"contribution_ira_limit": 0},
        ),
        ("hsa", "contribution_hsa_limit", {}),
    ],
)
def test_legacy_contribution_overrides_are_active_in_both_engines(
    asset_type: str,
    override: str,
    companion_override: dict[str, float],
):
    age = 55 if "catchup" in override else 40
    policy = {
        "irs_retirement_age": age,
        "federal_standard_deduction": 1_000_000,
        override: 1_234,
        **companion_override,
    }
    scenario = _scenario(
        current_age=age,
        assumptions=_assumptions(**policy),
        income_sources=[IncomeSource(name="Job", amount=100_000, growth_rate=0)],
        assets=[Asset(name="Target", type=asset_type, balance=0, expected_return=0)],
    )

    deterministic = run_simulation(scenario).snapshots[0]
    sampled = run_simulation_with_samples(scenario, ZeroSamples()).snapshots[0]

    assert deterministic.assets["Target"] == pytest.approx(1_234)
    assert sampled.assets["Target"] == pytest.approx(1_234)


def test_legacy_standard_deduction_override_is_active_in_both_engines():
    base = _scenario(
        current_age=60,
        assumptions=_assumptions(irs_retirement_age=60),
        income_sources=[IncomeSource(name="Job", amount=50_000, growth_rate=0)],
    )
    overridden = base.model_copy(
        update={"assumptions": base.assumptions.model_copy(
            update={"federal_standard_deduction": 0}
        )}
    )

    deterministic_default = run_simulation(base).snapshots[0]
    deterministic_override = run_simulation(overridden).snapshots[0]
    sampled_override = run_simulation_with_samples(overridden, ZeroSamples()).snapshots[0]

    assert deterministic_override.federal_tax > deterministic_default.federal_tax
    assert sampled_override.federal_tax == pytest.approx(deterministic_override.federal_tax)


def test_income_change_switches_to_its_own_sampled_growth_distribution():
    scenario = _scenario(
        current_age=60,
        assumptions=_assumptions(irs_retirement_age=63),
        income_sources=[IncomeSource(name="Job", amount=100, growth_rate=0.10)],
        assets=[Asset(name="Brokerage", type="taxable", balance=0, expected_return=0)],
        life_events=[
            LifeEvent(
                name="New contract",
                year=2027,
                type="income_change",
                details={"source_name": "Job", "new_amount": 1_000, "growth_rate": 0.50},
            )
        ],
    )
    sampled = SampledScenario(scenario, np.random.default_rng(42))
    for category in sampled.inflation_samples:
        sampled.inflation_samples[category].fill(0)
    sampled.asset_return_samples["Brokerage"].fill(0)
    sampled.income_growth_samples["Job"].fill(0.10)
    sampled.income_event_growth_samples[("Job", 2027)].fill(0.50)

    result = run_simulation_with_samples(scenario, sampled)

    assert result.snapshots[1].gross_income == pytest.approx(1_000)
    assert result.snapshots[2].gross_income == pytest.approx(1_500)
