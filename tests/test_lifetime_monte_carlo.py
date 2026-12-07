"""Regression tests for portfolio and life-event Monte Carlo semantics."""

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
    SimulationResult,
    YearlySnapshot,
)
from futurebucks.monte_carlo import (
    SampledScenario,
    _aggregate_results,
    run_monte_carlo,
    run_simulation_with_samples,
)
from futurebucks.simulation import run_simulation


def _set_model_value(model, name: str, value: object) -> None:
    """Set a field while the matching model change may land in parallel."""
    object.__setattr__(model, name, value)


def _portfolio_scenario(
    *,
    assets: list[Asset],
    market_return_stddev: float = 0.15,
) -> Scenario:
    scenario = Scenario(
        name="Portfolio sampling",
        person=PersonConfig(
            name="Test Person",
            # A long horizon gives a stable within-simulation correlation
            # estimate without making the production API configurable here.
            birth_year=2100,
            retirement_age=65,
        ),
        assets=assets,
        assumptions=Assumptions(market_return_stddev=market_return_stddev),
        start_year=2026,
    )
    return scenario


def _probabilistic_event(probability: float) -> LifeEvent:
    event = LifeEvent(
        name="Possible windfall",
        year=2026,
        type="windfall",
        details={"amount": 500.0, "target_asset": "Market Account"},
    )
    _set_model_value(event, "probability", probability)
    return event


def test_asset_returns_use_configured_annual_correlation():
    scenario = _portfolio_scenario(
        assets=[
            Asset(
                name="Market A",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.06, "stddev": 0.20},
            ),
            Asset(
                name="Market B",
                type="401k",
                balance=1_000,
                expected_return={"mean": 0.06, "stddev": 0.20},
            ),
        ]
    )
    _set_model_value(scenario.assumptions, "asset_return_correlation", 0.80)

    sampled = SampledScenario(scenario, np.random.default_rng(42))
    observed = np.corrcoef(
        sampled.asset_return_samples["Market A"],
        sampled.asset_return_samples["Market B"],
    )[0, 1]

    assert observed == pytest.approx(0.80, abs=0.12)


def test_shared_shock_only_applies_to_market_exposed_assets():
    cash_like = Asset(
        name="Cash Savings",
        type="taxable",
        balance=1_000,
        expected_return={"mean": 0.06, "stddev": 0.20},
    )
    explicitly_exposed = Asset(
        name="Explicitly Exposed Property",
        type="real_estate",
        balance=1_000,
        expected_return={"mean": 0.06, "stddev": 0.20},
    )
    _set_model_value(explicitly_exposed, "market_exposed", True)
    scenario = _portfolio_scenario(
        assets=[
            Asset(
                name="Market A",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.06, "stddev": 0.20},
            ),
            Asset(
                name="Market B",
                type="401k",
                balance=1_000,
                expected_return={"mean": 0.06, "stddev": 0.20},
            ),
            cash_like,
            explicitly_exposed,
        ]
    )
    _set_model_value(scenario.assumptions, "asset_return_correlation", 0.90)

    samples = SampledScenario(scenario, np.random.default_rng(1776)).asset_return_samples

    assert np.corrcoef(samples["Market A"], samples["Market B"])[0, 1] > 0.75
    assert (
        np.corrcoef(samples["Market A"], samples["Explicitly Exposed Property"])[0, 1]
        > 0.75
    )
    assert abs(np.corrcoef(samples["Market A"], samples["Cash Savings"])[0, 1]) < 0.25


def test_market_return_stddev_is_the_default_for_market_accounts():
    zero_volatility = _portfolio_scenario(
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.06, "stddev": 0.0},
            ),
            Asset(
                name="Cash Savings",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.02, "stddev": 0.0},
            ),
        ],
        market_return_stddev=0.0,
    )
    _set_model_value(zero_volatility.assumptions, "asset_return_correlation", 0.75)
    zero_samples = SampledScenario(
        zero_volatility,
        np.random.default_rng(7),
    ).asset_return_samples["Market Account"]
    assert np.array_equal(zero_samples, np.full(zero_samples.shape, 0.06))

    configured_volatility = zero_volatility.model_copy(deep=True)
    configured_volatility.assumptions.market_return_stddev = 0.24
    configured_samples = SampledScenario(
        configured_volatility,
        np.random.default_rng(7),
    ).asset_return_samples
    samples = configured_samples["Market Account"]
    assert np.std(samples) == pytest.approx(0.24, rel=0.20)
    assert np.array_equal(
        configured_samples["Cash Savings"],
        np.full(samples.shape, 0.02),
    )


def test_zero_market_volatility_matches_deterministic_asset_path():
    scenario = Scenario(
        name="Zero volatility parity",
        person=PersonConfig(name="Test Person", birth_year=1976, retirement_age=80),
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.05, "stddev": 0.0},
            )
        ],
        assumptions=Assumptions(market_return_stddev=0.0),
        start_year=2026,
    )
    _set_model_value(scenario.assumptions, "asset_return_correlation", 0.90)

    deterministic = run_simulation(scenario)
    sampled = run_simulation_with_samples(
        scenario,
        SampledScenario(scenario, np.random.default_rng(19)),
    )

    assert [snapshot.net_worth for snapshot in sampled.snapshots] == pytest.approx(
        [snapshot.net_worth for snapshot in deterministic.snapshots]
    )


def test_all_zero_volatility_inputs_match_the_full_deterministic_path():
    scenario = Scenario(
        name="Full zero-volatility parity",
        person=PersonConfig(
            name="Test Person",
            birth_year=1976,
            retirement_age=80,
            life_expectancy=55,
        ),
        income_sources=[
            IncomeSource(name="Job", amount=100_000, growth_rate=0.0)
        ],
        expenses=[Expense(name="Living", amount=50_000, inflation_adjusted=True)],
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=1_000,
                expected_return=0.0,
            )
        ],
        assumptions=Assumptions(
            inflation_rate=0.0,
            market_return_mean=0.0,
            market_return_stddev=0.0,
        ),
        start_year=2026,
    )

    deterministic = run_simulation(scenario)
    sampled = run_simulation_with_samples(
        scenario,
        SampledScenario(scenario, np.random.default_rng(20260720)),
    )

    assert [snapshot.model_dump() for snapshot in sampled.snapshots] == [
        snapshot.model_dump() for snapshot in deterministic.snapshots
    ]


def test_january_windfall_is_settled_after_the_asset_return_period():
    scenario = Scenario(
        name="Beginning of year returns",
        person=PersonConfig(name="Test Person", birth_year=1976, retirement_age=80),
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.10, "stddev": 0.0},
            )
        ],
        life_events=[_probabilistic_event(1.0)],
        assumptions=Assumptions(market_return_stddev=0.0),
        start_year=2026,
    )

    result = run_simulation_with_samples(
        scenario,
        SampledScenario(scenario, np.random.default_rng(31)),
    )

    # A net windfall is part of the year's cash-flow settlement. The opening
    # capital earns its annual return; the after-tax receipt is then deposited.
    assert result.snapshots[0].assets["Market Account"] == pytest.approx(1_600)


def test_zero_probability_event_is_disabled_in_every_mode():
    event = _probabilistic_event(0.0)
    scenario = Scenario(
        name="Probabilistic event",
        person=PersonConfig(name="Test Person", birth_year=1976, retirement_age=80),
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=1_000,
                expected_return=0.0,
            )
        ],
        life_events=[event],
        assumptions=Assumptions(market_return_stddev=0.0),
        start_year=2026,
    )

    deterministic = run_simulation(scenario)
    sampled_scenario = SampledScenario(scenario, np.random.default_rng(23))
    monte_carlo_path = run_simulation_with_samples(scenario, sampled_scenario)

    assert deterministic.snapshots[0].assets["Market Account"] == pytest.approx(1_000)
    assert sampled_scenario.life_events == []
    assert monte_carlo_path.snapshots[0].assets["Market Account"] == pytest.approx(1_000)


def test_probabilistic_event_sampling_is_seeded_and_reproducible():
    scenario = Scenario(
        name="Seeded event",
        person=PersonConfig(name="Test Person", birth_year=1976, retirement_age=80),
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=1_000,
                expected_return={"mean": 0.02, "stddev": 0.10},
            )
        ],
        life_events=[_probabilistic_event(0.5)],
        start_year=2026,
    )
    config = MonteCarloConfig(num_simulations=20, seed=8675309)

    first = run_monte_carlo(scenario, config)
    second = run_monte_carlo(scenario, config)

    assert first.final_net_worth_distribution == second.final_net_worth_distribution
    assert first.snapshots == second.snapshots

    selections = {
        bool(SampledScenario(scenario, np.random.default_rng(seed)).life_events)
        for seed in range(40)
    }
    assert selections == {False, True}


def test_compact_monte_carlo_exactly_matches_legacy_aggregation():
    """Compact path storage must not change any seeded result semantics."""
    scenario = Scenario(
        name="Compact aggregation parity",
        person=PersonConfig(
            name="Test Person",
            birth_year=1990,
            retirement_age=65,
            life_expectancy=50,
        ),
        income_sources=[
            IncomeSource(
                name="Job",
                amount=200_000,
                growth_rate={"mean": 0.03, "stddev": 0.02},
            )
        ],
        assets=[
            Asset(
                name="Market Account",
                type="taxable",
                balance=30_000_000,
                expected_return={"mean": 0.06, "stddev": 0.18},
            )
        ],
        expenses=[
            Expense(name="Living", amount=150_000, inflation_adjusted=True)
        ],
        life_events=[_probabilistic_event(0.35)],
        assumptions=Assumptions(
            inflation_rate={"mean": 0.025, "stddev": 0.01},
        ),
        start_year=2026,
    )
    config = MonteCarloConfig(
        num_simulations=20,
        seed=20260720,
        percentiles=[5, 50, 95],
    )

    master_rng = np.random.default_rng(config.seed)
    seeds = master_rng.integers(0, 2**31, size=config.effective_num_simulations)
    legacy_results = [
        run_simulation_with_samples(
            scenario,
            SampledScenario(scenario, np.random.default_rng(int(seed))),
        )
        for seed in seeds
    ]

    legacy = _aggregate_results(scenario, legacy_results, config.percentiles)
    compact = run_monte_carlo(scenario, config)

    assert compact.seed == config.seed
    assert compact.model_dump(exclude={"seed"}) == legacy.model_dump(exclude={"seed"})
    assert list(compact.snapshots[0].net_worth_percentiles) == [5, 50, 95]


@pytest.mark.parametrize(
    "percentiles",
    ([], [10, 10], [-1, 50], [50, 101]),
)
def test_monte_carlo_percentiles_must_be_nonempty_unique_and_bounded(
    percentiles: list[int],
):
    with pytest.raises(ValueError):
        MonteCarloConfig(percentiles=percentiles)


def test_monte_carlo_default_percentiles_are_not_shared():
    first = MonteCarloConfig()
    second = MonteCarloConfig()

    first.percentiles.append(99)

    assert second.percentiles == [10, 25, 50, 75, 90]


def test_aggregation_reports_lifetime_solvency_probability():
    scenario = Scenario(
        name="Solvency aggregation",
        person=PersonConfig(name="Test Person", birth_year=1990),
        start_year=2026,
    )
    snapshot = YearlySnapshot(
        year=2026,
        age=36,
        gross_income=0,
        federal_tax=0,
        state_tax=0,
        fica_tax=0,
        total_tax=0,
        net_income=0,
        total_expenses=0,
        savings=0,
        assets={},
        net_worth=0,
    )
    results = [
        SimulationResult(
            scenario_name=scenario.name,
            snapshots=[snapshot],
            lifetime_solvency=solvent,
        )
        for solvent in (True, False, True)
    ]

    aggregated = _aggregate_results(scenario, results, [10, 50, 90])

    assert aggregated.lifetime_solvency_probability == pytest.approx(2 / 3)
