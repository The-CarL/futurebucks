"""Numerical and cohort checks for the planner's published result contract."""

import numpy as np
import pytest

from futurebucks.models import Distribution, MonteCarloConfig
from futurebucks.monte_carlo import SampledScenario, run_monte_carlo, run_simulation_with_samples
from futurebucks.planner_analysis import (
    AssetReturnChange,
    EquityDelay,
    comparison_scenario,
    run_planner_analysis,
)
from futurebucks.scenarios import load_scenario
from tests.test_analysis_outcomes import purchase_plan


def test_planner_matches_current_nominal_engine_and_ranks_real_paths_individually():
    scenario = load_scenario("starter_household.yaml", from_samples=True)
    scenario.projection_end_age = 39
    config = MonteCarloConfig(num_simulations=20, seed=71)
    original = run_monte_carlo(scenario, config)
    plan = run_planner_analysis(scenario, 20, 71).baseline
    path_seeds = np.random.default_rng(71).integers(0, 2**31, size=20)
    paths = [
        run_simulation_with_samples(scenario, SampledScenario(scenario, np.random.default_rng(seed)))
        for seed in path_seeds
    ]
    assert (plan.attempted, plan.completed, plan.stopped) == (20, 20, 0)
    for index, (point, legacy) in enumerate(zip(plan.years, original.snapshots, strict=True)):
        assert point.year == legacy.year
        assert (point.nominal.p10, point.nominal.p50, point.nominal.p90) == (
            legacy.net_worth_p10, legacy.net_worth_p50, legacy.net_worth_p90
        )
        values = [path.snapshots[index].net_worth / path.snapshots[index].price_index for path in paths]
        assert [point.real.p10, point.real.p50, point.real.p90] == pytest.approx(np.percentile(values, [10, 50, 90]))
    assert plan.years[-1].real != plan.years[-1].nominal


def test_paired_return_change_keeps_the_same_shocks_and_reports_both_arms():
    scenario = load_scenario("starter_household.yaml", from_samples=True)
    scenario.projection_end_age = 40
    name = "Primary 401k"
    original = scenario.model_dump()
    change = AssetReturnChange(asset_name=name, mean=0.08)
    alternate = comparison_scenario(scenario, change)
    base_path = SampledScenario(scenario, np.random.default_rng(71))
    alt_path = SampledScenario(alternate, np.random.default_rng(71))
    assert alt_path.asset_return_samples[name] - base_path.asset_return_samples[name] == pytest.approx(0.02)
    for category in base_path.inflation_samples:
        assert np.array_equal(base_path.inflation_samples[category], alt_path.inflation_samples[category])
    assert np.array_equal(base_path.asset_return_samples["Cash savings"], alt_path.asset_return_samples["Cash savings"])
    progress = []
    result = run_planner_analysis(scenario, 12, 71, change, lambda i, n: progress.append((i, n)))
    assert progress == [(i, 24) for i in range(1, 25)]
    assert result.comparison.years[-1].real.p50 > result.baseline.years[-1].real.p50
    assert scenario.model_dump() == original


def test_selected_payout_delay_changes_only_the_selected_events_and_preserves_failures():
    scenario = purchase_plan()
    original = scenario.model_dump()
    delay = EquityDelay(event_indices=[0], years=2)
    alternate = comparison_scenario(scenario, delay)
    assert alternate.life_events[0].details["liquidity_year"] == 2028
    assert alternate.life_events[1] == scenario.life_events[1]
    paired = run_planner_analysis(scenario, 20, 1, delay)
    base, alternative = paired.baseline, paired.comparison
    assert 0 < base.completed < base.attempted
    assert alternative.completed == 0
    for arm in (base, alternative):
        assert arm.completed + arm.stopped == arm.attempted
        assert [row.stopped_this_year for row in arm.years] == [0, arm.stopped, 0]
        failure, = arm.funding_findings
        assert (failure.path_count, failure.year, failure.median_funding_gap) == (arm.stopped, 2027, 2500)
    assert all(row.nominal is None and row.real is None for row in alternative.years)
    assert scenario.model_dump() == original
    with pytest.raises(ValueError, match="positive windfall"):
        comparison_scenario(scenario, EquityDelay(event_indices=[1], years=2))
    with pytest.raises(ValueError, match="only once"):
        EquityDelay(event_indices=[0, 0], years=2)


def test_uniform_bounds_move_with_the_mean_and_log_remains_a_paired_distribution():
    scenario = load_scenario("starter_household.yaml", from_samples=True)
    scenario.assets[1].expected_return = Distribution(
        type="uniform", mean=0.06, stddev=0.05, min=-0.04, max=0.16,
    )
    change = AssetReturnChange(asset_name="Primary 401k", mean=0.07)
    distribution = comparison_scenario(scenario, change).assets[1].expected_return
    assert (distribution.min, distribution.max) == pytest.approx((-0.03, 0.17))
    scenario.assets[1].expected_return = Distribution(type="lognormal", mean=0.06, stddev=0.15)
    scenario.assumptions.use_conservative_defaults = True
    with pytest.raises(ValueError, match="positive effective means"):
        comparison_scenario(scenario, AssetReturnChange(asset_name="Primary 401k", mean=0.005))


def test_financed_shortfall_has_a_named_yearly_debt_schedule():
    scenario = purchase_plan(0)
    scenario.life_events[1].details.update(
        on_shortfall="finance",
        shortfall_loan={"name": "Car funding gap", "annual_rate": 0.03, "term_months": 36},
    )
    projection = run_planner_analysis(scenario, 10, 1).baseline
    finding, = projection.funding_findings
    assert (finding.action, finding.loan_name, projection.completed) == ("financed", "Car funding gap", 10)
    first, borrowed, following = projection.gap_loan_history["Car funding gap"]
    assert first.originated_paths == 0
    assert (borrowed.year, borrowed.originated_paths, borrowed.median_new_principal) == (2027, 10, 2500)
    assert 0 < following.mean_closing_balance < borrowed.mean_closing_balance < 2500
    assert borrowed.mean_interest_paid > 0


def test_an_unusable_price_index_preserves_nominal_results_and_the_cohort():
    scenario = load_scenario("starter_household.yaml", from_samples=True)
    scenario.projection_end_age = 38
    scenario.assumptions.inflation_rates.general = Distribution(mean=-1)
    projection = run_planner_analysis(scenario, 10, 123).baseline
    assert projection.completed == projection.attempted == 10
    assert all(point.nominal is not None for point in projection.years)
    assert [point.real is None for point in projection.years] == [False, True, True]
