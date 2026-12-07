"""Verify the displayed cash flows and milestones against individual accounting paths."""

import numpy as np
import pytest

from futurebucks.models import LifeEvent
from futurebucks.monte_carlo import SampledScenario, run_simulation_with_samples
from futurebucks.planner_analysis import EquityDelay, PlanProjection, run_planner_analysis
from futurebucks.planner_health import deterministic_health
from futurebucks.scenarios import load_scenario
from futurebucks.simulation import UnderfundedPurchase, run_simulation
from tests.test_analysis_outcomes import purchase_plan
from tests.test_loan_health_ledger import household


def test_retirement_cash_and_distributions_are_not_double_counted():
    scenario = household(
        person={"name": "A", "birth_year": 1953}, projection_end_age=73,
        assets=[{"name": "IRA", "type": "traditional_ira", "balance": 2_650_000, "expected_return": 0}],
        assumptions={"required_distributions": True, "state_tax_rate": 0, "filing_status": "single"},
    )
    result = run_simulation(scenario)
    health = deterministic_health(scenario, result)
    point = health.years[0].nominal
    assert point.required_distributions == point.retirement_withdrawals == point.withdrawals == 100_000
    assert point.withdrawals_by_account == {"IRA": 100_000}
    assert (health.first_draw_year, health.drawing_paths, health.years[0].drawing_paths) == (2026, 1, 1)
    assert point.income == 0 and point.taxes > 0
    assert health.funded_paths == health.attempted == 1
    assert health.fire_by_retirement_paths is None  # Retirement target predates this projection.
    assert health.projection_end_year == 2026 < health.lifetime_year


@pytest.mark.parametrize("basis", ["first_year", "current", "target", "max"])
def test_fire_benchmark_uses_the_actual_spending_rule_for_each_year(basis):
    scenario = household(
        assumptions={"fire_expense_basis": basis, "fire_target_expenses": 12_000, "inflation_rate": 0.05},
        expenses=[{"name": "Annual expenses", "amount": 1000}],
        life_events=[{"name": "Change spending", "year": 2027, "type": "expense_change",
                      "details": {"expense_name": "Annual expenses", "new_amount": 1500}}],
    )
    result = run_simulation(scenario)
    health = deterministic_health(scenario, result)
    for snapshot, year in zip(result.snapshots, health.years, strict=True):
        expense = (snapshot.total_expenses if basis == "current"
                   else result.fire_target_expenses * snapshot.price_index)
        assert year.nominal.fire_target == pytest.approx(25 * expense)
        assert year.real.fire_target == pytest.approx(25 * expense / snapshot.price_index)
        assert year.nominal.fire_capital == snapshot.fire_net_worth
        assert year.nominal.bridge_capital == snapshot.post_tax_accessible_net_worth


def test_insufficient_accessible_bridge_does_not_pass_fire_at_capital_crossing():
    scenario = household(
        projection_end_age=40,
        assets=[{"name": "Locked IRA", "type": "traditional_ira", "balance": 1_000_000, "expected_return": 0}],
        expenses=[{"name": "Household spending", "amount": 10_000}],
    )
    health = deterministic_health(scenario, run_simulation(scenario))
    point = health.years[0].nominal
    assert point.fire_capital > point.fire_target
    assert health.fire_year is None and health.fire_reached_paths == 0
    assert health.funded_paths == 0


def test_active_events_and_effective_payout_dates_match_each_comparison():
    scenario = household(
        household_members=[{"name": "B", "birth_year": 1961, "retirement_age": 66,
                            "social_security_start_age": 67, "social_security_annual_benefit": 20_000}],
        life_events=[
            {"name": "Equity vests", "type": "windfall", "year": 2026, "month": 8, "probability": 0.7,
             "details": {"amount": 500, "liquidity_year": 2027}},
            {"name": "B leaves work", "type": "retirement", "year": 2026, "month": 3, "details": {"owner": "B"}},
            {"name": "Disabled", "type": "child", "year": 2027, "probability": 0},
        ],
    )
    run = run_planner_analysis(scenario, 10, 7, EquityDelay(event_indices=[0], years=1))
    events = run.baseline.health.events
    assert not any(e.label == "Disabled" for e in events)
    assert [(e.year, e.month, e.kind) for e in events] == [
        (2026, 3, "retirement_event"), (2026, 8, "windfall"), (2027, None, "retirement"),
        (2027, 1, "liquidity"), (2028, None, "social_security"),
    ]
    assert "B" in events[0].label and events[1].probability == events[3].probability == 0.7
    alternative_liquidity, = [e for e in run.comparison.health.events if e.kind == "liquidity"]
    assert (alternative_liquidity.year, alternative_liquidity.month) == (2028, 1)


def test_stochastic_health_uses_each_completed_path_and_its_own_prices():
    scenario = load_scenario("starter_household.yaml", from_samples=True)
    scenario.projection_end_age = 40
    result = run_planner_analysis(scenario, 20, 21).baseline
    paths = [run_simulation_with_samples(scenario, SampledScenario(scenario, np.random.default_rng(child)))
             for child in np.random.default_rng(21).integers(0, 2**31, size=20)]
    for i, point in enumerate(result.health.years):
        samples = [p.snapshots[i] for p in paths]
        assert point.nominal.fire_capital == pytest.approx(np.mean([s.fire_net_worth for s in samples]))
        assert point.real.fire_capital == pytest.approx(np.mean([s.fire_net_worth / s.price_index for s in samples]))
        assert point.real.fire_target == pytest.approx(np.mean([s.fire_capital_target / s.price_index for s in samples]))
        assert point.nominal.withdrawals_by_account is None
    assert result.health.funded_paths == sum(p.lifetime_solvency for p in paths)


def test_stopped_paths_do_not_contribute_healthy_years_or_funding_success():
    scenario = purchase_plan()
    result = run_planner_analysis(scenario, 20, 1, EquityDelay(event_indices=[0], years=2))
    completed = []
    for child in np.random.default_rng(1).integers(0, 2**31, size=20):
        try:
            completed.append(run_simulation_with_samples(scenario, SampledScenario(scenario, np.random.default_rng(child))))
        except UnderfundedPurchase:
            pass
    health = result.baseline.health
    assert 0 < health.completed == len(completed) < health.attempted == 20
    assert health.funded_paths == sum(p.lifetime_solvency for p in completed)
    assert health.fire_reached_paths == sum(p.milestones["fire_number"] is not None for p in completed)
    assert result.comparison.health.years == [] and result.comparison.health.funded_paths == 0
    assert result.comparison.health.fire_year is None
    assert result.comparison.health.drawing_paths == 0 and result.comparison.health.first_draw_year is None
    assert PlanProjection.model_validate(result.baseline.model_dump(exclude={"health"})).health is None


def test_stopped_preview_preserves_the_plan_without_observed_milestones():
    plan = purchase_plan()
    plan.life_events.append(LifeEvent(type="retirement", name="Early exit", year=2027))
    health = deterministic_health(plan, None)
    assert health.completed == health.funded_paths == 0
    assert health.attempted == 1 and len(health.events) > 0
    assert health.years == [] and health.fire_year is None


def test_first_draw_uses_individual_paths_and_excludes_non_drawing_paths_from_timing():
    plan = household(life_events=[
        {"name": "Early spending", "type": "expense_change", "year": 2026, "probability": 0.1,
         "details": {"expense_name": "Early", "new_amount": 500, "end_year": 2026}},
        {"name": "Later spending", "type": "expense_change", "year": 2028, "probability": 0.8,
         "details": {"expense_name": "Later", "new_amount": 500}},
    ])
    n, seed = 60, 45
    health = run_planner_analysis(plan, n, seed).baseline.health
    first_draws = []
    draw_counts = {2026: 0, 2027: 0, 2028: 0}
    for child in np.random.default_rng(seed).integers(0, 2**31, size=n):
        path = run_simulation_with_samples(plan, SampledScenario(plan, np.random.default_rng(child)))
        draws = [s.year for s in path.snapshots if s.assets_sold > 0]
        if draws:
            first_draws.append(draws[0])
        for year in draws:
            draw_counts[year] += 1
    assert 0 < health.drawing_paths == len(first_draws) < n
    assert {(p.year, p.drawing_paths) for p in health.years} == set(draw_counts.items())
    assert health.first_draw_year == int(np.median(first_draws)) == 2028
    assert health.years[0].nominal.withdrawals > 0 and min(first_draws) == 2026
