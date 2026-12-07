"""Regression tests for funding, censoring and uncertainty in plan analyses."""

import math

import pytest

from futurebucks.charts import milestone_probability_chart, milestone_timing_table, sensitivity_heatmap
from futurebucks.models import MonteCarloConfig, Scenario
from futurebucks.monte_carlo import run_monte_carlo
from futurebucks.sensitivity import SensitivityAnalyzer

CONFIG = MonteCarloConfig(num_simulations=20, seed=1)


def purchase_plan(probability=0.5):
    return Scenario.model_validate({
        "name": "Household", "start_year": 2026, "projection_end_age": 38,
        "person": {"name": "Adult", "birth_year": 1990},
        "assets": [{"name": "Cash", "type": "taxable", "balance": 5000,
                    "expected_return": 0, "market_exposed": False}],
        "life_events": [
            {"name": "Gift", "type": "windfall", "year": 2026, "probability": probability,
             "details": {"amount": 4000, "tax_treatment": "net", "target_asset": "Cash"}},
            {"name": "Car", "type": "asset_purchase", "year": 2027,
             "details": {"asset_name": "Car", "source_asset": "Cash", "cost": 7500,
                         "asset_value": 7500}},
        ],
    })


def test_purchase_failure_has_an_explicit_outcome_and_denominator():
    progress = []
    r = run_monte_carlo(purchase_plan(), CONFIG, lambda i, n: progress.append((i, n)))
    assert progress == [(i, 20) for i in range(1, 21)]
    assert 0 < r.completed_paths < r.num_simulations
    failure, = r.purchase_funding_failures
    assert (failure.event_name, failure.year, failure.median_funding_gap) == ("Car", 2027, 2500)
    assert failure.path_count == 20 - r.completed_paths
    assert r.lifetime_solvency_probability == r.completed_paths / 20
    assert r.final_net_worth_distribution == [9000] * r.completed_paths
    assert r.snapshots[-1].net_worth_p10 == 9000
    assert run_monte_carlo(purchase_plan(), CONFIG) == r


def test_all_purchase_paths_can_fail_without_manufacturing_financials():
    r = run_monte_carlo(purchase_plan(0), CONFIG)
    assert r.completed_paths == 0
    assert r.lifetime_solvency_probability == 0
    assert r.purchase_funding_failures[0].path_count == r.num_simulations
    assert r.snapshots == r.milestone_probabilities == r.final_net_worth_distribution == []


def test_shortfall_frequency_first_year_and_size():
    s = Scenario.model_validate({
        "name": "Debt", "start_year": 2026, "projection_end_age": 37,
        "person": {"name": "Adult", "birth_year": 1990},
        "expenses": [{"name": "Living", "amount": 100, "inflation_adjusted": False}],
    })
    r = run_monte_carlo(s, CONFIG)
    assert r.shortfall_paths == 20
    assert r.median_peak_shortfall_among_affected == 200
    assert [point.first_shortfall_paths for point in r.snapshots] == [20, 0]
    assert [point.probability_of_shortfall for point in r.snapshots] == [1, 1]
    assert [point.shortfall_debt_median_among_affected for point in r.snapshots] == [100, 200]


@pytest.mark.parametrize(("retirement_age", "covered"), [(35, False), (36, True), (65, False)])
def test_target_age_requires_coverage_and_chart_uses_correct_label(retirement_age, covered):
    s = purchase_plan(1)
    s.person.retirement_age = retirement_age
    r = run_monte_carlo(s, CONFIG)
    p = next(p for p in r.milestone_probabilities if p.milestone == "net_worth_1m")
    assert (p.probability_by_target is not None) == covered
    assert ("by Age" in milestone_probability_chart(r).layout.title.text) == covered
    assert ("Prob during projection" in milestone_timing_table(r)) == (not covered)


def test_infeasible_and_unreached_variations_remain_distinct_from_numbers():
    plan = purchase_plan(1)
    analyzer = SensitivityAnalyzer(plan)
    matrix = analyzer.run_what_if_matrix("assets[0].balance", (2500, 6000, 2),
                                         "simulation_years", (1, 2, 2))
    failed = [cell for cell in matrix.cells if cell.var1_value == 2500]
    assert all(c.status == "infeasible" and c.result is None and "underfunded" in c.reason for c in failed)
    assert math.isnan(sensitivity_heatmap(matrix).data[0].z[0][0])
    assert [c.result for c in matrix.cells if c.var1_value == 6000] == [10000, 10000]
    tornado = analyzer.run_tornado_analysis(variation_pct=0.5)
    variation = next(v for v in tornado.unranked if "Starting Balance" in v.variable_label)
    assert variation.low.status == "infeasible"
    assert variation.high.status == "computed"

    unreachable = Scenario.model_validate({
        "name": "No income", "start_year": 2026, "projection_end_age": 46,
        "person": {"name": "Adult", "birth_year": 1990},
        "expenses": [{"name": "Core", "amount": 1000}],
    })
    analyzer = SensitivityAnalyzer(unreachable)
    report = analyzer.run_tornado_analysis(target_metric="fire_year")
    assert report.base_value is None
    assert not report.sensitivities
    horizon = next(v for v in report.unranked if v.variable_label == "Simulation Years")
    assert horizon.low.status == horizon.high.status == "unreached"
    matrix = analyzer.run_what_if_matrix("expenses[0].amount", (1000, 1500, 2),
                                         "simulation_years", (2, 4, 2), "fire_year")
    assert all(c.status == "unreached" and c.result is None for c in matrix.cells)
    with pytest.raises(ValueError, match="different inputs"):
        analyzer.run_what_if_matrix("simulation_years", (2, 3, 2), "simulation_years", (2, 3, 2))


@pytest.mark.parametrize("action", ["skip", "finance"])
def test_resolved_purchase_keeps_seed_and_reports_path_specific_gap(action):
    s = purchase_plan()
    s.life_events[1].details.update(
        financing={"principal": 1000, "annual_rate": 0, "term_months": 24},
        on_shortfall=action,
    )
    if action == "finance":
        s.life_events[1].details["shortfall_loan"] = {
            "name": "Car gap loan", "annual_rate": 0.04, "term_months": 36,
        }
    r = run_monte_carlo(s, CONFIG)
    assert r.completed_paths == CONFIG.num_simulations
    assert not r.purchase_funding_failures
    finding, = r.resolved_purchase_findings
    assert (finding.event_index, finding.year, finding.month) == (1, 2027, 1)
    assert (finding.cost, finding.required, finding.available, finding.gap) == (7500, 6500, 5000, 1500)
    assert 0 < finding.path_count < r.num_simulations
    assert finding.action == ("skipped" if action == "skip" else "financed")
    assert finding.loan_name == (None if action == "skip" else "Car gap loan")


def test_generated_seed_replays_the_same_paths():
    r = run_monte_carlo(purchase_plan(), MonteCarloConfig(num_simulations=10))
    assert r.seed is not None
    replay = run_monte_carlo(purchase_plan(), MonteCarloConfig(num_simulations=10, seed=r.seed))
    assert replay == r


def test_finding_observed_before_later_stop_is_retained_even_with_zero_completed_paths():
    s = purchase_plan(0)
    first = s.life_events[1]
    first.details["on_shortfall"] = "skip"
    s.life_events.append(first.model_copy(update={
        "month": 2, "details": {**first.details, "on_shortfall": "stop", "asset_name": "Second car"},
    }))
    r = run_monte_carlo(s, CONFIG)
    assert r.completed_paths == 0
    resolved, = r.resolved_purchase_findings
    stopped, = r.purchase_funding_failures
    assert (resolved.month, resolved.event_index, resolved.path_count) == (1, 1, 20)
    assert (stopped.month, stopped.event_index, stopped.path_count) == (2, 2, 20)


def test_what_if_purchase_decision_replays_selected_axes(tmp_path, monkeypatch):
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from futurebucks.scenarios import save_scenario

    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path))
    get_option = st.get_option
    monkeypatch.setattr(st, "get_option", lambda key: "127.0.0.1" if key == "server.address" else get_option(key))
    save_scenario(purchase_plan(1), "sample.yaml")
    app = AppTest.from_file(str(Path(__file__).parents[1] / "src/futurebucks/app.py")).run()

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception, [s.value for s in app.exception]

    click("Load Scenario")
    app.slider(key="var1_steps").set_value(3).run()
    app.slider(key="var2_steps").set_value(4).run()
    click("Run What-If Analysis")
    assert len(app.session_state["what_if_result"].cells) == 12
    click("Review purchase funding for this combination")
    assert app.session_state["purchase_pending"].analysis == "what_if_result"
    next(option for option in app.radio if option.label == "How should this analysis proceed?").set_value("Remove purchase").run()
    click("Confirm purchase decision")
    result = app.session_state["what_if_result"]
    assert len(result.cells) == 12
    assert all(cell.status == "computed" for cell in result.cells)
    assert app.slider(key="var1_steps").value == 3
    assert app.slider(key="var2_steps").value == 4


def test_final_savings_rate_is_undefined_when_spending_down_assets_with_no_income():
    from futurebucks.charts import savings_rate_chart
    from futurebucks.simulation import run_simulation

    scenario = Scenario.model_validate({
        "name": "Retiree", "start_year": 2026, "projection_end_age": 71,
        "person": {"name": "Adult", "birth_year": 1955},
        "assets": [{"name": "Cash", "type": "taxable", "balance": 100_000, "expected_return": 0}],
        "expenses": [{"name": "Living", "amount": 10_000}],
    })
    analyzer = SensitivityAnalyzer(scenario)
    tornado = analyzer.run_tornado_analysis(target_metric="final_savings_rate")
    assert tornado.base_value is None and "gross cash inflow" in tornado.base_reason
    assert not tornado.sensitivities
    matrix = analyzer.run_what_if_matrix("assets[0].balance", (100_000, 200_000, 2),
                                         "expenses[0].amount", (5000, 10000, 2), "final_savings_rate")
    assert matrix.base_result is None and "gross cash inflow" in matrix.base_reason
    assert all(cell.status == "undefined" and cell.result is None for cell in matrix.cells)
    assert list(savings_rate_chart(run_simulation(scenario)).data[0].y) == [None]


def test_stress_path_gap_loan_history_tracks_origination_amortization_and_payoff():
    from futurebucks.simulation import run_simulation

    s = purchase_plan()
    s.projection_end_age = 39  # Includes the year after an 18-month loan is paid off.
    s.life_events[1].details.update(on_shortfall="finance", shortfall_loan={
        "name": "Car gap", "annual_rate": 0.06, "term_months": 18,
    })
    assert all("Car gap" not in p.loan_activity for p in run_simulation(s).snapshots)
    monte_carlo = run_monte_carlo(s, CONFIG)
    assert monte_carlo.completed_paths == monte_carlo.num_simulations == 20
    originated = monte_carlo.resolved_purchase_findings[0].path_count
    assert 0 < originated < monte_carlo.completed_paths
    share = originated / monte_carlo.completed_paths

    # All borrowing paths have the same deterministic contract and balances here.
    s.life_events[0].probability = 0
    borrowing_path = run_simulation(s)
    history = monte_carlo.gap_loan_history["Car gap"]
    assert [row.originated_paths for row in history] == [0, originated, 0, 0]
    assert history[1].median_new_principal == 2500
    assert [row.paths_with_closing_balance for row in history] == [0, originated, 0, 0]
    for point, reference in zip(history, borrowing_path.snapshots, strict=True):
        loan = reference.loan_activity.get("Car gap")
        assert point.year == reference.year
        end_balance = loan.closing_balance if loan else 0
        if end_balance:
            assert point.median_balance_among_outstanding == pytest.approx(end_balance)
        else:
            assert point.median_balance_among_outstanding is None
        assert point.share_with_closing_balance == (share if end_balance > 0 else 0)
        assert point.mean_closing_balance == pytest.approx(share * end_balance)
        assert point.mean_principal_paid == pytest.approx(share * (loan.principal_paid if loan else 0))
        assert point.mean_interest_paid == pytest.approx(share * (loan.interest_paid if loan else 0))
    assert history[2].mean_principal_paid > 0 and history[2].mean_interest_paid > 0
    assert history[3].mean_principal_paid == history[3].mean_interest_paid == 0
    s.life_events[0].probability = 1
    assert run_monte_carlo(s, CONFIG).gap_loan_history == {}


def test_paths_stopped_after_borrowing_stay_out_of_completed_loan_history():
    s = purchase_plan()
    s.life_events[1].details.update(on_shortfall="finance", shortfall_loan={
        "name": "Car gap", "annual_rate": 0, "term_months": 18,
    })
    s.life_events.append(s.life_events[1].model_copy(update={
        "name": "Purchase after car", "year": 2028,
        "details": {"asset_name": "Second asset", "source_asset": "Cash", "cost": 1000},
    }))
    result = run_monte_carlo(s, CONFIG)
    assert 0 < result.completed_paths < result.num_simulations
    assert result.resolved_purchase_findings[0].path_count == result.num_simulations - result.completed_paths
    assert all(row.originated_paths == 0 and row.mean_closing_balance == 0
               for row in result.gap_loan_history["Car gap"])
