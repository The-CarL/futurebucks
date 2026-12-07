"""Exercise the local application through user-visible widgets and real scenario files."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from futurebucks.models import Scenario
from futurebucks.scenarios import load_scenario, save_scenario


def widget(elements, label):
    return next(element for element in elements if element.label == label)


def click(app, label):
    widget(app.button, label).click().run(timeout=15)
    assert not app.exception, [error.value for error in app.exception]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path))
    get_option = st.get_option
    monkeypatch.setattr(st, "get_option", lambda key: "127.0.0.1" if key == "server.address" else get_option(key))
    values = dict(name="Plan", person={"name": "Primary", "birth_year": 1986},
                  start_year=2026, projection_end_age=42,
                  income_sources=[{"name": "Job", "amount": 100000}],
                  expenses=[{"name": "Rent", "amount": 20000}])
    for filename, spending in [("a.yml", 20000), ("b.yaml", 24000)]:
        plan = Scenario.model_validate(values)
        plan.expenses[0].amount = spending
        save_scenario(plan, filename)
    app = AppTest.from_file(str(Path(__file__).parents[1] / "src/futurebucks/app.py")).run()
    click(app, "Load Scenario")
    return app


def test_apply_and_save_preserve_file_identity_and_source(app, tmp_path):
    editor = app.text_area[0]
    changed = "# My planning note\n" + editor.value.replace("amount: 100000.0", "amount: 200000.0")
    editor.set_value(changed).run()
    assert not app.exception
    assert not any(b.label == "Run Tornado Analysis" for b in app.button)
    click(app, "Apply and run")
    assert app.session_state["loaded_scenario"].income_sources[0].amount == 200000
    assert app.session_state["simulation_result"].snapshots[0].gross_income == 200000
    click(app, "Run Tornado Analysis")
    assert app.session_state["sensitivity_result"] is not None
    assert load_scenario("a.yml").income_sources[0].amount == 100000
    click(app, "Save")
    assert (tmp_path / "a.yml").read_text() == changed
    assert load_scenario("b.yaml").income_sources[0].amount == 100000

    widget(app.text_input, "New scenario filename").set_value("b.yaml").run()
    click(app, "Save As")
    assert any("already exists" in r.value for r in app.error)
    assert load_scenario("b.yaml").income_sources[0].amount == 100000
    widget(app.text_input, "New scenario filename").set_value("copy").run()
    click(app, "Save As")
    assert app.session_state["loaded_filename"] == "copy.yaml"
    assert (tmp_path / "copy.yaml").read_text() == changed


def test_duplicate_names_compare_at_a_common_year_and_clear_on_selection_change(app):
    app.multiselect[0].set_value(["a.yml", "b.yaml"]).run()
    click(app, "Compare")
    widget(app.selectbox, "Common comparison year").select(2026).run()
    comparison = next(df.value for df in app.dataframe if "Post-tax FIRE capital ($)" in df.value)
    assert comparison["Scenario"].tolist() == ["Plan (a.yml)", "Plan (b.yaml)"]
    assert comparison["Year"].tolist() == [2026, 2026]
    assert comparison["Net worth ($)"][0] > comparison["Net worth ($)"][1]
    app.multiselect[0].set_value(["b.yaml"]).run()
    assert app.session_state["comparison_results"] == []


def test_guided_edits_sync_yaml_analyses_and_shortfall_display(app):
    widget(app.selectbox, "Input to change").select("Spending").run()
    widget(app.number_input, "Annual spending ($)").set_value(250000)
    click(app, "Apply guided change")
    assert app.session_state["loaded_scenario"].expenses[0].amount == 250000
    assert "250000" in app.text_area[0].value
    assert any("First unfunded spending in 2026" in message.value for message in app.error)
    assert any("Lifetime funding is not assessed" in message.value for message in app.warning)
    yearly = next(df.value for df in app.dataframe if "New shortfall" in df.value)
    assert yearly.iloc[0]["New shortfall"] > 0
    widget(app.radio, "Results dollar basis").set_value("Start-year dollars").run()
    assert not app.exception
    assert any("2026 dollars" in m.label for m in app.metric)
    result = app.session_state["simulation_result"]
    real_yearly = next(df.value for df in app.dataframe if "New shortfall" in df.value)
    assert real_yearly.iloc[-1]["Net worth"] == pytest.approx(
        result.snapshots[-1].net_worth / result.snapshots[-1].price_index
    )
    assert load_scenario("a.yml").expenses[0].amount == 20000


def apply_unfunded_purchase(app):
    scenario = app.session_state["loaded_scenario"].model_dump()
    scenario.update(
        assets=[{"name": "Cash", "type": "taxable", "balance": 3000, "expected_return": 0}],
        life_events=[{"name": "Car", "type": "asset_purchase", "year": 2026,
                      "details": {"source_asset": "Cash", "asset_name": "Vehicle", "cost": 20000}}],
    )
    from futurebucks.scenarios import scenario_to_yaml
    app.text_area[0].set_value(scenario_to_yaml(Scenario.model_validate(scenario))).run()
    click(app, "Apply and run")
    assert app.session_state["purchase_pending"].gap == 17000


@pytest.mark.parametrize("decision", ["Stop analysis", "Remove purchase", "Finance the gap"])
def test_purchase_decisions_apply_to_the_draft_only(app, decision):
    apply_unfunded_purchase(app)
    widget(app.radio, "How should this analysis proceed?").set_value(decision).run()
    if decision == "Finance the gap":
        widget(app.text_input, "New loan name").set_value("Car loan")
        widget(app.number_input, "Loan APR (%)").set_value(6.0)
        widget(app.number_input, "Loan term (months)").set_value(60)
    click(app, "Confirm purchase decision")
    assert not load_scenario("a.yml").life_events
    if decision == "Stop analysis":
        assert app.session_state["simulation_result"] is None
        assert any("Analysis stopped" in m.value for m in app.error)
    elif decision == "Remove purchase":
        assert not app.session_state["loaded_scenario"].life_events
        assert app.session_state["simulation_result"] is not None
        assert any("removed" in m.value for m in app.warning)
    else:
        snap = app.session_state["simulation_result"].snapshots[0]
        assert snap.loan_activity["Car loan"].borrowed == 17000
        assert snap.ledger.purchase_findings[0].loan_name == "Car loan"
        assert "on_shortfall: finance" in app.text_area[0].value
        assert any("Car loan ends the projection" in m.value for m in app.warning)


def test_stochastic_purchase_resolution_reuses_seed_and_applied_inputs(app, monkeypatch):
    from futurebucks.scenarios import scenario_to_yaml
    monkeypatch.setattr("futurebucks.monte_carlo.secrets.randbits", lambda bits: 137)
    data = app.session_state["loaded_scenario"].model_dump()
    data.update(
        assets=[{"name": "Cash", "type": "taxable", "balance": 3000, "expected_return": 0}],
        income_sources=[], expenses=[],
        monte_carlo={"enabled": True, "num_simulations": 20},
        life_events=[
            {"type": "windfall", "name": "Possible gift", "year": 2026, "probability": 0.5,
             "details": {"amount": 20000, "target_asset": "Cash"}},
            {"type": "asset_purchase", "name": "Car", "year": 2027,
             "details": {"asset_name": "Vehicle", "source_asset": "Cash", "cost": 20000}},
        ],
    )
    app.text_area[0].set_value(scenario_to_yaml(Scenario.model_validate(data))).run()
    click(app, "Apply and run")
    click(app, "Run Monte Carlo")
    pending = app.session_state["purchase_pending"]
    assert pending.analysis == "mc_result"
    assert pending.seed is not None
    assert 0 < pending.affected_paths < 20
    widget(app.radio, "How should this analysis proceed?").set_value("Finance the gap").run()
    widget(app.text_input, "New loan name").set_value("Car loan")
    widget(app.number_input, "Loan APR (%)").set_value(5.0)
    widget(app.number_input, "Loan term (months)").set_value(36)
    click(app, "Confirm purchase decision")
    result = app.session_state["mc_result"]
    assert result.seed == pending.seed
    assert result.completed_paths == result.num_simulations == 20
    assert result.resolved_purchase_findings[0].path_count == pending.affected_paths
    assert not load_scenario("a.yml").life_events


def test_real_amounts_require_a_finite_conversion(app):
    from futurebucks.app import _can_show_start_year_dollars, _fire_display_expenses

    original = app.session_state["simulation_result"]
    for factor in (0.0, 1e-310):
        snap = original.snapshots[0].model_copy(update={"price_index": factor})
        result = original.model_copy(update={"snapshots": [snap]})
        assert not _can_show_start_year_dollars(result)
        plan = app.session_state["loaded_scenario"].model_copy(deep=True)
        plan.assumptions.fire_expense_basis = "current"
        basis, reference = _fire_display_expenses(plan, result, snap)
        assert basis is None
        assert reference == snap.total_expenses
    snap = original.snapshots[0].model_copy(update={"price_index": 1e-12})
    assert _can_show_start_year_dollars(original.model_copy(update={"snapshots": [snap]}))


def test_comparison_uses_intersection_of_different_projection_windows(app):
    plan = load_scenario("b.yaml")
    plan.start_year, plan.projection_end_age = 2027, 44
    save_scenario(plan, "b.yaml")
    app.multiselect[0].set_value(["a.yml", "b.yaml"]).run()
    click(app, "Compare")
    assert widget(app.selectbox, "Common comparison year").options == ["2027", "2028"]
    plan.start_year = 2029
    save_scenario(plan, "b.yaml")
    click(app, "Compare")
    assert any("no overlapping projection years" in e.value for e in app.info)
    assert not any(s.label == "Common comparison year" for s in app.selectbox)


def test_reload_resets_pending_purchase_choice_and_handles_conflicting_loan(app):
    from futurebucks.scenarios import scenario_to_yaml

    apply_unfunded_purchase(app)
    data = app.session_state["loaded_scenario"].model_dump()
    data["life_events"][0]["details"]["optional"] = False
    data["liabilities"] = [{"name": "Existing loan", "balance": 500, "annual_rate": 0.05, "remaining_months": 24}]
    scenario = Scenario.model_validate(data)
    save_scenario(scenario, "a.yml")
    app.text_area[0].set_value(scenario_to_yaml(scenario)).run()
    click(app, "Apply and run")
    widget(app.radio, "How should this analysis proceed?").set_value("Finance the gap").run()
    # Reopening the identical file starts a fresh decision.
    discard = [c for c in app.checkbox if c.label == "Discard unsaved changes on load"]
    if discard:
        discard[0].check().run()
    click(app, "Load Scenario")
    choice = widget(app.radio, "How should this analysis proceed?")
    assert choice.value == "Stop analysis"
    choice.set_value("Finance the gap").run()
    widget(app.text_input, "New loan name").set_value("Existing loan")
    widget(app.number_input, "Loan APR (%)").set_value(5.0)
    widget(app.number_input, "Loan term (months)").set_value(24)
    click(app, "Confirm purchase decision")
    assert any("unique" in e.value for e in app.error)
    assert app.session_state["purchase_pending"].event_name == "Car"
    widget(app.text_input, "New loan name").set_value("Car loan").run()
    click(app, "Confirm purchase decision")
    details = app.session_state["loaded_scenario"].life_events[0].details
    assert details["on_shortfall"] == "finance" and "optional" not in details
    assert load_scenario("a.yml").life_events[0].details["optional"] is False


def test_comparison_decision_is_scoped_to_its_file_and_original_revision(app):
    plan = load_scenario("b.yaml").model_dump()
    plan.update(assets=[{"name": "Car savings", "type": "taxable", "balance": 1000}],
                life_events=[{"name": "Car", "type": "asset_purchase", "year": 2026, "month": 1,
                              "details": {"source_asset": "Car savings", "cost": 5000}}])
    save_scenario(Scenario.model_validate(plan), "b.yaml")
    app.multiselect[0].set_value(["a.yml", "b.yaml"]).run()
    click(app, "Compare")
    assert any("Car savings" in m.value and "2026-01" in m.value for m in app.error)
    widget(app.radio, "How should this analysis proceed?").set_value("Remove purchase").run()
    click(app, "Confirm purchase decision")
    assert app.session_state["loaded_filename"] == "a.yml"
    assert any("b.yaml" in m.value and "Car savings" in m.value for m in app.warning)
    assert load_scenario("b.yaml").life_events
    plan["description"] = "Changed independently on disk"
    save_scenario(Scenario.model_validate(plan), "b.yaml")
    widget(app.selectbox, "Scenario file").select("b.yaml").run()
    click(app, "Load Scenario")
    assert not app.session_state["loaded_scenario"].life_events
    click(app, "Save")
    assert any("changed on disk" in m.value for m in app.error)
    assert load_scenario("b.yaml").description == "Changed independently on disk"
    click(app, "Discard comparison draft")
    widget(app.checkbox, "Discard unsaved changes on load").check().run()
    click(app, "Load Scenario")
    assert app.session_state["purchase_pending"].source_account == "Car savings"
    assert not any("removed" in m.value for m in app.warning)
