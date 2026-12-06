"""Focused tests for scenario-bound UI analysis state."""

from types import SimpleNamespace

import pytest

from futurebucks.app import (
    ANALYSIS_FINGERPRINT_KEYS,
    ANALYSIS_STATE_KEYS,
    _activate_scenario,
    _asset_capital_breakdown,
    _configured_opening_net_worth,
    _current_analysis_result,
    _enforce_local_only_bind,
    _fire_display_expenses,
    _household_lifetime_endpoint,
    _invalidate_changed_editor,
    _is_local_server_address,
    _sidebar_monte_carlo_config,
    _store_analysis_result,
    scenario_fingerprint,
)
from futurebucks.models import (
    Asset,
    Assumptions,
    MonteCarloConfig,
    PersonConfig,
    Scenario,
)


def _scenario(name: str = "Synthetic", salary: float = 100_000) -> Scenario:
    return Scenario(
        name=name,
        person=PersonConfig(
            name="Primary",
            birth_year=1990,
            retirement_age=65,
            life_expectancy=95,
        ),
        income_sources=[
            {
                "name": "Employment",
                "owner": "Primary",
                "amount": salary,
            }
        ],
        start_year=2026,
    )


def _seed_results(state: dict) -> None:
    for key in ANALYSIS_STATE_KEYS:
        state[key] = object()
        state[ANALYSIS_FINGERPRINT_KEYS[key]] = "old-inputs"


def test_scenario_fingerprint_changes_with_financial_inputs():
    base = _scenario()
    changed = _scenario(salary=101_000)

    assert scenario_fingerprint(base) != scenario_fingerprint(changed)
    assert scenario_fingerprint(base) == scenario_fingerprint(base.model_copy(deep=True))


def test_activating_different_scenario_clears_every_analysis_result():
    first = _scenario("First")
    second = _scenario("Second")
    state = {"active_scenario_fingerprint": scenario_fingerprint(first)}
    _seed_results(state)

    fingerprint = _activate_scenario(
        second,
        "name: Second\n",
        sync_editor_widget=True,
        state=state,
    )

    assert fingerprint == scenario_fingerprint(second)
    assert state["loaded_scenario"] == second
    assert state["yaml_editor"] == "name: Second\n"
    assert all(state[key] is None for key in ANALYSIS_STATE_KEYS)
    assert all(state[key] is None for key in ANALYSIS_FINGERPRINT_KEYS.values())


def test_editor_input_change_invalidates_results_before_rendering():
    scenario = _scenario()
    state = {
        "loaded_scenario": scenario,
        "yaml_editor_content": "old",
        "yaml_editor": "changed",
    }
    _seed_results(state)

    assert _invalidate_changed_editor(state) is True
    assert state["yaml_editor_content"] == "changed"
    assert all(state[key] is None for key in ANALYSIS_STATE_KEYS)


def test_result_is_visible_only_for_exact_inputs_and_scenario_name():
    scenario = _scenario()
    result = SimpleNamespace(scenario_name=scenario.name)
    state: dict = {}

    _store_analysis_result("simulation_result", result, scenario, state)
    assert _current_analysis_result("simulation_result", scenario, state) is result

    changed = _scenario(salary=101_000)
    assert _current_analysis_result("simulation_result", changed, state) is None

    wrong_name = SimpleNamespace(scenario_name="Another scenario")
    _store_analysis_result("simulation_result", wrong_name, scenario, state)
    assert _current_analysis_result("simulation_result", scenario, state) is None


def test_home_equity_is_reported_separately_from_investable_capital():
    scenario = _scenario()
    scenario.assets = [
        Asset(name="Brokerage", type="taxable", balance=1, include_in_fire=True),
        Asset(
            name="Home",
            type="real_estate",
            balance=1,
            is_primary_residence=True,
            include_in_fire=False,
            liquid=False,
        ),
        Asset(name="Excluded", type="other", balance=1, include_in_fire=False),
    ]
    snapshot = SimpleNamespace(
        assets={"Brokerage": 250_000, "Home": 400_000, "Excluded": 25_000}
    )

    investable, retained_home = _asset_capital_breakdown(scenario, snapshot)

    assert investable == 250_000
    assert retained_home == 400_000


def test_fire_capital_display_uses_snapshot_eligibility_and_shortfall():
    scenario = _scenario()
    scenario.assets = [
        Asset(name="Brokerage", type="taxable", balance=1),
        Asset(
            name="Private Business",
            type="other",
            balance=1,
            liquid=False,
            include_in_fire=True,
        ),
    ]
    snapshot = SimpleNamespace(
        assets={"Brokerage": 250_000, "Private Business": 1_000_000},
        fire_net_worth=225_000,
        shortfall_debt=25_000,
    )

    investable, retained_home = _asset_capital_breakdown(scenario, snapshot)

    assert investable == 225_000
    assert retained_home == 0


def test_sidebar_mc_config_preserves_yaml_seed_and_detailed_mode():
    scenario = _scenario()
    scenario.monte_carlo = MonteCarloConfig(
        enabled=False,
        num_simulations=2_000,
        seed=20260720,
        detailed_analysis_mode=True,
        percentiles=[5, 50, 95],
    )

    config = _sidebar_monte_carlo_config(scenario, num_simulations=700)

    assert config.enabled is True
    assert config.num_simulations == 700
    assert config.seed == 20260720
    assert config.detailed_analysis_mode is True
    assert config.effective_num_simulations == 10_000
    assert config.percentiles == [5, 50, 95]
    assert scenario.monte_carlo.num_simulations == 2_000
    assert scenario.monte_carlo.enabled is False


def test_current_fire_display_does_not_inflate_nominal_expenses_twice():
    scenario = _scenario()
    scenario.assumptions = Assumptions(
        inflation_rate=0.10,
        fire_expense_basis="current",
    )
    result = SimpleNamespace(fire_target_expenses=121.0)
    reference_snapshot = SimpleNamespace(year=2028, total_expenses=121.0)

    start_year_expenses, reference_expenses = _fire_display_expenses(
        scenario,
        result,
        reference_snapshot,
    )

    assert start_year_expenses == pytest.approx(100.0)
    assert reference_expenses == pytest.approx(121.0)


@pytest.mark.parametrize("address", ["localhost", "127.0.0.1", "::1", " LOCALHOST "])
def test_local_only_guard_accepts_explicit_loopback_addresses(address):
    assert _is_local_server_address(address) is True


@pytest.mark.parametrize("address", [None, "", "0.0.0.0", "::", "192.168.1.20"])
def test_local_only_guard_rejects_unset_wildcard_and_remote_addresses(address):
    assert _is_local_server_address(address) is False


def test_remote_bind_stops_before_app_initialization(monkeypatch):
    errors = []
    commands = []

    monkeypatch.setattr(
        "futurebucks.app.st.get_option",
        lambda option: "0.0.0.0",
    )
    monkeypatch.setattr("futurebucks.app.st.error", errors.append)
    monkeypatch.setattr("futurebucks.app.st.code", commands.append)

    def stop():
        raise RuntimeError("stopped")

    monkeypatch.setattr("futurebucks.app.st.stop", stop)

    with pytest.raises(RuntimeError, match="stopped"):
        _enforce_local_only_bind()

    assert "local, single-user" in errors[0]
    assert "--server.address 127.0.0.1" in commands[0]


def test_household_lifetime_endpoint_uses_latest_member_death_year():
    scenario = _scenario()
    scenario.person.life_expectancy = 80
    scenario.household_members = [
        PersonConfig(
            name="Younger Partner",
            birth_year=2000,
            life_expectancy=95,
        )
    ]

    endpoint_year, endpoint_members = _household_lifetime_endpoint(scenario)

    assert endpoint_year == 2095
    assert endpoint_members == ["Younger Partner"]


def test_configured_opening_net_worth_precedes_first_year_activity():
    scenario = _scenario()
    scenario.assets = [
        Asset(name="Cash", type="taxable", balance=25_000),
        Asset(name="401k", type="401k", balance=75_000),
    ]

    assert _configured_opening_net_worth(scenario) == 100_000
