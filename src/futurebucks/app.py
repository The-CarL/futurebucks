"""Streamlit application for FutureBucks financial simulation."""

import hashlib
import json
import math
from typing import Any, cast

import pandas as pd
import streamlit as st

from futurebucks.models import (
    MonteCarloConfig,
    MonteCarloResult,
    Scenario,
    SimulationResult,
)
from futurebucks.scenarios import (
    list_scenarios,
    list_sample_scenarios,
    load_scenario_document,
    save_scenario,
    copy_samples_to_scenarios,
    scenario_to_yaml,
    yaml_to_scenario,
)
from futurebucks.simulation import UnderfundedPurchase, run_simulation
from futurebucks.purchase_ui import PendingPurchase, prompt_for_purchase
from futurebucks.policy import scenario_state_rate
from futurebucks.monte_carlo import run_monte_carlo
from futurebucks.charts import (
    net_worth_chart,
    income_expenses_chart,
    asset_allocation_chart,
    tax_breakdown_chart,
    comparison_chart,
    monte_carlo_fan_chart,
    final_net_worth_histogram,
    milestone_probability_chart,
    milestone_timing_table,
    tornado_chart,
    sensitivity_heatmap,
    spider_chart,
    sensitivity_summary_table,
)
from futurebucks.sensitivity import (
    SensitivityAnalyzer,
    TargetMetric,
    TornadoResult,
    WhatIfMatrix,
    run_sensitivity_analysis,
)


st.set_page_config(
    page_title="FutureBucks",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)


ANALYSIS_STATE_KEYS = (
    "simulation_result",
    "mc_result",
    "sensitivity_result",
    "what_if_result",
)
ANALYSIS_FINGERPRINT_KEYS = {
    "simulation_result": "simulation_scenario_fingerprint",
    "mc_result": "mc_scenario_fingerprint",
    "sensitivity_result": "sensitivity_scenario_fingerprint",
    "what_if_result": "what_if_scenario_fingerprint",
}
LOCAL_SERVER_ADDRESSES = frozenset({"localhost", "127.0.0.1", "::1"})


def _is_local_server_address(address: object) -> bool:
    """Return whether Streamlit is explicitly bound to a loopback address."""
    return (
        isinstance(address, str)
        and address.strip().lower() in LOCAL_SERVER_ADDRESSES
    )


def _enforce_local_only_bind() -> None:
    """Stop before reading scenarios when Streamlit is not loopback-bound."""
    server_address = st.get_option("server.address")
    if _is_local_server_address(server_address):
        return

    st.error(
        "FutureBucks is a local, single-user tool and will not open private "
        "scenario storage on an unset, wildcard, or remote server address."
    )
    st.code(
        "uv run streamlit run src/futurebucks/app.py "
        "--server.address 127.0.0.1"
    )
    st.stop()


def scenario_fingerprint(scenario: Scenario) -> str:
    """Return a stable identity for every input that can affect a scenario run."""
    payload = scenario.model_dump_json(exclude_none=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sidebar_monte_carlo_config(
    scenario: Scenario,
    num_simulations: int,
) -> MonteCarloConfig:
    """Apply the sidebar path count without discarding scenario MC policy."""
    return scenario.monte_carlo.model_copy(
        update={
            "enabled": True,
            "num_simulations": num_simulations,
        }
    )


def clear_analysis_state(state: Any | None = None) -> None:
    """Clear results that must never survive a scenario input change."""
    target = st.session_state if state is None else state
    for result_key in ANALYSIS_STATE_KEYS:
        target[result_key] = None
        target[ANALYSIS_FINGERPRINT_KEYS[result_key]] = None


def _activate_scenario(
    scenario: Scenario,
    yaml_content: str,
    *,
    sync_editor_widget: bool,
    state: Any | None = None,
) -> str:
    """Make a scenario current and invalidate results from different inputs."""
    target = st.session_state if state is None else state
    previous = target.get("loaded_scenario")
    if previous is None or previous.monte_carlo != scenario.monte_carlo:
        target["pending_mc_controls"] = (scenario.monte_carlo.enabled, scenario.monte_carlo.num_simulations)
    fingerprint = scenario_fingerprint(scenario)
    if target.get("active_scenario_fingerprint") != fingerprint:
        clear_analysis_state(target)
        target.pop("purchase_pending", None)
        target.pop("purchase_retry", None)

    target["loaded_scenario"] = scenario
    target["active_scenario_fingerprint"] = fingerprint
    target["yaml_editor_content"] = yaml_content
    target["applied_yaml"] = yaml_content
    target["draft_dirty"] = False
    if sync_editor_widget:
        # Sidebar actions execute before the editor widget is instantiated.
        target["yaml_editor"] = yaml_content
    return fingerprint


def _store_analysis_result(
    result_key: str,
    result: Any,
    scenario: Scenario,
    state: Any | None = None,
    *,
    settings: Any = None,
) -> None:
    """Bind an analysis result to the exact scenario inputs that produced it."""
    target = st.session_state if state is None else state
    target[result_key] = result
    target[ANALYSIS_FINGERPRINT_KEYS[result_key]] = _analysis_fingerprint(scenario, settings)


def _analysis_fingerprint(scenario: Scenario, settings: Any) -> str:
    fingerprint = scenario_fingerprint(scenario)
    if settings is None:
        return fingerprint
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{fingerprint}|{encoded}".encode()).hexdigest()


def _current_analysis_result(
    result_key: str,
    scenario: Scenario | None,
    state: Any | None = None,
    *,
    settings: Any = None,
) -> Any | None:
    """Return a result only when it belongs to the exact current scenario."""
    if scenario is None:
        return None
    target = st.session_state if state is None else state
    result = target.get(result_key)
    if target.get("draft_dirty"):
        return None
    expected = _analysis_fingerprint(scenario, settings)
    if result is None or target.get(ANALYSIS_FINGERPRINT_KEYS[result_key]) != expected:
        return None
    result_scenario_name = getattr(result, "scenario_name", scenario.name)
    if result_scenario_name != scenario.name:
        return None
    return result


def _invalidate_changed_editor(
    state: Any | None = None,
) -> bool:
    """Invalidate results as soon as the YAML widget differs from its last value."""
    target = st.session_state if state is None else state
    editor_content = target.get("yaml_editor")
    tracked_content = target.get("yaml_editor_content")
    if (
        target.get("loaded_scenario") is not None
        and editor_content is not None
        and editor_content != tracked_content
    ):
        clear_analysis_state(target)
        target["yaml_editor_content"] = editor_content
        target["draft_dirty"] = editor_content != target.get("applied_yaml")
        return True
    return False


def _asset_capital_breakdown(scenario: Scenario, snapshot: Any) -> tuple[float, float]:
    """Return investable FIRE capital and separately retained primary-home equity."""
    retained_home = 0.0
    for asset in scenario.assets:
        balance = snapshot.assets.get(asset.name, 0.0)
        if getattr(asset, "is_primary_residence", False):
            retained_home += balance
    if getattr(scenario, "liabilities", None):
        retained_home = snapshot.primary_residence_equity

    # The snapshot is the source of truth for FIRE eligibility, including
    # liquidity exclusions and carried shortfall debt. Keep a fallback for
    # result objects created before this field existed.
    if hasattr(snapshot, "fire_net_worth"):
        investable = float(snapshot.fire_net_worth)
    else:
        retirement_types = {"401k", "roth_ira", "traditional_ira", "hsa"}
        investable = sum(
            snapshot.assets.get(asset.name, 0.0)
            for asset in scenario.assets
            if getattr(asset, "include_in_fire", True)
            and not getattr(asset, "is_primary_residence", False)
            and (
                getattr(asset, "liquid", True)
                or getattr(asset, "type", None) in retirement_types
            )
        ) - float(getattr(snapshot, "shortfall_debt", 0.0))
    return investable, retained_home


def _fire_display_expenses(
    scenario: Scenario,
    result: SimulationResult,
    reference_snapshot: Any,
) -> tuple[float | None, float]:
    """Return start-year and reference-year expenses for the FIRE display."""
    reference_price_factor = getattr(reference_snapshot, "price_index", None)
    if reference_price_factor is None:
        reference_price_factor = (
            1 + scenario.assumptions.get_inflation_rate("general").mean
        ) ** (reference_snapshot.year - scenario.start_year)

    if scenario.assumptions.fire_expense_basis == "current":
        # The current policy compares each snapshot with that same snapshot's
        # nominal spending. The result's start-year reference is not the
        # applicable target for a later snapshot in this mode.
        reference_expenses = float(reference_snapshot.total_expenses)
        start_year_expenses = (
            reference_expenses / reference_price_factor
            if reference_price_factor > 0
            else None
        )
        if start_year_expenses is not None and not math.isfinite(start_year_expenses):
            start_year_expenses = None
    else:
        start_year_expenses = result.fire_target_expenses
        reference_expenses = start_year_expenses * reference_price_factor

    return start_year_expenses, reference_expenses


def _household_lifetime_endpoint(scenario: Scenario) -> tuple[int, list[str]]:
    """Return the latest configured death year and member names at that endpoint."""
    people = [scenario.person, *scenario.household_members]
    death_years = {
        person.name: person.birth_year + person.life_expectancy for person in people
    }
    endpoint_year = max(death_years.values())
    endpoint_members = [
        name for name, death_year in death_years.items() if death_year == endpoint_year
    ]
    return endpoint_year, endpoint_members


def _configured_opening_net_worth(scenario: Scenario) -> float:
    """Return net worth before any first-year income, spending, or returns."""
    return sum(float(asset.balance) for asset in scenario.assets) - sum(
        loan.balance for loan in getattr(scenario, "liabilities", [])
    )


def format_currency(value: float) -> str:
    """Format a number as currency."""
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    elif abs(value) >= 1_000:
        return f"${value / 1_000:.1f}K"
    else:
        return f"${value:.0f}"


def init_session_state():
    """Initialize session state variables."""
    if "loaded_scenario" not in st.session_state:
        st.session_state.loaded_scenario = None
    if "simulation_result" not in st.session_state:
        st.session_state.simulation_result = None
    if "comparison_results" not in st.session_state:
        st.session_state.comparison_results = []
    if "yaml_editor_content" not in st.session_state:
        st.session_state.yaml_editor_content = ""
    st.session_state.setdefault("loaded_filename", None)
    st.session_state.setdefault("applied_yaml", st.session_state.yaml_editor_content)
    st.session_state.setdefault("draft_dirty", False)
    st.session_state.setdefault("saved_yaml", None)
    st.session_state.setdefault("comparison_selection", [])
    st.session_state.setdefault("purchase_history", [])
    st.session_state.setdefault("comparison_drafts", {})
    st.session_state.setdefault("comparison_revisions", {})
    if "mc_result" not in st.session_state:
        st.session_state.mc_result = None
    if "mc_enabled" not in st.session_state:
        st.session_state.mc_enabled = False
    if "mc_num_sims" not in st.session_state:
        st.session_state.mc_num_sims = 500
    if "sensitivity_result" not in st.session_state:
        st.session_state.sensitivity_result = None
    if "what_if_result" not in st.session_state:
        st.session_state.what_if_result = None
    if "active_scenario_fingerprint" not in st.session_state:
        # Results created by an older UI session have no reliable input identity.
        # Clear them once rather than risk presenting them under changed inputs.
        clear_analysis_state()
        scenario = st.session_state.loaded_scenario
        st.session_state.active_scenario_fingerprint = (
            scenario_fingerprint(scenario) if scenario is not None else None
        )
    for fingerprint_key in ANALYSIS_FINGERPRINT_KEYS.values():
        if fingerprint_key not in st.session_state:
            st.session_state[fingerprint_key] = None


def _queue_purchase_decision(
    scenario: Scenario, finding: Any, *, analysis: str = "simulation_result",
    settings: Any = None, affected_paths: int | None = None,
    total_paths: int | None = None, seed: int | None = None,
) -> None:
    fields = ("event_index", "year", "month", "event_name", "cost", "required", "available", "gap")
    values = {name: finding[name] if isinstance(finding, dict) else getattr(finding, name) for name in fields}
    source = settings["file"] if analysis == "comparison" else st.session_state.loaded_filename
    st.session_state.purchase_history = [entry for entry in st.session_state.purchase_history
        if not (entry["file"] == source and entry["analysis"] == analysis
                and entry["action"] == "stopped" and entry["event"] == values["event_name"]
                and entry["year"] == values["year"])]
    st.session_state.purchase_pending = PendingPurchase(
        scenario=scenario, analysis=analysis, settings=settings, **values,
        affected_paths=affected_paths, total_paths=total_paths, seed=seed,
    )
    st.rerun()


def _run_applied_simulation(scenario: Scenario) -> None:
    try:
        _store_analysis_result("simulation_result", run_simulation(scenario), scenario)
    except UnderfundedPurchase as finding:
        _queue_purchase_decision(scenario, finding)


def _run_mc(scenario: Scenario, config: MonteCarloConfig, seed: int | None = None) -> None:
    replay = config if seed is None else config.model_copy(update={"seed": seed})
    with st.spinner(f"Running {replay.effective_num_simulations:,} paths…"):
        result = run_monte_carlo(scenario, replay)
    settings = config.model_dump(mode="json")
    _store_analysis_result("mc_result", result, scenario, settings=settings)
    if result.purchase_funding_failures:
        finding = result.purchase_funding_failures[0]
        _queue_purchase_decision(scenario, finding, analysis="mc_result", settings=settings,
                                 affected_paths=finding.path_count, total_paths=result.num_simulations,
                                 seed=result.seed)


def _compare_files(filenames: list[str]) -> None:
    results = []
    for filename in filenames:
        try:
            saved, source = load_scenario_document(filename)
            scenario = st.session_state.comparison_drafts.get(filename, saved)
            revision = st.session_state.comparison_revisions.get(filename, hashlib.sha256(source.encode()).hexdigest())
            results.append((filename, run_simulation(scenario)))
        except UnderfundedPurchase as finding:
            _queue_purchase_decision(scenario, finding, analysis="comparison",
                                     settings={"filenames": filenames, "file": filename, "revision": revision})
        except (ValueError, OSError, ArithmeticError) as exc:
            st.sidebar.error(f"Comparison failed for {filename}: {exc}")
            st.session_state.comparison_results = []
            return
    st.session_state.comparison_results = results
    st.session_state.comparison_selection = filenames


def _purchase_decisions() -> None:
    displayed = set()
    for previous in st.session_state.purchase_history:
        if previous["analysis"] == "comparison":
            if previous["file"] not in st.session_state.get("comparison_files", []):
                continue
        elif previous["file"] != st.session_state.loaded_filename:
            continue
        identity = (previous["file"], previous["event"], previous["year"], previous.get("month"), previous["action"])
        if identity in displayed:
            continue
        displayed.add(identity)
        month = previous.get("month")
        date = f"{previous['year']}-{month:02}" if month is not None else str(previous["year"])
        source = previous.get("source_account", "designated purchase account")
        message = (f"{previous['file']} · {previous['event']} ({date}) · {source} · purchase ${previous['cost']:,.2f}, "
                   f"available ${previous['available']:,.2f}, gap ${previous['gap']:,.2f}.")
        if previous["action"] == "stopped":
            st.error(f"Analysis stopped · {message}")
        else:
            st.warning(f"Purchase decision · {previous['action']} · {message}")
    pending = st.session_state.get("purchase_pending")
    if pending is None:
        return
    if st.session_state.draft_dirty and pending.analysis != "comparison":
        st.info("Apply the edited draft to refresh its purchase funding decision.")
        return
    decision = prompt_for_purchase(pending)
    if decision is None:
        return
    action, changed = decision
    st.session_state.pop("purchase_pending")
    st.session_state.purchase_history.append({
        "analysis": pending.analysis,
        "file": pending.settings["file"] if pending.analysis == "comparison" else st.session_state.loaded_filename,
        "event": pending.event_name, "year": pending.year, "month": pending.month,
        "source_account": pending.source_account,
        "cost": pending.cost, "available": pending.available, "gap": pending.gap, "action": action,
    })
    if action == "stopped":
        if pending.analysis == "comparison":
            st.session_state.comparison_results = []
        else:
            st.session_state[pending.analysis] = None
        st.rerun()
    if pending.analysis == "comparison":
        st.session_state.comparison_drafts[pending.settings["file"]] = changed
        st.session_state.comparison_revisions[pending.settings["file"]] = pending.settings["revision"]
        _compare_files(pending.settings["filenames"])
    else:
        content = scenario_to_yaml(changed)
        _activate_scenario(changed, content, sync_editor_widget=True)
        if pending.analysis == "mc_result":
            _run_mc(changed, MonteCarloConfig.model_validate(pending.settings), pending.seed)
        elif pending.analysis == "simulation_result":
            _run_applied_simulation(changed)
        else:
            st.session_state.purchase_retry = {"analysis": pending.analysis, "settings": pending.settings}
    st.rerun()


def sidebar():
    """Render the sidebar."""
    st.sidebar.title("FutureBucks")
    st.sidebar.caption("Life-Event Financial Simulator")

    st.sidebar.divider()

    # Load sample scenarios button
    if st.sidebar.button("Load Sample Scenarios", width="stretch"):
        copied = copy_samples_to_scenarios()
        if copied:
            st.sidebar.success(f"Copied {len(copied)} sample scenarios")
        else:
            st.sidebar.info("No new samples to copy")
        st.rerun()

    # Scenario selector
    scenarios = list_scenarios()

    if not scenarios:
        st.sidebar.warning("No scenarios found. Click 'Load Sample Scenarios' to get started.")
        sample_scenarios = list_sample_scenarios()
        if sample_scenarios:
            st.sidebar.caption(f"{len(sample_scenarios)} sample scenarios available")
        return

    st.sidebar.subheader("Select Scenario")
    selected = st.sidebar.selectbox(
        "Scenario file",
        scenarios,
        label_visibility="collapsed",
        key="scenario_file",
    )
    if selected in st.session_state.comparison_drafts:
        st.sidebar.caption("This file has a comparison draft. Load it to review or save the purchase decision.")
        if st.sidebar.button("Discard comparison draft"):
            st.session_state.comparison_drafts.pop(selected)
            st.session_state.comparison_revisions.pop(selected, None)
            st.session_state.comparison_results = []
            st.session_state.purchase_history = [entry for entry in st.session_state.purchase_history
                if entry["file"] != selected or entry["analysis"] != "comparison"]
            st.rerun()

    unsaved = st.session_state.loaded_filename and st.session_state.get("yaml_editor") != st.session_state.saved_yaml
    can_load = not unsaved or st.sidebar.checkbox(
        "Discard unsaved changes on load", key=f"discard-{selected}-{st.session_state.active_scenario_fingerprint}"
    )
    if st.sidebar.button("Load Scenario", width="stretch", disabled=not can_load):
        try:
            scenario, saved_content = load_scenario_document(selected)
            scenario = st.session_state.comparison_drafts.get(selected, scenario)
            yaml_content = scenario_to_yaml(scenario) if selected in st.session_state.comparison_drafts else saved_content
            _activate_scenario(
                scenario,
                yaml_content,
                sync_editor_widget=True,
            )
            st.session_state.loaded_filename = selected
            st.session_state.saved_yaml = saved_content
            st.session_state.loaded_revision = st.session_state.comparison_revisions.get(
                selected, hashlib.sha256(saved_content.encode()).hexdigest()
            )
            st.session_state.purchase_history = [
                entry for entry in st.session_state.purchase_history
                if entry["analysis"] == "comparison" and entry["file"] in st.session_state.comparison_drafts
            ]
            if selected in st.session_state.comparison_drafts:
                comparison_history = [entry for entry in st.session_state.purchase_history if entry["file"] == selected]
                st.session_state.purchase_history.extend(
                    {**entry, "analysis": "simulation_result"} for entry in comparison_history
                )
            st.session_state.pop("purchase_pending", None)
            _run_applied_simulation(scenario)

            st.sidebar.success(f"Loaded: {scenario.name}")
        except Exception as e:
            st.sidebar.error(f"Error loading scenario: {e}")

    st.sidebar.divider()

    # Scenario comparison
    st.sidebar.subheader("Compare Scenarios")
    comparison_scenarios = st.sidebar.multiselect(
        "Select scenarios to compare",
        scenarios,
        label_visibility="collapsed",
        key="comparison_files",
    )

    if comparison_scenarios != st.session_state.comparison_selection:
        st.session_state.comparison_results = []
    pending = st.session_state.get("purchase_pending")
    if pending and pending.analysis == "comparison" and pending.settings["filenames"] != comparison_scenarios:
        st.session_state.pop("purchase_pending")
    if st.sidebar.button("Compare", disabled=len(comparison_scenarios) < 2, width="stretch"):
        _compare_files(comparison_scenarios)

    st.sidebar.divider()

    # Monte Carlo settings
    st.sidebar.subheader("Monte Carlo")
    if "pending_mc_controls" in st.session_state:
        enabled, count = st.session_state.pop("pending_mc_controls")
        st.session_state.mc_enabled = enabled
        st.session_state.mc_num_sims = count
        st.session_state.mc_toggle = enabled
        st.session_state.mc_paths = count
    previous_mc_enabled = st.session_state.mc_enabled
    st.session_state.setdefault("mc_toggle", previous_mc_enabled)
    mc_enabled = st.sidebar.toggle("Enable Monte Carlo", key="mc_toggle", help="Run sampled paths on the applied scenario")
    st.session_state.mc_enabled = mc_enabled
    if mc_enabled != previous_mc_enabled:
        st.session_state.mc_result = None
        st.session_state.mc_scenario_fingerprint = None

    if st.session_state.mc_enabled:
        previous_num_sims = st.session_state.mc_num_sims
        st.session_state.setdefault("mc_paths", previous_num_sims)
        mc_num_sims = st.sidebar.number_input(
            "Number of simulations", min_value=10, max_value=100000,
            step=10, key="mc_paths",
            help="Detailed analysis mode uses 10,000 paths. Larger runs take longer.",
        )
        st.session_state.mc_num_sims = mc_num_sims
        if mc_num_sims != previous_num_sims:
            st.session_state.mc_result = None
            st.session_state.mc_scenario_fingerprint = None

        loaded_scenario = st.session_state.loaded_scenario
        if loaded_scenario is not None:
            mc_policy = loaded_scenario.monte_carlo
            policy_notes = []
            if mc_policy.seed is not None:
                policy_notes.append(f"reproducible seed {mc_policy.seed}")
            if mc_policy.detailed_analysis_mode:
                policy_notes.append("detailed mode (10,000 paths)")
            if policy_notes:
                st.sidebar.caption(
                    "Scenario MC policy: " + ", ".join(policy_notes) + "."
                )
            if st.sidebar.button("Run Monte Carlo", disabled=st.session_state.draft_dirty, width="stretch"):
                config = _sidebar_monte_carlo_config(loaded_scenario, mc_num_sims)
                try:
                    _run_mc(loaded_scenario, config)
                except (ValueError, ArithmeticError) as exc:
                    st.sidebar.error(f"Monte Carlo failed: {exc}")

    st.sidebar.divider()

    # Info
    st.sidebar.caption(
        "**Note:** This tool is for planning purposes only and should not be "
        "considered financial or tax advice. Consult a professional for "
        "personalized guidance."
    )


_MONETARY_FIELDS = (
    "gross_income", "federal_tax", "state_tax", "fica_tax", "capital_gains_tax",
    "total_tax", "net_income", "total_expenses", "savings", "assets_sold",
    "shortfall_debt", "new_shortfall_debt", "debt_repaid", "net_worth",
    "accessible_net_worth", "post_tax_accessible_net_worth", "fire_net_worth",
    "primary_residence_equity",
)


def _can_show_start_year_dollars(result: SimulationResult) -> bool:
    cumulative_tax = 0.0
    for snap in result.snapshots:
        factor = snap.price_index
        if not math.isfinite(factor) or factor <= 0:
            return False
        cumulative_tax += snap.total_tax / factor
        if not math.isfinite(cumulative_tax):
            return False
        if factor < 1:
            amounts = [getattr(snap, key) for key in _MONETARY_FIELDS]
            amounts.extend(snap.assets.values())
            if snap.ledger:
                ledger = snap.ledger
                amounts.extend((ledger.opening_net_worth, ledger.income, ledger.investment_growth,
                                ledger.event_asset_change, ledger.spending, ledger.taxes, ledger.closing_net_worth,
                                ledger.loan_principal_repaid, ledger.loan_interest_paid))
                for items in (ledger.income_by_source, ledger.contributions_by_account,
                              ledger.withdrawals_by_account, ledger.required_distributions):
                    amounts.extend(items.values())
                for loan in snap.loan_activity.values():
                    amounts.extend(loan.model_dump().values())
            if not math.isfinite(max(map(abs, amounts)) / factor):
                return False
    return True


def _display_result(result: SimulationResult, in_start_year_dollars: bool) -> SimulationResult:
    """Translate annual balances and flows; add annual real taxes for the cumulative figure."""
    if not in_start_year_dollars:
        return result
    snapshots = []
    cumulative_taxes = 0.0
    for snap in result.snapshots:
        factor = snap.price_index
        values = {key: getattr(snap, key) / factor for key in _MONETARY_FIELDS}
        cumulative_taxes += values["total_tax"]
        values["cumulative_taxes_paid"] = cumulative_taxes
        values["assets"] = {name: balance / factor for name, balance in snap.assets.items()}
        snapshots.append(snap.model_copy(update=values))
    return result.model_copy(update={"snapshots": snapshots})


def _show_yearly_details(raw: SimulationResult, display: SimulationResult, units: str, real: bool) -> None:
    with st.expander("View yearly details and reconcile a year"):
        st.caption(f"Annual values in {units}.")
        data = [{
            "Year": s.year, "Primary age": s.age, "Gross cash inflow": s.gross_income,
            "Income and payroll taxes": s.federal_tax + s.state_tax + s.fica_tax,
            "Asset sales and withdrawals": s.assets_sold, "Sale / withdrawal tax": s.capital_gains_tax,
            "Total tax": s.total_tax, "Expenses": s.total_expenses, "Savings": s.savings,
            "New shortfall": s.new_shortfall_debt, "Shortfall repaid": s.debt_repaid,
            "Carried shortfall": s.shortfall_debt, "Net worth": s.net_worth,
        } for s in display.snapshots]
        st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)
        year = st.selectbox("Year to reconcile", [s.year for s in raw.snapshots])
        snap = next(s for s in raw.snapshots if s.year == year)
        ledger = snap.ledger
        if ledger is None:
            st.info("Run the projection again to generate its annual ledger.")
            return
        factor = snap.price_index if real else 1.0
        st.caption(f"Policy year {ledger.policy_year} · {ledger.filing_status} · "
                   + ("projected policy" if ledger.policy_projected else "base-year policy"))
        bridge = {
            "Opening net worth": ledger.opening_net_worth, "Income": ledger.income,
            "Investment growth": ledger.investment_growth, "Asset changes from events": ledger.event_asset_change,
            "Spending": -ledger.spending, "Taxes": -ledger.taxes, "Closing net worth": ledger.closing_net_worth,
        }
        st.dataframe(pd.DataFrame([{"Reconciliation": label, "Amount ($)": value / factor}
            for label, value in bridge.items()]), width="stretch", hide_index=True)
        if real:
            st.caption(f"All entries in the reconciliation, including the opening balance, use the {year} price index.")
        details = []
        for kind, values in (("Income", ledger.income_by_source), ("Contribution", ledger.contributions_by_account),
                             ("Withdrawal", ledger.withdrawals_by_account), ("Required distribution", ledger.required_distributions)):
            details.extend({"Type": kind, "Source or account": name, "Amount ($)": amount / factor}
                           for name, amount in values.items() if amount)
        for kind, value in (("Loan principal repaid", ledger.loan_principal_repaid), ("Loan interest paid", ledger.loan_interest_paid)):
            if value:
                details.append({"Type": kind, "Source or account": "Household", "Amount ($)": value / factor})
        if details:
            st.dataframe(pd.DataFrame(details), width="stretch", hide_index=True)
        if snap.loan_activity:
            st.dataframe(pd.DataFrame([{"Loan": name, **{field.replace("_", " ").title(): value / factor
                for field, value in loan.model_dump().items()}} for name, loan in snap.loan_activity.items()]),
                width="stretch", hide_index=True)
        if ledger.skipped_purchases:
            st.warning("Purchases skipped: " + ", ".join(ledger.skipped_purchases))


def tab_results(result: SimulationResult):
    """Render the single scenario results tab."""
    scenario = st.session_state.loaded_scenario

    raw_result = result
    findings = [
        finding for snap in result.snapshots if snap.ledger
        for finding in snap.ledger.purchase_findings
    ]
    if findings:
        st.subheader("Purchase funding findings")
        for finding in findings:
            source = scenario.life_events[finding.event_index].details.get("source_asset", "Taxable Brokerage")
            message = (f"{finding.event_name} · {finding.year}-{finding.month:02} · "
                       f"cost ${finding.cost:,.2f}, cash available from {source} ${finding.available:,.2f}, "
                       f"funding gap ${finding.gap:,.2f}")
            if finding.action == "financed":
                ending = result.snapshots[-1].liabilities.get(finding.loan_name, 0.0)
                st.warning(f"Financed · {message}. {finding.loan_name} ends the projection at ${ending:,.2f}.")
            else:
                st.warning(f"Purchase skipped · {message}.")
    real_available = _can_show_start_year_dollars(result)
    basis = st.radio(
        "Results dollar basis", ["Nominal dollars", "Start-year dollars"] if real_available else ["Nominal dollars"],
        horizontal=True, help="Start-year dollars use this scenario’s cumulative general inflation.",
    )
    real = basis == "Start-year dollars"
    units = f"{scenario.start_year} dollars" if real else "nominal dollars"
    if not real_available:
        st.caption("The modeled price index cannot produce finite start-year amounts across this projection. Showing nominal dollars.")
    result = _display_result(result, real)
    last_snapshot = result.snapshots[-1]
    opening_net_worth = _configured_opening_net_worth(scenario)
    with st.expander("Planning assumptions"):
        assumptions = scenario.assumptions
        st.write(
            f"Starting filing status: {assumptions.filing_status.replace('_', ' ')}. "
            f"Tax policy: {assumptions.policy_calendar.replace('_', ' ')}. "
            f"Required distributions: {'enabled' if assumptions.required_distributions else 'disabled'}. "
            f"Assumed tax rate on pre-tax retirement withdrawals: {assumptions.retirement_withdrawal_tax_rate:.1%}."
        )
        st.write(
            f"General annual inflation: {assumptions.get_inflation_rate('general').mean:.1%}. "
            f"FIRE expense basis: {assumptions.fire_expense_basis}. "
            f"Cash reserve target: {assumptions.cash_buffer_months:g} months of expenses."
        )
        if assumptions.spouse_name:
            st.caption(f"The survivor filing rule uses {assumptions.spouse_name} as the spouse.")

    # Life Events Timeline - Prominent display at top
    if scenario.life_events:
        st.subheader("Life Events Timeline")

        # Sort events by year
        sorted_events = sorted((e for e in scenario.life_events if e.probability > 0), key=lambda e: (e.year, e.month))

        # Create a timeline table
        events_data = []
        event_icons = {
            "income_change": "💼",
            "expense_change": "💰",
            "windfall": "🎉",
            "asset_purchase": "🏠",
            "child": "👶",
            "retirement": "🏖️",
        }

        for event in sorted_events:
            age = event.year - scenario.person.birth_year
            icon = event_icons.get(event.type, "📌")
            events_data.append({
                "Year": event.year,
                "Primary person age": age,
                "Event": f"{icon} {event.name}",
                "Type": event.type.replace("_", " ").title(),
            })

        st.dataframe(
            pd.DataFrame(events_data),
            width="stretch",
            hide_index=True,
            height=min(400, len(events_data) * 35 + 38),
        )

        st.divider()

    # Key Milestones
    st.subheader("Key Milestones")
    st.caption(
        f"Dollar amounts use {units}. Ages shown without a "
        "person's name are the primary person's age."
    )

    # FIRE is a screening milestone. It is deliberately presented separately
    # from the through-horizon cash-flow check below.
    fire_year = result.milestones.get("fire_number")
    target_fire_age = scenario.person.retirement_age
    target_fire_year = scenario.person.birth_year + target_fire_age
    projection_end_age = last_snapshot.age
    projection_end_year = last_snapshot.year
    household_lifetime_year, endpoint_members = _household_lifetime_endpoint(scenario)

    reference_year = fire_year or min(target_fire_year, projection_end_year)
    reference_snapshot = next(
        (snapshot for snapshot in result.snapshots if snapshot.year >= reference_year),
        last_snapshot,
    )
    investable_capital, retained_home_equity = _asset_capital_breakdown(
        scenario, reference_snapshot
    )
    fire_expense_basis, reference_fire_expenses = _fire_display_expenses(
        scenario,
        raw_result,
        raw_result.snapshots[reference_snapshot.year - scenario.start_year],
    )
    if real:
        reference_fire_expenses /= reference_snapshot.price_index
    fire_capital_target = reference_fire_expenses * 25

    if fire_year and fire_year <= target_fire_year:
        fire_age = fire_year - scenario.person.birth_year
        st.success(
            f"**FIRE screen passes by the primary person's target age:** "
            f"{fire_year} (primary age {fire_age})."
        )
    elif fire_year:
        fire_age = fire_year - scenario.person.birth_year
        st.warning(
            f"**FIRE screen first passes after the primary person's target age:** "
            f"{fire_year} (primary age {fire_age}), "
            f"{fire_age - target_fire_age} years later."
        )
    else:
        st.error(
            f"**FIRE screen does not pass through {projection_end_year}** "
            f"(primary age {projection_end_age})."
        )

    st.caption(
        "The FIRE screen is a capital-and-expense checkpoint. Passing it is not a "
        "guarantee of retirement success or lifetime solvency."
    )

    outstanding_shortfall = getattr(last_snapshot, "shortfall_debt", 0.0)
    reaches_household_lifetime = projection_end_year >= household_lifetime_year
    if not reaches_household_lifetime:
        endpoint_label = ", ".join(endpoint_members)
        year_gap = household_lifetime_year - projection_end_year
        st.warning(
            f"**Lifetime funding is not assessed.** The projection ends in "
            f"{projection_end_year}, {year_gap} years before the latest configured "
            f"household lifetime endpoint in {household_lifetime_year} "
            f"({endpoint_label})."
        )
    if not result.lifetime_solvency:
        peak_shortfall = max(
            getattr(snapshot, "shortfall_debt", 0.0)
            for snapshot in result.snapshots
        )
        first_shortfall = next(s for s in result.snapshots if s.new_shortfall_debt > 0)
        st.error(
            f"**First unfunded spending in {first_shortfall.year}: {format_currency(first_shortfall.new_shortfall_debt)}.** "
            f"Peak carried shortfall: {format_currency(peak_shortfall)}. "
            f"Ending shortfall at primary age {projection_end_age}: "
            f"{format_currency(outstanding_shortfall)}."
        )
    else:
        st.info(
            f"**No modeled shortfall in any projected year:** "
            f"projection runs through primary age {projection_end_age}."
        )
    st.caption(
        "This through-horizon check reflects only the configured cash flows and model "
        "assumptions; it is not a promise that the household will remain solvent."
    )

    with st.expander("FIRE Screening Inputs and Projection Horizon", expanded=True):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Primary target retirement age", f"{target_fire_age}")
            st.caption(f"Year {target_fire_year}")

        with col2:
            st.metric("Projection end (primary age)", f"{projection_end_age}")
            st.caption(f"Year {projection_end_year}")

        with col3:
            st.metric("Latest household lifetime year", f"{household_lifetime_year}")
            st.caption(", ".join(endpoint_members))

        with col4:
            household_size = 1 + len(getattr(scenario, "household_members", []))
            st.metric("Household members modeled", f"{household_size}")
            st.caption("People explicitly configured")

        st.divider()
        capital_col1, capital_col2, capital_col3, capital_col4 = st.columns(4)
        with capital_col1:
            st.metric(
                f"Screen expense basis in {scenario.start_year}",
                format_currency(fire_expense_basis) if fire_expense_basis is not None else "Unavailable",
            )
        with capital_col2:
            st.metric(
                f"25× screen target in {reference_snapshot.year} ({units})",
                format_currency(fire_capital_target),
            )
        with capital_col3:
            st.metric(
                f"Estimated post-tax FIRE capital in {reference_snapshot.year} ({units})",
                format_currency(investable_capital),
            )
        with capital_col4:
            st.metric(
                f"Estimated post-tax bridge capital in {reference_snapshot.year} ({units})",
                format_currency(reference_snapshot.post_tax_accessible_net_worth),
            )

        if any(getattr(asset, "is_primary_residence", False) for asset in scenario.assets):
            st.metric(
                f"Retained primary-home equity in {reference_snapshot.year} ({units}, excluded from FIRE)",
                format_currency(retained_home_equity),
            )

    # Major milestones in columns
    milestone_cols = st.columns(4)

    key_milestones = [
        ("net_worth_1m", "$1M"),
        ("net_worth_2m", "$2M"),
        ("net_worth_5m", "$5M"),
        ("net_worth_10m", "$10M"),
        ("net_worth_20m", "$20M"),
        ("net_worth_50m", "$50M"),
        ("net_worth_100m", "$100M"),
    ]

    # Filter to only show relevant milestones (achieved or within reach)
    relevant_milestones: list[tuple[str, int | None, int | None, bool]] = []
    for key, label in key_milestones:
        year = result.milestones.get(key)
        if year:
            age = year - scenario.person.birth_year
            relevant_milestones.append((label, year, age, True))
        elif last_snapshot.net_worth >= float(label.replace("$", "").replace("M", "")) * 500_000:
            # Show if we're at least halfway there
            relevant_milestones.append((label, None, None, False))

    # Display up to 4 key milestones
    for i, (label, year, age, achieved) in enumerate(relevant_milestones[:4]):
        with milestone_cols[i]:
            if achieved:
                st.metric(label, f"{year}", f"Primary age {age}")
            else:
                st.metric(label, "Not reached", "")

    st.divider()

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            f"Configured opening net worth ({scenario.start_year})",
            format_currency(opening_net_worth),
        )
    with col2:
        st.metric(
            f"Horizon household net worth ({units})",
            format_currency(last_snapshot.net_worth),
        )
        st.caption(f"{last_snapshot.year}, primary age {last_snapshot.age}")
    with col3:
        growth = last_snapshot.net_worth - opening_net_worth
        st.metric(
            f"Change in net worth ({units})",
            format_currency(growth),
        )
    with col4:
        st.metric(
            f"Cumulative modeled taxes ({units})",
            format_currency(last_snapshot.cumulative_taxes_paid),
        )

    st.divider()

    # Charts
    st.caption(f"Charts use {units}. Net-worth milestone thresholds are evaluated in nominal dollars.")
    st.plotly_chart(net_worth_chart(result, life_events=[e for e in scenario.life_events if e.probability > 0], show_milestones=not real), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(income_expenses_chart(result), use_container_width=True)

    with col2:
        st.plotly_chart(asset_allocation_chart(result), use_container_width=True)

    st.plotly_chart(tax_breakdown_chart(result), use_container_width=True)

    st.divider()

    # All Milestones Table
    with st.expander("View All Milestones"):
        milestone_data = []
        all_milestone_labels = {
            "net_worth_100k": "Net Worth $100K",
            "net_worth_500k": "Net Worth $500K",
            "net_worth_1m": "Net Worth $1M",
            "net_worth_2m": "Net Worth $2M",
            "net_worth_3m": "Net Worth $3M",
            "net_worth_5m": "Net Worth $5M",
            "net_worth_10m": "Net Worth $10M",
            "net_worth_20m": "Net Worth $20M",
            "net_worth_50m": "Net Worth $50M",
            "net_worth_100m": "Net Worth $100M",
            "fire_number": "FIRE screen (bridge + 4% rule)",
            "retirement_ready": "25× capital screen",
        }

        for key, label in all_milestone_labels.items():
            year = result.milestones.get(key)
            if year:
                age = year - scenario.person.birth_year
                milestone_data.append({
                    "Milestone": label,
                    "Year": str(year),
                    "Primary person age": str(age),
                    "Status": "First passes",
                })
            else:
                milestone_data.append({
                    "Milestone": label,
                    "Year": "-",
                    "Primary person age": "-",
                    "Status": "Does not pass",
                })

        st.dataframe(
            pd.DataFrame(milestone_data),
            width="stretch",
            hide_index=True,
        )

    _show_yearly_details(raw_result, result, units, real)


def _apply_and_run(scenario: Scenario, content: str) -> None:
    if st.session_state.active_scenario_fingerprint != scenario_fingerprint(scenario):
        st.session_state.purchase_history = []
    _activate_scenario(scenario, content, sync_editor_widget=False)
    _run_applied_simulation(scenario)


def _guided_editor(scenario: Scenario) -> None:
    with st.expander("Guided inputs"):
        st.caption("Edit a household retirement age, annual income, account balance, or annual spending. Applying a guided change regenerates the YAML from the validated values.")
        sections = {
            "Retirement age": ("person", "retirement_age"),
            "Income": ("income_sources", "amount"),
            "Account": ("assets", "balance"),
            "Spending": ("expenses", "amount"),
        }
        section = st.selectbox("Input to change", list(sections))
        field, amount_key = sections[section]
        people = [scenario.person, *scenario.household_members]
        entries = people if field == "person" else getattr(scenario, field)
        labels = [entry.name for entry in entries]
        index = st.selectbox(
            "Household member" if field == "person" else section + " item",
            range(len(entries) if field == "person" else len(entries) + 1),
            format_func=lambda i: labels[i] if i < len(labels) else "Add new",
        )
        existing = index < len(entries)
        token = (st.session_state.active_scenario_fingerprint, section, index)
        with st.form(f"guided-{token}"):
            if not existing:
                new_name = st.text_input("New item name")
                if field in {"income_sources", "assets"}:
                    owner = st.selectbox("Owner", [person.name for person in people])
                if field == "assets":
                    account_type = st.selectbox("Account type", ["taxable", "401k", "roth_ira", "traditional_ira", "hsa", "real_estate", "other"])
            old_value = getattr(entries[index], amount_key) if existing else 0.0
            if field == "person":
                value = st.number_input("Retirement age", min_value=0, value=int(old_value), step=1)
            else:
                value = st.number_input(
                    {"income_sources": "Annual income ($)", "expenses": "Annual spending ($)", "assets": "Account balance ($)"}[field],
                    min_value=0.0, value=float(old_value), step=100.0,
                )
            submit = st.form_submit_button("Apply guided change", disabled=st.session_state.draft_dirty)
        if submit:
            data = scenario.model_dump(exclude_unset=True)
            if field == "person":
                person = data["person"] if index == 0 else data["household_members"][index - 1]
                person[amount_key] = value
            elif existing:
                data[field][index][amount_key] = value
            else:
                if not new_name.strip():
                    st.error("Enter a name for the new item.")
                    return
                item = {"name": new_name.strip(), amount_key: value}
                if field in {"income_sources", "assets"}:
                    item["owner"] = owner
                if field == "assets":
                    item["type"] = account_type
                data.setdefault(field, []).append(item)
            try:
                changed = Scenario.model_validate(data)
                content = scenario_to_yaml(changed)
                st.session_state.pending_editor_yaml = content
                _apply_and_run(changed, content)
                st.rerun()
            except (ValueError, ArithmeticError) as exc:
                st.error(str(exc))


def tab_editor():
    """Apply a draft to all analyses, or persist it under its actual filename."""
    st.subheader("Scenario Editor")
    current = st.session_state.loaded_scenario
    if current is None:
        st.info("Load a scenario from the sidebar to edit it.")
        return

    filename = st.session_state.loaded_filename
    if filename:
        st.caption(f"Open file · {filename}")
    _guided_editor(current)
    content = st.text_area("Edit scenario YAML", height=500, key="yaml_editor")
    if st.session_state.draft_dirty:
        st.info("Draft changes are pending. Apply the draft to use it in every analysis.")
    elif content != st.session_state.saved_yaml:
        st.info("Applied to analyses. Save to keep these changes on disk.")

    if st.button("Apply and run", type="primary"):
        try:
            _apply_and_run(yaml_to_scenario(content), content)
            st.rerun()
        except (ValueError, ArithmeticError) as exc:
            st.error(f"Could not apply the draft: {exc}")

    overwrite = st.button("Save", disabled=not filename, help=f"Save to the open file, {filename}")
    new_name = st.text_input("New scenario filename", placeholder="retirement_alternative.yaml")
    save_as = st.button("Save As", disabled=not new_name.strip())
    if overwrite or save_as:
        try:
            scenario = yaml_to_scenario(content)
            if overwrite:
                _, current_content = load_scenario_document(filename)
                if hashlib.sha256(current_content.encode()).hexdigest() != st.session_state.loaded_revision:
                    raise ValueError(f"{filename} changed on disk. Use Save As to keep this draft, or reload the file.")
            _apply_and_run(scenario, content)
            dest = new_name.strip() if save_as else filename
            path = save_scenario(scenario, dest, overwrite=overwrite, source_yaml=content)
            st.session_state.comparison_drafts.pop(path.name, None)
            st.session_state.comparison_revisions.pop(path.name, None)
            for prior in st.session_state.purchase_history:
                if prior["file"] == filename and prior["analysis"] != "comparison":
                    prior["file"] = path.name
            st.session_state.loaded_filename = path.name
            st.session_state.saved_yaml = content
            st.session_state.loaded_revision = hashlib.sha256(content.encode()).hexdigest()
            st.session_state.pending_selection = path.name
            st.session_state.comparison_results = []
            st.session_state.saved_notice = f"Saved {path.name}."
            st.rerun()
        except (OSError, ValueError, ArithmeticError) as exc:
            st.error(f"Could not save the scenario: {exc}")


def tab_comparison():
    """Render the scenario comparison tab."""
    st.subheader("Scenario Comparison")

    if not st.session_state.comparison_results:
        st.info("Select scenarios to compare in the sidebar.")
        return

    pairs = st.session_state.comparison_results
    labels = [f"{r.scenario_name} ({filename})" for filename, r in pairs]
    # The chart uses the result name for its legend. Keep the original models intact.
    chart_results = [
        result.model_copy(update={"scenario_name": label})
        for label, (_, result) in zip(labels, pairs, strict=True)
    ]
    st.plotly_chart(comparison_chart(chart_results), width="stretch")
    first = max(result.snapshots[0].year for _, result in pairs)
    last = min(result.snapshots[-1].year for _, result in pairs)
    if first > last:
        st.info("The scenarios have no overlapping projection years.")
        return
    year = st.selectbox("Common comparison year", range(first, last + 1), index=last - first)
    st.caption("Each balance is measured at the end of the selected calendar year in nominal dollars.")
    rows = []
    for label, (_, result) in zip(labels, pairs, strict=True):
        snap = next(s for s in result.snapshots if s.year == year)
        first_shortfall = next(
            (s.year for s in result.snapshots if s.year <= year and s.new_shortfall_debt > 0),
            None,
        )
        rows.append({
            "Scenario": label, "Year": year, "Primary age": snap.age,
            "Net worth ($)": snap.net_worth, "Post-tax FIRE capital ($)": snap.fire_net_worth,
            "Carried shortfall ($)": snap.shortfall_debt,
            "First shortfall through selected year": first_shortfall,
            "Projection ends": result.snapshots[-1].year,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.subheader("Milestone comparison")
    milestones = {
        "fire_number": "FIRE screen", "retirement_ready": "25× capital screen",
        "net_worth_1m": "$1M net worth", "net_worth_2m": "$2M net worth",
        "net_worth_5m": "$5M net worth", "net_worth_10m": "$10M net worth",
        "net_worth_20m": "$20M net worth", "net_worth_50m": "$50M net worth",
    }
    rows = []
    for key, name in milestones.items():
        row = {"Milestone": name}
        for label, (_, result) in zip(labels, pairs, strict=True):
            crossing = result.milestones.get(key)
            row[label] = str(crossing) if crossing is not None and crossing <= year else "Pending"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def tab_monte_carlo():
    """Render the Monte Carlo results tab."""
    st.subheader("Monte Carlo Analysis")

    scenario = st.session_state.loaded_scenario
    if scenario is None:
        st.info("Apply a scenario to run Monte Carlo.")
        return
    settings = _sidebar_monte_carlo_config(scenario, st.session_state.mc_num_sims)
    mc_result: MonteCarloResult | None = _current_analysis_result(
        "mc_result", scenario, settings=settings.model_dump(mode="json"),
    )
    if not mc_result:
        st.info("Run Monte Carlo from the sidebar for the applied scenario and selected settings.")
        return

    attempted = mc_result.num_simulations
    completed = mc_result.completed_paths
    end_year = scenario.start_year + scenario.simulation_years
    st.markdown(f"**{completed:,} of {attempted:,} paths completed the projection.**")
    st.metric(f"Paths funding the plan through {end_year}", f"{mc_result.lifetime_solvency_probability:.1%}",
              help="Denominator: all attempted paths. A path must fund required purchases and avoid any spending shortfall.")
    if mc_result.purchase_funding_failures:
        st.warning(f"Required purchases stopped {attempted - completed:,} paths ({(attempted - completed) / attempted:.1%}).")
        st.caption("Each stopped path appears once, at its first unfunded required purchase. Amounts summarize the paths stopped at that event.")
        st.dataframe([{
            "Year": failure.year, "First unfunded purchase": failure.event_name,
            "Paths": failure.path_count, "Share of all attempts": f"{failure.path_count / attempted:.1%}",
            "Median amount missing": format_currency(failure.median_funding_gap),
        } for failure in mc_result.purchase_funding_failures], hide_index=True)
        for finding in mc_result.purchase_funding_failures:
            if st.button(f"Review {finding.event_name} funding ({finding.year}-{finding.month:02})",
                         key=f"mc_purchase_{finding.event_index}"):
                _queue_purchase_decision(scenario, finding, analysis="mc_result",
                                         settings=settings.model_dump(mode="json"), affected_paths=finding.path_count,
                                         total_paths=attempted, seed=mc_result.seed)
    if mc_result.resolved_purchase_findings:
        st.subheader("Purchase funding decisions observed across all paths")
        st.dataframe([{
            "Year": finding.year, "Purchase": finding.event_name, "Decision": finding.action,
            "Paths": finding.path_count, "Share of all attempts": f"{finding.path_count / attempted:.1%}",
            "Required": format_currency(finding.required), "Median available": format_currency(finding.available),
            "Median funding gap": format_currency(finding.gap), "Loan": finding.loan_name or "—",
        } for finding in mc_result.resolved_purchase_findings], hide_index=True)
    st.caption(f"Random seed: {mc_result.seed}")
    if not completed:
        st.info("Every path stopped at a required purchase. Horizon wealth and milestone timing are unavailable.")
        return
    if mc_result.gap_loan_history:
        st.subheader("Gap loans across Monte Carlo paths")
        name = st.selectbox("Gap loan", sorted(mc_result.gap_loan_history))
        st.caption(
            f"Shares and mean dollar amounts use all {completed:,} completed paths, including paths "
            "that paid cash. New-loan medians use paths that borrowed that year. Outstanding-balance "
            "medians use paths still owing money at year end."
        )
        st.dataframe([{
            "Year": year.year, "New loans (paths)": year.originated_paths,
            "Median new loan": format_currency(year.median_new_principal) if year.median_new_principal is not None else "—",
            "Outstanding (paths)": year.paths_with_closing_balance,
            "Outstanding (%)": f"{year.share_with_closing_balance:.1%}",
            "Median outstanding balance": format_currency(year.median_balance_among_outstanding) if year.median_balance_among_outstanding is not None else "—",
            "Mean year-end balance": format_currency(year.mean_closing_balance),
            "Mean principal paid": format_currency(year.mean_principal_paid),
            "Mean interest paid": format_currency(year.mean_interest_paid),
        } for year in mc_result.gap_loan_history[name]], hide_index=True)
    st.caption(f"Wealth distributions, spending shortfalls and milestone probabilities below use the {completed:,} completed paths.")
    final_snapshot = mc_result.snapshots[-1]
    projection_end_age = final_snapshot.age
    projection_end_year = final_snapshot.year
    household_lifetime_year, endpoint_members = _household_lifetime_endpoint(scenario)
    st.caption(
        f"Net worth outcomes are nominal dollars at the projection horizon: "
        f"{projection_end_year}, primary age {projection_end_age}."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "10th percentile (nominal)",
            format_currency(final_snapshot.net_worth_p10),
            help="Pessimistic outcome - only 10% of simulations ended lower",
        )
    with col2:
        st.metric(
            "Median (nominal)",
            format_currency(final_snapshot.net_worth_p50),
            help="Middle outcome - half ended higher, half lower",
        )
    with col3:
        st.metric(
            "90th percentile (nominal)",
            format_currency(final_snapshot.net_worth_p90),
            help="Optimistic outcome - only 10% of simulations ended higher",
        )
    with col4:
        st.metric(
            "Mean ± std. dev. (nominal)",
            format_currency(final_snapshot.net_worth_mean),
            f"± {format_currency(final_snapshot.net_worth_stddev)}",
        )

    st.divider()

    st.subheader("Projection Horizon and Outcome Checks")
    target_fire_age = scenario.person.retirement_age
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Primary target retirement age", f"{target_fire_age}")
    with col2:
        st.metric("Projection end (primary age)", f"{projection_end_age}")
        st.caption(f"Year {projection_end_year}")
    with col3:
        st.metric("Latest household lifetime year", f"{household_lifetime_year}")
        st.caption(", ".join(endpoint_members))
    with col4:
        household_size = 1 + len(getattr(scenario, "household_members", []))
        st.metric("Household members modeled", f"{household_size}")

    if projection_end_year < household_lifetime_year:
        st.warning(
            f"The modeled horizon ends in {projection_end_year}. The latest household lifetime "
            f"endpoint is {household_lifetime_year} ({', '.join(endpoint_members)})."
        )
    st.subheader("Spending shortfalls")
    st.write(f"{mc_result.shortfall_paths:,} of {completed:,} completed paths had a spending shortfall.")
    if mc_result.shortfall_paths:
        st.metric("Median peak debt among affected paths", format_currency(mc_result.median_peak_shortfall_among_affected))
    with st.expander("Yearly shortfall frequency and severity"):
        st.dataframe([{
            "Year": point.year, "First shortfall (paths)": point.first_shortfall_paths,
            "Carrying debt (% of completed paths)": f"{point.probability_of_shortfall:.1%}",
            "Median debt among paths carrying debt": (
                format_currency(point.shortfall_debt_median_among_affected)
                if point.shortfall_debt_median_among_affected is not None else "—"
            ),
        } for point in mc_result.snapshots], hide_index=True)

    st.divider()
    st.subheader("Screening Milestone Probabilities")
    target_retirement_year = scenario.person.birth_year + scenario.person.retirement_age
    if scenario.start_year <= target_retirement_year <= projection_end_year:
        st.caption(f"Probabilities are measured by primary retirement age {scenario.person.retirement_age}.")
    else:
        st.caption(f"Retirement year {target_retirement_year} is outside the projection. Probabilities cover {scenario.start_year}–{projection_end_year}.")
    st.caption("Timing ranges use only completed paths that reached the milestone during the projection.")
    for prob in mc_result.milestone_probabilities:
        # Build milestone label
        if prob.milestone == "fire_number":
            label = "FIRE screen"
        else:
            label = prob.milestone.replace("_", " ").title()
            if prob.target_value:
                label = f"{label} (${prob.target_value / 1_000_000:.0f}M)"

        # Use probability_by_target as primary metric (by retirement age)
        display_prob = prob.probability_by_target if prob.probability_by_target is not None else prob.probability

        col1, col2 = st.columns([3, 1])
        with col1:
            # Show probability by retirement age
            if prob.target_age and prob.probability_by_target is not None:
                progress_text = (
                    f"{label} by primary age {prob.target_age}: "
                    f"**{display_prob:.0%}**"
                )
            else:
                progress_text = f"{label} during projection: **{display_prob:.0%}**"

            st.progress(display_prob, text=progress_text)

        with col2:
            # Show when it's likely achieved (range)
            if prob.p10_year and prob.p90_year:
                p10_age = prob.p10_year - scenario.person.birth_year
                p90_age = prob.p90_year - scenario.person.birth_year
                median_age = prob.median_year - scenario.person.birth_year if prob.median_year else None

                if p10_age == p90_age:
                    st.caption(f"Typically primary age {p10_age}")
                elif median_age:
                    st.caption(
                        f"Primary ages {p10_age}-{p90_age} (median {median_age})"
                    )
                else:
                    st.caption(f"Primary ages {p10_age}-{p90_age}")
            elif prob.probability == 0:
                st.caption("Not reached")
            else:
                st.caption("—")

    st.divider()

    # Fan Chart
    st.subheader("Net Worth Projections")
    st.caption("All charted dollar values are nominal.")
    st.plotly_chart(monte_carlo_fan_chart(mc_result), use_container_width=True)

    # Histogram and Milestone Chart side by side
    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(final_net_worth_histogram(mc_result), use_container_width=True)

    with col2:
        st.plotly_chart(milestone_probability_chart(mc_result), use_container_width=True)

    # Detailed timing table
    with st.expander("Milestone Timing Details"):
        timing_df = milestone_timing_table(mc_result, birth_year=scenario.person.birth_year)
        st.dataframe(timing_df, use_container_width=True, hide_index=True)


def tab_sensitivity():
    """Render the Sensitivity Analysis tab."""
    st.subheader("Sensitivity Analysis")

    if not st.session_state.loaded_scenario:
        st.info("Load a scenario from the sidebar to run sensitivity analysis.")
        return

    scenario = st.session_state.loaded_scenario

    retry = st.session_state.get("purchase_retry") or {}
    retry_analysis = retry.get("analysis")
    if retry_analysis in {"sensitivity_result", "what_if_result"}:
        st.session_state.pop("purchase_retry")
    if retry_analysis == "sensitivity_result":
        metric, pct, count = retry["settings"]
        st.session_state["tornado_metric"] = metric
        st.session_state["tornado_percent"] = round(100 * pct)
        st.session_state["tornado_top_n"] = count

    # Controls
    st.markdown("Analyze which variables have the most impact on your financial outcomes.")

    col1, col2, col3 = st.columns(3)

    with col1:
        target_metric = cast(TargetMetric, st.selectbox(
            "Target Metric",
            ["final_net_worth", "fire_year", "final_savings_rate"],
            format_func=lambda x: {
                "final_net_worth": "Horizon Net Worth (Nominal)",
                "fire_year": "FIRE Screen Year",
                "final_savings_rate": "Final Savings Rate",
            }.get(x, x),
            help="The metric to analyze sensitivity for", key="tornado_metric",
        ))

    with col2:
        variation_pct = st.slider(
            "Variation %",
            min_value=5,
            max_value=50,
            value=20, key="tornado_percent",
            step=5,
            help="How much to vary each parameter (e.g., ±20%)",
        ) / 100

    with col3:
        top_n = st.slider(
            "Top Variables",
            min_value=5,
            max_value=15,
            value=10, key="tornado_top_n",
            help="Number of top variables to show",
        )

    tornado_settings = (target_metric, variation_pct, top_n)

    # Run Tornado Analysis
    if st.button("Run Tornado Analysis", type="primary") or retry_analysis == "sensitivity_result":
        with st.spinner("Running sensitivity analysis... This may take a moment."):
            progress_bar = st.progress(0)

            def update_progress(completed, total):
                progress_bar.progress(completed / total)

            try:
                run_result = run_sensitivity_analysis(
                    scenario=scenario,
                    target_metric=target_metric,
                    variation_pct=variation_pct,
                    top_n=top_n,
                    progress_callback=update_progress,
                )
                _store_analysis_result("sensitivity_result", run_result, scenario, settings=tornado_settings)
                progress_bar.empty()
                st.success(
                    f"Showing {len(run_result.sensitivities)} ranked variables."
                )
            except UnderfundedPurchase as exc:
                _queue_purchase_decision(scenario, exc, analysis="sensitivity_result", settings=tornado_settings)
            except Exception as e:
                st.error(f"Error running analysis: {e}")

    # Display results
    result = cast(
        TornadoResult | None,
        _current_analysis_result("sensitivity_result", scenario, settings=tornado_settings),
    )
    if result:

        st.divider()

        # Summary
        col1, col2 = st.columns([2, 1])

        with col1:
            metric_label = {
                "final_net_worth": "horizon net worth (nominal)",
                "fire_year": "FIRE screen year",
                "final_savings_rate": "final savings rate",
            }.get(result.metric_name, result.metric_name.replace("_", " "))
            st.markdown(f"**Base {metric_label}:** ")
            if result.base_value is None:
                st.markdown(f"### {result.base_reason}")
            elif result.metric_name == "final_net_worth":
                st.markdown(f"### {format_currency(result.base_value)}")
            elif result.metric_name == "fire_year":
                st.markdown(f"### {int(result.base_value)}")
            else:
                st.markdown(f"### {result.base_value:.2%}")

        with col2:
            # Top impact variable
            if result.sensitivities:
                top_var = result.sensitivities[0]
                st.markdown("**Most Impactful Variable:**")
                st.markdown(f"**{top_var.variable_label}**")

        st.divider()

        if result.unranked:
            with st.expander(f"Unranked inputs ({len(result.unranked)})", expanded=not result.sensitivities):
                for item in result.unranked:
                    st.write(item.variable_label)
                    st.caption(item.reason)
                    for label, bound in (("Low", item.low), ("High", item.high)):
                        if bound is not None:
                            st.caption(f"{label}: {bound.value:g}" if bound.value is not None else f"{label}: {bound.reason}")
                            if bound.purchase_failure and st.button(
                                f"Review purchase for {label.lower()} {item.variable_label}",
                                key=f"tornado_purchase_{label}_{item.variable_label}",
                            ):
                                _queue_purchase_decision(scenario, bound.purchase_failure,
                                                         analysis="sensitivity_result", settings=tornado_settings)

        if result.sensitivities:
            # Tornado Chart
            st.subheader("Tornado Chart")
            st.caption("Shows how varying each input affects the outcome. Longer bars = more impact.")
            st.plotly_chart(tornado_chart(result), use_container_width=True)

            # Spider Chart
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Spider Chart")
                st.caption("Relative impact of each variable (normalized to 100%)")
                st.plotly_chart(
                    spider_chart(result.sensitivities, result.metric_name),
                    use_container_width=True,
                )

            with col2:
                st.subheader("Key Insights")
                st.markdown("**Top 5 Most Impactful Variables:**")

                for i, sens in enumerate(result.sensitivities[:5], 1):
                    # Determine direction
                    if sens.high_result > sens.low_result:
                        direction = "Higher values increase the outcome"
                    elif sens.high_result < sens.low_result:
                        direction = "Higher values decrease the outcome"
                    else:
                        direction = "Both settings have the same outcome"

                    if result.metric_name == "final_net_worth":
                        impact_str = format_currency(sens.impact)
                    elif result.metric_name == "fire_year":
                        impact_str = f"{sens.impact:.1f} years"
                    else:
                        impact_str = f"{sens.impact:.2%}"

                    st.markdown(f"{i}. **{sens.variable_label}**: {impact_str} spread")
                    st.caption(f"   {direction}")

            # Detailed Table
            with st.expander("View Detailed Results"):
                df = sensitivity_summary_table(result.sensitivities, result.metric_name)
                st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()

    # What-If Analysis Section
    st.subheader("What-If Analysis")
    st.caption("Explore how two variables interact by creating a heatmap of outcomes.")

    # Build dynamic variable list from the actual scenario
    available_vars = []

    # Add income sources with actual names and values
    for i, source in enumerate(scenario.income_sources):
        available_vars.append((
            f"income_sources[{i}].amount",
            f"Income: {source.name} (${source.amount:,.0f}/yr)",
        ))
        # Also add growth rate
        growth_rate = source.growth_rate.mean if hasattr(source.growth_rate, 'mean') else source.growth_rate
        available_vars.append((
            f"income_sources[{i}].growth_rate",
            f"Income Growth: {source.name} ({growth_rate:.1%}/yr)",
        ))

    # Add assets with actual names and values
    for i, asset in enumerate(scenario.assets):
        available_vars.append((
            f"assets[{i}].balance",
            f"Asset: {asset.name} (${asset.balance:,.0f})",
        ))
        exp_return = asset.expected_return.mean if hasattr(asset.expected_return, 'mean') else asset.expected_return
        available_vars.append((
            f"assets[{i}].expected_return",
            f"Return Rate: {asset.name} ({exp_return:.1%}/yr)",
        ))

    # Add expenses with actual names and values
    for i, expense in enumerate(scenario.expenses):
        available_vars.append((
            f"expenses[{i}].amount",
            f"Expense: {expense.name} (${expense.amount:,.0f}/yr)",
        ))

    # Add assumptions
    available_vars.append((
        "assumptions.state_tax_rate",
        f"State Tax Rate ({scenario_state_rate(scenario, scenario.start_year):.1%})",
    ))
    general_inflation = scenario.assumptions.get_inflation_rate("general").mean
    available_vars.append((
        "assumptions.inflation_rates.general",
        f"General Inflation Rate ({general_inflation:.1%}/yr)",
    ))

    # Add simulation config
    available_vars.append((
        "simulation_years",
        f"Projection Years ({scenario.simulation_years} years)",
    ))

    analyzer = SensitivityAnalyzer(scenario)
    paths = [path for path, _ in available_vars]
    if retry_analysis == "what_if_result":
        p1, lo1, hi1, n1, p2, lo2, hi2, n2, metric = retry["settings"]
        st.session_state.update({
            "matrix_x": paths.index(p1), "matrix_y": paths.index(p2),
            f"matrix_low_{p1}": lo1, f"matrix_high_{p1}": hi1, "var1_steps": n1,
            f"matrix_low_{p2}": lo2, f"matrix_high_{p2}": hi2, "var2_steps": n2,
            "what_if_metric": metric,
        })

    def axis_range(index, axis):
        path, label = available_vars[index]
        base = analyzer._resolve_path(path)[0][1]
        low, high = sorted((float(base * 0.5), float(base * 1.5))) if base else (0.0, 1.0)
        low = st.number_input(f"{label} Min", value=low, format="%.2f", key=f"matrix_low_{path}")
        high = st.number_input(f"{label} Max", value=high, format="%.2f", key=f"matrix_high_{path}")
        steps = st.slider("Steps", min_value=3, max_value=10, value=5, key=f"var{axis}_steps")
        return path, label, low, high, steps

    col1, col2 = st.columns(2)
    with col1:
        var1_idx = st.selectbox("Variable 1 (X-axis)", range(len(available_vars)),
                                format_func=lambda i: available_vars[i][1], key="matrix_x")
        var1_path, var1_label, var1_min, var1_max, var1_steps = axis_range(var1_idx, 1)
    with col2:
        other_indices = [i for i in range(len(available_vars)) if i != var1_idx]
        if st.session_state.get("matrix_y") not in other_indices:
            st.session_state["matrix_y"] = other_indices[0]
        var2_idx = st.selectbox("Variable 2 (Y-axis)", other_indices,
                                format_func=lambda i: available_vars[i][1], key="matrix_y")
        var2_path, var2_label, var2_min, var2_max, var2_steps = axis_range(var2_idx, 2)
    can_run_what_if = var1_min <= var1_max and var2_min <= var2_max
    if not can_run_what_if:
        st.warning("Each axis minimum must be at or below its maximum.")

    what_if_metric = cast(TargetMetric, st.selectbox(
        "What-If Target Metric",
        ["final_net_worth", "fire_year"],
        format_func=lambda x: {
            "final_net_worth": "Horizon Net Worth (Nominal)",
            "fire_year": "FIRE Screen Year",
        }.get(x, x),
        key="what_if_metric",
    ))

    matrix_settings = (var1_path, var1_min, var1_max, var1_steps,
                       var2_path, var2_min, var2_max, var2_steps, what_if_metric)

    if st.button("Run What-If Analysis", disabled=not can_run_what_if) or retry_analysis == "what_if_result":
        with st.spinner(f"Running what-if analysis ({var1_steps * var2_steps} simulations)..."):
            progress_bar = st.progress(0)

            def update_progress(completed, total):
                progress_bar.progress(completed / total)

            # Extract clean labels for axis (remove the current value in parentheses)
            # "Income: Primary Job ($120,000/yr)" -> "Income: Primary Job"
            def clean_label(label: str) -> str:
                if "(" in label:
                    return label.split("(")[0].strip()
                return label

            try:
                run_what_if_result = analyzer.run_what_if_matrix(
                    variable1_path=var1_path,
                    variable1_range=(var1_min, var1_max, var1_steps),
                    variable2_path=var2_path,
                    variable2_range=(var2_min, var2_max, var2_steps),
                    target_metric=what_if_metric,
                    progress_callback=update_progress,
                    variable1_label=clean_label(var1_label),
                    variable2_label=clean_label(var2_label),
                )
                _store_analysis_result(
                    "what_if_result", run_what_if_result, scenario, settings=matrix_settings
                )
                progress_bar.empty()
                st.success("What-if analysis complete!")
            except UnderfundedPurchase as exc:
                _queue_purchase_decision(scenario, exc, analysis="what_if_result", settings=matrix_settings)
            except Exception as e:
                st.error(f"Error: {e}")

    # Display what-if results
    what_if_result = cast(
        WhatIfMatrix | None,
        _current_analysis_result("what_if_result", scenario, settings=matrix_settings),
    )
    if what_if_result:

        st.plotly_chart(
            sensitivity_heatmap(what_if_result),
            use_container_width=True,
        )

        unavailable = [cell for cell in what_if_result.cells if cell.status != "computed"]
        if unavailable:
            with st.expander(f"Combinations without a numeric result ({len(unavailable)})", expanded=True):
                st.dataframe([{
                    what_if_result.variable1_label: cell.var1_value,
                    what_if_result.variable2_label: cell.var2_value,
                    "Outcome": cell.status, "Reason": cell.reason,
                } for cell in unavailable], hide_index=True)
                blocked_cells = [cell for cell in unavailable if cell.purchase_failure]
                if blocked_cells:
                    selected = st.selectbox("Choose a blocked combination", blocked_cells,
                        format_func=lambda cell: f"{what_if_result.variable1_label} {cell.var1_value:g} · "
                                                 f"{what_if_result.variable2_label} {cell.var2_value:g} · "
                                                 f"{cell.purchase_failure.event_name}")
                    if st.button("Review purchase funding for this combination"):
                        _queue_purchase_decision(scenario, selected.purchase_failure,
                                                 analysis="what_if_result", settings=matrix_settings)

        st.caption(
            f"Heatmap shows {what_if_result.metric_name.replace('_', ' ').title()} "
            f"for different combinations of {what_if_result.variable1_label} and {what_if_result.variable2_label}. "
            f"Green = better outcomes, Red = worse outcomes. Dollar outputs are nominal; "
            "a FIRE year is only the first year the screening rule passes."
        )


def main():
    """Main application entry point."""
    _enforce_local_only_bind()
    init_session_state()
    if "pending_editor_yaml" in st.session_state:
        st.session_state.yaml_editor = st.session_state.pop("pending_editor_yaml")
    if "pending_selection" in st.session_state:
        st.session_state.scenario_file = st.session_state.pop("pending_selection")
    _invalidate_changed_editor()
    sidebar()

    # Main content area
    if st.session_state.loaded_scenario:
        st.title(st.session_state.loaded_scenario.name)
        st.caption(st.session_state.loaded_scenario.description)
    else:
        st.title("FutureBucks")
        st.caption("Life-event-driven financial simulation tool")

    _purchase_decisions()

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Results", "Monte Carlo", "Sensitivity", "Editor", "Comparison"])

    with tab1:
        simulation_result = _current_analysis_result(
            "simulation_result",
            st.session_state.loaded_scenario,
        )
        if simulation_result:
            tab_results(simulation_result)
        else:
            st.info("Load and run the current scenario inputs to see results.")

    with tab2:
        tab_monte_carlo()

    with tab3:
        if st.session_state.draft_dirty:
            st.info("Apply the draft in the editor to run sensitivity analysis.")
        else:
            tab_sensitivity()

    with tab4:
        if "saved_notice" in st.session_state:
            st.success(st.session_state.pop("saved_notice"))
        tab_editor()

    with tab5:
        tab_comparison()


if __name__ == "__main__":
    main()
