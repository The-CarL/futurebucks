"""Streamlit application for FutureBucks financial simulation."""

import hashlib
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
    load_scenario,
    save_scenario,
    copy_samples_to_scenarios,
    scenario_to_yaml,
    yaml_to_scenario,
)
from futurebucks.simulation import run_simulation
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
    fingerprint = scenario_fingerprint(scenario)
    if target.get("active_scenario_fingerprint") != fingerprint:
        clear_analysis_state(target)

    target["loaded_scenario"] = scenario
    target["active_scenario_fingerprint"] = fingerprint
    target["yaml_editor_content"] = yaml_content
    if sync_editor_widget:
        # Sidebar actions execute before the editor widget is instantiated.
        target["yaml_editor"] = yaml_content
    return fingerprint


def _store_analysis_result(
    result_key: str,
    result: Any,
    scenario: Scenario,
    state: Any | None = None,
) -> None:
    """Bind an analysis result to the exact scenario inputs that produced it."""
    target = st.session_state if state is None else state
    target[result_key] = result
    target[ANALYSIS_FINGERPRINT_KEYS[result_key]] = scenario_fingerprint(scenario)


def _current_analysis_result(
    result_key: str,
    scenario: Scenario | None,
    state: Any | None = None,
) -> Any | None:
    """Return a result only when it belongs to the exact current scenario."""
    if scenario is None:
        return None
    target = st.session_state if state is None else state
    result = target.get(result_key)
    expected = scenario_fingerprint(scenario)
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
        return True
    return False


def _asset_capital_breakdown(scenario: Scenario, snapshot: Any) -> tuple[float, float]:
    """Return investable FIRE capital and separately retained primary-home equity."""
    retained_home = 0.0
    for asset in scenario.assets:
        balance = snapshot.assets.get(asset.name, 0.0)
        if getattr(asset, "is_primary_residence", False):
            retained_home += balance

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
) -> tuple[float, float]:
    """Return start-year and reference-year expenses for the FIRE display."""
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
            else reference_expenses
        )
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
    return sum(float(asset.balance) for asset in scenario.assets)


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
    )

    if st.sidebar.button("Load Scenario", width="stretch"):
        try:
            scenario = load_scenario(selected)
            yaml_content = scenario_to_yaml(scenario)
            _activate_scenario(
                scenario,
                yaml_content,
                sync_editor_widget=True,
            )
            # Run simulation immediately
            result = run_simulation(scenario)
            _store_analysis_result("simulation_result", result, scenario)

            # Run Monte Carlo if enabled
            if st.session_state.mc_enabled:
                config = _sidebar_monte_carlo_config(
                    scenario,
                    st.session_state.mc_num_sims,
                )
                mc_result = run_monte_carlo(scenario, config)
                _store_analysis_result("mc_result", mc_result, scenario)
            else:
                st.session_state.mc_result = None
                st.session_state.mc_scenario_fingerprint = None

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
    )

    if st.sidebar.button("Compare", width="stretch") and comparison_scenarios:
        results = []
        for filename in comparison_scenarios:
            try:
                scenario = load_scenario(filename)
                result = run_simulation(scenario)
                results.append(result)
            except Exception as e:
                st.sidebar.error(f"Error with {filename}: {e}")
        st.session_state.comparison_results = results
        st.sidebar.success(f"Loaded {len(results)} scenarios for comparison")

    st.sidebar.divider()

    # Monte Carlo settings
    st.sidebar.subheader("Monte Carlo")
    previous_mc_enabled = st.session_state.mc_enabled
    mc_enabled = st.sidebar.toggle(
        "Enable Monte Carlo",
        value=st.session_state.mc_enabled,
        help="Run multiple simulations with stochastic parameters",
    )
    st.session_state.mc_enabled = mc_enabled
    if mc_enabled != previous_mc_enabled:
        st.session_state.mc_result = None
        st.session_state.mc_scenario_fingerprint = None

    if st.session_state.mc_enabled:
        previous_num_sims = st.session_state.mc_num_sims
        mc_num_sims = st.sidebar.slider(
            "Number of simulations",
            min_value=100,
            max_value=15000,
            value=st.session_state.mc_num_sims,
            step=100,
            help="More simulations = more accurate results but slower (10k+ recommended for detailed analysis)",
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

    st.sidebar.divider()

    # Info
    st.sidebar.caption(
        "**Note:** This tool is for planning purposes only and should not be "
        "considered financial or tax advice. Consult a professional for "
        "personalized guidance."
    )


def tab_results(result: SimulationResult):
    """Render the single scenario results tab."""
    scenario = st.session_state.loaded_scenario

    last_snapshot = result.snapshots[-1]
    opening_net_worth = _configured_opening_net_worth(scenario)

    # Life Events Timeline - Prominent display at top
    if scenario.life_events:
        st.subheader("Life Events Timeline")

        # Sort events by year
        sorted_events = sorted(scenario.life_events, key=lambda e: e.year)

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
        "Dollar amounts are nominal (future-year) dollars. Ages shown without a "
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
        result,
        reference_snapshot,
    )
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
    elif not result.lifetime_solvency:
        peak_shortfall = max(
            getattr(snapshot, "shortfall_debt", 0.0)
            for snapshot in result.snapshots
        )
        st.error(
            f"**The plan has an unfunded-spending shortfall during the projection.** "
            f"Peak carried shortfall: {format_currency(peak_shortfall)}. "
            f"Ending shortfall at primary age {projection_end_age}: "
            f"{format_currency(outstanding_shortfall)}."
        )
    else:
        st.info(
            f"**No outstanding modeled funding shortfall at the horizon:** "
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
                format_currency(fire_expense_basis),
            )
        with capital_col2:
            st.metric(
                f"25× screen target in {reference_snapshot.year} (nominal)",
                format_currency(fire_capital_target),
            )
        with capital_col3:
            st.metric(
                f"Estimated post-tax FIRE capital in {reference_snapshot.year} (nominal)",
                format_currency(investable_capital),
            )
        with capital_col4:
            st.metric(
                f"Estimated post-tax bridge capital in {reference_snapshot.year} (nominal)",
                format_currency(reference_snapshot.post_tax_accessible_net_worth),
            )

        if any(getattr(asset, "is_primary_residence", False) for asset in scenario.assets):
            st.metric(
                f"Retained primary-home equity in {reference_snapshot.year} "
                "(nominal; excluded from FIRE)",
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
            "Horizon household net worth (nominal)",
            format_currency(last_snapshot.net_worth),
        )
        st.caption(f"{last_snapshot.year}, primary age {last_snapshot.age}")
    with col3:
        growth = last_snapshot.net_worth - opening_net_worth
        st.metric(
            "Change in net worth (nominal)",
            format_currency(growth),
        )
    with col4:
        st.metric(
            "Cumulative modeled taxes (nominal)",
            format_currency(last_snapshot.cumulative_taxes_paid),
        )

    st.divider()

    # Charts
    st.caption("All dollar values in the charts below are nominal.")
    st.plotly_chart(net_worth_chart(result, life_events=scenario.life_events), use_container_width=True)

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

    # Detailed yearly table
    with st.expander("View Yearly Details"):
        st.caption("All dollar columns are nominal.")
        df_data = []
        for snapshot in result.snapshots:
            # Get taxable brokerage balance
            brokerage = next(
                (v for k, v in snapshot.assets.items() if "brokerage" in k.lower()),
                0.0
            )
            df_data.append({
                "Year": snapshot.year,
                "Primary person age": snapshot.age,
                "Gross Cash Inflow": f"${snapshot.gross_income:,.0f}",
                "Income Tax": f"${snapshot.federal_tax + snapshot.state_tax + snapshot.fica_tax:,.0f}",
                "Assets Sold": f"${snapshot.assets_sold:,.0f}",
                "Asset Sale / Withdrawal Tax": f"${snapshot.capital_gains_tax:,.0f}",
                "Total Tax": f"${snapshot.total_tax:,.0f}",
                "Expenses": f"${snapshot.total_expenses:,.0f}",
                "Savings": f"${snapshot.savings:,.0f}",
                "Brokerage": f"${brokerage:,.0f}",
                "Net Worth": f"${snapshot.net_worth:,.0f}",
            })

        st.dataframe(
            pd.DataFrame(df_data),
            use_container_width=True,
            hide_index=True,
        )


def tab_editor():
    """Render the scenario editor tab."""
    st.subheader("Scenario Editor")

    if not st.session_state.loaded_scenario:
        st.info("Load a scenario from the sidebar to edit it.")
        return

    # YAML editor
    yaml_content = st.text_area(
        "Edit scenario YAML",
        value=st.session_state.yaml_editor_content,
        height=500,
        key="yaml_editor",
    )

    col1, col2, col3 = st.columns([1, 1, 2])

    with col1:
        if st.button("Validate", width="stretch"):
            try:
                scenario = yaml_to_scenario(yaml_content)
                st.success(f"Valid scenario: {scenario.name}")
                st.session_state.yaml_editor_content = yaml_content
            except Exception as e:
                st.error(f"Invalid YAML: {e}")

    with col2:
        if st.button("Run Simulation", width="stretch"):
            try:
                scenario = yaml_to_scenario(yaml_content)
                _activate_scenario(
                    scenario,
                    yaml_content,
                    sync_editor_widget=False,
                )
                result = run_simulation(scenario)
                _store_analysis_result("simulation_result", result, scenario)
                st.success("Simulation complete!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    st.divider()

    # Save scenario
    st.subheader("Save Scenario")

    filename = st.text_input(
        "Filename (without .yaml extension)",
        value=st.session_state.loaded_scenario.name.lower().replace(" ", "_") if st.session_state.loaded_scenario else "",
    )

    if st.button("Save", width="stretch"):
        if not filename:
            st.error("Please enter a filename")
        else:
            try:
                scenario = yaml_to_scenario(yaml_content)
                filepath = save_scenario(scenario, f"{filename}.yaml")
                st.success(f"Saved to {filepath}")
            except Exception as e:
                st.error(f"Error saving: {e}")


def tab_comparison():
    """Render the scenario comparison tab."""
    st.subheader("Scenario Comparison")

    if not st.session_state.comparison_results:
        st.info("Select scenarios to compare in the sidebar.")
        return

    results = st.session_state.comparison_results

    # Net worth comparison chart
    st.caption(
        "All dollar values are nominal. Each scenario may have a different projection "
        "horizon; compare the reported end year and primary-person age."
    )
    st.plotly_chart(comparison_chart(results), width="stretch")

    st.divider()

    # Side-by-side milestone comparison
    st.subheader("Milestone Comparison")

    milestone_labels = {
        "net_worth_1m": "$1M",
        "net_worth_2m": "$2M",
        "net_worth_5m": "$5M",
        "net_worth_10m": "$10M",
        "net_worth_20m": "$20M",
        "net_worth_50m": "$50M",
        "fire_number": "FIRE screen first passes",
    }

    # Build comparison table
    comparison_data = {"Milestone": list(milestone_labels.values())}

    for result in results:
        col_data = []
        for key in milestone_labels:
            year = result.milestones.get(key)
            col_data.append(str(year) if year else "-")
        comparison_data[result.scenario_name] = col_data

    st.dataframe(
        pd.DataFrame(comparison_data),
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Projection-horizon net worth comparison
    st.subheader("Projection-Horizon Net Worth Comparison")

    final_data = []
    for result in results:
        last = result.snapshots[-1]
        final_data.append({
            "Scenario": result.scenario_name,
            "Horizon net worth (nominal)": format_currency(last.net_worth),
            "Projection end year": last.year,
            "Primary person age": last.age,
            "Cumulative modeled taxes (nominal)": format_currency(
                last.cumulative_taxes_paid
            ),
        })

    st.dataframe(
        pd.DataFrame(final_data),
        width="stretch",
        hide_index=True,
    )


def tab_monte_carlo():
    """Render the Monte Carlo results tab."""
    st.subheader("Monte Carlo Analysis")

    scenario = st.session_state.loaded_scenario
    mc_result: MonteCarloResult | None = _current_analysis_result(
        "mc_result",
        scenario,
    )
    if not mc_result:
        if not st.session_state.mc_enabled:
            st.info("Enable Monte Carlo in the sidebar and reload a scenario to see probabilistic analysis.")
        else:
            st.info("Load the current scenario inputs to run Monte Carlo simulation.")
        return

    # Summary metrics
    st.markdown(f"**{mc_result.num_simulations} simulations run**")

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

    lifetime_solvency_probability = getattr(
        mc_result, "lifetime_solvency_probability", 0.0
    )
    if projection_end_year < household_lifetime_year:
        year_gap = household_lifetime_year - projection_end_year
        st.warning(
            f"Lifetime funding is not assessed: simulations stop in "
            f"{projection_end_year}, {year_gap} years before the latest configured "
            f"household lifetime endpoint in {household_lifetime_year} "
            f"({', '.join(endpoint_members)})."
        )
    else:
        st.metric(
            "Paths without any modeled shortfall",
            f"{lifetime_solvency_probability:.0%}",
            help=(
                "Share of paths that never create an unfunded-spending liability "
                "through the projection. This is not a retirement-success guarantee."
            ),
        )
    st.caption(
        "The horizon shortfall measure and FIRE screen answer different questions. "
        "Neither probability guarantees future retirement success."
    )

    st.divider()

    # Milestone Probabilities
    st.subheader("Screening Milestone Probabilities")
    retirement_age = scenario.person.retirement_age
    st.caption(
        f"Showing probability of first passing each screen by the primary person's "
        f"target retirement age {retirement_age}. FIRE is a screening milestone, "
        "not a lifetime-solvency result."
    )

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
                progress_text = f"{label}: **{display_prob:.0%}**"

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
            help="The metric to analyze sensitivity for",
        ))

    with col2:
        variation_pct = st.slider(
            "Variation %",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help="How much to vary each parameter (e.g., ±20%)",
        ) / 100

    with col3:
        top_n = st.slider(
            "Top Variables",
            min_value=5,
            max_value=15,
            value=10,
            help="Number of top variables to show",
        )

    # Run Tornado Analysis
    if st.button("Run Tornado Analysis", type="primary"):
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
                _store_analysis_result("sensitivity_result", run_result, scenario)
                progress_bar.empty()
                st.success(
                    f"Analysis complete! Analyzed "
                    f"{len(run_result.sensitivities)} variables."
                )
            except Exception as e:
                st.error(f"Error running analysis: {e}")

    # Display results
    result = cast(
        TornadoResult | None,
        _current_analysis_result("sensitivity_result", scenario),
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
            if result.metric_name == "final_net_worth":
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
                    direction = "Higher values increase outcome"
                else:
                    direction = "Higher values decrease outcome"

                if result.metric_name == "final_net_worth":
                    impact_str = format_currency(sens.impact)
                elif result.metric_name == "fire_year":
                    impact_str = f"{sens.impact:.1f} years"
                else:
                    impact_str = f"{sens.impact:.2%}"

                st.markdown(f"{i}. **{sens.variable_label}**: ±{impact_str}")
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
        f"State Tax Rate ({scenario.assumptions.state_tax_rate:.1%})",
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

    # Initialize analyzer
    analyzer = SensitivityAnalyzer(scenario)

    # Initialize variables with defaults
    var1_min, var1_max, var1_steps = 0.0, 1.0, 5
    var2_min, var2_max, var2_steps = 0.0, 1.0, 5
    can_run_what_if = False

    col1, col2 = st.columns(2)

    with col1:
        var1_idx = st.selectbox(
            "Variable 1 (X-axis)",
            range(len(available_vars)),
            format_func=lambda i: available_vars[i][1],
        )
        var1_path, var1_label = available_vars[var1_idx]

        # Get current value to set default range
        # Tuple format: (resolved_path, current_value, is_distribution, item_name)
        resolved1 = analyzer._resolve_path(var1_path)
        if resolved1:
            base_val1 = resolved1[0][1]  # current_value is at index 1
            if base_val1 != 0:
                var1_min = st.number_input(
                    f"{var1_label} Min",
                    value=float(base_val1 * 0.5),
                    format="%.2f",
                )
                var1_max = st.number_input(
                    f"{var1_label} Max",
                    value=float(base_val1 * 1.5),
                    format="%.2f",
                )
            else:
                var1_min = st.number_input(f"{var1_label} Min", value=0.0, format="%.2f")
                var1_max = st.number_input(f"{var1_label} Max", value=1.0, format="%.2f")
            var1_steps = st.slider("Steps", min_value=3, max_value=10, value=5, key="var1_steps")
            can_run_what_if = True
        else:
            st.warning(f"Could not resolve path: {var1_path}")

    with col2:
        # Default to a different variable than var1 if possible
        default_var2_idx = min(1, len(available_vars) - 1) if len(available_vars) > 1 else 0
        # Try to pick an asset if var1 is income, or vice versa
        if var1_idx < len(available_vars):
            var1_type = available_vars[var1_idx][1].split(":")[0] if ":" in available_vars[var1_idx][1] else ""
            for i, (_, label) in enumerate(available_vars):
                if i != var1_idx and ":" in label and label.split(":")[0] != var1_type:
                    default_var2_idx = i
                    break

        var2_idx = st.selectbox(
            "Variable 2 (Y-axis)",
            range(len(available_vars)),
            format_func=lambda i: available_vars[i][1],
            index=default_var2_idx,
        )
        var2_path, var2_label = available_vars[var2_idx]

        # Tuple format: (resolved_path, current_value, is_distribution, item_name)
        resolved2 = analyzer._resolve_path(var2_path)
        if resolved2:
            base_val2 = resolved2[0][1]  # current_value is at index 1
            if base_val2 != 0:
                var2_min = st.number_input(
                    f"{var2_label} Min",
                    value=float(base_val2 * 0.5),
                    format="%.2f",
                )
                var2_max = st.number_input(
                    f"{var2_label} Max",
                    value=float(base_val2 * 1.5),
                    format="%.2f",
                )
            else:
                var2_min = st.number_input(f"{var2_label} Min", value=0.0, format="%.2f")
                var2_max = st.number_input(f"{var2_label} Max", value=1.0, format="%.2f")
            var2_steps = st.slider("Steps", min_value=3, max_value=10, value=5, key="var2_steps")
        else:
            st.warning(f"Could not resolve path: {var2_path}")
            can_run_what_if = False

    what_if_metric = cast(TargetMetric, st.selectbox(
        "What-If Target Metric",
        ["final_net_worth", "fire_year"],
        format_func=lambda x: {
            "final_net_worth": "Horizon Net Worth (Nominal)",
            "fire_year": "FIRE Screen Year",
        }.get(x, x),
        key="what_if_metric",
    ))

    if st.button("Run What-If Analysis", disabled=not can_run_what_if):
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
                    "what_if_result", run_what_if_result, scenario
                )
                progress_bar.empty()
                st.success("What-if analysis complete!")
            except Exception as e:
                st.error(f"Error: {e}")

    # Display what-if results
    what_if_result = cast(
        WhatIfMatrix | None,
        _current_analysis_result("what_if_result", scenario),
    )
    if what_if_result:

        st.plotly_chart(
            sensitivity_heatmap(what_if_result),
            use_container_width=True,
        )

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
    sidebar()
    _invalidate_changed_editor()

    # Main content area
    if st.session_state.loaded_scenario:
        st.title(st.session_state.loaded_scenario.name)
        st.caption(st.session_state.loaded_scenario.description)
    else:
        st.title("FutureBucks")
        st.caption("Life-event-driven financial simulation tool")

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
        tab_sensitivity()

    with tab4:
        tab_editor()

    with tab5:
        tab_comparison()


if __name__ == "__main__":
    main()
