"""Cross-year household accounting and published-policy regression scenarios."""

import pytest

from futurebucks.models import (
    Asset,
    Assumptions,
    Expense,
    HealthcareConfig,
    IncomeSource,
    LifeEvent,
    PersonConfig,
    Scenario,
)
from futurebucks.policy import scenario_state_rate
from futurebucks.simulation import run_simulation


def plan(*, start=2026, years=1, person=None, policy=None, **fields):
    person = person or PersonConfig(name="Pat", birth_year=start - 40, retirement_age=65)
    return Scenario(
        name="Household regression",
        person=person,
        start_year=start,
        projection_end_age=start - person.birth_year + years - 1,
        assumptions=Assumptions(inflation_rate=0, **(policy or {})),
        **fields,
    )


def account(name, kind, *, balance=0, **fields):
    return Asset(name=name, type=kind, balance=balance, expected_return=0, **fields)


def test_primary_alias_and_individual_plan_caps_share_one_persons_room():
    sources = [IncomeSource(name="Salary", amount=150_000)]
    assets = [
        account("Plan A", "401k", contribution_limit=10_000),
        account("Plan B", "401k", owner="Pat", contribution_limit=10_000),
        account("Plan C", "401k", owner="Pat"),
        account("Roth A", "roth_ira", contribution_limit=4_000),
        account("Roth B", "roth_ira", owner="Pat", contribution_limit=4_000),
    ]
    snapshot = run_simulation(plan(income_sources=sources, assets=assets)).snapshots[0]
    assert [snapshot.assets[a.name] for a in assets] == [10_000, 10_000, 4_500, 4_000, 3_500]
    control = run_simulation(
        plan(income_sources=sources, assets=[account("Combined", "401k")])
    ).snapshots[0]
    assert snapshot.total_tax == pytest.approx(control.total_tax)


def test_late_capital_gains_are_counted_and_named_primary_retires_ownerless_wages():
    primary = PersonConfig(name="Pat", birth_year=1950, retirement_age=60)
    gain = LifeEvent(
        name="Sale",
        year=2026,
        type="windfall",
        details={"amount": 100_000, "tax_treatment": "capital_gains"},
    )
    result = run_simulation(
        plan(person=primary, life_events=[gain], expenses=[Expense(name="Living", amount=20_000)])
    )
    assert result.snapshots[0].gross_income == 100_000
    assert result.lifetime_solvency
    retirement = LifeEvent(
        name="Retire", year=2026, month=7, type="retirement", details={"owner": "Pat"}
    )
    result = run_simulation(
        plan(income_sources=[IncomeSource(name="Job", amount=120_000)], life_events=[retirement])
    )
    assert result.snapshots[0].gross_income == 60_000


def test_expired_job_does_not_resume_until_new_job_begins():
    old = IncomeSource(name="Former job", amount=120_000, end_year=2025, owner="Pat")
    event = LifeEvent(
        name="New role",
        type="income_change",
        year=2026,
        month=7,
        details={"source_name": "New job", "end_source_name": "Former job", "new_amount": 240_000},
    )
    assert (
        run_simulation(plan(income_sources=[old], life_events=[event])).snapshots[0].gross_income
        == 120_000
    )


def test_midyear_stop_event_precedes_whole_year_overlap_validation():
    old = IncomeSource(name="Former job", owner="Pat", amount=120_000)
    next_job = IncomeSource(
        name="New job", owner="Pat", amount=240_000, start_year=2026, start_month=7
    )
    end = LifeEvent(
        name="Leave",
        type="income_change",
        year=2026,
        month=7,
        details={"source_name": "Former job"},
    )
    assert (
        run_simulation(plan(income_sources=[old, next_job], life_events=[end]))
        .snapshots[0]
        .gross_income
        == 180_000
    )


def test_automatic_brokerage_handles_collisions_and_funds_spending_first():
    person = PersonConfig(name="Pat", birth_year=1950, retirement_age=65)
    result = run_simulation(
        plan(
            person=person,
            years=2,
            assets=[
                account("Taxable Brokerage", "traditional_ira", balance=30_000),
                account("Taxable Brokerage (2)", "other", balance=50_000, liquid=False),
            ],
            income_sources=[
                IncomeSource(name="Gift", amount=12_000, income_type="non_taxable", end_year=2026)
            ],
            expenses=[Expense(name="Travel", amount=10_000, start_year=2027)],
        )
    )
    assert result.snapshots[0].assets["Taxable Brokerage (3)"] == 12_000
    end = result.snapshots[-1]
    assert end.assets == {
        "Taxable Brokerage": 30_000,
        "Taxable Brokerage (2)": 50_000,
        "Taxable Brokerage (3)": 2_000,
    }
    assert end.post_tax_accessible_net_worth == 2_000
    assert end.capital_gains_tax == 0


def test_multiple_cash_accounts_share_household_buffer_and_draw_before_investments():
    assets = [
        account("Investments", "taxable", balance=100_000, tax_basis=0),
        account("Cash A", "taxable", balance=10_000),
        account("Cash B", "taxable", balance=10_000),
    ]

    def result(order):
        return run_simulation(
            plan(
                assets=order,
                expenses=[Expense(name="Spending", amount=12_000)],
                policy={"cash_buffer_months": 2},
            )
        ).snapshots[0]

    snapshot = result(assets)
    assert result(list(reversed(assets))).assets == snapshot.assets
    assert snapshot.assets["Cash A"] + snapshot.assets["Cash B"] == 2_000
    assert snapshot.assets["Investments"] == 106_000
    assert snapshot.capital_gains_tax == 0


def test_default_horizon_must_reach_start_year():
    with pytest.raises(ValueError, match="end year"):
        Scenario(
            name="Horizon",
            start_year=2026,
            person=PersonConfig(name="Pat", birth_year=1900, life_expectancy=90),
        )


@pytest.mark.parametrize(
    "status,standard,federal,additional",
    [
        ("married_joint", 33_200, 2_560, 0),
        ("single", 16_600, 2_816, 450),
    ],
)
def test_published_2027_filing_schedules_and_payroll(status, standard, federal, additional):
    policy = {"filing_status": status, "policy_calendar": "published"}
    low = run_simulation(
        plan(
            start=2027,
            policy=policy,
            income_sources=[IncomeSource(name="Pay", amount=standard + 25_600)],
        )
    )
    assert low.snapshots[0].federal_tax == pytest.approx(federal)
    high = run_simulation(
        plan(start=2027, policy=policy, income_sources=[IncomeSource(name="Pay", amount=250_000)])
    )
    assert high.snapshots[0].fica_tax == pytest.approx(
        192_300 * 0.062 + 250_000 * 0.0145 + additional
    )


def test_published_contribution_limits_then_inflate_from_latest_policy_year():
    scenario = plan(
        years=3,
        policy={"policy_calendar": "published"},
        income_sources=[IncomeSource(name="Pay", amount=140_000, growth_rate=0)],
        assets=[account("401k", "401k")],
    )
    scenario.assumptions.inflation_rates.general.mean = 0.1
    snapshots = run_simulation(scenario).snapshots
    assert [s.assets["401k"] for s in snapshots] == pytest.approx([24_500, 50_000, 78_050])
    scenario = plan(
        start=2029,
        policy={"policy_calendar": "published"},
        income_sources=scenario.income_sources,
        assets=scenario.assets,
    )
    scenario.assumptions.inflation_rates.general.mean = 0.1
    assert run_simulation(scenario).snapshots[0].assets["401k"] == pytest.approx(25_500 * 1.1**2)


@pytest.mark.parametrize(
    "year,coverage,eligible,amount",
    [
        (2026, "individual", True, 4_400),
        (2027, "individual", True, 4_500),
        (2026, "family", True, 8_750),
        (2027, "family", True, 9_000),
        (2027, "family", False, 0),
    ],
)
def test_hsa_respects_year_coverage_and_eligibility(year, coverage, eligible, amount):
    healthcare = HealthcareConfig(
        coverage_type=coverage,
        hsa_eligible=eligible,
        monthly_premium=0,
        annual_deductible=0,
        annual_out_of_pocket_max=0,
    )
    s = plan(
        start=year,
        policy={"policy_calendar": "published"},
        healthcare=healthcare,
        assets=[account("HSA", "hsa")],
        income_sources=[IncomeSource(name="Pay", amount=100_000)],
    )
    assert run_simulation(s).snapshots[0].assets["HSA"] == amount


def test_survivor_changes_filing_status_only_after_death_year():
    s = plan(
        years=2,
        policy={"spouse_name": "Quinn", "policy_calendar": "published"},
        household_members=[PersonConfig(name="Quinn", birth_year=1940, life_expectancy=86)],
        income_sources=[IncomeSource(name="Wages", amount=100_000, growth_rate=0)],
    )
    first, second = run_simulation(s).snapshots
    assert first.federal_tax == pytest.approx(2_480 + (100_000 - 32_200 - 24_800) * 0.12)
    assert second.federal_tax == pytest.approx(
        1_280 + (52_025 - 12_800) * 0.12 + (100_000 - 16_600 - 52_025) * 0.22
    )


def test_state_schedule_and_explicit_override_survive_serialization():
    def load(policy):
        return Scenario.model_validate_json(plan(policy=policy).model_dump_json())

    published = load({"policy_calendar": "published"})
    assert published.assumptions.state_tax_rate == 0.0399
    assert [scenario_state_rate(published, y) for y in [2026, 2027, 2030, 2033]] == [
        0.0399,
        0.0349,
        0.0324,
        0.0299,
    ]
    assert (
        scenario_state_rate(load({"policy_calendar": "published", "state_tax_rate": 0.0399}), 2027)
        == 0.0399
    )
    assert scenario_state_rate(load({}), 2030) == 0.0399


def test_published_2027_capital_gain_band_and_roth_phaseout():
    # At the midpoint of the single Roth range, the planning-level Roth room is half the limit.
    source = IncomeSource(name="Job", amount=165_500)
    single = {"policy_calendar": "published", "filing_status": "single"}
    result = run_simulation(
        plan(
            start=2027, policy=single, income_sources=[source], assets=[account("Roth", "roth_ira")]
        )
    )
    assert result.snapshots[0].assets["Roth"] == 3_750

    gain = IncomeSource(name="Investment gains", income_type="capital_gains", amount=100_000)
    result = run_simulation(plan(start=2027, policy=single, income_sources=[gain]))
    assert result.snapshots[0].federal_tax == pytest.approx((100_000 - 16_600 - 51_050) * 0.15)


def test_published_2027_enhanced_catchup_and_override_indexing():
    person = PersonConfig(name="Pat", birth_year=1965)
    job = IncomeSource(name="Wages", amount=100_000, growth_rate=0)
    assets = [account("Work plan", "401k")]
    result = run_simulation(
        plan(
            start=2027,
            person=person,
            policy={"policy_calendar": "published"},
            income_sources=[job],
            assets=assets,
        )
    )
    assert result.snapshots[0].assets["Work plan"] == 25_500 + 11_750

    scenario = plan(
        start=2028,
        policy={"policy_calendar": "published", "contribution_401k_limit": 10_000},
        income_sources=[job],
        assets=assets,
    )
    scenario.assumptions.inflation_rates.general.mean = 0.10
    assert run_simulation(scenario).snapshots[0].assets["Work plan"] == pytest.approx(
        10_000 * 1.1**2
    )


def test_sampled_inflation_only_indexes_published_policy_after_last_table():
    from futurebucks.monte_carlo import run_simulation_with_samples

    class Samples:
        def get_inflation_rate(self, year_index, category):
            return (0, 0.5, 0.2)[year_index]

    scenario = plan(
        years=3,
        policy={"policy_calendar": "published"},
        income_sources=[IncomeSource(name="Job", amount=150_000)],
        assets=[account("Plan", "401k")],
    )
    result = run_simulation_with_samples(scenario, Samples())
    assert [s.assets["Plan"] for s in result.snapshots] == pytest.approx([24_500, 50_000, 80_600])
    assert [(s.ledger.policy_year, s.ledger.policy_projected) for s in result.snapshots] == [
        (2026, False),
        (2027, False),
        (2027, True),
    ]


def test_a_new_surplus_funds_each_purchase_reserve_then_the_general_cash_buffer():
    first = LifeEvent(
        name="First purchase",
        type="asset_purchase",
        year=2027,
        details={
            "asset_name": "Item A",
            "cost": 10_000,
            "source_asset": "Cash B",
            "reserve_cash": True,
        },
    )
    second = LifeEvent(
        name="Second purchase",
        type="asset_purchase",
        year=2027,
        details={
            "asset_name": "Item B",
            "cost": 15_000,
            "source_asset": "Cash C",
            "reserve_cash": True,
        },
    )
    result = run_simulation(
        plan(
            years=2,
            assets=[
                account("Cash A", "taxable"),
                account("Cash B", "taxable"),
                account("Cash C", "taxable"),
                account("Brokerage", "taxable", market_exposed=True),
            ],
            income_sources=[
                IncomeSource(name="Gift", income_type="non_taxable", amount=62_000, end_year=2026)
            ],
            expenses=[Expense(name="Spending", amount=12_000, inflation_adjusted=False)],
            life_events=[first, second],
            policy={"cash_buffer_months": 2},
        )
    )
    assert result.snapshots[0].assets == {
        "Cash A": 2_000,
        "Cash B": 10_000,
        "Cash C": 15_000,
        "Brokerage": 23_000,
    }
    assert result.snapshots[-1].assets["Item A"] == 10_000
    assert result.snapshots[-1].assets["Item B"] == 15_000


def test_published_nc_state_base_excludes_social_security_but_includes_realized_gains():
    incomes = [
        IncomeSource(name="Benefits", income_type="social_security", amount=60_000),
        IncomeSource(name="Gain", income_type="capital_gains", amount=40_000),
    ]
    new = run_simulation(
        plan(policy={"policy_calendar": "published"}, income_sources=incomes)
    ).snapshots[0]
    old = run_simulation(plan(income_sources=incomes)).snapshots[0]
    assert new.state_tax == pytest.approx((40_000 - 25_500) * 0.0399)
    assert old.state_tax == pytest.approx((51_000 + 40_000 - 25_500) * 0.0399)
    assert old.federal_tax == pytest.approx(new.federal_tax)
