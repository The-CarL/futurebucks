"""Regression tests for corrected household and lifetime financial semantics."""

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
from futurebucks.simulation import (
    _calculate_bridge_needed,
    _calculate_healthcare_base_expenses,
    run_simulation,
)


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


def _one_year_scenario(**overrides: object) -> Scenario:
    person = PersonConfig(
        name="Primary",
        birth_year=1966,
        retirement_age=90,
        life_expectancy=95,
    )
    values: dict[str, object] = {
        "name": "Lifetime financial probe",
        "person": person,
        "projection_end_age": 60,
        "start_year": 2026,
        "assumptions": _assumptions(),
    }
    values.update(overrides)
    return Scenario(**values)


def test_social_security_wage_cap_is_applied_per_earner() -> None:
    scenario = _one_year_scenario(
        household_members=[
            PersonConfig(name="Partner", birth_year=1966, retirement_age=90)
        ],
        income_sources=[
            IncomeSource(name="Primary job", owner="Primary", amount=150_000),
            IncomeSource(name="Partner job", owner="Partner", amount=150_000),
        ],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    expected = (300_000 * 0.062) + (300_000 * 0.0145) + (50_000 * 0.009)
    assert snapshot.fica_tax == pytest.approx(expected)


def test_midyear_job_replacement_prorates_both_sides_without_overlap() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Job", owner="Primary", amount=120_000)
        ],
        life_events=[
            LifeEvent(
                name="New role",
                year=2026,
                month=7,
                type="income_change",
                details={
                    "source_name": "Job",
                    "end_source_name": "Job",
                    "new_amount": 240_000,
                    "growth_rate": 0.0,
                    "owner": "Primary",
                    "income_type": "wages",
                },
            )
        ],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.gross_income == pytest.approx(180_000)


def test_december_wage_windfall_keeps_full_lump_and_pays_payroll_tax() -> None:
    scenario = _one_year_scenario(
        life_events=[
            LifeEvent(
                name="Severance",
                year=2026,
                month=12,
                type="windfall",
                details={
                    "amount": 120_000,
                    "tax_treatment": "wages",
                    "owner": "Primary",
                },
            )
        ]
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.gross_income == pytest.approx(120_000)
    assert snapshot.fica_tax > 0


def test_retirement_assets_fund_lifetime_spending_after_access_with_tax_drag() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="401k",
                owner="Primary",
                type="401k",
                balance=1_000,
                expected_return=0.0,
            )
        ],
        expenses=[Expense(name="Living", amount=800, inflation_adjusted=False)],
        assumptions=_assumptions(retirement_withdrawal_tax_rate=0.20),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["401k"] == pytest.approx(0)
    assert snapshot.assets_sold == pytest.approx(1_000)
    assert snapshot.capital_gains_tax == pytest.approx(200)
    assert snapshot.shortfall_debt == 0


def test_retained_primary_home_never_counts_as_fire_or_deficit_funding() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="Home",
                type="real_estate",
                balance=1_000_000,
                expected_return=0.0,
                is_primary_residence=True,
                include_in_fire=False,
                liquid=False,
            )
        ],
        expenses=[Expense(name="Living", amount=10_000, inflation_adjusted=False)],
    )

    result = run_simulation(scenario)
    snapshot = result.snapshots[0]

    assert snapshot.primary_residence_equity == 1_000_000
    assert snapshot.fire_net_worth < 0
    assert snapshot.shortfall_debt == 10_000
    assert result.milestones["fire_number"] is None
    assert result.lifetime_solvency is False


def test_configured_social_security_is_full_cash_but_partly_taxable() -> None:
    person = PersonConfig(
        name="Primary",
        birth_year=1959,
        retirement_age=60,
        life_expectancy=95,
        social_security_start_age=67,
        social_security_annual_benefit=100_000,
    )
    scenario = _one_year_scenario(
        person=person,
        projection_end_age=67,
        assumptions=_assumptions(
            social_security_taxable_fraction=0.85,
            federal_standard_deduction=0.0,
        ),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.gross_income == pytest.approx(100_000)
    assert snapshot.fica_tax == 0
    assert snapshot.federal_tax > 0


def test_realized_capital_gain_uses_preferential_federal_rate_and_no_fica() -> None:
    scenario = _one_year_scenario(
        life_events=[
            LifeEvent(
                name="Asset sale",
                year=2026,
                month=12,
                type="windfall",
                details={"amount": 120_000, "tax_treatment": "capital_gains"},
            )
        ],
        assumptions=_assumptions(federal_standard_deduction=0.0),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    # 2026 MFJ: the first $98,900 is in the zero-rate band.
    assert snapshot.federal_tax == pytest.approx((120_000 - 98_900) * 0.15)
    assert snapshot.fica_tax == 0


def test_age_60_uses_the_2026_secure_2_super_catchup_limit() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Job", owner="Primary", amount=100_000)
        ],
        assets=[
            Asset(
                name="401k",
                owner="Primary",
                type="401k",
                balance=0,
                expected_return=0.0,
            )
        ],
        assumptions=_assumptions(federal_standard_deduction=1_000_000),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["401k"] == pytest.approx(24_500 + 11_250)


def test_self_employment_is_cash_income_and_pays_self_employment_tax() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(
                name="Consulting",
                owner="Primary",
                income_type="self_employment",
                amount=120_000,
            )
        ]
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.gross_income == pytest.approx(120_000)
    assert snapshot.fica_tax > 120_000 * (0.062 + 0.0145)


def test_explicit_end_date_does_not_override_retirement_without_opt_in() -> None:
    scenario = _one_year_scenario(
        person=PersonConfig(
            name="Primary", birth_year=1966, retirement_age=60, life_expectancy=95
        ),
        projection_end_age=61,
        income_sources=[
            IncomeSource(
                name="Job",
                owner="Primary",
                amount=100_000,
                end_year=2040,
            )
        ],
    )

    snapshots = run_simulation(scenario).snapshots

    assert snapshots[0].gross_income == pytest.approx(100_000)
    assert snapshots[1].gross_income == 0


def test_default_horizon_covers_the_younger_household_member_lifespan() -> None:
    scenario = Scenario(
        name="Younger partner horizon",
        person=PersonConfig(name="Primary", birth_year=1970, life_expectancy=95),
        household_members=[
            PersonConfig(name="Partner", birth_year=1980, life_expectancy=95)
        ],
        start_year=2026,
    )

    result = run_simulation(scenario)

    assert result.snapshots[-1].year == 1980 + 95
    assert result.snapshots[-1].age == 105


def test_fractional_bridge_year_is_not_truncated() -> None:
    assert _calculate_bridge_needed(10_000, 1.5, 0.0) == pytest.approx(15_000)


def test_fire_does_not_unlock_a_younger_partners_retirement_account() -> None:
    scenario = _one_year_scenario(
        household_members=[
            PersonConfig(
                name="Partner", birth_year=1976, retirement_age=90, life_expectancy=95
            )
        ],
        assets=[
            Asset(
                name="Partner 401k",
                owner="Partner",
                type="401k",
                balance=1_000_000,
                expected_return=0.0,
            )
        ],
        expenses=[Expense(name="Living", amount=10_000, inflation_adjusted=False)],
    )

    result = run_simulation(scenario)

    assert result.milestones["fire_number"] is None


def test_all_taxable_portfolio_can_pass_fire_without_retirement_accounts() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="Brokerage",
                type="taxable",
                balance=1_000_000,
                expected_return=0.0,
            )
        ],
        expenses=[Expense(name="Living", amount=10_000, inflation_adjusted=False)],
    )

    result = run_simulation(scenario)

    assert result.milestones["fire_number"] == 2026


def test_taxable_cost_basis_is_preserved_when_principal_is_sold() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="Brokerage",
                type="taxable",
                balance=1_000,
                tax_basis=1_000,
                expected_return=0.0,
            )
        ],
        expenses=[Expense(name="Living", amount=500, inflation_adjusted=False)],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets_sold == pytest.approx(500)
    assert snapshot.capital_gains_tax == pytest.approx(0)
    assert snapshot.assets["Brokerage"] == pytest.approx(500)


def test_taxed_windfall_is_routed_to_its_explicit_taxable_destination() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(name="Cash", type="taxable", balance=0, expected_return=0.0),
            Asset(name="Brokerage", type="taxable", balance=0, expected_return=0.0),
        ],
        life_events=[
            LifeEvent(
                name="Equity payout",
                year=2026,
                month=12,
                type="windfall",
                details={
                    "amount": 100_000,
                    "tax_treatment": "wages",
                    "owner": "Primary",
                    "target_asset": "Brokerage",
                },
            )
        ],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["Brokerage"] > 0
    assert snapshot.assets["Cash"] == 0
    assert snapshot.assets["Brokerage"] == pytest.approx(snapshot.savings)


def test_roth_contribution_cannot_exceed_earned_compensation() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(
                name="Passive income",
                income_type="passive",
                amount=100_000,
            )
        ],
        assets=[
            Asset(
                name="Roth IRA",
                owner="Primary",
                type="roth_ira",
                balance=0,
                expected_return=0.0,
            ),
            Asset(name="Brokerage", type="taxable", balance=0, expected_return=0.0),
        ],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["Roth IRA"] == 0
    assert snapshot.assets["Brokerage"] > 0


def test_multiple_401k_accounts_share_owner_compensation_cap() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Small job", owner="Primary", amount=10_000),
            IncomeSource(name="Passive income", income_type="passive", amount=100_000),
        ],
        assets=[
            Asset(
                name="Old 401k",
                owner="Primary",
                type="401k",
                balance=0,
                expected_return=0.0,
                contribution_limit=6_000,
            ),
            Asset(
                name="New 401k",
                owner="Primary",
                type="401k",
                balance=0,
                expected_return=0.0,
            ),
        ],
        assumptions=_assumptions(federal_standard_deduction=1_000_000),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["Old 401k"] + snapshot.assets["New 401k"] == pytest.approx(
        10_000
    )


def test_hsa_contributions_stop_at_medicare_age() -> None:
    scenario = _one_year_scenario(
        person=PersonConfig(
            name="Primary",
            birth_year=1961,
            retirement_age=90,
            life_expectancy=95,
        ),
        projection_end_age=65,
        income_sources=[IncomeSource(name="Job", owner="Primary", amount=100_000)],
        assets=[
            Asset(
                name="HSA",
                owner="Primary",
                type="hsa",
                balance=0,
                expected_return=0.0,
            )
        ],
        assumptions=_assumptions(federal_standard_deduction=1_000_000),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["HSA"] == 0


def test_hsa_does_not_fund_nonmedical_spending_before_age_65() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="HSA",
                owner="Primary",
                type="hsa",
                balance=1_000,
                expected_return=0.0,
            )
        ],
        expenses=[Expense(name="Living", amount=800, inflation_adjusted=False)],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["HSA"] == pytest.approx(1_000)
    assert snapshot.shortfall_debt == pytest.approx(800)


def test_illiquid_nonretirement_property_is_excluded_from_reported_fire_capital() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Passive income", income_type="passive", amount=10_000)
        ],
        assets=[
            Asset(
                name="Private business",
                type="other",
                balance=1_000_000,
                expected_return=0.0,
                liquid=False,
                include_in_fire=True,
            )
        ],
        expenses=[Expense(name="Living", amount=10_000, inflation_adjusted=False)],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.fire_net_worth == 0
    assert run_simulation(scenario).milestones["fire_number"] is None


def test_ordinary_income_windfall_honors_its_explicit_destination() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(name="First Brokerage", type="taxable", balance=0, expected_return=0),
            Asset(name="Named Reserve", type="taxable", balance=0, expected_return=0),
        ],
        life_events=[
            LifeEvent(
                name="Taxable award",
                year=2026,
                type="windfall",
                details={
                    "amount": 100,
                    "tax_treatment": "ordinary_income",
                    "target_asset": "Named Reserve",
                },
            )
        ],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["First Brokerage"] == 0
    assert snapshot.assets["Named Reserve"] == pytest.approx(snapshot.savings)


def test_owner_income_social_security_and_healthcare_stop_after_death_year() -> None:
    scenario = Scenario(
        name="Survivor cash flow",
        person=PersonConfig(
            name="Older",
            birth_year=1960,
            retirement_age=65,
            life_expectancy=70,
            social_security_start_age=65,
            social_security_annual_benefit=100,
        ),
        household_members=[
            PersonConfig(
                name="Younger",
                birth_year=1990,
                retirement_age=65,
                life_expectancy=80,
            )
        ],
        income_sources=[
            IncomeSource(
                name="Older pension",
                owner="Older",
                income_type="passive",
                amount=200,
                growth_rate=0,
            )
        ],
        healthcare=HealthcareConfig(
            coverage_type="individual",
            monthly_premium=100,
            annual_deductible=0,
            annual_out_of_pocket_max=0,
            medicare_start_age=100,
        ),
        assumptions=_assumptions(),
        start_year=2026,
    )

    snapshots = {snapshot.year: snapshot for snapshot in run_simulation(scenario).snapshots}

    assert snapshots[2030].gross_income == pytest.approx(300)
    assert snapshots[2031].gross_income == 0
    assert _calculate_healthcare_base_expenses(scenario, 2030) == pytest.approx(2_400)
    assert _calculate_healthcare_base_expenses(scenario, 2031) == pytest.approx(1_200)


def test_target_fire_policy_requires_an_explicit_expense_amount() -> None:
    with pytest.raises(ValueError, match="fire_target_expenses is required"):
        _assumptions(fire_expense_basis="target")


def test_asset_purchase_requires_cash_and_uses_only_post_event_returns() -> None:
    with pytest.raises(ValueError, match="cash account"):
        _one_year_scenario(
            assets=[
                Asset(
                    name="Brokerage",
                    type="taxable",
                    balance=100,
                    tax_basis=0,
                    expected_return=0.10,
                    market_exposed=True,
                )
            ],
            life_events=[
                LifeEvent(
                    name="Equipment",
                    year=2026,
                    type="asset_purchase",
                    details={
                        "asset_name": "Equipment",
                        "source_asset": "Brokerage",
                        "cost": 100,
                        "asset_value": 100,
                    },
                )
            ],
        )

    cash_purchase = _one_year_scenario(
        assets=[
            Asset(
                name="Cash",
                type="taxable",
                balance=100,
                expected_return=0.10,
                market_exposed=False,
            )
        ],
        life_events=[
            LifeEvent(
                name="Equipment",
                year=2026,
                month=1,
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

    snapshot = run_simulation(cash_purchase).snapshots[0]

    assert snapshot.assets == {"Cash": 0.0, "Equipment": 100.0}


def test_small_later_access_hsa_does_not_block_sufficient_401k_capital() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="401k",
                owner="Primary",
                type="401k",
                balance=3_000_000,
                expected_return=0,
            ),
            Asset(
                name="HSA",
                owner="Primary",
                type="hsa",
                balance=1,
                expected_return=0,
            ),
        ],
        expenses=[Expense(name="Living", amount=100_000, inflation_adjusted=False)],
        assumptions=_assumptions(retirement_withdrawal_tax_rate=0),
    )

    result = run_simulation(scenario)

    assert result.milestones["fire_number"] == 2026


def test_non_market_exposed_taxable_account_is_full_basis_cash_regardless_of_name() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="Emergency Fund",
                type="taxable",
                balance=100,
                expected_return=0,
                market_exposed=False,
            )
        ],
        expenses=[Expense(name="Emergency", amount=100, inflation_adjusted=False)],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets_sold == pytest.approx(100)
    assert snapshot.capital_gains_tax == 0
    assert snapshot.shortfall_debt == 0
    assert snapshot.savings == pytest.approx(-100)
    assert snapshot.savings == pytest.approx(snapshot.net_income - snapshot.total_expenses)


def test_fire_bridge_uses_each_retirement_accounts_declared_return() -> None:
    scenario = _one_year_scenario(
        person=PersonConfig(
            name="Primary",
            birth_year=1976,
            retirement_age=90,
            life_expectancy=95,
        ),
        projection_end_age=50,
        assets=[
            Asset(
                name="Cash",
                type="taxable",
                balance=420_000,
                expected_return=0,
                market_exposed=False,
            ),
            Asset(
                name="401k",
                owner="Primary",
                type="401k",
                balance=600_000,
                expected_return=0,
            ),
        ],
        expenses=[Expense(name="Living", amount=40_000, inflation_adjusted=False)],
        assumptions=_assumptions(
            market_return_mean=0.07,
            retirement_withdrawal_tax_rate=0,
        ),
    )

    result = run_simulation(scenario)

    assert result.milestones["fire_number"] is None


def test_zero_month_cash_buffer_moves_surplus_out_of_cash() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Passive income", income_type="passive", amount=100_000)
        ],
        assets=[
            Asset(
                name="Emergency Fund",
                type="taxable",
                balance=0,
                expected_return=0,
                market_exposed=False,
            ),
            Asset(
                name="Brokerage",
                type="taxable",
                balance=0,
                expected_return=0,
                market_exposed=True,
            ),
        ],
        assumptions=_assumptions(cash_buffer_months=0),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["Emergency Fund"] == 0
    assert snapshot.assets["Brokerage"] == pytest.approx(snapshot.savings)


def test_positive_cash_buffer_is_filled_regardless_of_asset_order() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Passive income", income_type="passive", amount=100_000)
        ],
        assets=[
            Asset(
                name="Brokerage",
                type="taxable",
                balance=0,
                expected_return=0,
                market_exposed=True,
            ),
            Asset(
                name="Emergency Fund",
                type="taxable",
                balance=0,
                expected_return=0,
                market_exposed=False,
            ),
        ],
        expenses=[Expense(name="Living", amount=12_000, inflation_adjusted=False)],
        assumptions=_assumptions(cash_buffer_months=2),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.assets["Emergency Fund"] == pytest.approx(2_000)
    assert snapshot.assets["Brokerage"] == pytest.approx(snapshot.savings - 2_000)


def test_retirement_event_truncates_income_with_an_explicit_future_end_date() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(
                name="Job",
                owner="Primary",
                amount=100_000,
                growth_rate=0,
                end_year=2030,
            )
        ],
        life_events=[
            LifeEvent(name="Retire", year=2026, type="retirement", details={})
        ],
    )

    assert run_simulation(scenario).snapshots[0].gross_income == 0


def test_explicit_market_exposure_overrides_a_cash_like_name() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="Cash Growth ETF",
                type="taxable",
                balance=100,
                tax_basis=0,
                expected_return=0,
                market_exposed=True,
            )
        ],
        expenses=[Expense(name="Living", amount=100, inflation_adjusted=False)],
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.capital_gains_tax == pytest.approx(15)
    assert snapshot.shortfall_debt == pytest.approx(15)


def test_future_long_term_gain_thresholds_follow_the_modeled_policy_inflation() -> None:
    scenario = Scenario(
        name="Future gain thresholds",
        person=PersonConfig(
            name="Primary",
            birth_year=1990,
            retirement_age=90,
            life_expectancy=95,
        ),
        projection_end_age=66,
        start_year=2056,
        life_events=[
            LifeEvent(
                name="Gain",
                year=2056,
                type="windfall",
                details={"amount": 150_000, "tax_treatment": "capital_gains"},
            )
        ],
        assumptions=_assumptions(
            inflation_rate=0.02,
            federal_standard_deduction=0,
        ),
    )

    snapshot = run_simulation(scenario).snapshots[0]

    assert snapshot.federal_tax == 0


def test_irs_access_gap_accounts_for_elapsed_projection_time() -> None:
    assumptions = _assumptions(
        irs_retirement_age=59.5,
        irs_retirement_age_increase_per_decade=1.0,
    )

    assert assumptions.get_years_until_irs_access(60, years_from_start=20) == pytest.approx(
        1.5 / 0.9
    )


def test_positive_net_windfall_is_nontaxable_cash_and_repays_debt_before_targeting() -> None:
    scenario = _one_year_scenario(
        projection_end_age=61,
        assets=[Asset(name="Brokerage", type="taxable", balance=0, expected_return=0)],
        expenses=[
            Expense(
                name="One-year expense",
                amount=100,
                inflation_adjusted=False,
                end_year=2026,
            )
        ],
        life_events=[
            LifeEvent(
                name="Gift",
                year=2027,
                type="windfall",
                details={
                    "amount": 100,
                    "tax_treatment": "net",
                    "target_asset": "Brokerage",
                },
            )
        ],
    )

    first, second = run_simulation(scenario).snapshots

    assert first.shortfall_debt == pytest.approx(100)
    assert second.gross_income == pytest.approx(100)
    assert second.total_tax == 0
    assert second.debt_repaid == pytest.approx(100)
    assert second.shortfall_debt == 0
    assert second.assets["Brokerage"] == 0


def test_ownerless_earned_income_stops_at_primary_death() -> None:
    scenario = Scenario(
        name="Ownerless legacy wage",
        person=PersonConfig(
            name="Primary",
            birth_year=1990,
            retirement_age=65,
            life_expectancy=40,
        ),
        household_members=[
            PersonConfig(name="Partner", birth_year=2000, life_expectancy=80)
        ],
        income_sources=[IncomeSource(name="Legacy job", amount=100, growth_rate=0)],
        assumptions=_assumptions(),
        start_year=2026,
    )

    snapshots = {snapshot.year: snapshot for snapshot in run_simulation(scenario).snapshots}

    assert snapshots[2030].gross_income == pytest.approx(100)
    assert snapshots[2031].gross_income == 0


def test_deceased_owner_hsa_stops_receiving_contributions() -> None:
    scenario = Scenario(
        name="HSA after death",
        person=PersonConfig(
            name="Primary",
            birth_year=1990,
            retirement_age=65,
            life_expectancy=40,
        ),
        household_members=[
            PersonConfig(name="Partner", birth_year=2000, life_expectancy=80)
        ],
        income_sources=[
            IncomeSource(
                name="Household passive income",
                income_type="passive",
                amount=20_000,
                growth_rate=0,
            )
        ],
        assets=[
            Asset(
                name="Primary HSA",
                owner="Primary",
                type="hsa",
                balance=0,
                expected_return=0,
            )
        ],
        assumptions=_assumptions(federal_standard_deduction=1_000_000),
        start_year=2026,
    )

    snapshots = {snapshot.year: snapshot for snapshot in run_simulation(scenario).snapshots}

    assert snapshots[2030].assets["Primary HSA"] > 0
    assert snapshots[2031].assets["Primary HSA"] == pytest.approx(
        snapshots[2030].assets["Primary HSA"]
    )


def test_ownerless_retirement_accounts_bind_to_primary_and_stop_after_death() -> None:
    scenario = Scenario(
        name="Ownerless legacy retirement accounts",
        person=PersonConfig(
            name="Primary",
            birth_year=1990,
            retirement_age=65,
            life_expectancy=40,
        ),
        household_members=[
            PersonConfig(name="Partner", birth_year=2000, retirement_age=65)
        ],
        projection_end_age=42,
        income_sources=[
            IncomeSource(name="Primary job", owner="Primary", amount=100_000),
            IncomeSource(name="Partner job", owner="Partner", amount=100_000),
        ],
        assets=[
            Asset(name="Legacy 401k", type="401k", balance=0, expected_return=0),
            Asset(name="Legacy Roth", type="roth_ira", balance=0, expected_return=0),
        ],
        assumptions=_assumptions(federal_standard_deduction=1_000_000),
        start_year=2026,
    )

    snapshots = {snapshot.year: snapshot for snapshot in run_simulation(scenario).snapshots}

    assert snapshots[2030].assets["Legacy 401k"] > 0
    assert snapshots[2030].assets["Legacy Roth"] > 0
    for year in (2031, 2032):
        assert snapshots[year].assets["Legacy 401k"] == pytest.approx(
            snapshots[2030].assets["Legacy 401k"]
        )
        assert snapshots[year].assets["Legacy Roth"] == pytest.approx(
            snapshots[2030].assets["Legacy Roth"]
        )


def test_fire_screen_applies_taxable_embedded_gain_haircut() -> None:
    scenario = _one_year_scenario(
        assets=[
            Asset(
                name="Brokerage",
                type="taxable",
                balance=2_700_000,
                tax_basis=0,
                expected_return=0,
                market_exposed=True,
            )
        ],
        expenses=[Expense(name="Living", amount=100_000, inflation_adjusted=False)],
    )

    result = run_simulation(scenario)
    snapshot = result.snapshots[0]

    assert snapshot.fire_net_worth < 2_500_000
    assert result.milestones["fire_number"] is None


def test_engine_created_fallback_is_consistently_accessible_and_fire_eligible() -> None:
    scenario = _one_year_scenario(
        income_sources=[
            IncomeSource(name="Passive income", income_type="passive", amount=100_000)
        ],
        expenses=[Expense(name="Living", amount=1_000, inflation_adjusted=False)],
    )

    result = run_simulation(scenario)
    snapshot = result.snapshots[0]

    assert snapshot.assets["Taxable Brokerage"] > 0
    assert snapshot.post_tax_accessible_net_worth == pytest.approx(
        snapshot.assets["Taxable Brokerage"]
    )
    assert snapshot.fire_net_worth == pytest.approx(
        snapshot.assets["Taxable Brokerage"]
    )
    assert result.milestones["fire_number"] == 2026


def test_shortfall_debt_offsets_retirement_capital_when_it_unlocks() -> None:
    scenario = Scenario(
        name="Debt before retirement access",
        person=PersonConfig(
            name="Primary",
            birth_year=1968,
            retirement_age=90,
            life_expectancy=60,
        ),
        projection_end_age=60,
        assets=[
            Asset(
                name="401k",
                owner="Primary",
                type="401k",
                balance=3_000_000,
                expected_return=0,
            )
        ],
        expenses=[
            Expense(
                name="One-time gap",
                amount=1_000_000,
                inflation_adjusted=False,
                end_year=2026,
            ),
            Expense(
                name="Living",
                amount=100_000,
                inflation_adjusted=False,
                start_year=2027,
            ),
        ],
        assumptions=_assumptions(
            fire_expense_basis="current",
            retirement_withdrawal_tax_rate=0,
        ),
        start_year=2026,
    )

    result = run_simulation(scenario)
    final = result.snapshots[-1]

    assert final.shortfall_debt > 1_000_000
    assert final.assets["401k"] > 2_500_000
    assert final.fire_net_worth < 2_500_000
    assert result.milestones["fire_number"] is None
