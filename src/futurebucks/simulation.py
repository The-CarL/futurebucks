"""Year-by-year financial simulation engine."""

from copy import deepcopy
import math
from typing import Literal, Protocol, cast

from futurebucks.household import LoanBook, take_required_distributions
from futurebucks.models import (
    InstallmentLoan,
    PurchaseFinding,
    GoalFunding,
    YearlyLedger,
    Scenario,
    YearlySnapshot,
    SimulationResult,
    IncomeSource,
    Asset,
    Expense,
    LifeEvent,
    Distribution,
    PersonConfig,
)
from futurebucks.policy import POLICY, federal_brackets, filing_status_for, policy_amount, scenario_state_rate
from futurebucks.tax_engine import (
    calculate_taxes,
    calculate_capital_gains_tax,
    BASE_YEAR,
    BASE_LTCG_FIFTEEN_RATE_MAX_MFJ,
    BASE_LTCG_ZERO_RATE_MAX_MFJ,
    SOCIAL_SECURITY_RATE,
    MEDICARE_RATE,
    MEDICARE_ADDITIONAL_RATE,
    MEDICARE_ADDITIONAL_THRESHOLD,
    TaxBreakdown,
)


# Asset types that are locked until IRS retirement age (penalty for early withdrawal)
RETIREMENT_ACCOUNT_TYPES = {"401k", "roth_ira", "traditional_ira", "hsa"}
TaxBasisState = dict[str, float]


class SampleProvider(Protocol):
    def get_asset_return(self, asset_name: str, year_index: int) -> float: ...
    def get_income_growth(self, source_name: str, year_index: int) -> float: ...
    def get_inflation_rate(self, year_index: int, category: str = "general") -> float: ...


class UnderfundedPurchase(ValueError):
    def __init__(self, event_name: str, year: int, required: float, available: float,
                 *, month: int = 1, event_index: int = -1, cost: float | None = None):
        self.event_index = event_index
        self.month = month
        self.cost = required if cost is None else cost
        self.gap = required - available
        self.prior_findings: list[PurchaseFinding] = []
        self.event_name = event_name
        self.year = year
        self.required = required
        self.available = available
        super().__init__(f"Asset purchase event '{event_name}' is underfunded in {year}: "
                         f"requires {required:,.2f}, available {available:,.2f}")


def _add_tax_basis(
    tax_bases: TaxBasisState | None,
    asset_name: str,
    amount: float,
) -> None:
    """Record after-tax principal added to an asset."""
    if tax_bases is not None and amount > 0:
        tax_bases[asset_name] = tax_bases.get(asset_name, 0.0) + amount


def _reduce_tax_basis_pro_rata(
    tax_bases: TaxBasisState | None,
    asset_name: str,
    balance_before: float,
    gross_draw: float,
) -> float:
    """Reduce basis proportionally and return the principal removed."""
    if tax_bases is None or balance_before <= 0 or gross_draw <= 0:
        return 0.0
    current_basis = max(0.0, tax_bases.get(asset_name, 0.0))
    basis_removed = current_basis * min(1.0, gross_draw / balance_before)
    tax_bases[asset_name] = max(0.0, current_basis - basis_removed)
    return basis_removed


def _is_cash_like_asset(name: str, config: Asset | None = None) -> bool:
    """Return whether a taxable account is modeled as cash rather than securities."""
    if (
        config is not None
        and config.type == "taxable"
        and config.market_exposed is not None
    ):
        return not config.market_exposed
    lower_name = name.lower()
    return any(token in lower_name for token in ("cash", "saving", "checking"))


def _initialize_tax_bases(asset_configs: list[Asset]) -> TaxBasisState:
    """Create mutable cost-basis state for taxable assets.

    Cash-like accounts begin with basis equal to balance. For an investment
    account with no declared basis, preserve the prior conservative assumption
    that half of the opening balance is unrealized gain. All later after-tax
    deposits and pro-rata sales update this state.
    """
    tax_bases: TaxBasisState = {}
    for config in asset_configs:
        if config.type != "taxable":
            continue
        if config.tax_basis is not None:
            basis = config.tax_basis
        elif _is_cash_like_asset(config.name, config):
            basis = config.balance
        else:
            basis = config.balance * 0.50
        tax_bases[config.name] = basis
    return tax_bases


def _bounded_annual_rate(rate: float, context: str) -> float:
    """Return a finite annual rate whose loss is limited to 100 percent."""
    if not math.isfinite(rate):
        raise ValueError(f"{context} must be finite")
    return max(-1.0, rate)


def _calculate_accessible_net_worth(
    assets: dict[str, float],
    asset_configs: list[Asset],
) -> float:
    """Calculate net worth from non-retirement accounts only.

    These are liquid funds accessible before IRS retirement age without
    penalty. A retained primary residence and any asset explicitly marked
    non-liquid or excluded from FIRE are not bridge capital.

    Excludes:
    - 401k, Traditional IRA, Roth IRA, HSA (locked until ~59.5)

    Note: Roth contributions (not earnings) can technically be withdrawn
    penalty-free, but we take a conservative approach and exclude all Roth.
    """
    config_by_name = {a.name: a for a in asset_configs}
    accessible = 0.0

    for name, balance in assets.items():
        config = config_by_name.get(name)
        if config:
            if not getattr(config, "include_in_fire", True):
                continue
            if getattr(config, "is_primary_residence", False):
                continue
            if not getattr(config, "liquid", True):
                continue
            if config.type not in RETIREMENT_ACCOUNT_TYPES:
                accessible += balance

    return accessible


def _calculate_roth_ira_limit(
    income: float,
    base_limit: float,
    phase_out_start: float,
    phase_out_end: float,
) -> float:
    """Calculate Roth IRA contribution limit based on income phase-out.

    Args:
        income: Modified Adjusted Gross Income (MAGI)
        base_limit: Base IRA contribution limit for the year
        phase_out_start: Income where phase-out begins
        phase_out_end: Income where contributions are fully phased out

    Returns:
        Maximum Roth IRA contribution allowed
    """
    if income <= phase_out_start:
        return base_limit
    elif income >= phase_out_end:
        return 0.0
    else:
        # Linear phase-out
        phase_out_range = phase_out_end - phase_out_start
        income_over = income - phase_out_start
        reduction_ratio = income_over / phase_out_range
        return base_limit * (1 - reduction_ratio)


def _is_active(item: IncomeSource | Expense, year: int) -> bool:
    """Check if an income source or expense is active in a given year."""
    if item.start_year is not None and year < item.start_year:
        return False
    if item.end_year is not None and year > item.end_year:
        return False
    return True


def _active_fraction(item: IncomeSource | Expense, year: int) -> float:
    """Return the fraction of a calendar year an annual item is active."""
    if not _is_active(item, year):
        return 0.0

    start_month = int(getattr(item, "start_month", 1)) if item.start_year == year else 1
    end_month = int(getattr(item, "end_month", 12)) if item.end_year == year else 12
    if end_month < start_month:
        return 0.0
    return (end_month - start_month + 1) / 12.0


def _scenario_people(scenario: Scenario) -> list[PersonConfig]:
    """Return primary and additional household members without duplicating names."""
    people = [scenario.person, *scenario.household_members]
    unique: dict[str, PersonConfig] = {}
    for person in people:
        unique[person.name] = person
    return list(unique.values())


def _retirement_years(scenario: Scenario) -> dict[str, int]:
    return {
        getattr(person, "name"): getattr(person, "birth_year")
        + getattr(person, "retirement_age")
        for person in _scenario_people(scenario)
    }


def _death_years(scenario: Scenario) -> dict[str, int]:
    """Return each household member's final modeled living year."""
    return {
        person.name: person.birth_year + person.life_expectancy
        for person in _scenario_people(scenario)
    }


def _source_income_amount(
    source: IncomeSource,
    year: int,
    start_year: int,
    retirement_year: int | None,
    retirement_years: dict[str, int] | None,
    growth_rate_overrides: dict[str, float] | None,
    death_years: dict[str, int] | None = None,
) -> float:
    """Calculate one source's annual cash income with owner and month semantics."""
    active_fraction = _active_fraction(source, year)
    if active_fraction <= 0:
        return 0.0

    source_type = getattr(source, "income_type", "wages")
    owner = getattr(source, "owner", None)
    death_owner = owner
    if death_owner is None and source_type in {
        "wages",
        "self_employment",
        "unemployment",
        "social_security",
    }:
        death_owner = next(iter(death_years), None) if death_years is not None else None
    if (
        death_owner is not None
        and death_years is not None
        and year > death_years.get(death_owner, year)
    ):
        return 0.0
    owner_retirement_year = (
        retirement_years.get(owner)
        if retirement_years is not None and owner is not None
        else retirement_year
    )
    retirement_stops_source = (
        source_type in {"wages", "self_employment"}
        and not getattr(source, "continues_after_retirement", False)
    )
    if (
        retirement_stops_source
        and owner_retirement_year is not None
        and year > owner_retirement_year
    ):
        return 0.0

    source_start = source.start_year or start_year
    years_active = max(0, year - source_start)
    if growth_rate_overrides and source.name in growth_rate_overrides:
        growth_rate = growth_rate_overrides[source.name]
    else:
        growth_rate = float(source.growth_rate.mean)
    growth_rate = _bounded_annual_rate(growth_rate, f"Growth rate for '{source.name}'")
    return source.amount * ((1 + growth_rate) ** years_active) * active_fraction


def _calculate_gross_income(
    income_sources: list[IncomeSource],
    year: int,
    start_year: int,
    retirement_year: int | None = None,
    growth_rate_overrides: dict[str, float] | None = None,
    retirement_years: dict[str, int] | None = None,
    death_years: dict[str, int] | None = None,
) -> float:
    """Calculate total gross income for a year.

    Args:
        income_sources: List of income sources
        year: Current year
        start_year: Simulation start year
        retirement_year: Year when person retires (income stops if no explicit end_year)
        growth_rate_overrides: Optional dict of source_name -> growth_rate for Monte Carlo
    """
    return sum(
        _source_income_amount(
            source,
            year,
            start_year,
            retirement_year,
            retirement_years,
            growth_rate_overrides,
            death_years,
        )
        for source in income_sources
    )


def _calculate_income_by_tax_class(
    income_sources: list[IncomeSource],
    year: int,
    start_year: int,
    retirement_year: int | None,
    retirement_years: dict[str, int] | None = None,
    growth_rate_overrides: dict[str, float] | None = None,
    death_years: dict[str, int] | None = None,
) -> tuple[float, dict[str, float], float]:
    """Return total income, wage income by owner, and non-wage income."""
    wage_by_owner: dict[str, float] = {}
    non_wage_income = 0.0
    for source in income_sources:
        amount = _source_income_amount(
            source,
            year,
            start_year,
            retirement_year,
            retirement_years,
            growth_rate_overrides,
            death_years,
        )
        income_type = getattr(source, "income_type", "wages")
        if income_type in {"wages", "self_employment"}:
            owner = getattr(source, "owner", None) or "__household__"
            wage_by_owner[owner] = wage_by_owner.get(owner, 0.0) + amount
        else:
            non_wage_income += amount
    return sum(wage_by_owner.values()) + non_wage_income, wage_by_owner, non_wage_income


def _calculate_runtime_income_by_tax_class(
    income_sources: list[IncomeSource],
    income_amounts: dict[str, float],
    year: int,
    retirement_year: int | None,
    retirement_years: dict[str, int] | None = None,
    death_years: dict[str, int] | None = None,
    default_owner: str | None = None,
    income_by_source: dict[str, float] | None = None,
) -> tuple[
    float,
    dict[str, float],
    dict[str, float],
    float,
    float,
    float,
    float,
]:
    """Classify already-compounded runtime income amounts.

    Returns total cash income, wages by owner, non-wage income, and Social
    Security cash income, and realized long-term capital gains.
    """
    wage_by_owner: dict[str, float] = {}
    self_employment_by_owner: dict[str, float] = {}
    non_wage_income = 0.0
    social_security_income = 0.0
    capital_gains_income = 0.0
    non_taxable_income = 0.0
    for source in income_sources:
        fraction = _active_fraction(source, year)
        if fraction <= 0:
            continue
        source_type = source.income_type
        death_owner = source.owner
        if death_owner is None and source_type in {
            "wages",
            "self_employment",
            "unemployment",
            "social_security",
        }:
            death_owner = (
                next(iter(death_years), None) if death_years is not None else None
            )
        if (
            death_owner is not None
            and death_years is not None
            and year > death_years.get(death_owner, year)
        ):
            continue
        owner_retirement_year = (
            retirement_years.get(source.owner)
            if retirement_years is not None and source.owner is not None
            else retirement_year
        )
        if (
            source_type in {"wages", "self_employment"}
            and not source.continues_after_retirement
            and owner_retirement_year is not None
            and year > owner_retirement_year
        ):
            continue
        amount = income_amounts.get(source.name, source.amount) * fraction
        if income_by_source is not None:
            income_by_source[source.name] = amount
        if source_type == "wages":
            owner = source.owner or default_owner or "__household__"
            wage_by_owner[owner] = wage_by_owner.get(owner, 0.0) + amount
        elif source_type == "self_employment":
            owner = source.owner or default_owner or "__household__"
            self_employment_by_owner[owner] = (
                self_employment_by_owner.get(owner, 0.0) + amount
            )
        else:
            non_wage_income += amount
            if source_type == "social_security":
                social_security_income += amount
            elif source_type == "capital_gains":
                capital_gains_income += amount
            elif source_type == "non_taxable":
                non_taxable_income += amount
    total = (
        sum(wage_by_owner.values())
        + sum(self_employment_by_owner.values())
        + non_wage_income
    )
    return (
        total,
        wage_by_owner,
        self_employment_by_owner,
        non_wage_income,
        social_security_income,
        capital_gains_income,
        non_taxable_income,
    )


def _calculate_targeted_runtime_income(
    income_sources: list[IncomeSource],
    income_amounts: dict[str, float],
    year: int,
    retirement_year: int | None,
    retirement_years: dict[str, int] | None = None,
    death_years: dict[str, int] | None = None,
) -> dict[str, float]:
    """Return active gross income earmarked for each taxable destination.

    Targeting controls where remaining after-tax cash is placed; it never
    creates money or bypasses taxes, expenses, debt repayment, or deductible
    contribution limits.
    """
    targeted: dict[str, float] = {}
    for source in income_sources:
        if source.target_asset is None:
            continue
        source_type = source.income_type
        death_owner = source.owner
        if death_owner is None and source_type in {
            "wages",
            "self_employment",
            "unemployment",
            "social_security",
        }:
            death_owner = (
                next(iter(death_years), None) if death_years is not None else None
            )
        if (
            death_owner is not None
            and death_years is not None
            and year > death_years.get(death_owner, year)
        ):
            continue
        fraction = _active_fraction(source, year)
        if fraction <= 0:
            continue
        owner_retirement_year = (
            retirement_years.get(source.owner)
            if retirement_years is not None and source.owner is not None
            else retirement_year
        )
        if (
            source.income_type in {"wages", "self_employment"}
            and not source.continues_after_retirement
            and owner_retirement_year is not None
            and year > owner_retirement_year
        ):
            continue
        amount = income_amounts.get(source.name, source.amount) * fraction
        targeted[source.target_asset] = targeted.get(source.target_asset, 0.0) + amount
    return targeted


def _calculate_expenses(
    expenses: list[Expense],
    year: int,
    start_year: int,
    inflation_rate: float,
    inflation_rate_overrides: dict[str, float] | None = None,
) -> float:
    """Calculate total expenses for a year.

    Args:
        expenses: List of expense items
        year: Current simulation year
        start_year: First year of simulation
        inflation_rate: Default inflation rate (general)
        inflation_rate_overrides: Optional dict of category -> rate for Monte Carlo
    """
    total = 0.0
    for expense in expenses:
        active_fraction = _active_fraction(expense, year)
        if active_fraction <= 0:
            continue

        expense_start = expense.start_year or start_year
        years_active = max(0, year - expense_start)

        if expense.inflation_adjusted:
            # Use category-specific inflation rate if available
            category = getattr(expense, "inflation_category", "general")
            if inflation_rate_overrides and category in inflation_rate_overrides:
                rate = inflation_rate_overrides[category]
            else:
                rate = inflation_rate

            rate = _bounded_annual_rate(rate, f"Inflation rate for '{expense.name}'")
            amount = expense.amount * ((1 + rate) ** years_active)
        else:
            amount = expense.amount

        total += amount * active_fraction

    return total


def _calculate_healthcare_expenses(
    scenario: "Scenario",
    year: int,
    start_year: int,
    healthcare_inflation_rate: float,
) -> float:
    """Calculate healthcare expenses for a year.

    Args:
        scenario: The scenario configuration
        year: Current simulation year
        start_year: First year of simulation
        healthcare_inflation_rate: Healthcare-specific inflation rate

    Returns:
        Annual healthcare cost (inflation-adjusted), or 0 if no healthcare config
    """
    if scenario.healthcare is None:
        return 0.0

    base_cost = _calculate_healthcare_base_expenses(scenario, year)

    if base_cost == 0.0:
        return 0.0

    # Apply healthcare inflation from simulation start
    years_active = max(0, year - start_year)
    healthcare_inflation_rate = _bounded_annual_rate(
        healthcare_inflation_rate, "Healthcare inflation rate"
    )
    return base_cost * ((1 + healthcare_inflation_rate) ** years_active)


def _calculate_healthcare_base_expenses(scenario: Scenario, year: int) -> float:
    """Return coverage-era household healthcare cost before price inflation."""
    return _household_healthcare_costs(scenario, year)[0]


def _household_healthcare_costs(scenario: Scenario, year: int) -> tuple[float, float]:
    if scenario.healthcare is None:
        return 0.0, 0.0
    ages = [year - p.birth_year for p in _scenario_people(scenario)
            if p.birth_year <= year <= p.birth_year + p.life_expectancy]
    return scenario.healthcare.household_costs(year, ages)


def _calculate_household_fica(
    wage_income_by_owner: dict[str, float],
    ss_wage_cap: float,
    self_employment_income_by_owner: dict[str, float] | None = None,
    medicare_threshold: float = MEDICARE_ADDITIONAL_THRESHOLD,
) -> float:
    """Apply payroll and self-employment tax with per-earner SS caps."""
    self_employment_income_by_owner = self_employment_income_by_owner or {}
    owners = set(wage_income_by_owner) | set(self_employment_income_by_owner)
    social_security = 0.0
    total_medicare_base = 0.0
    for owner in owners:
        wages = max(0.0, wage_income_by_owner.get(owner, 0.0))
        # Schedule SE generally applies the 15.3% tax to 92.35% of net
        # self-employment earnings. W-2 wages consume the SS cap first.
        se_tax_base = max(
            0.0, self_employment_income_by_owner.get(owner, 0.0)
        ) * 0.9235
        wage_ss_base = min(wages, ss_wage_cap)
        se_ss_base = min(se_tax_base, max(0.0, ss_wage_cap - wage_ss_base))
        social_security += wage_ss_base * SOCIAL_SECURITY_RATE
        social_security += se_ss_base * (SOCIAL_SECURITY_RATE * 2)
        total_medicare_base += wages + (se_tax_base * 2)

    wages_total = sum(max(0.0, amount) for amount in wage_income_by_owner.values())
    se_additional_base = sum(
        max(0.0, amount) * 0.9235
        for amount in self_employment_income_by_owner.values()
    )
    # The doubled portion above represents both halves of the regular 2.9%
    # self-employment Medicare tax. Convert the combined base to the employee
    # rate for one calculation.
    medicare = total_medicare_base * MEDICARE_RATE
    medicare += (
        max(
            0.0,
            wages_total + se_additional_base - medicare_threshold,
        )
        * MEDICARE_ADDITIONAL_RATE
    )
    return social_security + medicare


def _calculate_income_taxes_with_capital_gains(
    *,
    ordinary_gross_income: float,
    capital_gains_income: float,
    pre_tax_deductions: float,
    standard_deduction: float,
    state_standard_deduction: float,
    state_rate: float,
    federal_brackets: list[tuple[float, float]],
    ss_wage_cap: float,
    ltcg_zero_rate_max: float = BASE_LTCG_ZERO_RATE_MAX_MFJ,
    ltcg_fifteen_rate_max: float = BASE_LTCG_FIFTEEN_RATE_MAX_MFJ,
) -> TaxBreakdown:
    """Calculate ordinary and realized-gain income taxes without payroll tax."""
    tax_result = calculate_taxes(
        gross_income=ordinary_gross_income,
        pre_tax_deductions=pre_tax_deductions,
        standard_deduction=standard_deduction,
        state_rate=state_rate,
        federal_brackets=federal_brackets,
        ss_wage_cap=ss_wage_cap,
        employment_income=0.0,
        state_standard_deduction=state_standard_deduction,
    )
    ordinary_after_pre_tax = max(
        0.0, ordinary_gross_income - pre_tax_deductions
    )
    unused_federal_deduction = max(
        0.0, standard_deduction - ordinary_after_pre_tax
    )
    taxable_capital_gains = max(
        0.0, capital_gains_income - unused_federal_deduction
    )
    ordinary_taxable_income = max(
        0.0, ordinary_after_pre_tax - standard_deduction
    )
    tax_result.federal_tax += calculate_capital_gains_tax(
        taxable_capital_gains,
        ordinary_taxable_income,
        is_long_term=True,
        zero_rate_max=ltcg_zero_rate_max,
        fifteen_rate_max=ltcg_fifteen_rate_max,
    )

    unused_state_deduction = max(
        0.0, state_standard_deduction - ordinary_after_pre_tax
    )
    state_taxable_capital_gains = max(
        0.0, capital_gains_income - unused_state_deduction
    )
    tax_result.state_tax += state_taxable_capital_gains * state_rate
    tax_result.total_tax = tax_result.federal_tax + tax_result.state_tax
    return tax_result


def _calculate_configured_social_security(
    scenario: Scenario,
    year: int,
    start_year: int,
    inflation_rate: float,
    inflation_factor: float | None = None,
) -> float:
    """Return household Social Security cash benefits in nominal dollars."""
    total = 0.0
    years_from_start = max(0, year - start_year)
    benefit_factor = (
        inflation_factor
        if inflation_factor is not None
        else (1 + inflation_rate) ** years_from_start
    )
    for person in _scenario_people(scenario):
        if year > person.birth_year + person.life_expectancy:
            continue
        start_age = getattr(person, "social_security_start_age", 67)
        benefit = getattr(person, "social_security_annual_benefit", 0.0)
        if year - getattr(person, "birth_year") >= start_age:
            total += benefit * benefit_factor
    return total


def _calculate_post_tax_accessible_net_worth(
    assets: dict[str, float],
    asset_configs: list[Asset],
    tax_bases: TaxBasisState | None = None,
) -> float:
    """Return liquid FIRE bridge capital after modeled taxable-sale drag."""
    configs = {config.name: config for config in asset_configs}
    total = 0.0
    for name, balance in assets.items():
        config = configs.get(name)
        if config is None:
            continue
        if config.type in RETIREMENT_ACCOUNT_TYPES:
            continue
        if not getattr(config, "include_in_fire", True):
            continue
        if getattr(config, "is_primary_residence", False):
            continue
        if not config.liquid:
            continue
        if config.type == "taxable" and not _is_cash_like_asset(name, config):
            if tax_bases is not None:
                basis = max(0.0, tax_bases.get(name, 0.0))
            elif config.tax_basis is not None:
                basis = config.tax_basis
            else:
                basis = balance * 0.50
            gain = max(0.0, balance - basis)
            total += balance - (gain * 0.15)
        else:
            total += balance
    return total


def _calculate_post_tax_retirement_net_worth(
    assets: dict[str, float],
    asset_configs: list[Asset],
    withdrawal_tax_rate: float,
) -> float:
    """Return retirement balances after their modeled withdrawal tax drag."""
    total = 0.0
    for config in asset_configs:
        if config.type not in RETIREMENT_ACCOUNT_TYPES:
            continue
        if not getattr(config, "include_in_fire", True):
            continue
        balance = assets.get(config.name, 0.0)
        if config.type == "roth_ira":
            total += balance
        else:
            total += balance * (1 - withdrawal_tax_rate)
    return total


def _apply_life_events(
    year: int,
    income_sources: list[IncomeSource],
    expenses: list[Expense],
    assets: dict[str, float],
    events: list[LifeEvent],
    inflation_rate: float,
    start_year: int,
    tax_bases: TaxBasisState | None = None,
    asset_configs: list[Asset] | None = None,
    processing_month: int | None = None,
    primary_owner: str | None = None,
    purchase_findings: list[PurchaseFinding] | None = None,
    previous_purchase_findings: list[PurchaseFinding] | None = None,
    home_names: set[str] | None = None,
    event_indices: dict[int, int] | None = None,
    loans: LoanBook | None = None,
    goal_funding: list[GoalFunding] | None = None,
) -> tuple[list[IncomeSource], list[Expense], dict[str, float], float]:
    """Apply life events for a given year.

    Returns updated income sources, expenses, assets, and any windfall amount.
    """
    windfall = 0.0

    for event in events:
        effective_year = (
            int(event.details.get("liquidity_year", event.year))
            if event.type == "windfall"
            else event.year
        )
        if effective_year != year:
            continue
        effective_month = (
            event.month
            if event.type != "windfall" or effective_year == event.year
            else 1
        )
        if processing_month is not None and effective_month != processing_month:
            continue

        if event.type == "income_change":
            source_name = event.details.get("source_name", "Primary Job")
            end_source_name = event.details.get("end_source_name", source_name)
            event_month = int(event.details.get("start_month", event.month))
            prior_source: IncomeSource | None = None

            for index, source in enumerate(income_sources):
                if source.name != end_source_name:
                    continue
                prior_source = source
                end_year = year if event_month > 1 else year - 1
                end_month = event_month - 1 if event_month > 1 else 12
                if source.end_year is not None:
                    end_year, end_month = min(
                        (source.end_year, source.end_month), (end_year, end_month)
                    )
                # Preserve the outgoing source as a partial-year historical
                # stream while keeping its public name available for the new
                # stream and future events.
                historical_name = (
                    f"{source.name} [through {end_year}-{end_month:02d}]"
                    if source_name == end_source_name
                    else source.name
                )
                income_sources[index] = source.model_copy(
                    update={
                        "name": historical_name,
                        "end_year": end_year,
                        "end_month": end_month,
                    }
                )
                break

            # An income_change may be used solely to stop a source.
            if "new_amount" not in event.details:
                continue

            new_source = IncomeSource(
                name=source_name,
                amount=event.details["new_amount"],
                growth_rate=event.details.get(
                    "growth_rate",
                    prior_source.growth_rate if prior_source is not None else 0.03,
                ),
                start_year=year,
                start_month=event_month,
                end_year=year if "end_month" in event.details else None,
                end_month=int(event.details.get("end_month", 12)),
                target_asset=prior_source.target_asset if prior_source is not None else None,
                owner=event.details.get(
                    "owner", prior_source.owner if prior_source is not None else None
                ),
                income_type=event.details.get(
                    "income_type",
                    prior_source.income_type if prior_source is not None else "wages",
                ),
                continues_after_retirement=(
                    prior_source.continues_after_retirement
                    if prior_source is not None
                    else False
                ),
            )
            replacement_index = next(
                (
                    index
                    for index, source in enumerate(income_sources)
                    if source.name == source_name
                ),
                None,
            )
            if replacement_index is None:
                income_sources.append(new_source)
            else:
                income_sources[replacement_index] = new_source

        elif event.type == "expense_change":
            expense_name = event.details.get("expense_name", "New Expense")
            new_amount = event.details.get("new_amount", 0)
            inflation_adjusted = event.details.get("inflation_adjusted", True)

            found = False
            event_month = int(event.details.get("start_month", event.month))
            if event.details.get("one_time"):
                # The expense engine prorates annualized amounts by active months.
                # One active month with a 12x annual rate spends this exact lump sum.
                event_id = event_indices[id(event)] if event_indices is not None else events.index(event)
                expenses.append(Expense(
                    name=f"{expense_name} [payment {event_id}]", amount=float(new_amount) * 12,
                    start_year=year, start_month=event_month, end_year=year, end_month=event_month,
                    inflation_adjusted=False, hsa_qualified=event.details.get("hsa_qualified", False),
                    goal_name=event.details.get("goal_name", expense_name),
                    funding_account=event.details.get("funding_account"),
                ))
                continue
            for i, expense in enumerate(expenses):
                if expense.name == expense_name:
                    end_year = year if event_month > 1 else year - 1
                    end_month = event_month - 1 if event_month > 1 else 12
                    old_end = (
                        (expense.end_year, expense.end_month)
                        if expense.end_year is not None else None
                    )
                    if old_end is not None:
                        end_year, end_month = min(old_end, (end_year, end_month))
                    planned_end = old_end if old_end and old_end >= (year, event_month) else None
                    new_end_year = event.details.get("end_year", planned_end[0] if planned_end else None)
                    new_end_month = event.details.get("end_month", planned_end[1] if planned_end else 12)
                    expenses[i] = expense.model_copy(
                        update={
                            "name": f"{expense.name} [through {end_year}-{end_month:02d}]",
                            "end_year": end_year,
                            "end_month": end_month,
                        }
                    )
                    expenses.append(Expense(
                        name=expense_name,
                        amount=new_amount,
                        inflation_adjusted=event.details.get(
                            "inflation_adjusted", expense.inflation_adjusted
                        ),
                        hsa_qualified=event.details.get("hsa_qualified", expense.hsa_qualified),
                        goal_name=event.details.get("goal_name", expense.goal_name),
                        funding_account=event.details.get("funding_account", expense.funding_account),
                        start_year=year,
                        start_month=event_month,
                        end_year=new_end_year,
                        end_month=new_end_month,
                        inflation_category=event.details.get(
                            "inflation_category", expense.inflation_category
                        ),
                    ))
                    found = True
                    break

            if not found:
                expenses.append(
                    Expense(
                        name=expense_name,
                        amount=new_amount,
                        inflation_adjusted=inflation_adjusted,
                        hsa_qualified=event.details.get("hsa_qualified", False),
                        goal_name=event.details.get("goal_name"),
                        funding_account=event.details.get("funding_account"),
                        start_year=year,
                        start_month=event_month,
                        end_year=event.details.get("end_year"),
                        end_month=int(event.details.get("end_month", 12)),
                        inflation_category=event.details.get(
                            "inflation_category", "general"
                        ),
                    )
                )

        elif event.type == "windfall":
            amount = _require_finite_event_amount(
                event.details.get("amount", 0), "amount", event
            )
            target_asset = event.details.get("target_asset")
            tax_treatment = event.details.get(
                "tax_treatment", "net" if target_asset is not None else "ordinary_income"
            )

            routed_income = (
                tax_treatment in {"wages", "capital_gains"}
                or (tax_treatment == "ordinary_income" and target_asset is not None)
                or tax_treatment == "net"
            )
            if routed_income and amount >= 0:
                event_source_name = f"{event.name} [{year}]"
                if any(source.name == event_source_name for source in income_sources):
                    raise ValueError(
                        f"Windfall event '{event.name}' creates duplicate income source "
                        f"'{event_source_name}'"
                    )
                start_month = event.month if year == event.year else 1
                if target_asset is not None and target_asset not in assets:
                    raise ValueError(
                        f"Windfall event '{event.name}' references unknown target asset "
                        f"'{target_asset}'"
                    )
                active_months = 13 - start_month
                # IncomeSource amounts are annual rates and therefore prorated
                # by month. Annualize this one-time payment so the event's
                # configured amount remains the actual lump sum received.
                annualized_amount = amount * 12 / active_months
                event_income_type: Literal[
                    "wages",
                    "capital_gains",
                    "passive",
                    "non_taxable",
                ]
                if tax_treatment == "wages":
                    event_income_type = "wages"
                elif tax_treatment == "capital_gains":
                    event_income_type = "capital_gains"
                elif tax_treatment == "net":
                    event_income_type = "non_taxable"
                else:
                    event_income_type = "passive"
                income_sources.append(
                    IncomeSource(
                        name=event_source_name,
                        amount=annualized_amount,
                        growth_rate=Distribution(mean=0.0),
                        start_year=year,
                        start_month=start_month,
                        end_year=year,
                        end_month=12,
                        owner=event.details.get("owner"),
                        income_type=event_income_type,
                        target_asset=target_asset,
                    )
                )
            elif target_asset is not None and tax_treatment == "net":
                if not isinstance(target_asset, str) or target_asset not in assets:
                    raise ValueError(
                        f"Windfall event '{event.name}' references unknown target asset "
                        f"'{target_asset}'"
                    )
                # `net` means the configured amount is already after tax.
                balance_before = assets[target_asset]
                resulting_balance = balance_before + amount
                if resulting_balance < 0:
                    raise ValueError(
                        f"Windfall event '{event.name}' is underfunded by target asset "
                        f"'{target_asset}'"
                    )
                assets[target_asset] = resulting_balance
                if amount >= 0:
                    _add_tax_basis(tax_bases, target_asset, amount)
                else:
                    _reduce_tax_basis_pro_rata(
                        tax_bases, target_asset, balance_before, -amount
                    )
            else:
                # Ordinary-income and capital-gain events are included in the
                # tax base. Capital-gain bracket support remains simplified by
                # the tax engine, but the receipt is never silently untaxed.
                if amount < 0:
                    raise ValueError(
                        f"Negative windfall event '{event.name}' requires a target asset"
                    )
                windfall += amount

        elif event.type == "asset_purchase":
            asset_name = event.details.get("asset_name", "New Asset")
            if not isinstance(asset_name, str) or not asset_name.strip():
                raise ValueError(
                    f"Asset purchase event '{event.name}' must provide a non-empty asset_name"
                )

            cost = _require_nonnegative_event_amount(
                event.details.get("cost", 0), "cost", event
            )
            asset_value = _require_nonnegative_event_amount(
                event.details.get("asset_value", cost), "asset_value", event
            )

            # Deduct from taxable or specified source
            source_asset = event.details.get("source_asset", "Taxable Brokerage")
            if not isinstance(source_asset, str) or source_asset not in assets:
                raise ValueError(
                    f"Asset purchase event '{event.name}' references unknown source asset "
                    f"'{source_asset}'"
                )
            source_config = next(
                (
                    config
                    for config in (asset_configs or [])
                    if config.name == source_asset
                ),
                None,
            )
            is_cash_source = _is_cash_like_asset(source_asset, source_config) or (
                source_config is not None
                and source_config.type == "taxable"
                and source_config.liquid
                and not source_config.is_primary_residence
                and source_config.market_exposed is False
            )
            if not is_cash_source:
                raise ValueError(
                    f"Asset purchase event '{event.name}' source '{source_asset}' must be "
                    "a liquid, non-market-exposed taxable cash account; sell investments "
                    "explicitly before purchase"
                )
            if asset_name in assets:
                raise ValueError(
                    f"Asset purchase event '{event.name}' would overwrite existing asset "
                    f"'{asset_name}'"
                )
            if asset_value > cost:
                raise ValueError(
                    f"Asset purchase event '{event.name}' has asset_value greater than cost; "
                    "financed purchases require an explicit liability model"
                )

            financing = event.details.get("financing", {})
            principal = float(financing.get("principal", 0))
            cash_due = cost - principal
            available = assets[source_asset]
            if math.isclose(available, cash_due, rel_tol=0.0, abs_tol=1e-8):
                cash_due = min(cash_due, available)
            gap = max(0.0, cash_due - available)
            event_index = event_indices[id(event)] if event_indices is not None else events.index(event)
            if gap:
                choice = event.details.get("on_shortfall", "skip" if event.details.get("optional") else "stop")
                if choice == "stop":
                    failure = UnderfundedPurchase(event.name, year, cash_due, available,
                                                  event_index=event_index, month=event.month, cost=cost)
                    failure.prior_findings = [*(previous_purchase_findings or []), *(purchase_findings or [])]
                    raise failure
                loan_name = None
                if choice == "finance":
                    terms = event.details["shortfall_loan"]
                    loan_name = terms["name"]
                    if loans is None:
                        raise ValueError("Financing a purchase requires a loan ledger")
                    loans.borrow(InstallmentLoan(name=loan_name, balance=gap, annual_rate=terms["annual_rate"],
                                                  remaining_months=terms["term_months"], collateral_asset=asset_name))
                    cash_due = available
                if purchase_findings is not None:
                    purchase_findings.append(PurchaseFinding(
                        event_index=event_index, event_name=event.name, year=year, month=event.month,
                        cost=cost, available=available, gap=gap,
                        action="financed" if choice == "finance" else "skipped", loan_name=loan_name,
                    ))
                if choice == "skip":
                    continue
            if principal:
                if loans is None:
                    raise ValueError("Financing a purchase requires a loan ledger")
                loans.borrow(InstallmentLoan(name=f"{asset_name} financing", balance=principal,
                                              annual_rate=financing["annual_rate"], remaining_months=financing["term_months"],
                                              collateral_asset=asset_name))

            if goal_funding is not None:
                goal_funding.append(GoalFunding(
                    name=event.name, kind="purchase", cost=cost, source_account=source_asset,
                    from_account=cash_due, source_gap=gap, planned_financing=principal, gap_financing=gap,
                ))
            assets[source_asset] -= cash_due
            _reduce_tax_basis_pro_rata(tax_bases, source_asset, available, cash_due)
            assets[asset_name] = asset_value
            if home_names is not None and event.details.get("is_primary_residence"):
                home_names.add(asset_name)
            _add_tax_basis(tax_bases, asset_name, asset_value)

        elif event.type == "child":
            annual_cost = event.details.get("annual_cost", 20000)
            child_name = event.details.get("name", f"Child (born {year})")
            end_year = event.details.get("end_year", year + 18)

            if any(expense.name == child_name for expense in expenses):
                raise ValueError(
                    f"Child event '{event.name}' would create duplicate expense name "
                    f"'{child_name}'"
                )

            expenses.append(
                Expense(
                    name=child_name,
                    amount=annual_cost,
                    inflation_adjusted=True,
                    start_year=year,
                    end_year=end_year,
                    start_month=event.month,
                    inflation_category=event.details.get(
                        "inflation_category", "general"
                    ),
                )
            )

        elif event.type == "retirement":
            owner = event.details.get("owner")
            event_month = event.month
            # End the selected owner's earned income sources. Passive and
            # Social Security streams continue unless explicitly ended.
            for i, source in enumerate(income_sources):
                if (
                    source.income_type in {"wages", "self_employment"}
                    and (owner is None or (source.owner or primary_owner) == owner)
                    and _is_active(source, year)
                    and not (
                        source.end_year == year and source.end_month < event_month
                    )
                ):
                    income_sources[i] = source.model_copy(
                        update={
                            "end_year": year if event_month > 1 else year - 1,
                            "end_month": event_month - 1 if event_month > 1 else 12,
                        }
                    )

    return income_sources, expenses, assets, windfall


def _validate_active_wage_sources(
    income_sources: list[IncomeSource],
    year: int,
) -> None:
    """Reject overlapping primary wage streams for one owner in a calendar year."""
    intervals_by_owner: dict[str, list[tuple[int, int, str]]] = {}
    for source in income_sources:
        if source.income_type not in {"wages", "self_employment"}:
            continue
        # A one-year earned-income item represents a bonus, severance, or
        # similar supplemental payment rather than a second ongoing job.
        if source.start_year is not None and source.start_year == source.end_year:
            continue
        if not _is_active(source, year):
            continue
        start_month = source.start_month if source.start_year == year else 1
        end_month = source.end_month if source.end_year == year else 12
        # Legacy scenarios did not identify owners, so multiple unassigned
        # household wages cannot safely be inferred to belong to one person.
        # Owner-aware scenarios are validated strictly.
        if source.owner is None:
            continue
        owner = source.owner
        intervals = intervals_by_owner.setdefault(owner, [])
        for other_start, other_end, other_name in intervals:
            if max(start_month, other_start) <= min(end_month, other_end):
                raise ValueError(
                    f"Overlapping earned-income sources for owner '{owner}' in {year}: "
                    f"'{other_name}' and '{source.name}'"
                )
        intervals.append((start_month, end_month, source.name))


def _require_nonnegative_event_amount(
    value: object,
    field_name: str,
    event: LifeEvent,
) -> float:
    """Validate free-form monetary values stored in a life event's details."""
    amount = _require_finite_event_amount(value, field_name, event)
    if amount < 0:
        raise ValueError(
            f"Life event '{event.name}' field '{field_name}' must be non-negative and finite"
        )
    return amount


def _require_finite_event_amount(
    value: object,
    field_name: str,
    event: LifeEvent,
) -> float:
    """Validate a signed monetary value stored in a life event's details."""
    if isinstance(value, bool):
        raise ValueError(
            f"Life event '{event.name}' field '{field_name}' must be a finite number"
        )
    try:
        amount = float(cast(str | int | float, value))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Life event '{event.name}' field '{field_name}' must be a finite number"
        ) from exc
    if not math.isfinite(amount):
        raise ValueError(f"Life event '{event.name}' field '{field_name}' must be finite")
    return amount


def _taxable_accounts(asset_configs: list[Asset]) -> tuple[list[Asset], list[Asset]]:
    """Return spendable cash and investment destinations in stable name order."""
    cash = []
    investments = []
    for config in sorted(asset_configs, key=lambda account: account.name):
        if config.type != "taxable" or not config.liquid or config.is_primary_residence:
            continue
        if _is_cash_like_asset(config.name, config):
            cash.append(config)
        else:
            investments.append(config)
    return cash, investments


def _accounting_assets(scenario: Scenario) -> list[Asset]:
    """Give automatic savings their own identity, distinct from named property."""
    cash, investments = _taxable_accounts(scenario.assets)
    if cash or investments:
        return scenario.assets

    reserved = {asset.name for asset in scenario.assets}
    reserved.update(
        event.details.get("asset_name", "New Asset")
        for event in scenario.life_events if event.type == "asset_purchase"
    )
    name = "Taxable Brokerage"
    number = 2
    while name in reserved:
        name = f"Taxable Brokerage ({number})"
        number += 1
    fallback = Asset(
        name=name,
        type="taxable",
        balance=0,
        expected_return=Distribution(mean=0),
        market_exposed=False,
    )
    return [*scenario.assets, fallback]


def _contribution_room(
    asset_configs: list[Asset],
    account_type: str,
    owner_limits: dict[str, float],
    primary_owner: str,
) -> dict[str, float]:
    """Distribute owner-wide room over plans, applying each plan's individual cap."""
    remaining_by_owner = owner_limits.copy()
    room = {}
    for account in asset_configs:
        if account.type != account_type:
            continue
        owner = account.owner or primary_owner
        remaining = remaining_by_owner.get(owner, 0.0)
        if remaining <= 0:
            continue
        limit = account.contribution_limit
        allocation = remaining if limit is None else min(remaining, limit)
        if allocation:
            room[account.name] = allocation
            remaining_by_owner[owner] -= allocation
    return room


def _deposit_contributions(
    available: float,
    assets: dict[str, float],
    room_by_account: dict[str, float],
) -> float:
    for name, room in room_by_account.items():
        amount = min(available, room)
        assets[name] += amount
        available -= amount
        if available <= 0:
            break
    return available


def _allocate_savings(
    savings: float,
    assets: dict[str, float],
    asset_configs: list[Asset],
    pre_tax_room: dict[str, float],
    roth_room: dict[str, float],
    tax_bases: TaxBasisState,
    targeted_savings_by_asset: dict[str, float],
    target_cash_balance: float,
    reserved_cash: dict[str, float],
) -> dict[str, float]:
    """Allocate surplus after taxes, expenses and debt service."""
    remaining = _deposit_contributions(savings, assets, pre_tax_room)
    config_by_name = {a.name: a for a in asset_configs}

    # Honor explicit destinations for one-time or earmarked income after taxes,
    # expenses, debt repayment, and the pre-tax contributions used in the tax
    # calculation. Only actual remaining cash can reach the destination.
    if targeted_savings_by_asset:
        for name, requested in targeted_savings_by_asset.items():
            if remaining <= 0:
                break
            target_config = config_by_name.get(name)
            if (
                target_config is None
                or target_config.type != "taxable"
                or not target_config.liquid
                or target_config.is_primary_residence
            ):
                raise ValueError(
                    f"Income target asset '{name}' must be a liquid taxable account"
                )
            contribution = min(remaining, max(0.0, requested))
            assets[name] = assets.get(name, 0.0) + contribution
            _add_tax_basis(tax_bases, name, contribution)
            remaining -= contribution

    remaining = _deposit_contributions(remaining, assets, roth_room)
    if remaining > 0:
        cash, investments = _taxable_accounts(asset_configs)
        for name, target in reserved_cash.items():
            needed = max(0.0, target - assets.get(name, 0.0))
            deposit = min(remaining, needed)
            assets[name] += deposit
            _add_tax_basis(tax_bases, name, deposit)
            remaining -= deposit
        if cash and remaining > 0:
            existing_cash = sum(
                max(0.0, assets.get(account.name, 0.0) - reserved_cash.get(account.name, 0.0))
                for account in cash
            )
            needed = max(0.0, target_cash_balance - existing_cash)
            contribution = min(remaining, needed)
            name = cash[0].name
            assets[name] = assets.get(name, 0.0) + contribution
            _add_tax_basis(tax_bases, name, contribution)
            remaining -= contribution
        if remaining > 0:
            name = (investments or cash)[0].name
            assets[name] = assets.get(name, 0.0) + remaining
            _add_tax_basis(tax_bases, name, remaining)

    return assets


def _rebalance_cash_to_investments(
    assets: dict[str, float],
    asset_configs: list[Asset],
    annual_expenses: float,
    cash_buffer_months: float,
    tax_bases: TaxBasisState | None = None,
    reserved_cash: dict[str, float] | None = None,
) -> dict[str, float]:
    """Sweep the aggregate cash surplus, keeping purchase reserves in their accounts."""
    cash, investments = _taxable_accounts(asset_configs)
    if not cash or not investments:
        return assets
    buffer_remaining = annual_expenses * cash_buffer_months / 12
    destination = investments[0].name
    reserves = reserved_cash or {}
    for account in cash:
        name = account.name
        balance = assets.get(name, 0.0)
        unreserved = max(0.0, balance - reserves.get(name, 0.0))
        buffer = min(buffer_remaining, unreserved)
        buffer_remaining -= buffer
        excess = unreserved - buffer
        if excess > 0:
            assets[name] -= excess
            assets[destination] += excess
            _reduce_tax_basis_pro_rata(tax_bases, name, balance, excess)
            # The cash deposit into the new investment is its purchase price.
            _add_tax_basis(tax_bases, destination, excess)
    return assets


def _apply_returns(
    assets: dict[str, float],
    asset_configs: list[Asset],
    default_return: float,
    return_overrides: dict[str, float] | None = None,
    period_fraction: float = 1.0,
) -> dict[str, float]:
    """Apply investment returns to all assets.

    Args:
        assets: Current asset balances
        asset_configs: Asset configurations
        default_return: Default return rate for unknown assets
        return_overrides: Optional dict of asset_name -> return for Monte Carlo
        period_fraction: Fraction of the annual return period to apply
    """
    config_by_name = {a.name: a for a in asset_configs}

    for name in assets:
        # Use override if provided
        if return_overrides and name in return_overrides:
            expected_return = return_overrides[name]
        elif name in config_by_name:
            # Use mean from Distribution
            expected_return = float(config_by_name[name].expected_return.mean)
        else:
            # Dynamically created/unknown assets have no declared risk or
            # return policy. Holding their value constant avoids fabricating
            # market growth for a car, equipment purchase, or other property.
            expected_return = 0.0

        # A limited-liability asset can lose at most its entire value. Normal
        # return distributions are unbounded, so sampled tails below -100%
        # must not turn an asset into a fabricated liability.
        bounded_return = _bounded_annual_rate(expected_return, f"Return for asset '{name}'")
        growth_factor = (1 + bounded_return) ** period_fraction
        assets[name] = max(0.0, assets[name] * growth_factor)

    return assets


def _fund_cash_flow(
    savings: float,
    assets: dict[str, float],
    asset_configs: list[Asset],
    shortfall_debt: float,
    owner_ages: dict[str, int] | None = None,
    irs_access_age: float = 59.5,
    retirement_withdrawal_tax_rate: float = 0.20,
    hsa_nonmedical_access_age: float = 65.0,
    tax_bases: TaxBasisState | None = None,
) -> tuple[dict[str, float], float, float, float, float, float, float, float]:
    """Fund a year's cash flow without dropping an uncovered deficit.

    Positive cash flow repays prior shortfall debt before it can be invested.
    Negative cash flow first liquidates taxable assets, including the modeled
    capital-gains tax drag. Any remaining gap becomes an explicit zero-interest
    shortfall liability instead of disappearing from the balance sheet.

    Returns:
        assets, reported_savings, investable_savings, assets_sold,
        capital_gains_tax, ending_shortfall_debt, new_shortfall_debt,
        debt_repaid
    """
    if shortfall_debt < 0 or not math.isfinite(shortfall_debt):
        raise ValueError("shortfall_debt must be non-negative and finite")

    assets_sold = 0.0
    capital_gains_tax = 0.0
    new_shortfall_debt = 0.0
    debt_repaid = 0.0

    if savings >= 0:
        debt_repaid = min(savings, shortfall_debt)
        ending_debt = shortfall_debt - debt_repaid
        investable_savings = savings - debt_repaid
        return (
            assets,
            savings,
            investable_savings,
            assets_sold,
            capital_gains_tax,
            ending_debt,
            new_shortfall_debt,
            debt_repaid,
        )

    needed = -savings

    # Liquid taxable accounts are used first. Cash-like balances have no
    # assumed capital-gain drag; for investments, an explicit basis wins and
    # the conservative legacy 50% gain assumption is retained as a fallback.
    cash_accounts, investments = _taxable_accounts(asset_configs)
    for config in [*cash_accounts, *investments]:
        name = config.name
        if name not in assets or needed <= 0:
            continue

        balance_before = assets[name]
        if _is_cash_like_asset(name, config):
            gain_fraction = 0.0
        elif tax_bases is not None and balance_before > 0:
            current_basis = max(0.0, tax_bases.get(name, 0.0))
            gain_fraction = max(
                0.0,
                min(1.0, (balance_before - current_basis) / balance_before),
            )
        elif config.tax_basis is not None and balance_before > 0:
            gain_fraction = max(
                0.0,
                min(1.0, (balance_before - config.tax_basis) / balance_before),
            )
        else:
            gain_fraction = 0.50
        tax_drag = 0.15 * gain_fraction

        gross_needed = needed / (1 - tax_drag)
        gross_draw = min(gross_needed, balance_before)
        assets[name] -= gross_draw
        _reduce_tax_basis_pro_rata(tax_bases, name, balance_before, gross_draw)
        assets_sold += gross_draw

        draw_tax = gross_draw * tax_drag
        capital_gains_tax += draw_tax
        needed = max(0.0, needed - (gross_draw - draw_tax))

    # Other explicitly liquid, non-retirement property can fund spending, but
    # a retained home can never be consumed implicitly.
    for config in asset_configs:
        name = config.name
        if (
            config.type in RETIREMENT_ACCOUNT_TYPES | {"taxable"}
            or name not in assets
            or needed <= 0
            or not config.liquid
            or config.is_primary_residence
        ):
            continue
        gross_draw = min(needed, assets[name])
        assets[name] -= gross_draw
        assets_sold += gross_draw
        needed = max(0.0, needed - gross_draw)

    # Once an account owner reaches penalty-free access age, retirement assets
    # can support actual retirement spending. Roth withdrawals are modeled as
    # tax-free; other retirement withdrawals use the configured effective tax.
    for config in asset_configs:
        name = config.name
        if config.type not in RETIREMENT_ACCOUNT_TYPES or name not in assets or needed <= 0:
            continue
        owner_age = None
        if owner_ages is not None:
            if config.owner is not None:
                owner_age = owner_ages.get(config.owner)
            elif owner_ages:
                owner_age = next(iter(owner_ages.values()))
        access_age = (
            hsa_nonmedical_access_age if config.type == "hsa" else irs_access_age
        )
        if owner_age is None or owner_age < access_age:
            continue
        tax_drag = 0.0 if config.type == "roth_ira" else retirement_withdrawal_tax_rate
        gross_needed = needed / (1 - tax_drag)
        gross_draw = min(gross_needed, assets[name])
        assets[name] -= gross_draw
        assets_sold += gross_draw
        draw_tax = gross_draw * tax_drag
        capital_gains_tax += draw_tax
        needed = max(0.0, needed - (gross_draw - draw_tax))

    if needed < 1e-9:
        needed = 0.0

    if needed > 0:
        new_shortfall_debt = needed

    ending_debt = shortfall_debt + new_shortfall_debt
    # Preserve the operating cash-flow result. Asset sales and shortfall debt
    # fund that deficit; they do not turn it into zero "savings."
    reported_savings = savings
    return (
        assets,
        reported_savings,
        0.0,
        assets_sold,
        capital_gains_tax,
        ending_debt,
        new_shortfall_debt,
        debt_repaid,
    )


def _calculate_bridge_needed(
    annual_expenses: float,
    years: float,
    inflation_rate: float,
) -> float:
    """Calculate inflation-adjusted bridge funds needed until IRS retirement age.

    Sums inflated annual expenses over the bridge period using the geometric series.

    Args:
        annual_expenses: Current annual expenses
        years: Number of bridge years
        inflation_rate: Expected annual inflation rate

    Returns:
        Total bridge funds needed (inflation-adjusted)
    """
    if years <= 0:
        return 0.0
    bounded_rate = _bounded_annual_rate(inflation_rate, "Bridge inflation rate")
    if bounded_rate != 0:
        return annual_expenses * ((1 + bounded_rate) ** years - 1) / bounded_rate
    return annual_expenses * years


def _is_fire_ready_with_staged_access(
    annual_expenses: float,
    accessible_capital: float,
    retirement_buckets: list[tuple[float, float, float]],
    inflation_rate: float,
) -> bool:
    """Screen FIRE readiness as retirement-account buckets become accessible.

    At each access date, the capital already available may independently pass
    the 4% screen. If it does not, it must conservatively cover spending until
    the next bucket unlocks. This prevents a small later-access HSA or a younger
    partner's account from delaying otherwise sufficient earlier capital.
    """
    if annual_expenses <= 0:
        return True

    bounded_inflation = _bounded_annual_rate(
        inflation_rate,
        "FIRE bridge inflation rate",
    )
    available = accessible_capital
    current_expenses = annual_expenses
    current_time = 0.0

    grouped_buckets: dict[float, list[tuple[float, float]]] = {}
    for access_gap, balance, expected_return in retirement_buckets:
        gap = max(0.0, access_gap)
        grouped_buckets.setdefault(gap, []).append(
            (
                max(0.0, balance),
                _bounded_annual_rate(
                    expected_return,
                    "FIRE retirement-bucket expected return",
                ),
            )
        )

    for gap in sorted(grouped_buckets):
        if gap <= 0:
            available += sum(balance for balance, _return in grouped_buckets[gap])
            continue

        if available * 0.04 >= current_expenses:
            return True

        duration = gap - current_time
        bridge_needed = _calculate_bridge_needed(
            current_expenses,
            duration,
            bounded_inflation,
        )
        if available < bridge_needed:
            return False

        # Do not invent a single return for the mixed accessible bridge pool.
        # Locked accounts retain their own declared expected return until access.
        available -= bridge_needed
        available += sum(
            balance * ((1 + bucket_return) ** gap)
            for balance, bucket_return in grouped_buckets[gap]
        )
        current_expenses *= (1 + bounded_inflation) ** duration
        current_time = gap

    return available * 0.04 >= current_expenses


def _validate_runtime_identities(scenario: Scenario) -> None:
    """Protect name-keyed state from duplicate identities after model mutation."""
    for field_name in ("income_sources", "assets", "expenses"):
        seen: set[str] = set()
        duplicates: set[str] = set()
        for item in getattr(scenario, field_name):
            if item.name in seen:
                duplicates.add(item.name)
            seen.add(item.name)
        if duplicates:
            rendered = ", ".join(sorted(repr(name) for name in duplicates))
            raise ValueError(f"{field_name} names must be unique; duplicates: {rendered}")


def run_simulation(
    scenario: Scenario,
    *,
    sampled: SampleProvider | None = None,
) -> SimulationResult:
    """Run a complete financial simulation.

    Args:
        scenario: The scenario configuration to simulate
        sampled: Optional Monte Carlo sample provider. This private integration
            hook keeps deterministic and stochastic accounting on one path.

    Returns:
        SimulationResult with yearly snapshots and milestones
    """
    _validate_runtime_identities(scenario)

    start_year = scenario.start_year
    end_year = start_year + scenario.simulation_years
    retirement_year = scenario.person.birth_year + scenario.person.retirement_age
    retirement_years = _retirement_years(scenario)
    death_years = _death_years(scenario)

    # Initialize mutable state
    income_sources = deepcopy(scenario.income_sources)
    expenses = deepcopy(scenario.expenses)
    assets = {a.name: a.balance for a in scenario.assets}
    loans = LoanBook(scenario.liabilities)
    previous_purchase_findings: list[PurchaseFinding] = []
    event_indices = {id(event): index for index, event in enumerate(scenario.life_events)}
    home_names = {a.name for a in scenario.assets if a.is_primary_residence}
    accounting_assets = _accounting_assets(scenario)
    tax_bases = _initialize_tax_bases(accounting_assets)
    hsa_contribution_end_age = (
        float(scenario.healthcare.medicare_start_age)
        if scenario.healthcare is not None
        else 65.0
    )

    snapshots: list[YearlySnapshot] = []
    milestones: dict[str, int | None] = {
        "net_worth_100k": None,
        "net_worth_500k": None,
        "net_worth_1m": None,
        "net_worth_2m": None,
        "net_worth_3m": None,
        "net_worth_5m": None,
        "net_worth_10m": None,
        "net_worth_20m": None,
        "net_worth_50m": None,
        "net_worth_100m": None,
        "retirement_ready": None,
        "fire_number": None,
    }

    cumulative_taxes = 0.0
    shortfall_debt = 0.0
    # Extract mean from Distribution for deterministic simulation
    general_inflation = _bounded_annual_rate(
        float(scenario.assumptions.get_inflation_rate("general").mean),
        "General inflation rate",
    )
    healthcare_inflation = _bounded_annual_rate(
        float(scenario.assumptions.get_inflation_rate("healthcare").mean),
        "Healthcare inflation rate",
    )

    base_to_start_years = max(0, start_year - BASE_YEAR)
    cumulative_general_factor = (1 + general_inflation) ** base_to_start_years
    assumptions = scenario.assumptions
    latest_policy_year = max(POLICY) if assumptions.policy_calendar == "published" else BASE_YEAR
    policy_factor = (1 + general_inflation) ** max(0, start_year - latest_policy_year)
    cumulative_healthcare_factor = 1.0
    projection_price_factor = 1.0
    projection_price_factors: dict[int, float] = {}

    income_amounts: dict[str, float] = {}
    for source in income_sources:
        source_start = source.start_year or start_year
        years_before_projection = max(0, start_year - source_start)
        growth_mean = _bounded_annual_rate(
            float(source.growth_rate.mean), f"Growth rate for '{source.name}'"
        )
        income_amounts[source.name] = source.amount * (
            (1 + growth_mean) ** years_before_projection
        )

    expense_amounts: dict[str, float] = {}
    for expense in expenses:
        expense_start = expense.start_year or start_year
        years_before_projection = max(0, start_year - expense_start)
        expense_rate = _bounded_annual_rate(
            float(
                scenario.assumptions.get_inflation_rate(
                    expense.inflation_category
                ).mean
            ),
            f"Inflation rate for '{expense.name}'",
        )
        expense_amounts[expense.name] = expense.amount * (
            (1 + expense_rate) ** years_before_projection
            if expense.inflation_adjusted
            else 1.0
        )

    # Partial sample providers override individual series; omitted series use
    # their deterministic assumptions throughout the projection.
    get_inflation_rate = getattr(sampled, "get_inflation_rate", None)
    get_income_growth = getattr(sampled, "get_income_growth", None)
    get_asset_return = getattr(sampled, "get_asset_return", None)
    selected_events = getattr(sampled, "life_events", None)
    if selected_events is None:
        # A zero-probability event is disabled in every mode. Other uncertain
        # events remain the configured deterministic narrative, while Monte
        # Carlo samples their occurrence once per path.
        selected_events = [
            event for event in scenario.life_events if event.probability > 0.0
        ]

    for year_index, year in enumerate(range(start_year, end_year + 1)):
        age = year - scenario.person.birth_year
        owner_ages = {
            getattr(person, "name"): year - getattr(person, "birth_year")
            for person in _scenario_people(scenario)
        }
        alive_owners = {
            name for name, death_year in death_years.items() if year <= death_year
        }
        yearly_cap_gains_tax = 0.0
        yearly_assets_sold = 0.0
        opening_assets = assets.copy()
        opening_net_worth = sum(assets.values()) - sum(loans.balances.values()) - shortfall_debt
        loans.begin_year()
        investment_growth = 0.0
        purchase_findings: list[PurchaseFinding] = []
        goal_funding: list[GoalFunding] = []
        income_by_source: dict[str, float] = {}
        event_asset_change = 0.0
        yearly_new_shortfall_debt = 0.0
        yearly_debt_repaid = 0.0

        if get_inflation_rate is None:
            annual_general_inflation = general_inflation
            annual_healthcare_inflation = healthcare_inflation
        else:
            annual_general_inflation = _bounded_annual_rate(
                float(get_inflation_rate(year_index, "general")),
                "Sampled general inflation rate",
            )
            annual_healthcare_inflation = _bounded_annual_rate(
                float(get_inflation_rate(year_index, "healthcare")),
                "Sampled healthcare inflation rate",
            )

        if year_index > 0:
            if year > BASE_YEAR:
                cumulative_general_factor *= 1 + annual_general_inflation
            if year > latest_policy_year:
                policy_factor *= 1 + annual_general_inflation
            cumulative_healthcare_factor *= 1 + annual_healthcare_inflation
            projection_price_factor *= 1 + annual_general_inflation

            for expense in expenses:
                expense_start = expense.start_year or start_year
                if (
                    expense.inflation_adjusted
                    and expense.name in expense_amounts
                    and year > expense_start
                ):
                    if get_inflation_rate is None:
                        category_rate = _bounded_annual_rate(
                            float(
                                scenario.assumptions.get_inflation_rate(
                                    expense.inflation_category
                                ).mean
                            ),
                            f"Inflation rate for '{expense.name}'",
                        )
                    else:
                        category_rate = _bounded_annual_rate(
                            float(
                                get_inflation_rate(
                                    year_index, expense.inflation_category
                                )
                            ),
                            f"Sampled inflation rate for '{expense.name}'",
                        )
                    expense_amounts[expense.name] *= 1 + category_rate

            for source in income_sources:
                source_start = source.start_year or start_year
                if source.name not in income_amounts or year <= source_start:
                    continue
                growth_rate = (
                    float(source.growth_rate.mean)
                    if get_income_growth is None
                    else float(get_income_growth(source.name, year_index))
                )
                income_amounts[source.name] *= 1 + _bounded_annual_rate(
                    growth_rate, f"Growth rate for '{source.name}'"
                )

        projection_price_factors[year] = projection_price_factor

        filing_status = filing_status_for(scenario, year, death_years)
        policy_year = max(BASE_YEAR, min(year, latest_policy_year))
        policy_projected = year != policy_year
        policy = POLICY[policy_year]
        joint = filing_status == "married_joint"
        schedule = policy.married_joint if joint else policy.single
        adjusted_standard_deduction = policy_amount(
            schedule.standard_deduction, policy_factor, assumptions.federal_standard_deduction,
            cumulative_general_factor,
        )
        # NC's standard deduction is fixed by statute. Preserve the existing
        # CPI convention only when explicitly using the 2026 baseline model.
        adjusted_state_standard_deduction = float(25_500 if joint else 12_750)
        if assumptions.policy_calendar == "2026_baseline":
            adjusted_state_standard_deduction *= cumulative_general_factor
        state_rate = scenario_state_rate(scenario, year)
        adjusted_ss_wage_cap = policy.ss_wage_cap * policy_factor
        adjusted_401k_limit = policy_amount(
            policy.limit_401k, policy_factor, assumptions.contribution_401k_limit, cumulative_general_factor
        )
        adjusted_401k_catchup = policy_amount(
            policy.catchup_401k, policy_factor, assumptions.contribution_401k_catchup, cumulative_general_factor
        )
        adjusted_401k_super_catchup = policy.enhanced_catchup_401k * policy_factor
        adjusted_ira_limit = policy_amount(
            policy.limit_ira, policy_factor, assumptions.contribution_ira_limit, cumulative_general_factor
        )
        adjusted_ira_catchup = policy_amount(
            policy.catchup_ira, policy_factor, assumptions.contribution_ira_catchup, cumulative_general_factor
        )
        individual_hsa = scenario.healthcare is not None and scenario.healthcare.coverage_type == "individual"
        adjusted_hsa_limit = policy_amount(
            policy.hsa_individual if individual_hsa else policy.hsa_family,
            policy_factor, assumptions.contribution_hsa_limit, cumulative_general_factor,
        )
        if scenario.healthcare is not None and not scenario.healthcare.hsa_eligible:
            adjusted_hsa_limit = 0.0
        adjusted_roth_phase_out_start, adjusted_roth_phase_out_end = (
            value * policy_factor for value in schedule.roth_phaseout
        )
        adjusted_brackets = federal_brackets(schedule, policy_factor)
        adjusted_ltcg_zero_rate_max, adjusted_ltcg_fifteen_rate_max = (
            value * policy_factor for value in schedule.capital_gains_limits
        )

        # Resolve one annual return draw per configured asset, then compound it
        # across monthly subperiods so dated asset events receive only the
        # return earned after their event month. Annual income, spending, and
        # contribution cash flow is still settled after the monthly event loop.
        return_overrides = (
            {
                asset.name: float(get_asset_return(asset.name, year_index))
                for asset in scenario.assets
            }
            if get_asset_return is not None
            else None
        )
        stress = assumptions.market_stress
        if stress is not None and (stress.kind == "persistent_drag" or year == retirement_year):
            if return_overrides is None:
                return_overrides = {}
            for stressed_asset in scenario.assets:
                if stressed_asset.has_market_exposure:
                    rate = return_overrides.get(stressed_asset.name, stressed_asset.expected_return.mean)
                    return_overrides[stressed_asset.name] = (
                        -stress.magnitude if stress.kind == "retirement_drop" else rate - stress.magnitude
                    )
        prior_income_amounts = dict(income_amounts)
        prior_expense_amounts = dict(expense_amounts)
        windfall = 0.0
        for month in range(1, 13):
            loans.pay_month()
            before_events = sum(assets.values())
            income_sources, expenses, assets, monthly_windfall = _apply_life_events(
                year=year,
                income_sources=income_sources,
                expenses=expenses,
                assets=assets,
                events=selected_events,
                inflation_rate=annual_general_inflation,
                start_year=start_year,
                tax_bases=tax_bases,
                asset_configs=scenario.assets,
                processing_month=month,
                purchase_findings=purchase_findings,
                previous_purchase_findings=previous_purchase_findings,
                home_names=home_names,
                event_indices=event_indices,
                loans=loans, goal_funding=goal_funding,
                primary_owner=scenario.person.name,
            )
            windfall += monthly_windfall
            before_returns = sum(assets.values())
            event_asset_change += before_returns - before_events
            assets = _apply_returns(
                assets=assets,
                asset_configs=scenario.assets,
                default_return=scenario.assumptions.market_return_mean,
                return_overrides=return_overrides,
                period_fraction=1 / 12,
            )
            investment_growth += sum(assets.values()) - before_returns

        _validate_active_wage_sources(income_sources, year)
        activate_income_growth = getattr(sampled, "activate_income_growth", None)
        for source in income_sources:
            if source.start_year == year:
                income_amounts[source.name] = source.amount
                if activate_income_growth is not None:
                    activate_income_growth(source.name, year)
                continue
            if source.name in prior_income_amounts:
                income_amounts[source.name] = prior_income_amounts[source.name]
                continue
            original_name = source.name.split(" [through ", 1)[0]
            income_amounts[source.name] = prior_income_amounts.get(
                original_name, source.amount
            )

        for expense in expenses:
            if expense.start_year == year:
                expense_amounts[expense.name] = expense.amount
                continue
            if expense.name in prior_expense_amounts:
                expense_amounts[expense.name] = prior_expense_amounts[expense.name]
                continue
            original_name = expense.name.split(" [through ", 1)[0]
            expense_amounts[expense.name] = prior_expense_amounts.get(
                original_name, expense.amount
            )

        # Separate cash income, taxable income, and payroll-tax wages. Social
        # Security is fully spendable but only its configured fraction enters
        # this planning-level federal/state tax approximation.
        (
            source_cash_income,
            wage_income_by_owner,
            self_employment_income_by_owner,
            _non_wage_income,
            source_social_security,
            capital_gains_income,
            non_taxable_income,
        ) = _calculate_runtime_income_by_tax_class(
            income_sources,
            income_amounts,
            year,
            retirement_year,
            retirement_years,
            death_years,
            scenario.person.name,
            income_by_source,
        )
        configured_social_security = _calculate_configured_social_security(
            scenario,
            year,
            start_year,
            general_inflation,
            inflation_factor=projection_price_factor,
        )
        total_social_security = source_social_security + configured_social_security
        required_distributions = take_required_distributions(scenario, year, opening_assets, assets)
        rmd_total = sum(required_distributions.values())
        gross_income = source_cash_income + configured_social_security + windfall + rmd_total
        for label, amount in (("Configured Social Security", configured_social_security),
                              ("Ordinary windfalls", windfall)):
            if amount:
                income_by_source[label] = income_by_source.get(label, 0.0) + amount
        targeted_income_by_asset = _calculate_targeted_runtime_income(
            income_sources,
            income_amounts,
            year,
            retirement_year,
            retirement_years,
            death_years,
        )
        taxable_gross_income = (
            gross_income
            - total_social_security
            * (1 - scenario.assumptions.social_security_taxable_fraction)
            - capital_gains_income
            - non_taxable_income
        )

        healthcare_cost, qualified_medical = _household_healthcare_costs(scenario, year)
        qualified_medical *= cumulative_healthcare_factor
        loan_interest = sum(item.interest_paid for item in loans.year.values())
        loan_principal = sum(item.principal_paid for item in loans.year.values())
        new_borrowing = sum(item.borrowed for item in loans.year.values())
        # North Carolina removes the portion of Social Security included in
        # federal AGI. Treat it as a state-only deduction before stacking gains.
        state_deductions = adjusted_state_standard_deduction
        if assumptions.policy_calendar == "published" and assumptions.state.upper() == "NC":
            state_deductions += total_social_security * assumptions.social_security_taxable_fraction

        healthcare_spending = healthcare_cost * cumulative_healthcare_factor
        spending_by_item: dict[str, float] = {}
        total_expenses = healthcare_spending + loan_interest + loan_principal
        goal_costs: dict[tuple[str, str | None], float] = {}
        for expense in expenses:
            amount = expense_amounts.get(expense.name, expense.amount) * _active_fraction(expense, year)
            if amount and (expense.goal_name or expense.funding_account or expense.inflation_category == "education"):
                key = (expense.goal_name or expense.name.split(" [through ", 1)[0], expense.funding_account)
                goal_costs[key] = goal_costs.get(key, 0.0) + amount
            if amount:
                spending_by_item[expense.name] = spending_by_item.get(expense.name, 0.0) + amount
            total_expenses += amount
            if expense.hsa_qualified:
                qualified_medical += amount

        # A designated account funds its goal even in a year with surplus wages.
        # Apply the same tax and basis rules as any other sale from this account.
        before_funding = assets.copy()
        goal_net_proceeds = goal_draws = goal_sale_tax = 0.0
        for (goal_name, source_account), cost in goal_costs.items():
            funding = GoalFunding(name=goal_name, source_account=source_account, cost=cost)
            if source_account:
                config = next(config for config in scenario.assets if config.name == source_account)
                _, _, _, draw, tax, _, gap, _ = _fund_cash_flow(
                    -cost, assets, [config], 0.0, tax_bases=tax_bases,
                )
                funding.from_account = draw - tax
                funding.source_gap = gap
                goal_draws += draw
                goal_sale_tax += tax
                goal_net_proceeds += funding.from_account
            goal_funding.append(funding)

        household_fica = _calculate_household_fica(
            wage_income_by_owner,
            adjusted_ss_wage_cap,
            self_employment_income_by_owner,
            medicare_threshold=250_000 if joint else 200_000,
        )
        contribution_earnings_by_owner = dict(wage_income_by_owner)
        for owner, amount in self_employment_income_by_owner.items():
            contribution_earnings_by_owner[owner] = (
                contribution_earnings_by_owner.get(owner, 0.0) + amount
            )

        # Per-owner compensation and statutory caps apply across all of that
        # person's accounts. Deduct and deposit against the same allocation.
        primary_owner = scenario.person.name
        owner_401k_limits = {}
        for owner in alive_owners:
            owner_age = owner_ages[owner]
            catchup = 0.0
            if 60 <= owner_age <= 63:
                catchup = adjusted_401k_super_catchup
            elif owner_age >= 50:
                catchup = adjusted_401k_catchup
            owner_401k_limits[owner] = min(
                contribution_earnings_by_owner.get(owner, 0.0),
                adjusted_401k_limit + catchup,
            )
        pre_tax_room = _contribution_room(
            scenario.assets, "401k", owner_401k_limits, primary_owner
        )
        hsa_remaining = adjusted_hsa_limit
        for account in scenario.assets:
            owner = account.owner or primary_owner
            if (
                account.type != "hsa" or owner not in alive_owners
                or owner_ages[owner] >= hsa_contribution_end_age
            ):
                continue
            cap = account.contribution_limit
            room = hsa_remaining if cap is None else min(cap, hsa_remaining)
            if room > 0:
                pre_tax_room[account.name] = room
                hsa_remaining -= room
        total_deductible_room = sum(pre_tax_room.values())

        # Solve the small feedback loop between deductible contributions and
        # the cash available to make them. This keeps the tax deduction equal
        # to the modeled contribution rather than deducting a rough estimate.
        pre_tax_deductions = 0.0
        for _ in range(10):
            tax_result = _calculate_income_taxes_with_capital_gains(
                ordinary_gross_income=taxable_gross_income,
                capital_gains_income=capital_gains_income,
                pre_tax_deductions=pre_tax_deductions,
                standard_deduction=adjusted_standard_deduction,
                state_standard_deduction=state_deductions,
                state_rate=state_rate,
                federal_brackets=adjusted_brackets,
                ss_wage_cap=adjusted_ss_wage_cap,
                ltcg_zero_rate_max=adjusted_ltcg_zero_rate_max,
                ltcg_fifteen_rate_max=adjusted_ltcg_fifteen_rate_max,
            )
            tax_result.fica_tax = household_fica
            tax_result.total_tax = (
                tax_result.federal_tax + tax_result.state_tax + household_fica
            )
            tax_result.effective_rate = (
                tax_result.total_tax / gross_income if gross_income > 0 else 0.0
            )
            available_for_contributions = max(
                0.0,
                gross_income + goal_net_proceeds
                - tax_result.total_tax
                - total_expenses
                - shortfall_debt,
            )
            next_deductions = min(available_for_contributions, total_deductible_room)
            if abs(next_deductions - pre_tax_deductions) < 0.01:
                pre_tax_deductions = next_deductions
                break
            pre_tax_deductions = next_deductions

        # Recalculate once with the converged contribution amount.
        tax_result = _calculate_income_taxes_with_capital_gains(
            ordinary_gross_income=taxable_gross_income,
            capital_gains_income=capital_gains_income,
            pre_tax_deductions=pre_tax_deductions,
            standard_deduction=adjusted_standard_deduction,
            state_standard_deduction=state_deductions,
            state_rate=state_rate,
            federal_brackets=adjusted_brackets,
            ss_wage_cap=adjusted_ss_wage_cap,
            ltcg_zero_rate_max=adjusted_ltcg_zero_rate_max,
            ltcg_fifteen_rate_max=adjusted_ltcg_fifteen_rate_max,
        )
        tax_result.fica_tax = household_fica
        tax_result.total_tax = (
            tax_result.federal_tax + tax_result.state_tax + household_fica
        )
        tax_result.effective_rate = (
            tax_result.total_tax / gross_income if gross_income > 0 else 0.0
        )

        # Calculate actual savings
        net_income = gross_income - tax_result.total_tax
        savings = net_income - total_expenses
        cumulative_taxes += tax_result.total_tax

        # Use MAGI for Roth IRA phase-out check (Fix #5)
        magi = taxable_gross_income + capital_gains_income - pre_tax_deductions

        # Cover qualifying medical costs tax-free when cash income cannot fund them.
        qualified_remaining = min(max(0.0, -savings - goal_net_proceeds), qualified_medical)
        hsa_draw = 0.0
        for account in scenario.assets:
            if qualified_remaining <= 0:
                break
            if account.type == "hsa" and (account.owner or scenario.person.name) in alive_owners:
                amount = min(qualified_remaining, assets[account.name])
                assets[account.name] -= amount
                qualified_remaining -= amount
                hsa_draw += amount

        # Resolve this year's cash flow. Existing shortfall debt is repaid
        # before investing; deficits that assets cannot fund become explicit.
        (
            assets,
            savings,
            investable_savings,
            yearly_assets_sold,
            yearly_cap_gains_tax,
            shortfall_debt,
            yearly_new_shortfall_debt,
            yearly_debt_repaid,
        ) = _fund_cash_flow(
            savings=savings + hsa_draw + goal_net_proceeds,
            assets=assets,
            asset_configs=accounting_assets,
            shortfall_debt=shortfall_debt,
            owner_ages=owner_ages,
            irs_access_age=scenario.assumptions.get_irs_retirement_age(
                year - start_year
            ),
            retirement_withdrawal_tax_rate=(
                scenario.assumptions.retirement_withdrawal_tax_rate
            ),
            hsa_nonmedical_access_age=(
                scenario.assumptions.hsa_nonmedical_access_age
            ),
            tax_bases=tax_bases,
        )

        yearly_assets_sold += hsa_draw + rmd_total + goal_draws
        yearly_cap_gains_tax += goal_sale_tax
        # Ordinary spending has priority over goals that draw from the pooled
        # budget. Within a year, the first configured goal has first claim.
        remaining_gap = yearly_new_shortfall_debt
        for funding in reversed(goal_funding):
            if funding.kind == "expense":
                pooled_cost = max(0.0, funding.cost - funding.from_account)
                funding.unfunded = min(pooled_cost, remaining_gap)
                remaining_gap -= funding.unfunded
                funding.from_household = pooled_cost - funding.unfunded
        withdrawals = required_distributions.copy()
        for name, prior in before_funding.items():
            if assets[name] < prior:
                withdrawals[name] = withdrawals.get(name, 0.0) + prior - assets[name]
        before_allocation = assets.copy()
        reserved_cash: dict[str, float] = {}
        for event in scenario.life_events:
            if (event.type == "asset_purchase" and event.year > year and event.probability > 0
                    and event.details.get("reserve_cash")):
                source = event.details.get("source_asset", "Taxable Brokerage")
                cash_price = float(event.details.get("cost", 0)) - float(event.details.get("financing", {}).get("principal", 0))
                reserved_cash[source] = reserved_cash.get(source, 0.0) + cash_price
        # Allocate only cash remaining after any debt repayment.
        if investable_savings > 0:
            roth_limits = {
                owner: min(
                    contribution_earnings_by_owner.get(owner, 0.0),
                    _calculate_roth_ira_limit(
                        magi,
                        adjusted_ira_limit + (adjusted_ira_catchup if owner_ages[owner] >= 50 else 0.0),
                        adjusted_roth_phase_out_start,
                        adjusted_roth_phase_out_end,
                    ),
                )
                for owner in alive_owners
            }
            assets = _allocate_savings(
                savings=investable_savings,
                assets=assets,
                asset_configs=accounting_assets,
                pre_tax_room=pre_tax_room,
                roth_room=_contribution_room(scenario.assets, "roth_ira", roth_limits, primary_owner),
                tax_bases=tax_bases,
                targeted_savings_by_asset=targeted_income_by_asset,
                target_cash_balance=total_expenses * scenario.assumptions.cash_buffer_months / 12,
                reserved_cash=reserved_cash,
            )

        # Add capital gains tax to cumulative taxes
        cumulative_taxes += yearly_cap_gains_tax

        # Fix #6: net_income includes all taxes (income tax + cap gains)
        total_tax_with_cap_gains = tax_result.total_tax + yearly_cap_gains_tax
        net_income = gross_income - total_tax_with_cap_gains
        savings = net_income - total_expenses

        contributions = {name: value - before_allocation.get(name, 0.0)
                         for name, value in assets.items() if value > before_allocation.get(name, 0.0)}
        # Rebalance: move excess cash above buffer target to investments
        assets = _rebalance_cash_to_investments(
            assets=assets,
            asset_configs=accounting_assets,
            annual_expenses=total_expenses,
            cash_buffer_months=scenario.assumptions.cash_buffer_months,
            reserved_cash=reserved_cash,
            tax_bases=tax_bases,
        )

        # Calculate net worth (total and accessible)
        net_worth = sum(assets.values()) - shortfall_debt - sum(loans.balances.values())
        accessible_net_worth = (
            _calculate_accessible_net_worth(assets, accounting_assets) - shortfall_debt
        )
        post_tax_accessible_net_worth = (
            _calculate_post_tax_accessible_net_worth(
                assets,
                accounting_assets,
                tax_bases,
            )
            - shortfall_debt
        )
        fire_net_worth = (
            post_tax_accessible_net_worth
            + _calculate_post_tax_retirement_net_worth(
                assets,
                scenario.assets,
                scenario.assumptions.retirement_withdrawal_tax_rate,
            )
        )
        home_debt = sum(loans.balances[name] for name, contract in loans.contracts.items()
                        if contract.collateral_asset in home_names)
        primary_residence_equity = sum(assets.get(name, 0.0) for name in home_names) - home_debt
        ledger = YearlyLedger(
            opening_net_worth=opening_net_worth, income=gross_income - rmd_total,
            investment_growth=investment_growth, event_asset_change=event_asset_change - new_borrowing,
            spending=total_expenses - loan_principal, taxes=total_tax_with_cap_gains, closing_net_worth=net_worth,
            contributions_by_account=contributions, withdrawals_by_account=withdrawals,
            spending_by_item=spending_by_item, healthcare_spending=healthcare_spending,
            income_by_source=income_by_source, skipped_purchases=[f.event_name for f in purchase_findings if f.action == "skipped"],
            purchase_findings=purchase_findings, goal_funding=goal_funding, required_distributions=required_distributions,
            loan_principal_repaid=loan_principal, loan_interest_paid=loan_interest,
            filing_status=filing_status, policy_year=policy_year, policy_projected=policy_projected,
        )
        snapshot = YearlySnapshot(
            ledger=ledger, price_index=projection_price_factor,
            liabilities=dict(loans.balances), loan_activity=dict(loans.year),
            year=year,
            age=age,
            gross_income=gross_income,
            federal_tax=tax_result.federal_tax,
            state_tax=tax_result.state_tax,
            fica_tax=tax_result.fica_tax,
            capital_gains_tax=yearly_cap_gains_tax,
            total_tax=total_tax_with_cap_gains,
            net_income=net_income,
            total_expenses=total_expenses,
            savings=savings,
            assets_sold=yearly_assets_sold,
            shortfall_debt=shortfall_debt,
            new_shortfall_debt=yearly_new_shortfall_debt,
            debt_repaid=yearly_debt_repaid,
            assets=dict(assets),
            net_worth=net_worth,
            accessible_net_worth=accessible_net_worth,
            post_tax_accessible_net_worth=post_tax_accessible_net_worth,
            fire_net_worth=fire_net_worth,
            primary_residence_equity=primary_residence_equity,
            cumulative_taxes_paid=cumulative_taxes,
        )
        snapshots.append(snapshot)
        previous_purchase_findings.extend(purchase_findings)

        # Check net worth milestones
        if milestones["net_worth_100k"] is None and net_worth >= 100_000:
            milestones["net_worth_100k"] = year
        if milestones["net_worth_500k"] is None and net_worth >= 500_000:
            milestones["net_worth_500k"] = year
        if milestones["net_worth_1m"] is None and net_worth >= 1_000_000:
            milestones["net_worth_1m"] = year
        if milestones["net_worth_2m"] is None and net_worth >= 2_000_000:
            milestones["net_worth_2m"] = year
        if milestones["net_worth_3m"] is None and net_worth >= 3_000_000:
            milestones["net_worth_3m"] = year
        if milestones["net_worth_5m"] is None and net_worth >= 5_000_000:
            milestones["net_worth_5m"] = year
        if milestones["net_worth_10m"] is None and net_worth >= 10_000_000:
            milestones["net_worth_10m"] = year
        if milestones["net_worth_20m"] is None and net_worth >= 20_000_000:
            milestones["net_worth_20m"] = year
        if milestones["net_worth_50m"] is None and net_worth >= 50_000_000:
            milestones["net_worth_50m"] = year
        if milestones["net_worth_100m"] is None and net_worth >= 100_000_000:
            milestones["net_worth_100m"] = year

    # Calculate FIRE milestone based on configured expense basis
    fire_basis = scenario.assumptions.fire_expense_basis
    fire_target: float | None

    if fire_basis == "max":
        # Compare each year's spending in start-year dollars. Using the raw
        # maximum nominal expense would compare early wealth to decades of
        # inflation and make the FIRE threshold internally inconsistent.
        real_expenses = []
        for snapshot in snapshots:
            multiplier = projection_price_factors[snapshot.year]
            real_expenses.append(
                snapshot.total_expenses / multiplier
                if multiplier > 0
                else snapshot.total_expenses
            )
        fire_target = max(real_expenses)
    elif fire_basis == "first_year":
        fire_target = snapshots[0].total_expenses
    elif fire_basis == "target":
        fire_target = scenario.assumptions.fire_target_expenses
        if fire_target is None:
            raise ValueError(
                "fire_target_expenses is required when fire_expense_basis is 'target'"
            )
    else:  # "current" - will be handled per-year below
        fire_target = None

    # Check FIRE and retirement milestones
    for snapshot in snapshots:
        year = snapshot.year
        age = snapshot.age

        if fire_basis == "current":
            year_fire_target = snapshot.total_expenses
        elif fire_target is not None:
            year_fire_target = fire_target * projection_price_factors[year]
        else:
            raise RuntimeError("FIRE target is unavailable for the configured expense basis")

        post_tax_fire_capital = snapshot.fire_net_worth
        snapshot.fire_capital_target = year_fire_target * 25

        if (
            milestones["retirement_ready"] is None
            and post_tax_fire_capital >= snapshot.fire_capital_target
        ):
            milestones["retirement_ready"] = year

        if milestones["fire_number"] is None:
            people_by_name = {
                getattr(person, "name"): person
                for person in _scenario_people(scenario)
            }
            retirement_buckets: list[tuple[float, float, float]] = []
            for config in scenario.assets:
                if (
                    config.type not in RETIREMENT_ACCOUNT_TYPES
                    or snapshot.assets.get(config.name, 0.0) <= 0
                    or not config.include_in_fire
                ):
                    continue
                owner_name = config.owner or scenario.person.name
                account_owner = people_by_name.get(owner_name, scenario.person)
                owner_age = year - account_owner.birth_year
                if config.type == "hsa":
                    access_gap = max(
                        0.0,
                        scenario.assumptions.hsa_nonmedical_access_age - owner_age,
                    )
                else:
                    access_gap = scenario.assumptions.get_years_until_irs_access(
                        owner_age,
                        year - start_year,
                    )
                balance = snapshot.assets.get(config.name, 0.0)
                post_tax_balance = (
                    balance
                    if config.type == "roth_ira"
                    else balance
                    * (1 - scenario.assumptions.retirement_withdrawal_tax_rate)
                )
                bucket_return = float(config.expected_return.mean)
                market_stress = scenario.assumptions.market_stress
                if config.has_market_exposure and market_stress is not None:
                    if market_stress.kind == "persistent_drag":
                        bucket_return -= market_stress.magnitude
                    elif year < retirement_year and access_gap > retirement_year - year - 1:
                        # The annual loss compounds monthly. A partial access year earns
                        # only its fraction of that loss. Annualize the scheduled change
                        # so the bridge uses the same return path up to the unlock date.
                        stressed_years = min(1.0, access_gap - (retirement_year - year - 1))
                        stressed_share = stressed_years / access_gap
                        bucket_return = ((1 - market_stress.magnitude) ** stressed_share
                                         * max(0, 1 + bucket_return) ** (1 - stressed_share) - 1)
                retirement_buckets.append(
                    (
                        access_gap,
                        post_tax_balance,
                        bucket_return,
                    )
                )

            is_fire_ready = _is_fire_ready_with_staged_access(
                annual_expenses=year_fire_target,
                accessible_capital=snapshot.post_tax_accessible_net_worth,
                retirement_buckets=retirement_buckets,
                inflation_rate=general_inflation,
            )

            if is_fire_ready:
                milestones["fire_number"] = year

    return SimulationResult(
        scenario_name=scenario.name,
        snapshots=snapshots,
        milestones=milestones,
        fire_target_expenses=(
            fire_target
            if fire_target is not None
            else snapshots[0].total_expenses
        ),
        lifetime_solvency=all(
            snapshot.new_shortfall_debt == 0 for snapshot in snapshots
        ),
        ending_shortfall_debt=snapshots[-1].shortfall_debt,
        projection_end_age=snapshots[-1].age,
        nominal_dollars=True,
    )
