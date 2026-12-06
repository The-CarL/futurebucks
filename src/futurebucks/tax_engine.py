"""Tax calculation engine for federal, state, and FICA taxes."""

from dataclasses import dataclass

# Tax-year 2026 federal brackets (Married Filing Jointly).
FEDERAL_BRACKETS_2026_MFJ = [
    (24800, 0.10),
    (100800, 0.12),
    (211400, 0.22),
    (403550, 0.24),
    (512450, 0.32),
    (768700, 0.35),
    (float("inf"), 0.37),
]
# Historical import retained as a compatibility alias.
FEDERAL_BRACKETS_2024_MFJ = FEDERAL_BRACKETS_2026_MFJ

# Published tax-year 2026 policy values. Future years may be projected from
# this base, but current law is no longer back-cast from a scenario's 2024 CPI.
BASE_YEAR = 2026
BASE_STANDARD_DEDUCTION_MFJ = 32200
BASE_SS_WAGE_CAP = 184500
BASE_401K_LIMIT = 24500
BASE_401K_CATCHUP = 8000
BASE_401K_SUPER_CATCHUP = 11250  # Ages 60-63 under SECURE 2.0
BASE_IRA_LIMIT = 7500
BASE_IRA_CATCHUP = 1100
BASE_HSA_LIMIT_FAMILY = 8750
BASE_ROTH_IRA_INCOME_LIMIT_START = 242000  # MFJ phase-out starts
BASE_ROTH_IRA_INCOME_LIMIT_END = 252000    # MFJ fully phased out
BASE_STATE_STANDARD_DEDUCTION_NC = 25500   # NC MFJ standard deduction 2026
BASE_LTCG_ZERO_RATE_MAX_MFJ = 98900
BASE_LTCG_FIFTEEN_RATE_MAX_MFJ = 613700

# FICA rates (these don't change with inflation)
SOCIAL_SECURITY_RATE = 0.062
MEDICARE_RATE = 0.0145
MEDICARE_ADDITIONAL_RATE = 0.009
MEDICARE_ADDITIONAL_THRESHOLD = 250000  # MFJ threshold


def inflate_value(base_value: float, inflation_rate: float, years: int) -> float:
    """Apply inflation to a base value."""
    return base_value * ((1 + inflation_rate) ** years)


def inflate_brackets(
    brackets: list[tuple[float, float]],
    inflation_rate: float,
    years: int,
) -> list[tuple[float, float]]:
    """Apply inflation to tax bracket thresholds."""
    multiplier = (1 + inflation_rate) ** years
    return [
        (limit * multiplier if limit != float("inf") else float("inf"), rate)
        for limit, rate in brackets
    ]


@dataclass
class TaxBreakdown:
    """Breakdown of tax liability."""

    federal_tax: float
    state_tax: float
    fica_tax: float
    total_tax: float
    effective_rate: float


def calculate_federal_tax(
    taxable_income: float,
    brackets: list[tuple[float, float]] | None = None,
) -> float:
    """Calculate federal income tax using progressive brackets.

    Args:
        taxable_income: Income after deductions
        brackets: List of (upper_limit, rate) tuples. Uses 2026 MFJ brackets if None.

    Returns:
        Federal tax owed
    """
    if brackets is None:
        brackets = FEDERAL_BRACKETS_2026_MFJ

    if taxable_income <= 0:
        return 0.0

    tax = 0.0
    prev_limit = 0.0

    for upper_limit, rate in brackets:
        if taxable_income <= prev_limit:
            break

        bracket_income = min(taxable_income, upper_limit) - prev_limit
        tax += bracket_income * rate
        prev_limit = upper_limit

    return tax


def calculate_state_tax(taxable_income: float, state_rate: float) -> float:
    """Calculate state income tax using flat rate.

    Args:
        taxable_income: Income after deductions
        state_rate: Flat state tax rate (e.g., 0.0525 for NC)

    Returns:
        State tax owed
    """
    if taxable_income <= 0:
        return 0.0
    return taxable_income * state_rate


def calculate_fica_tax(
    gross_income: float,
    ss_wage_cap: float | None = None,
) -> float:
    """Calculate FICA taxes (Social Security + Medicare).

    Args:
        gross_income: Gross employment income
        ss_wage_cap: Social Security wage cap (uses the current base policy value if None)

    Returns:
        Total FICA tax owed
    """
    if gross_income <= 0:
        return 0.0

    if ss_wage_cap is None:
        ss_wage_cap = BASE_SS_WAGE_CAP

    # Social Security (capped)
    ss_income = min(gross_income, ss_wage_cap)
    social_security = ss_income * SOCIAL_SECURITY_RATE

    # Medicare (no cap, but additional tax above threshold)
    medicare = gross_income * MEDICARE_RATE
    if gross_income > MEDICARE_ADDITIONAL_THRESHOLD:
        medicare += (gross_income - MEDICARE_ADDITIONAL_THRESHOLD) * MEDICARE_ADDITIONAL_RATE

    return social_security + medicare


def calculate_taxes(
    gross_income: float,
    pre_tax_deductions: float = 0.0,
    standard_deduction: float = BASE_STANDARD_DEDUCTION_MFJ,
    state_rate: float = 0.0399,
    federal_brackets: list[tuple[float, float]] | None = None,
    ss_wage_cap: float | None = None,
    employment_income: float | None = None,
    state_standard_deduction: float | None = None,
) -> TaxBreakdown:
    """Calculate complete tax breakdown.

    Args:
        gross_income: Total gross income (employment + non-employment)
        pre_tax_deductions: 401k, HSA, and other pre-tax deductions
        standard_deduction: Federal standard deduction
        state_rate: State income tax rate
        federal_brackets: Federal tax brackets (uses the current base year if None)
        ss_wage_cap: Social Security wage cap (uses the current base year if None)
        employment_income: Employment income only (for FICA). If None, uses gross_income.
        state_standard_deduction: State standard deduction. If None, uses federal standard_deduction.

    Returns:
        TaxBreakdown with all tax components
    """
    # Federal taxable income
    taxable_income = max(0, gross_income - pre_tax_deductions - standard_deduction)

    # State taxable income (states have their own standard deduction)
    effective_state_deduction = state_standard_deduction if state_standard_deduction is not None else standard_deduction
    state_taxable = max(0, gross_income - pre_tax_deductions - effective_state_deduction)

    federal = calculate_federal_tax(taxable_income, federal_brackets)
    state = calculate_state_tax(state_taxable, state_rate)

    # FICA only applies to employment income, not windfalls/investment income
    fica_income = employment_income if employment_income is not None else gross_income
    fica = calculate_fica_tax(fica_income, ss_wage_cap)

    total = federal + state + fica
    effective_rate = total / gross_income if gross_income > 0 else 0.0

    return TaxBreakdown(
        federal_tax=federal,
        state_tax=state,
        fica_tax=fica,
        total_tax=total,
        effective_rate=effective_rate,
    )


def calculate_capital_gains_tax(
    gains: float,
    ordinary_income: float,
    is_long_term: bool = True,
    zero_rate_max: float = BASE_LTCG_ZERO_RATE_MAX_MFJ,
    fifteen_rate_max: float = BASE_LTCG_FIFTEEN_RATE_MAX_MFJ,
) -> float:
    """Calculate capital gains tax.

    Args:
        gains: Capital gains amount
        ordinary_income: Ordinary income (affects bracket)
        is_long_term: Whether gains are long-term (held > 1 year)
        zero_rate_max: Top of the 0% long-term-gain band
        fifteen_rate_max: Top of the 15% long-term-gain band

    Returns:
        Capital gains tax owed
    """
    if gains <= 0:
        return 0.0

    if not is_long_term:
        # Short-term gains taxed as ordinary income
        return calculate_federal_tax(ordinary_income + gains) - calculate_federal_tax(ordinary_income)

    # Tax-year 2026 long-term capital-gain stacking thresholds for MFJ.
    # `ordinary_income` is ordinary taxable income after deductions.
    zero_rate_room = max(0.0, zero_rate_max - ordinary_income)
    gains_at_zero = min(gains, zero_rate_room)
    remaining = gains - gains_at_zero

    income_after_zero = ordinary_income + gains_at_zero
    fifteen_rate_room = max(
        0.0, fifteen_rate_max - income_after_zero
    )
    gains_at_fifteen = min(remaining, fifteen_rate_room)
    gains_at_twenty = max(0.0, remaining - gains_at_fifteen)
    return gains_at_fifteen * 0.15 + gains_at_twenty * 0.20
