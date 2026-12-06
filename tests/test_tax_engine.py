"""Tests for the tax engine module."""

import pytest
from futurebucks.tax_engine import (
    calculate_federal_tax,
    calculate_state_tax,
    calculate_fica_tax,
    calculate_taxes,
    calculate_capital_gains_tax,
    BASE_SS_WAGE_CAP,
)


class TestFederalTax:
    """Tests for federal tax calculations."""

    def test_zero_income(self):
        """Zero income should result in zero tax."""
        assert calculate_federal_tax(0) == 0

    def test_negative_income(self):
        """Negative income should result in zero tax."""
        assert calculate_federal_tax(-1000) == 0

    def test_first_bracket(self):
        """Income in first bracket should be taxed at 10%."""
        # $10,000 income should be taxed at 10%
        tax = calculate_federal_tax(10000)
        assert tax == pytest.approx(1000, rel=0.01)

    def test_second_bracket(self):
        """Income spanning two brackets (MFJ)."""
        # $30,000 taxable income
        # Tax-year 2026 MFJ: first $24,800 at 10% = $2,480
        # Remaining $5,200 at 12% = $624
        # Total = $3,104
        tax = calculate_federal_tax(30000)
        assert tax == pytest.approx(3104, rel=0.01)

    def test_higher_income(self):
        """Test higher income tax calculation."""
        # $150,000 taxable income
        tax = calculate_federal_tax(150000)
        # Should be progressive through multiple brackets
        assert tax > 0
        assert tax < 150000 * 0.37  # Less than max rate on all income


class TestStateTax:
    """Tests for state tax calculations."""

    def test_zero_income(self):
        """Zero income should result in zero tax."""
        assert calculate_state_tax(0, 0.05) == 0

    def test_flat_rate(self):
        """State tax should apply flat rate."""
        tax = calculate_state_tax(100000, 0.05)
        assert tax == pytest.approx(5000)

    def test_nc_rate(self):
        """Test North Carolina tax-year 2026 rate (3.99%)."""
        tax = calculate_state_tax(100000, 0.0399)
        assert tax == pytest.approx(3990)


class TestFicaTax:
    """Tests for FICA tax calculations."""

    def test_zero_income(self):
        """Zero income should result in zero tax."""
        assert calculate_fica_tax(0) == 0

    def test_below_ss_cap(self):
        """Income below Social Security cap."""
        income = 100000
        tax = calculate_fica_tax(income)
        expected_ss = income * 0.062
        expected_medicare = income * 0.0145
        assert tax == pytest.approx(expected_ss + expected_medicare)

    def test_above_ss_cap(self):
        """Income above Social Security cap should cap SS portion."""
        income = 200000
        tax = calculate_fica_tax(income)
        expected_ss = BASE_SS_WAGE_CAP * 0.062
        expected_medicare = income * 0.0145
        # Additional Medicare tax above $200k threshold
        assert tax >= expected_ss + expected_medicare

    def test_additional_medicare_tax(self):
        """Test additional Medicare tax above $250k (MFJ threshold)."""
        income = 300000
        tax = calculate_fica_tax(income)
        expected_ss = BASE_SS_WAGE_CAP * 0.062
        base_medicare = income * 0.0145
        additional_medicare = (income - 250000) * 0.009  # MFJ threshold
        assert tax == pytest.approx(expected_ss + base_medicare + additional_medicare)


class TestCalculateTaxes:
    """Tests for the complete tax calculation."""

    def test_complete_calculation(self):
        """Test complete tax breakdown."""
        result = calculate_taxes(
            gross_income=150000,
            pre_tax_deductions=20000,
            standard_deduction=14600,
            state_rate=0.05,
        )

        assert result.federal_tax > 0
        assert result.state_tax > 0
        assert result.fica_tax > 0
        assert result.total_tax == pytest.approx(
            result.federal_tax + result.state_tax + result.fica_tax
        )
        assert 0 < result.effective_rate < 1

    def test_pre_tax_deductions_reduce_taxes(self):
        """Pre-tax deductions should reduce federal and state taxes."""
        base = calculate_taxes(
            gross_income=100000,
            pre_tax_deductions=0,
        )

        with_deductions = calculate_taxes(
            gross_income=100000,
            pre_tax_deductions=20000,
        )

        assert with_deductions.federal_tax < base.federal_tax
        assert with_deductions.state_tax < base.state_tax
        # FICA is not affected by pre-tax deductions
        assert with_deductions.fica_tax == base.fica_tax


class TestCapitalGainsTax:
    """Tests for capital gains tax calculations."""

    def test_zero_gains(self):
        """Zero gains should result in zero tax."""
        assert calculate_capital_gains_tax(0, 50000) == 0

    def test_negative_gains(self):
        """Negative gains should result in zero tax."""
        assert calculate_capital_gains_tax(-1000, 50000) == 0

    def test_long_term_0_percent_bracket(self):
        """Low income should have 0% long-term capital gains."""
        # Under the tax-year 2026 MFJ zero-rate ceiling.
        tax = calculate_capital_gains_tax(10000, 30000)
        assert tax == pytest.approx(0)

    def test_long_term_15_percent_bracket(self):
        """Middle income should have 15% long-term capital gains (MFJ)."""
        # Total income of $200,000 (above $98,900 MFJ zero-rate threshold).
        tax = calculate_capital_gains_tax(20000, 180000)
        # All gains are in the 15% band.
        assert tax == pytest.approx(20000 * 0.15)

    def test_short_term_gains(self):
        """Short-term gains should be taxed as ordinary income."""
        tax = calculate_capital_gains_tax(10000, 50000, is_long_term=False)
        # Should be the marginal tax on additional $10k of ordinary income
        assert tax > 0

    def test_long_term_0_percent_bracket_mjf(self):
        """Tax-year 2026 MFJ 0% bracket extends to $98,900."""
        # $80k ordinary + $10k gains = $90k total, below $98,900.
        tax = calculate_capital_gains_tax(10000, 80000)
        assert tax == pytest.approx(0)


class TestCalculateTaxesExtended:
    """Extended tests for calculate_taxes with new parameters."""

    def test_employment_income_for_fica(self):
        """FICA should use employment_income, not gross_income."""
        # Gross = 300k (includes 200k windfall), employment = 100k
        result = calculate_taxes(
            gross_income=300000,
            employment_income=100000,
        )
        expected_fica = calculate_fica_tax(100000)
        assert result.fica_tax == pytest.approx(expected_fica)

    def test_state_standard_deduction(self):
        """State tax should use its own deduction when provided."""
        # Federal deduction 29200, state deduction 25500
        result_default = calculate_taxes(gross_income=100000)
        result_state = calculate_taxes(
            gross_income=100000,
            state_standard_deduction=25500,
        )
        # State tax should be higher with smaller deduction
        assert result_state.state_tax > result_default.state_tax

    def test_no_additional_medicare_below_250k_mjf(self):
        """No additional Medicare tax below $250k MFJ threshold."""
        income = 240000
        tax = calculate_fica_tax(income)
        expected_ss = min(income, BASE_SS_WAGE_CAP) * 0.062
        expected_medicare = income * 0.0145
        # No additional Medicare (below $250k MFJ)
        assert tax == pytest.approx(expected_ss + expected_medicare)
