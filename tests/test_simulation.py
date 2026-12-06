"""Tests for the simulation engine."""

import pytest

from futurebucks.models import (
    Scenario,
    PersonConfig,
    IncomeSource,
    Asset,
    Expense,
    LifeEvent,
    Assumptions,
)
from futurebucks.simulation import run_simulation


@pytest.fixture
def basic_scenario():
    """Create a basic test scenario."""
    return Scenario(
        name="Test Scenario",
        description="A basic test scenario",
        person=PersonConfig(
            name="Test User",
            birth_year=1990,
            retirement_age=65,
            life_expectancy=46,  # age 36 + 10 years of simulation
        ),
        income_sources=[
            IncomeSource(
                name="Primary Job",
                amount=100000,
                growth_rate=0.03,
            ),
        ],
        assets=[
            Asset(
                name="Taxable Brokerage",
                type="taxable",
                balance=100000,
                expected_return=0.07,
            ),
            Asset(
                name="401k",
                type="401k",
                balance=50000,
                expected_return=0.07,
            ),
        ],
        expenses=[
            Expense(
                name="Living Expenses",
                amount=50000,
                inflation_adjusted=True,
            ),
        ],
        life_events=[],
        assumptions=Assumptions(),
    )


class TestSimulationBasics:
    """Basic simulation tests."""

    def test_simulation_runs(self, basic_scenario):
        """Simulation should complete without errors."""
        result = run_simulation(basic_scenario)
        assert result is not None
        assert result.scenario_name == "Test Scenario"

    def test_correct_number_of_snapshots(self, basic_scenario):
        """Should produce correct number of yearly snapshots."""
        result = run_simulation(basic_scenario)
        # +1 because it includes both start and end years
        assert len(result.snapshots) == basic_scenario.simulation_years + 1

    def test_snapshots_have_correct_years(self, basic_scenario):
        """Snapshots should have sequential years."""
        result = run_simulation(basic_scenario)
        start_year = basic_scenario.start_year

        for i, snapshot in enumerate(result.snapshots):
            assert snapshot.year == start_year + i

    def test_age_calculation(self, basic_scenario):
        """Age should be calculated correctly."""
        result = run_simulation(basic_scenario)
        start_year = basic_scenario.start_year
        expected_age = start_year - basic_scenario.person.birth_year

        assert result.snapshots[0].age == expected_age


class TestIncomeCalculation:
    """Tests for income calculations."""

    def test_income_growth(self, basic_scenario):
        """Income should grow at specified rate."""
        result = run_simulation(basic_scenario)

        first_income = result.snapshots[0].gross_income
        second_income = result.snapshots[1].gross_income

        expected_growth = first_income * 1.03
        assert second_income == pytest.approx(expected_growth, rel=0.01)

    def test_multiple_income_sources(self, basic_scenario):
        """Multiple income sources should be summed."""
        basic_scenario.income_sources.append(
            IncomeSource(
                name="Side Job",
                amount=20000,
                growth_rate=0.02,
            )
        )

        result = run_simulation(basic_scenario)
        # First year income should be sum of both sources
        assert result.snapshots[0].gross_income == pytest.approx(120000, rel=0.01)


class TestExpenseCalculation:
    """Tests for expense calculations."""

    def test_expense_inflation(self, basic_scenario):
        """Expenses should inflate at specified rate."""
        result = run_simulation(basic_scenario)

        first_expenses = result.snapshots[0].total_expenses
        second_expenses = result.snapshots[1].total_expenses

        # Use the new category-specific inflation API
        inflation_rate = basic_scenario.assumptions.get_inflation_rate("general").mean
        expected = first_expenses * (1 + inflation_rate)
        assert second_expenses == pytest.approx(expected, rel=0.01)

    def test_non_inflation_adjusted_expense(self, basic_scenario):
        """Non-inflation-adjusted expenses should stay constant."""
        basic_scenario.expenses = [
            Expense(
                name="Fixed Expense",
                amount=30000,
                inflation_adjusted=False,
            )
        ]

        result = run_simulation(basic_scenario)
        assert result.snapshots[0].total_expenses == result.snapshots[5].total_expenses


class TestTaxCalculation:
    """Tests for tax calculations."""

    def test_taxes_are_calculated(self, basic_scenario):
        """All tax components should be calculated."""
        result = run_simulation(basic_scenario)
        snapshot = result.snapshots[0]

        assert snapshot.federal_tax > 0
        assert snapshot.state_tax > 0
        assert snapshot.fica_tax > 0
        assert snapshot.total_tax == pytest.approx(
            snapshot.federal_tax + snapshot.state_tax + snapshot.fica_tax
        )

    def test_net_income_calculation(self, basic_scenario):
        """Net income should be gross minus taxes."""
        result = run_simulation(basic_scenario)
        snapshot = result.snapshots[0]

        expected_net = snapshot.gross_income - snapshot.total_tax
        assert snapshot.net_income == pytest.approx(expected_net, rel=0.01)


class TestAssetGrowth:
    """Tests for asset growth."""

    def test_assets_grow(self, basic_scenario):
        """Assets should grow over time."""
        result = run_simulation(basic_scenario)

        first_net_worth = result.snapshots[0].net_worth
        last_net_worth = result.snapshots[-1].net_worth

        assert last_net_worth > first_net_worth

    def test_savings_allocated(self, basic_scenario):
        """Positive savings should increase assets."""
        result = run_simulation(basic_scenario)

        # With $100k income and $50k expenses, there should be savings
        assert result.snapshots[0].savings > 0


class TestLifeEvents:
    """Tests for life events."""

    def test_income_change_event(self, basic_scenario):
        """Income change events should modify income."""
        start_year = basic_scenario.start_year

        basic_scenario.life_events = [
            LifeEvent(
                name="Big Raise",
                year=start_year + 2,
                type="income_change",
                details={
                    "source_name": "Primary Job",
                    "new_amount": 150000,
                    "growth_rate": 0.03,
                },
            )
        ]

        result = run_simulation(basic_scenario)

        # Income before event
        assert result.snapshots[1].gross_income < 110000

        # Income after event should be around $150k
        assert result.snapshots[2].gross_income >= 150000

    def test_child_event(self, basic_scenario):
        """Child event should add expenses."""
        start_year = basic_scenario.start_year

        basic_scenario.life_events = [
            LifeEvent(
                name="First Child",
                year=start_year + 2,
                type="child",
                details={
                    "annual_cost": 15000,
                },
            )
        ]

        result = run_simulation(basic_scenario)

        expenses_before = result.snapshots[1].total_expenses
        expenses_after = result.snapshots[2].total_expenses

        # Expenses should increase by roughly child cost (accounting for inflation)
        assert expenses_after > expenses_before + 10000

    def test_windfall_event(self, basic_scenario):
        """Windfall event should increase net worth."""
        start_year = basic_scenario.start_year

        basic_scenario.life_events = [
            LifeEvent(
                name="Inheritance",
                year=start_year + 2,
                type="windfall",
                details={
                    "amount": 500000,
                    "target_asset": "Taxable Brokerage",
                },
            )
        ]

        result = run_simulation(basic_scenario)

        # Net worth should jump significantly at windfall year
        net_worth_before = result.snapshots[1].net_worth
        net_worth_after = result.snapshots[2].net_worth

        assert net_worth_after > net_worth_before + 400000


class TestMilestones:
    """Tests for milestone tracking."""

    def test_milestones_tracked(self, basic_scenario):
        """Milestones should be tracked."""
        result = run_simulation(basic_scenario)

        # Should have milestone dict
        assert "net_worth_100k" in result.milestones
        assert "net_worth_1m" in result.milestones
        assert "retirement_ready" in result.milestones

    def test_milestone_reached(self, basic_scenario):
        """Reaching a milestone should record the year."""
        # Start with enough to hit $100k milestone in year 1
        basic_scenario.assets[0].balance = 90000

        result = run_simulation(basic_scenario)

        # Should hit $100k milestone
        assert result.milestones["net_worth_100k"] is not None


class TestWindfallFixes:
    """Tests for windfall handling fixes."""

    def test_multiple_windfalls_same_year(self, basic_scenario):
        """Taxable and net windfalls conserve cash without double taxation."""
        start_year = basic_scenario.start_year

        basic_scenario.life_events = [
            LifeEvent(
                name="Gift",
                year=start_year + 1,
                type="windfall",
                details={"amount": 50000},  # No target - goes to income
            ),
            LifeEvent(
                name="Inheritance",
                year=start_year + 1,
                type="windfall",
                details={"amount": 100000, "target_asset": "Taxable Brokerage"},
            ),
        ]

        result = run_simulation(basic_scenario)

        # The inheritance is net of tax. Removing it must not change tax or
        # payroll withholding, only total cash received and invested.
        basic_scenario.life_events = basic_scenario.life_events[:1]
        taxable_only = run_simulation(basic_scenario).snapshots[1]

        year_1 = result.snapshots[1]

        # `gross_income` is gross cash inflow, so both receipts appear. The
        # targeted inheritance remains non-taxable and cannot bypass expenses.
        expected_employment = 100000 * 1.03  # year 1 salary with 3% growth
        assert year_1.gross_income == pytest.approx(
            expected_employment + 50_000 + 100_000,
            rel=0.01,
        )
        assert year_1.total_tax == pytest.approx(taxable_only.total_tax)
        assert year_1.fica_tax == pytest.approx(taxable_only.fica_tax)

    def test_allocated_windfall_no_fica(self, basic_scenario):
        """A targeted net windfall is cash received but is not taxed again."""
        start_year = basic_scenario.start_year

        baseline = run_simulation(basic_scenario).snapshots[1]

        basic_scenario.life_events = [
            LifeEvent(
                name="Inheritance",
                year=start_year + 1,
                type="windfall",
                details={"amount": 500000, "target_asset": "Taxable Brokerage"},
            ),
        ]

        result = run_simulation(basic_scenario)
        year_1 = result.snapshots[1]

        # Gross cash inflow includes the inheritance, while income and payroll
        # tax remain identical to the no-inheritance baseline.
        expected_employment = 100000 * 1.03
        assert year_1.gross_income == pytest.approx(
            expected_employment + 500_000,
            rel=0.01,
        )
        assert year_1.total_tax == pytest.approx(baseline.total_tax)
        assert year_1.fica_tax == pytest.approx(baseline.fica_tax)


class TestFICAFixes:
    """Tests for FICA on employment income only."""

    def test_fica_excludes_unallocated_windfall(self, basic_scenario):
        """Unallocated windfall should not have FICA applied."""
        start_year = basic_scenario.start_year

        # Run without windfall
        result_base = run_simulation(basic_scenario)
        base_fica = result_base.snapshots[1].fica_tax

        # Run with windfall
        basic_scenario.life_events = [
            LifeEvent(
                name="Gift",
                year=start_year + 1,
                type="windfall",
                details={"amount": 100000},  # Goes to gross income
            ),
        ]
        result_windfall = run_simulation(basic_scenario)
        windfall_fica = result_windfall.snapshots[1].fica_tax

        # FICA should be the same since windfall isn't employment income
        assert windfall_fica == pytest.approx(base_fica, rel=0.01)


class TestCategoryInflationDeterministic:
    """Tests for category-specific inflation in deterministic mode."""

    def test_healthcare_expense_inflates_faster(self, basic_scenario):
        """Healthcare expenses should inflate faster than general expenses."""
        basic_scenario.expenses = [
            Expense(
                name="General",
                amount=10000,
                inflation_adjusted=True,
                inflation_category="general",
            ),
            Expense(
                name="Medical",
                amount=10000,
                inflation_adjusted=True,
                inflation_category="healthcare",
            ),
        ]

        result = run_simulation(basic_scenario)

        # After several years, total expenses should be > 20k * general_inflation
        # because healthcare inflates faster (5.5% vs 2.5%)
        last = result.snapshots[-1]
        years = len(result.snapshots) - 1
        general_rate = basic_scenario.assumptions.get_inflation_rate("general").mean
        healthcare_rate = basic_scenario.assumptions.get_inflation_rate("healthcare").mean

        expected_general = 10000 * ((1 + general_rate) ** years)
        expected_healthcare = 10000 * ((1 + healthcare_rate) ** years)

        assert last.total_expenses == pytest.approx(
            expected_general + expected_healthcare, rel=0.02
        )
        # Healthcare component should be larger
        assert expected_healthcare > expected_general


class TestNetIncomeConsistency:
    """Tests for net_income and total_tax consistency."""

    def test_net_income_equals_gross_minus_total_tax(self, basic_scenario):
        """net_income should equal gross_income - total_tax (including cap gains)."""
        result = run_simulation(basic_scenario)
        for snapshot in result.snapshots:
            expected_net = snapshot.gross_income - snapshot.total_tax
            assert snapshot.net_income == pytest.approx(expected_net, rel=0.001)
