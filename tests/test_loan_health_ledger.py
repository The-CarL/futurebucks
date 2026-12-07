"""Reconcile balance sheets across purchases, medical spending and required withdrawals."""

import pytest
from pydantic import ValidationError

from futurebucks.models import Scenario
from futurebucks.simulation import UnderfundedPurchase, run_simulation


def household(**changes):
    data = dict(
        name="Test",
        person={"name": "A", "birth_year": 1986},
        projection_end_age=42,
        start_year=2026,
        assumptions={"market_return_stddev": 0, "state_tax_rate": 0},
        assets=[
            {
                "type": "taxable",
                "name": "Cash",
                "balance": 5000,
                "expected_return": 0,
                "market_exposed": False,
            }
        ],
    )
    return Scenario.model_validate(data | changes)


def purchase(**details):
    return {
        "type": "asset_purchase",
        "name": "Car",
        "year": 2026,
        "month": 12,
        "details": {"asset_name": "Vehicle", "source_asset": "Cash", "cost": 7500} | details,
    }


def reconcile(snap):
    ledger = snap.ledger
    assert ledger is not None
    assert (
        ledger.opening_net_worth
        + ledger.income
        + ledger.investment_growth
        + ledger.event_asset_change
        - ledger.spending
        - ledger.taxes
    ) == pytest.approx(snap.net_worth, abs=1e-7)
    assert snap.net_worth == pytest.approx(
        sum(snap.assets.values()) - sum(snap.liabilities.values()) - snap.shortfall_debt
    )
    for loan in snap.loan_activity.values():
        assert loan.opening_balance + loan.borrowed - loan.principal_paid == pytest.approx(
            loan.closing_balance
        )


def test_unaffordable_purchase_identifies_exact_event_and_cash_gap():
    with pytest.raises(UnderfundedPurchase) as failure:
        run_simulation(household(life_events=[purchase()]))
    assert (
        failure.value.event_index,
        failure.value.month,
        failure.value.cost,
        failure.value.available,
        failure.value.gap,
    ) == (0, 12, 7500, 5000, 2500)


def test_finance_only_the_gap_and_reconcile_interest_principal_and_payoff():
    event = purchase(
        on_shortfall="finance",
        shortfall_loan={"name": "Car gap", "annual_rate": 0.06, "term_months": 18},
    )
    salary = {"name": "Cash inflow", "amount": 5000, "income_type": "non_taxable", "growth_rate": 0}
    snaps = run_simulation(household(life_events=[event], income_sources=[salary])).snapshots
    first, second, final = snaps
    assert first.liabilities == {"Car gap": 2500}
    assert first.loan_activity["Car gap"].principal_paid == 0
    assert first.ledger.purchase_findings[0].gap == 2500
    assert second.loan_activity["Car gap"].interest_paid > 0
    assert 0 < second.liabilities["Car gap"] < 2500
    assert final.liabilities["Car gap"] == 0
    for snap in snaps:
        reconcile(snap)


def test_skip_and_affordable_paths_never_originate_gap_loan():
    event = purchase(on_shortfall="skip")
    first = run_simulation(household(life_events=[event])).snapshots[0]
    assert first.ledger.purchase_findings[0].action == "skipped"
    assert "Vehicle" not in first.assets and not first.liabilities
    event = purchase(
        cost=5000,
        on_shortfall="finance",
        shortfall_loan={"name": "Gap", "annual_rate": 0, "term_months": 12},
    )
    first = run_simulation(household(life_events=[event])).snapshots[0]
    assert first.assets["Vehicle"] == 5000 and not first.liabilities
    assert not first.ledger.purchase_findings
    reconcile(first)


def test_existing_and_new_mortgages_track_collateral_and_cash_separately():
    config = household()
    assets = [a.model_dump() for a in config.assets]
    assets.append(
        {
            "name": "Home",
            "type": "real_estate",
            "balance": 800,
            "expected_return": 0,
            "liquid": False,
            "is_primary_residence": True,
        }
    )
    loans = [
        {
            "name": "Mortgage",
            "balance": 2400,
            "annual_rate": 0,
            "remaining_months": 24,
            "collateral_asset": "Home",
        }
    ]
    event = purchase(
        cost=10000,
        asset_value=9500,
        financing={"principal": 9000, "annual_rate": 0, "term_months": 24},
    )
    snaps = run_simulation(
        household(assets=assets, liabilities=loans, life_events=[event])
    ).snapshots
    assert snaps[0].primary_residence_equity == -400
    assert snaps[0].liabilities == {"Mortgage": 1200, "Vehicle financing": 9000}
    assert snaps[0].ledger.event_asset_change == -500
    assert snaps[-1].liabilities == {"Mortgage": 0, "Vehicle financing": 0}
    for snap in snaps:
        reconcile(snap)


def test_medical_maximum_and_qualified_hsa_withdrawal_before_65():
    healthcare = dict(
        coverage_type="family",
        monthly_premium=0,
        annual_deductible=6000,
        annual_out_of_pocket_max=12000,
        expected_utilization=1,
    )
    plan = household(
        assets=[{"name": "HSA", "type": "hsa", "balance": 12000, "expected_return": 0}],
        healthcare=healthcare,
        projection_end_age=40,
    )
    snap = run_simulation(plan).snapshots[0]
    assert snap.total_expenses == 12000
    assert (snap.shortfall_debt, snap.assets["HSA"], snap.total_tax) == (0, 0, 0)
    assert snap.ledger.withdrawals_by_account == {"HSA": 12000}
    reconcile(snap)


def test_required_distributions_are_taxable_internal_transfers():
    account = {"name": "IRA", "type": "traditional_ira", "balance": 2650000, "expected_return": 0}
    plan = household(
        person={"name": "A", "birth_year": 1953},
        projection_end_age=73,
        assets=[account],
        assumptions={
            "required_distributions": True,
            "filing_status": "single",
            "state_tax_rate": 0,
        },
    )
    snap = run_simulation(plan).snapshots[0]
    assert snap.ledger.required_distributions == {"IRA": 100000}
    assert snap.ledger.income == 0
    assert snap.gross_income == 100000 and snap.federal_tax > 0 and snap.fica_tax == 0
    assert snap.net_worth == pytest.approx(2650000 - snap.total_tax)
    reconcile(snap)


def test_loan_names_for_distinct_purchases_must_be_unique():
    event = purchase(
        on_shortfall="finance",
        shortfall_loan={"name": "Existing", "annual_rate": 0, "term_months": 12},
    )
    with pytest.raises(ValidationError, match="liability names"):
        household(
            life_events=[event],
            liabilities=[
                {"name": "Existing", "balance": 100, "annual_rate": 0, "remaining_months": 12}
            ],
        )
