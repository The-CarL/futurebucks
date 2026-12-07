"""Collect explicit decisions about purchases that exceed available funding."""

from dataclasses import dataclass, field
from uuid import uuid4
from typing import Any

import streamlit as st

from futurebucks.models import Scenario


@dataclass
class PendingPurchase:
    scenario: Scenario
    analysis: str
    settings: Any
    event_index: int
    year: int
    month: int
    event_name: str
    cost: float
    required: float
    available: float
    gap: float
    affected_paths: int | None = None
    total_paths: int | None = None
    seed: int | None = None
    request_id: str = field(default_factory=lambda: uuid4().hex)

    @property
    def source_account(self) -> str:
        return self.scenario.life_events[self.event_index].details.get("source_asset", "Taxable Brokerage")


def prompt_for_purchase(pending: PendingPurchase) -> tuple[str, Scenario] | None:
    """Return the chosen action and revised draft when the runner submits a choice."""
    st.header("Purchase funding decision")
    st.error(f"**{pending.source_account} has insufficient cash for {pending.event_name} in {pending.year}-{pending.month:02}.**")
    if pending.affected_paths is not None and pending.total_paths:
        st.write(f"{pending.affected_paths:,} of {pending.total_paths:,} attempted paths stopped at this purchase. "
                 "Available cash and funding gap are medians across the affected paths.")
    cols = st.columns(4)
    for col, label, amount in zip(cols, ("Purchase price", "Cash required", "Cash available", "Funding gap"),
                                  (pending.cost, pending.required, pending.available, pending.gap), strict=True):
        col.metric(label, f"${amount:,.2f}")
    st.caption(f"Cash available is the balance available from {pending.source_account}. "
               "Amounts are nominal in the purchase year. Financing borrows only the gap for each path. "
               "Removing the purchase removes the event from every path in this draft.")
    key = f"purchase-{pending.request_id}"
    choice = st.radio("How should this analysis proceed?", ["Stop analysis", "Remove purchase", "Finance the gap"],
                      horizontal=True, key=key)
    scenario = pending.scenario
    if choice == "Finance the gap":
        loan = st.text_input("New loan name", value=f"{pending.event_name} funding gap", key=f"{key}-name")
        columns = st.columns(2)
        apr = columns[0].number_input("Loan APR (%)", min_value=0.0, max_value=100.0,
                                      value=None, step=0.25, key=f"{key}-apr")
        months = columns[1].number_input("Loan term (months)", min_value=1, max_value=1200,
                                         value=None, step=1, key=f"{key}-months")
    if not st.button("Confirm purchase decision", type="primary", key=f"{key}-confirm"):
        return None
    if choice == "Stop analysis":
        return "stopped", scenario
    data = scenario.model_dump(exclude_unset=True)
    events = data["life_events"]
    if choice == "Remove purchase":
        del events[pending.event_index]
        action = "removed"
    else:
        if apr is None or months is None or not loan.strip():
            st.error("Enter a distinct loan name, APR, and term to finance this gap.")
            return None
        details = events[pending.event_index]["details"]
        details.pop("optional", None)
        details["on_shortfall"] = "finance"
        details["shortfall_loan"] = {"name": loan.strip(), "annual_rate": apr / 100, "term_months": int(months)}
        action = "financed"
    try:
        return action, Scenario.model_validate(data)
    except ValueError as exc:
        st.error(f"Could not apply that purchase decision: {exc}")
        return None
