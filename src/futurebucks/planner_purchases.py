"""Apply a runner's purchase decision to a saved simulation's scenario copy."""

from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, model_validator

from futurebucks.models import Scenario, ScenarioConfigModel

if TYPE_CHECKING:
    from futurebucks.planner_analysis import PlannerResult


class PurchaseDecision(ScenarioConfigModel):
    event_index: int = Field(ge=0, strict=True)
    action: Literal["remove", "finance"]
    loan_name: str | None = None
    annual_rate: float | None = Field(default=None, ge=0, le=1, strict=True)
    term_months: int | None = Field(default=None, ge=1, le=1200, strict=True)

    @model_validator(mode="after")
    def validate_terms(self) -> Self:
        if self.action == "finance":
            if not (self.loan_name or "").strip() or self.annual_rate is None or self.term_months is None:
                raise ValueError("Enter a loan name, annual rate and term to finance the gap")
        elif any(value is not None for value in (self.loan_name, self.annual_rate, self.term_months)):
            raise ValueError("Loan terms apply only when financing a purchase")
        return self


def is_stopped_purchase(result: "PlannerResult", event_index: int) -> bool:
    return any(
        finding.event_index == event_index and finding.action == "stop"
        for arm in (result.baseline, result.comparison) if arm is not None
        for finding in arm.funding_findings
    )


def apply_purchase_decision(scenario: Scenario, decision: PurchaseDecision) -> Scenario:
    if decision.event_index >= len(scenario.life_events):
        raise ValueError("Purchase event does not exist in this scenario")
    event = scenario.life_events[decision.event_index]
    if event.type != "asset_purchase" or event.probability == 0:
        raise ValueError("Choose an active purchase event")
    data = scenario.model_dump(exclude_unset=True)
    purchase = data["life_events"][decision.event_index]
    if decision.action == "remove":
        # A disabled event preserves any equity-event indices in a paired comparison.
        purchase["probability"] = 0
    else:
        assert decision.loan_name is not None
        details = purchase["details"]
        details.pop("optional", None)
        details["on_shortfall"] = "finance"
        details["shortfall_loan"] = {
            "name": decision.loan_name.strip(),
            "annual_rate": decision.annual_rate,
            "term_months": decision.term_months,
        }
    return Scenario.model_validate(data)
