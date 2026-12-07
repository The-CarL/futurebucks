"""Inspect annual goal funding and resolve a deterministic purchase into a separate saved plan."""

from uuid import uuid4
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from futurebucks.models import GoalFunding, LoanYear, Scenario
from futurebucks.planner_purchases import PurchaseDecision, apply_purchase_decision
from futurebucks.planner_store import Source, revision_of
from futurebucks.scenarios import load_scenario_document, save_scenario, yaml_to_scenario
from futurebucks.simulation import UnderfundedPurchase, run_simulation


goals_router = APIRouter()


class GoalYear(BaseModel):
    year: int
    goals: list[GoalFunding]
    loans: dict[str, LoanYear]


class GoalReport(BaseModel):
    revision: str
    years: list[GoalYear]
    stopped_at: str | None = None


class ResolvePreviewPurchase(BaseModel):
    filename: str
    source: Source
    revision: str
    decision: PurchaseDecision


class SavedDecisionPlan(BaseModel):
    filename: str
    name: str


def _load_plan(filename: str, source: Source) -> tuple[Scenario, str]:
    try:
        return load_scenario_document(filename, from_samples=source == "sample")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Plan file is unavailable.") from exc
    except (ValueError, yaml.YAMLError) as exc:
        raise HTTPException(422, str(exc)) from exc


@goals_router.get("/api/plans/goals", operation_id="inspectGoalFunding")
def inspect_goal_funding(filename: str, source: Source) -> GoalReport:
    scenario, text = _load_plan(filename, source)
    revision = revision_of(text)
    try:
        result = run_simulation(scenario)
    except UnderfundedPurchase as exc:
        return GoalReport(revision=revision, years=[], stopped_at=f"{exc.event_name} ({exc.year})")
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return GoalReport(
        revision=revision,
        years=[
            GoalYear(year=point.year, goals=point.ledger.goal_funding, loans=point.loan_activity)
            for point in result.snapshots
            if point.ledger is not None
        ],
    )


@goals_router.post("/api/plans/purchase-decisions", operation_id="resolvePreviewPurchase")
def resolve_preview_purchase(request: ResolvePreviewPurchase) -> SavedDecisionPlan:
    scenario, text = _load_plan(request.filename, request.source)
    if request.revision != revision_of(text):
        raise HTTPException(409, "This plan changed. Reopen the current projection.")
    try:
        run_simulation(scenario)
    except UnderfundedPurchase as exc:
        if exc.event_index != request.decision.event_index:
            raise HTTPException(409, "Choose the purchase that stopped this projection.") from exc
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc
    else:
        raise HTTPException(409, "This projection contains no stopped purchase.")

    try:
        changed = apply_purchase_decision(scenario, request.decision)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    index = request.decision.event_index
    action = "removed" if request.decision.action == "remove" else "gap financed"
    name = f"{scenario.name} · {changed.life_events[index].name} {action}"
    # Copy the input as saved, preserving older inflation-field precedence and
    # all inputs unrelated to this purchase.
    original = yaml.safe_load(text)
    original["name"] = name
    original["life_events"][index] = changed.life_events[index].model_dump(
        mode="json", exclude_none=True
    )
    contents = yaml.safe_dump(original, sort_keys=False, allow_unicode=True)
    filename = (
        f"{Path(request.filename).stem[:90]}-{request.decision.action}-{uuid4().hex[:12]}.yaml"
    )
    try:
        save_scenario(yaml_to_scenario(contents), filename, source_yaml=contents, overwrite=False)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return SavedDecisionPlan(name=name, filename=filename)
