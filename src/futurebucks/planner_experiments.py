"""Sensitivity and deterministic market stresses for a selected planning scenario."""

import math
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from futurebucks.models import MarketStress, Scenario, ScenarioConfigModel
from futurebucks.planner_analysis import SimulationAssumptions
from futurebucks.planner_scenarios import PlanDocument, SavePlan, get_plan_document, save_plan_document
from futurebucks.planner_store import Source, revision_of
from futurebucks.sensitivity import SensitivityAnalyzer, TargetMetric, TornadoResult, VariationOutcome, WhatIfMatrix
from futurebucks.simulation import UnderfundedPurchase, run_simulation

router = APIRouter(prefix="/api/experiments")


class Experiment(ScenarioConfigModel):
    filename: str
    source: Source
    revision: str


class RankedExperiment(Experiment):
    metric: TargetMetric = "final_real_net_worth"
    variation: float = Field(default=0.2, gt=0, le=0.5)


class Axis(ScenarioConfigModel):
    path: str
    low: float
    high: float
    count: int = Field(default=5, ge=2, le=9)

    @model_validator(mode="after")
    def increasing(self) -> "Axis":
        if self.high <= self.low:
            raise ValueError("Maximum must exceed minimum for each input.")
        return self


class GridExperiment(Experiment):
    metric: TargetMetric = "final_real_net_worth"
    x: Axis
    y: Axis


class StressExperiment(Experiment):
    stress: MarketStress


class SaveStress(StressExperiment):
    new_filename: str = Field(min_length=1)
    name: str = Field(min_length=1)


class Variable(BaseModel):
    path: str
    label: str
    value: float
    unit: Literal["rate", "dollars", "years"]


class ExperimentOptions(BaseModel):
    variables: list[Variable]
    retirement_year: int
    assumptions: SimulationAssumptions


class StressYear(BaseModel):
    year: int
    net_worth: float | None
    withdrawals: float | None


class StressProjection(BaseModel):
    years: list[StressYear]
    fire_year: int | None = None
    first_shortfall_year: int | None = None
    peak_shortfall: float | None = None
    purchase_stop: str | None = None


class StressResult(BaseModel):
    retirement_year: int
    base_year: int
    baseline: StressProjection
    alternative: StressProjection


class _PlanSensitivity(SensitivityAnalyzer):
    # Compare on the same horizon. Extending a plan by years changes the question.
    TORNADO_VARIABLES = [entry for entry in SensitivityAnalyzer.TORNADO_VARIABLES if entry[0] != "simulation_years"]

    def _baseline_outcome(self, metric: TargetMetric) -> VariationOutcome:
        try:
            return super()._baseline_outcome(metric)
        except UnderfundedPurchase as exc:
            # A change in funds or timing can make the other cases feasible.
            return VariationOutcome(status="infeasible", reason=str(exc))


def _scenario(request: Experiment) -> Scenario:
    from futurebucks.planner_api import _load

    scenario, text = _load(request.filename, request.source)
    if revision_of(text) != request.revision:
        raise HTTPException(409, "The scenario changed. Reopen it to use the new assumptions.")
    return scenario


def _variables(analyzer: SensitivityAnalyzer) -> list[Variable]:
    return [
        Variable(path=path, label=label, value=value,
                 unit="years" if path.endswith("retirement_age") else
                      "dollars" if path.endswith((".balance", ".amount")) else "rate")
        for path, value, _, label in analyzer.variables()
    ]


@router.get("/options", operation_id="experimentOptions")
def options(filename: str, source: Source, revision: str) -> ExperimentOptions:
    scenario = _scenario(Experiment(filename=filename, source=source, revision=revision))
    return ExperimentOptions(variables=_variables(_PlanSensitivity(scenario)),
                             retirement_year=scenario.person.birth_year + scenario.person.retirement_age,
                             assumptions=SimulationAssumptions.from_scenario(scenario))


@router.post("/ranking", operation_id="rankSensitivity")
def ranking(request: RankedExperiment) -> TornadoResult:
    analyzer = _PlanSensitivity(_scenario(request))
    try:
        return analyzer.run_tornado_analysis(request.metric, request.variation, top_n=15)
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/grid", operation_id="sensitivityGrid")
def grid(request: GridExperiment) -> WhatIfMatrix:
    analyzer = _PlanSensitivity(_scenario(request))
    allowed = {var.path: var for var in _variables(analyzer)}
    for axis in (request.x, request.y):
        if axis.path not in allowed:
            raise HTTPException(422, "Select a listed input for each axis.")
        if allowed[axis.path].unit == "years":
            # Each cell must represent an actual, distinct retirement age.
            step = (axis.high - axis.low) / (axis.count - 1)
            if not axis.low.is_integer() or not step.is_integer():
                raise HTTPException(422, "Retirement ages must land on whole years. Adjust the range or grid size.")
    try:
        x, y = request.x, request.y
        return analyzer.run_what_if_matrix(x.path, (x.low, x.high, x.count), y.path, (y.low, y.high, y.count),
                                           request.metric, variable1_label=allowed[x.path].label,
                                           variable2_label=allowed[y.path].label)
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _stress_projection(scenario: Scenario) -> StressProjection:
    try:
        result = run_simulation(scenario)
    except UnderfundedPurchase as exc:
        return StressProjection(years=[], purchase_stop=str(exc))
    years = []
    first_shortfall = None
    peaks: list[float | None] = []
    for row in result.snapshots:
        def real(amount: float, price: float = row.price_index) -> float | None:
            if price <= 0 or not math.isfinite(amount / price):
                return None
            return amount / price

        withdrawals = sum(row.ledger.withdrawals_by_account.values()) if row.ledger else 0.0
        years.append(StressYear(year=row.year, net_worth=real(row.net_worth), withdrawals=real(withdrawals)))
        if row.shortfall_debt > 0:
            peaks.append(real(row.shortfall_debt))
            if first_shortfall is None:
                first_shortfall = row.year
    peak = None if None in peaks else max((v for v in peaks if v is not None), default=0.0)
    return StressProjection(years=years, fire_year=result.milestones.get("fire_number"),
                            first_shortfall_year=first_shortfall, peak_shortfall=peak)


@router.post("/stress", operation_id="stressScenario")
def stress(request: StressExperiment) -> StressResult:
    scenario = _scenario(request)
    retirement_year = scenario.person.retirement_age + scenario.person.birth_year
    if request.stress.kind == "retirement_drop" and not (
        scenario.start_year <= retirement_year <= scenario.start_year + scenario.simulation_years
    ):
        raise HTTPException(422, "The retirement target lies outside this projection.")
    if not any(asset.has_market_exposure for asset in scenario.assets):
        raise HTTPException(422, "This plan has no market-exposed accounts to stress.")
    alternative = scenario.model_copy(deep=True)
    alternative.assumptions.market_stress = request.stress
    try:
        return StressResult(retirement_year=retirement_year, base_year=scenario.start_year,
                            baseline=_stress_projection(scenario), alternative=_stress_projection(alternative))
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/stress/save", operation_id="saveStressedPlan")
def save_stress(request: SaveStress) -> PlanDocument:
    source = get_plan_document(request.filename, request.source)
    if source.revision != request.revision:
        raise HTTPException(409, "The source scenario changed. Reopen it before saving a copy.")
    document = source.document
    document["name"] = request.name.strip()
    document.setdefault("assumptions", {})["market_stress"] = request.stress.model_dump()
    return save_plan_document(SavePlan(filename=request.new_filename, revision=None, document=document))
