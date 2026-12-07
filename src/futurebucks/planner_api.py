"""Loopback API and bundled browser interface for the FutureBucks simulation planner."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import math
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError
import yaml

from futurebucks.models import GoalFunding, LoanYear, PurchaseFinding, PurchaseFundingFailure, Scenario, YearlySnapshot
from futurebucks.planner_analysis import comparison_scenario, liquidity_events
from futurebucks.planner_health import ProjectionHealth, deterministic_health
from futurebucks.planner_experiments import router as experiments_router
from futurebucks.planner_goals import goals_router
from futurebucks.planner_progress import progress_router
from futurebucks.planner_scenarios import scenario_router
from futurebucks.planner_purchases import PurchaseDecision, apply_purchase_decision, is_stopped_purchase
from futurebucks.planner_store import (
    RunDetail, RunRequest, RunStore, RunSummary, RunWorker, Source, history_path, revision_of,
)
from futurebucks.scenarios import list_sample_scenarios, list_scenarios, load_scenario_document, yaml_to_scenario
from futurebucks.simulation import UnderfundedPurchase, run_simulation


class AssetInput(BaseModel):
    name: str
    mean: float


class EquityEvent(BaseModel):
    index: int
    name: str
    year: int
    liquidity_year: int


class ScenarioSummary(BaseModel):
    filename: str
    source: Source
    name: str
    start_year: int | None = None
    end_year: int | None = None
    paths: int | None = None
    seed: int | None = None
    assets: list[AssetInput]
    equity_events: list[EquityEvent]
    revision: str
    error: str | None = None


class YearReconciliation(BaseModel):
    opening: float
    external_income: float
    investment_growth: float
    event_change: float
    spending: float
    taxes: float
    closing: float


class PreviewYear(BaseModel):
    year: int
    nominal: float
    real: float | None
    price_index: float | None
    reconciliation: YearReconciliation | None
    cash_flow: "AnnualCashFlow"


class AnnualCashFlow(BaseModel):
    goal_funding: list[GoalFunding]
    income: dict[str, float]
    spending: dict[str, float]
    healthcare: float
    loans: dict[str, LoanYear]
    taxes: dict[str, float]
    contributions: dict[str, float]
    withdrawals: dict[str, float]
    required_distributions: dict[str, float]
    new_shortfall: float
    shortfall_repaid: float

    @classmethod
    def from_snapshot(cls, point: YearlySnapshot) -> "AnnualCashFlow":
        ledger = point.ledger
        if ledger is None:
            raise ValueError("The projection is missing its annual cash-flow ledger.")
        return cls(
            goal_funding=ledger.goal_funding, income=ledger.income_by_source, spending=ledger.spending_by_item,
            healthcare=ledger.healthcare_spending, loans=point.loan_activity,
            taxes={"Federal income": point.federal_tax, "State income": point.state_tax,
                   "Payroll": point.fica_tax, "Asset sales and withdrawals": point.capital_gains_tax},
            contributions=ledger.contributions_by_account, withdrawals=ledger.withdrawals_by_account,
            required_distributions=ledger.required_distributions, new_shortfall=point.new_shortfall_debt,
            shortfall_repaid=point.debt_repaid,
        )


class PreviewResult(BaseModel):
    revision: str
    base_year: int
    years: list[PreviewYear]
    failure: PurchaseFundingFailure | None
    purchase_findings: list[PurchaseFundingFailure]
    health: ProjectionHealth


def _load(filename: str, source: Source) -> tuple[Scenario, str]:
    try:
        return load_scenario_document(filename, from_samples=source == "sample")
    except FileNotFoundError:
        raise HTTPException(404, "Scenario was not found.") from None
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        field = ".".join(str(item) for item in first["loc"])
        raise HTTPException(422, f"Invalid scenario {field}: {first['msg']}") from exc
    except yaml.YAMLError as exc:
        raise HTTPException(422, "The scenario contains invalid YAML.") from exc
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _scenario_summary(filename: str, source: Source) -> ScenarioSummary:
    try:
        scenario, text = _load(filename, source)
    except HTTPException as exc:
        return ScenarioSummary(filename=filename, source=source, name=filename,
                               assets=[], equity_events=[], revision="", error=str(exc.detail))
    seed = scenario.monte_carlo.seed
    return ScenarioSummary(
        filename=filename, source=source, name=scenario.name, revision=revision_of(text),
        start_year=scenario.start_year, end_year=scenario.start_year + scenario.simulation_years,
        paths=scenario.monte_carlo.effective_num_simulations,
        seed=seed if seed is not None and 0 <= seed <= 2**53 - 1 else None,
        assets=[AssetInput(name=a.name, mean=a.expected_return.mean) for a in scenario.assets],
        equity_events=[
            EquityEvent(index=i, name=scenario.life_events[i].name, year=scenario.life_events[i].year,
                        liquidity_year=int(scenario.life_events[i].details.get(
                            "liquidity_year", scenario.life_events[i].year)))
            for i in liquidity_events(scenario)
        ],
    )


def create_app(*, db_path: Path | None = None, web_dist: Path | None = None) -> FastAPI:
    """Create an application without opening local storage until server startup."""
    store = RunStore(db_path or history_path())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with store.own_history():
            store.interrupt()
            worker = RunWorker(store)
            app.state.worker = worker
            try:
                yield
            finally:
                worker.close()

    app = FastAPI(title="FutureBucks planner", version="1", lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url="/api/openapi.json")

    @app.middleware("http")
    async def local_request(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        host = request.headers.get("host", "")
        try:
            address = urlsplit("//" + host)
            valid_host = (address.hostname in {"127.0.0.1", "localhost", "::1"} and
                          address.username is None and not address.path and not address.fragment and
                          not address.query and (address.port is None or address.port > 0))
        except ValueError:
            valid_host = False
        if not valid_host:
            return JSONResponse({"detail": "The planner accepts only loopback hosts."}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if (origin is not None and origin != f"{request.url.scheme}://{host}") or (
                request.headers.get("sec-fetch-site") == "cross-site"
            ):
                return JSONResponse({"detail": "Use the local planner origin."}, status_code=403)
            if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                return JSONResponse({"detail": "Send a JSON request."}, status_code=415)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health", operation_id="health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/scenarios", operation_id="listScenarios")
    def scenarios() -> list[ScenarioSummary]:
        return ([_scenario_summary(filename, "saved") for filename in list_scenarios()] +
                [_scenario_summary(filename, "sample") for filename in list_sample_scenarios()])

    @app.get("/api/preview", operation_id="previewScenario")
    def preview(filename: str, source: Source) -> PreviewResult:
        scenario, text = _load(filename, source)
        years: list[PreviewYear] = []
        failure = None
        resolved: list[PurchaseFinding] = []
        result = None
        try:
            result = run_simulation(scenario)
        except UnderfundedPurchase as exc:
            resolved.extend(exc.prior_findings)
            failure = PurchaseFundingFailure(
                event_index=exc.event_index, event_name=exc.event_name, year=exc.year, month=exc.month,
                cost=exc.cost, required=exc.required, available=exc.available,
                path_count=1, median_funding_gap=exc.gap,
            )
        except (ValueError, ArithmeticError) as exc:
            raise HTTPException(422, str(exc)) from exc
        else:
            for point in result.snapshots:
                real = point.net_worth / point.price_index if point.price_index > 0 else None
                ledger = point.ledger
                if ledger is not None:
                    resolved.extend(ledger.purchase_findings)
                reconciliation = None if ledger is None else YearReconciliation(
                    opening=ledger.opening_net_worth, external_income=ledger.income,
                    investment_growth=ledger.investment_growth, event_change=ledger.event_asset_change,
                    spending=ledger.spending, taxes=ledger.taxes, closing=ledger.closing_net_worth,
                )
                years.append(PreviewYear(year=point.year, nominal=point.net_worth,
                                         real=real if real is not None and math.isfinite(real) else None,
                                         price_index=point.price_index if math.isfinite(point.price_index) else None,
                                         reconciliation=reconciliation, cash_flow=AnnualCashFlow.from_snapshot(point)))
        findings = [
            PurchaseFundingFailure(
                event_index=f.event_index, event_name=f.event_name, year=f.year, month=f.month,
                cost=f.cost, required=f.available + f.gap, available=f.available, action=f.action,
                loan_name=f.loan_name, path_count=1, median_funding_gap=f.gap,
            ) for f in resolved
        ]
        if failure:
            findings.append(failure)
        return PreviewResult(revision=revision_of(text), base_year=scenario.start_year, years=years,
                             failure=failure, purchase_findings=findings, health=deterministic_health(scenario, result))

    def enqueue(request: RunRequest, scenario: Scenario, source_yaml: str,
                parent_id: str | None = None, decision: PurchaseDecision | None = None) -> RunSummary:
        if request.comparison is not None:
            try:
                comparison_scenario(scenario, request.comparison)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        worker: RunWorker = app.state.worker
        worker.ensure()
        queued = store.insert(request, scenario.name, source_yaml, worker.owner, parent_id, decision)
        worker.notify_queued()
        return queued

    @app.post("/api/runs", status_code=202, operation_id="startRun")
    def start_run(request: RunRequest) -> RunSummary:
        scenario, text = _load(request.filename, request.source)
        if request.revision is not None and request.revision != revision_of(text):
            raise HTTPException(409, "The saved scenario changed. Reload it before starting a run.")
        return enqueue(request, scenario, text)

    @app.get("/api/runs", operation_id="listRuns")
    def runs() -> list[RunSummary]:
        app.state.worker.recover()
        return store.list_runs()

    @app.get("/api/runs/{run_id}", operation_id="getRun")
    def run(run_id: str) -> RunDetail:
        app.state.worker.recover()
        record = store.detail(run_id)
        if record is None:
            raise HTTPException(404, "Run was not found.")
        return record

    @app.get("/api/runs/{run_id}/scenario", response_class=PlainTextResponse, operation_id="getRunScenario")
    def stored_scenario(run_id: str) -> str:
        text = store.source_yaml(run_id)
        if text is None:
            raise HTTPException(404, "Run was not found.")
        return text

    @app.post("/api/runs/{run_id}/replay", status_code=202, operation_id="replayRun")
    def replay(run_id: str) -> RunSummary:
        parent = run(run_id)
        if parent.status in {"queued", "running"}:
            raise HTTPException(409, "Wait for this run to finish before replaying it.")
        source_yaml = stored_scenario(run_id)
        request = RunRequest(filename=parent.filename, source=parent.source, paths=parent.paths,
                             seed=parent.seed, comparison=parent.comparison)
        return enqueue(request, yaml_to_scenario(source_yaml), source_yaml, parent.id)

    @app.post("/api/runs/{run_id}/purchase-decisions", status_code=202, operation_id="resolvePurchase")
    def purchase_decision(run_id: str, decision: PurchaseDecision) -> RunSummary:
        parent = run(run_id)
        if parent.result is None or not is_stopped_purchase(parent.result, decision.event_index):
            raise HTTPException(409, "Choose a stopped purchase from a completed analysis.")
        source_yaml = stored_scenario(run_id)
        try:
            changed = apply_purchase_decision(yaml_to_scenario(source_yaml), decision)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        # Preserve the original YAML's legacy inputs. Re-serializing the entire
        # normalized model can change the precedence of its inflation settings.
        document = yaml.safe_load(source_yaml)
        document["life_events"][decision.event_index] = changed.life_events[decision.event_index].model_dump(
            mode="json", exclude_none=True
        )
        fork_yaml = yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
        request = RunRequest(filename=parent.filename, source=parent.source, paths=parent.paths,
                             seed=parent.seed, comparison=parent.comparison)
        return enqueue(request, changed, fork_yaml, parent.id, decision)

    app.include_router(progress_router(store, _load))
    app.include_router(scenario_router(store))
    app.include_router(goals_router)
    app.include_router(experiments_router)
    static_root = web_dist or Path(__file__).with_name("web_dist")
    if static_root.is_dir():
        app.mount("/", StaticFiles(directory=static_root, html=True), name="planner")
    else:
        @app.get("/", include_in_schema=False, response_class=PlainTextResponse, status_code=503)
        def missing_build() -> str:
            return "The planner frontend is missing. Build the web package and restart FutureBucks."

    return app
