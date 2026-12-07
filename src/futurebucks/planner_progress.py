"""Compare dated household balance observations with a fixed deterministic forecast."""

from collections.abc import Callable
from datetime import date, datetime, timezone
import json
import sqlite3

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from futurebucks.models import Scenario
from futurebucks.planner_store import RunStore, Source, engine_revision, revision_of
from futurebucks.simulation import UnderfundedPurchase, run_simulation


class PlanReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str
    source: Source


class FreezeRequest(PlanReference):
    revision: str


class BalanceObservation(PlanReference):
    as_of: date
    assets: float = Field(ge=0, allow_inf_nan=False)
    liabilities: float = Field(ge=0, allow_inf_nan=False)


class ForecastPoint(BaseModel):
    year: int
    net_worth: float


class CorrectBalance(BalanceObservation):
    previous_as_of: date | None = None
    previous_assets: float = Field(ge=0, allow_inf_nan=False)
    previous_liabilities: float = Field(ge=0, allow_inf_nan=False)


class FrozenForecast(BaseModel):
    captured_at: datetime
    scenario_name: str
    revision: str
    engine_revision: str
    projection: list[ForecastPoint]


class ProgressRecord(BaseModel):
    forecast: FrozenForecast | None
    observations: list[BalanceObservation]


def _validate_observation_date(conn: sqlite3.Connection, request: BalanceObservation) -> None:
    if request.as_of > date.today():
        raise HTTPException(422, "Choose today or an earlier balance date.")
    fixed = conn.execute("SELECT data FROM fixed_forecasts WHERE source=? AND filename=?",
                         (request.source, request.filename)).fetchone()
    if fixed is None:
        raise HTTPException(409, "Save the plan forecast before recording a balance.")
    years = json.loads(fixed[0])["projection"]
    if not years[0]["year"] <= request.as_of.year <= years[-1]["year"]:
        raise HTTPException(422, "Choose a balance date within the saved forecast.")


def progress_router(store: RunStore, load: Callable[[str, Source], tuple[Scenario, str]]) -> APIRouter:
    routes = APIRouter(prefix="/api/progress")

    @routes.get("", operation_id="getPlanProgress")
    def get_progress(filename: str, source: Source) -> ProgressRecord:
        with store.connect() as conn:
            row = conn.execute("SELECT data FROM fixed_forecasts WHERE source=? AND filename=?",
                               (source, filename)).fetchone()
            entries = conn.execute(
                "SELECT as_of, assets, liabilities FROM balance_observations "
                "WHERE source=? AND filename=? ORDER BY as_of", (source, filename)
            ).fetchall()
        return ProgressRecord(
            forecast=FrozenForecast.model_validate_json(row[0]) if row else None,
            observations=[BalanceObservation(filename=filename, source=source, **dict(entry)) for entry in entries],
        )

    @routes.post("/freeze", status_code=201, operation_id="freezePlanForecast")
    def freeze(request: FreezeRequest) -> ProgressRecord:
        scenario, document = load(request.filename, request.source)
        if revision_of(document) != request.revision:
            raise HTTPException(409, "Reload the changed plan before fixing its forecast.")
        try:
            snapshots = run_simulation(scenario).snapshots
        except UnderfundedPurchase as exc:
            raise HTTPException(409, "Resolve the stopped purchase before fixing this forecast.") from exc
        except (ArithmeticError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        forecast = FrozenForecast(
            captured_at=datetime.now(timezone.utc), scenario_name=scenario.name, revision=request.revision,
            engine_revision=engine_revision(),
            projection=[ForecastPoint(year=s.year, net_worth=s.net_worth) for s in snapshots],
        )
        try:
            with store.connect() as conn:
                conn.execute("INSERT INTO fixed_forecasts(source,filename,data) VALUES(?,?,?)",
                             (request.source, request.filename, forecast.model_dump_json()))
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "This plan already has a fixed forecast.") from exc
        return get_progress(request.filename, request.source)

    @routes.post("/observations", status_code=201, operation_id="recordActualBalance")
    def record(request: BalanceObservation) -> ProgressRecord:
        with store.connect() as conn:
            _validate_observation_date(conn, request)
            try:
                conn.execute("INSERT INTO balance_observations(source,filename,as_of,assets,liabilities) "
                             "VALUES(?,?,?,?,?)", (request.source, request.filename, request.as_of.isoformat(),
                                                   request.assets, request.liabilities))
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "A balance is already recorded for this date.") from exc
        return get_progress(request.filename, request.source)

    @routes.post("/corrections", operation_id="correctActualBalance")
    def correct(request: CorrectBalance) -> ProgressRecord:
        with store.connect() as conn:
            _validate_observation_date(conn, request)
            try:
                changed = conn.execute(
                    "UPDATE balance_observations SET as_of=?, assets=?, liabilities=? WHERE source=? AND "
                    "filename=? AND as_of=? AND assets=? AND liabilities=?",
                    (request.as_of.isoformat(), request.assets, request.liabilities, request.source, request.filename,
                     (request.previous_as_of or request.as_of).isoformat(), request.previous_assets,
                     request.previous_liabilities),
                )
            except sqlite3.IntegrityError as exc:
                raise HTTPException(409, "A different balance is already recorded for that date.") from exc
            if changed.rowcount != 1:
                raise HTTPException(409, "The recorded balance changed. Reload before correcting it.")
        return get_progress(request.filename, request.source)

    return routes
