"""Edit versioned scenario documents and compare the assumptions of named plans."""

from collections.abc import Iterator
import json
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema
import yaml

from futurebucks.models import Scenario
from futurebucks.planner_store import RunRequest, RunStore, RunWorker, Source, engine_revision, revision_of
from futurebucks.scenarios import (
    ScenarioRevisionConflict, list_scenarios, load_scenario_document, save_scenario, yaml_to_scenario,
)


class PlanDocument(BaseModel):
    filename: str
    source: Source
    revision: str
    document: dict[str, Any]
    effective: dict[str, Any]


class SavePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str
    revision: str | None = Field(pattern="^[0-9a-f]{64}$")
    document: dict[str, Any]


class BaselinePlan(BaseModel):
    filename: str | None


class PlanChoice(BaseModel):
    filename: str


class PlanVersion(PlanChoice):
    source: Source
    revision: str


class SimulatePlans(BaseModel):
    original: PlanVersion
    alternative: PlanVersion
    paths: int = Field(ge=10, le=100_000, strict=True)
    seed: int = Field(ge=0, le=2**53 - 1, strict=True)


class SavedComparison(BaseModel):
    reference_id: str
    alternative_id: str


class AssumptionChange(BaseModel):
    path: list[str]
    before: Any = None
    after: Any = None
    change: str


class PlanDifferences(BaseModel):
    original_revision: str
    alternative_revision: str
    changes: list[AssumptionChange]
    input_basis: Literal["effective", "saved_fields"] = "effective"


class EditorSchema(GenerateJsonSchema):
    """Show factory-backed planning defaults when a household creates a new input."""

    def get_default_value(self, schema: core_schema.WithDefaultSchema) -> Any:
        factory = schema.get("default_factory")
        if factory is not None and not schema.get("default_factory_takes_data"):
            return factory()  # type: ignore[call-arg]
        return super().get_default_value(schema)


def _invalid(exc: ValueError) -> HTTPException:
    if isinstance(exc, ValidationError):
        issues = exc.errors(include_input=False)
        detail = " · ".join(
            f"{'.'.join(str(part) for part in issue['loc']) or 'Scenario'}: {issue['msg']}" for issue in issues[:8]
        )
    else:
        detail = str(exc)
    return HTTPException(422, detail)


def _read(filename: str, source: Source) -> tuple[Scenario, str]:
    try:
        return load_scenario_document(filename, from_samples=source == "sample")
    except FileNotFoundError:
        raise HTTPException(404, "Scenario was not found.") from None
    except yaml.YAMLError:
        raise HTTPException(422, "The scenario contains invalid YAML.") from None
    except ValueError as exc:
        raise _invalid(exc) from exc


def get_plan_document(filename: str, source: Source = "saved") -> PlanDocument:
    scenario, original = _read(filename, source)
    return PlanDocument(filename=filename, source=source, revision=revision_of(original),
                        document=yaml.safe_load(original), effective=scenario.model_dump(mode="json"))


def save_plan_document(request: SavePlan) -> PlanDocument:
    try:
        plan = Scenario.model_validate(request.document)
        if not plan.name.strip():
            raise ValueError("Enter a name for the scenario.")
        content = yaml.safe_dump(request.document, sort_keys=False, allow_unicode=True)
        path = save_scenario(plan, request.filename, overwrite=request.revision is not None,
                             expected_revision=request.revision, source_yaml=content)
    except (FileExistsError, ScenarioRevisionConflict) as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise _invalid(exc) from exc
    # Return the exact revision that was published, even if a subsequent edit has already arrived.
    return PlanDocument(filename=path.name, source="saved", revision=revision_of(content),
                        document=request.document, effective=plan.model_dump(mode="json"))


def _named_rows(items: list[Any]) -> dict[tuple[str, int], dict[str, Any]]:
    counts: dict[str, int] = {}
    mapped = {}
    for item in items:
        name = item["name"]
        counts[name] = counts.get(name, 0) + 1
        mapped[(name, counts[name])] = item
    return mapped


def _changes(before: Any, after: Any, path: list[str]) -> Iterator[AssumptionChange]:
    if before == after:
        return
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() | after.keys()):
            if key not in before or key not in after:
                yield AssumptionChange(path=[*path, key], before=before.get(key), after=after.get(key),
                                       change="added" if key in after else "removed")
            else:
                yield from _changes(before[key], after[key], [*path, key])
    elif isinstance(before, list) and isinstance(after, list) and all(
        isinstance(row, dict) and isinstance(row.get("name"), str) for row in [*before, *after]
    ):
        baseline, alternative = _named_rows(before), _named_rows(after)
        common = baseline.keys() & alternative.keys()
        if [key for key in baseline if key in common] != [key for key in alternative if key in common]:
            yield AssumptionChange(path=[*path, "order"], before=[name for name, _ in baseline],
                                   after=[name for name, _ in alternative], change="changed")
        for key in sorted(baseline.keys() | alternative.keys()):
            name, occurrence = key
            location = [*path, name if occurrence == 1 else f"{name} (#{occurrence})"]
            if key not in baseline or key not in alternative:
                yield AssumptionChange(path=location, before=baseline.get(key), after=alternative.get(key),
                                       change="added" if key in alternative else "removed")
            else:
                yield from _changes(baseline[key], alternative[key], location)
    else:
        yield AssumptionChange(path=path, before=before, after=after, change="changed")


def _inputs(plan: Scenario) -> dict[str, Any]:
    # Compare what the engine consumes, including implicit defaults and scalar distributions.
    data = plan.model_dump(mode="json", exclude={"name", "description", "schema_version"})
    data["assumptions"].pop("inflation_rate", None)  # already resolved into category inflation
    return data


def scenario_router(store: RunStore) -> APIRouter:
    router = APIRouter(prefix="/api/plans")
    router.add_api_route("/document", get_plan_document, methods=["GET"], operation_id="getPlanDocument")
    router.add_api_route("/save", save_plan_document, methods=["POST"], operation_id="savePlanDocument")

    @router.get("/schema", operation_id="getPlanEditorSchema")
    def schema() -> dict[str, Any]:
        return Scenario.model_json_schema(schema_generator=EditorSchema)

    @router.get("/compare", operation_id="comparePlanInputs")
    def compare(original: str, alternative: str, original_source: Source = "saved",
                alternative_source: Source = "saved") -> PlanDifferences:
        left, raw_left = _read(original, original_source)
        right, raw_right = _read(alternative, alternative_source)
        return PlanDifferences(original_revision=revision_of(raw_left), alternative_revision=revision_of(raw_right),
                               changes=list(_changes(_inputs(left), _inputs(right), [])))

    @router.get("/baseline", operation_id="getBaselinePlan")
    def baseline() -> BaselinePlan:
        with store.connect() as conn:
            row = conn.execute("SELECT filename FROM planner_baseline WHERE id=1").fetchone()
        filename = row["filename"] if row else None
        return BaselinePlan(filename=filename if filename in list_scenarios() else None)

    @router.post("/baseline", operation_id="chooseBaselinePlan")
    def choose_baseline(choice: PlanChoice) -> BaselinePlan:
        _read(choice.filename, "saved")
        with store.connect() as conn:
            conn.execute("INSERT INTO planner_baseline VALUES(1, ?) "
                         "ON CONFLICT(id) DO UPDATE SET filename=excluded.filename", (choice.filename,))
        return BaselinePlan(filename=choice.filename)

    @router.post("/comparisons", status_code=202, operation_id="simulateSavedPlans")
    def simulate_plans(settings: SimulatePlans, request: Request) -> SavedComparison:
        refs = (settings.original, settings.alternative)
        if (refs[0].source, refs[0].filename) == (refs[1].source, refs[1].filename):
            raise HTTPException(422, "Choose two different plans.")
        docs = [_read(plan.filename, plan.source) for plan in refs]
        if any(ref.revision != revision_of(raw) for ref, (_, raw) in zip(refs, docs)):
            raise HTTPException(409, "A plan changed. Reopen the two plans before running the comparison.")
        worker: RunWorker = request.app.state.worker
        worker.ensure()
        with store.connect() as conn:
            runs = [store.insert(RunRequest(filename=ref.filename, source=ref.source, paths=settings.paths,
                                            seed=settings.seed), doc.name, raw, worker.owner, transaction=conn)
                    for ref, (doc, raw) in zip(refs, docs)]
            conn.execute("INSERT INTO named_comparisons VALUES(?,?,?,?,?,?)", (
                runs[0].id, runs[1].id, refs[0].source, refs[0].filename, refs[1].source, refs[1].filename,
            ))
        worker.notify_queued()
        return SavedComparison(reference_id=runs[0].id, alternative_id=runs[1].id)

    @router.get("/comparisons", operation_id="listSavedComparisons")
    def pairs(original: str, alternative: str, original_source: Source = "saved",
              alternative_source: Source = "saved") -> list[SavedComparison]:
        with store.connect() as conn:
            rows = conn.execute("""SELECT reference_id, alternative_id FROM named_comparisons
                                  WHERE reference_source=? AND reference_file=? AND alternative_source=?
                                  AND alternative_file=? ORDER BY rowid DESC""",
                                (original_source, original, alternative_source, alternative))
            return [SavedComparison(**dict(row)) for row in rows]

    @router.get("/comparisons/{reference_id}/inputs", operation_id="savedComparisonInputs")
    def saved_inputs(reference_id: str) -> PlanDifferences:
        with store.connect() as conn:
            record = conn.execute(
                """SELECT l.source_yaml AS original, r.source_yaml AS alternative,
                          l.metadata AS reference_metadata, r.metadata AS alternative_metadata
                   FROM named_comparisons c JOIN runs l ON l.id=c.reference_id
                   JOIN runs r ON r.id=c.alternative_id WHERE c.reference_id=?""",
                (reference_id,),
            ).fetchone()
        if record is None:
            raise HTTPException(404, "Saved comparison was not found.")
        left, right = record["original"], record["alternative"]
        # A replay may use an updated engine. Read the inputs as they were
        # saved instead of expanding them with today's schema defaults.
        current_engine = all(
            json.loads(record[key]).get("engine_revision") == engine_revision()
            for key in ("reference_metadata", "alternative_metadata")
        )
        inputs = [_inputs(yaml_to_scenario(raw)) for raw in (left, right)] if current_engine else [
            {key: value for key, value in yaml.safe_load(raw).items()
             if key not in {"name", "description", "schema_version"}}
            for raw in (left, right)
        ]
        return PlanDifferences(original_revision=revision_of(left), alternative_revision=revision_of(right),
                               changes=list(_changes(inputs[0], inputs[1], [])),
                               input_basis="effective" if current_engine else "saved_fields")

    return router
