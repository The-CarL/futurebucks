"""Saved document editing, named comparisons, and concurrent draft protection."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from futurebucks.planner_scenarios import scenario_router
from futurebucks.planner_store import RunStore


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
    store = RunStore(tmp_path / "history.sqlite3")
    app = FastAPI()
    app.include_router(scenario_router(store))
    with store.own_history(), TestClient(app) as client:
        yield client


def write(client, name, doc, revision=None):
    return client.post("/api/plans/save", json={"filename": name, "revision": revision, "document": doc})


def inputs():
    return {"name": "Family", "start_year": 2026, "person": {"name": "A", "birth_year": 1988, "retirement_age": 57},
            "assets": [{"name": "Cash", "type": "taxable", "balance": 12000, "expected_return": 0}],
            "assumptions": {"inflation_rate": 0.02}}


def test_create_reopen_duplicate_choose_baseline_and_conflicts(workspace):
    source = inputs()
    response = write(workspace, "family", source)
    assert response.status_code == 200
    original = response.json()
    assert original["filename"] == "family.yaml"
    assert original["document"] == source
    assert "inflation_rates" not in original["document"]["assumptions"]
    assert original["effective"]["assumptions"]["inflation_rates"]["general"]["mean"] == .02
    assert workspace.get("/api/plans/document", params={"filename":"family.yaml"}).json() == original

    assert workspace.post("/api/plans/baseline", json={"filename":"family.yaml"}).json()["filename"] == "family.yaml"
    assert workspace.get("/api/plans/baseline").json()["filename"] == "family.yaml"
    fork = deepcopy(source)
    fork["name"] = "Retire later"
    fork["person"]["retirement_age"] = 59
    assert write(workspace, "later.yaml", fork).status_code == 200
    assert write(workspace, "family.yaml", fork).status_code == 409
    assert write(workspace, "later.yaml", source, original["revision"]).status_code == 409
    assert write(workspace, "../invalid.yaml", source).status_code == 422
    assert workspace.get("/api/plans/document", params={"filename":"family.yaml"}).json() == original


def test_editor_shows_engine_defaults_for_new_inputs(workspace):
    from futurebucks.models import Asset, IncomeSource

    schema = workspace.get("/api/plans/schema").json()["$defs"]
    default_returns = Asset(name="Brokerage", type="taxable", balance=100).expected_return
    assert schema["Asset"]["properties"]["expected_return"]["default"] == default_returns.model_dump()
    default_growth = IncomeSource(name="Salary", amount=100).growth_rate
    assert schema["IncomeSource"]["properties"]["growth_rate"]["default"] == default_growth.model_dump()


def test_simultaneous_edits_one_version_wins(workspace):
    original = write(workspace, "case.yaml", inputs()).json()
    def save(age):
        alternate = inputs()
        alternate["person"]["retirement_age"] = age
        return write(workspace, "case.yaml", alternate, original["revision"])
    with ThreadPoolExecutor(2) as executor:
        responses = list(executor.map(save, (60, 61)))
    assert sorted(r.status_code for r in responses) == [200, 409]
    winner = next(r.json() for r in responses if r.status_code == 200)
    assert workspace.get("/api/plans/document", params={"filename":"case.yaml"}).json() == winner


def test_diff_uses_effective_defaults_names_and_order(workspace):
    first = inputs()
    first["assets"].append({"name":"Brokerage","balance":3500,"type":"taxable","expected_return":.04})
    assert write(workspace, "first.yaml", first).status_code == 200
    other = deepcopy(first)
    other["assets"][0]["expected_return"] = {"mean":0,"stddev":0}
    other["assets"][1]["balance"] += 30
    other["assets"].reverse()
    other["person"]["retirement_age"] += 2
    other["name"] = "Another name"
    assert write(workspace, "other.yaml", other).status_code == 200
    result=workspace.get("/api/plans/compare", params={"original":"first.yaml","alternative":"other.yaml"}).json()
    changes={tuple(c["path"]):(c["before"],c["after"]) for c in result["changes"]}
    assert changes == {("person","retirement_age"):(57,59), ("assets","Brokerage","balance"):(3500,3530),
                       ("assets","order"):(["Cash","Brokerage"],["Brokerage","Cash"])}
    assert result["original_revision"] != result["alternative_revision"]


def test_named_seeded_pairs_survive_restart_with_snapshots(tmp_path, monkeypatch):
    from tests.test_planner_api import client_for, finished

    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(tmp_path / "plans"))
    database = tmp_path / "history.sqlite3"
    with client_for(database) as client:
        first = inputs()
        first["projection_end_age"] = 43
        second = deepcopy(first)
        second["name"] = "Delay retirement"
        second["person"]["retirement_age"] += 2
        second["assets"][0]["expected_return"] = {"mean": 0}
        docs = [write(client, name+".yaml", doc).json() for name, doc in (("one", first), ("two", second))]
        original, alternative = [{k:d[k] for k in ("source","filename","revision")} for d in docs]
        settings = {"original":original,"alternative":alternative,"paths":10,"seed":51}
        assert client.post("/api/plans/comparisons", json={**settings, "original":{**original,"revision":"old"}}).status_code == 409
        pair = client.post("/api/plans/comparisons", json=settings)
        assert pair.status_code == 202
        ids = pair.json()
        assert len(client.get("/api/runs").json()) == 2
        for id_ in ids.values():
            outcome = finished(client, id_)
            assert outcome["seed"] == 51 and outcome["result"]["baseline"]["attempted"] == 10
        before = client.get("/api/runs/"+ids["reference_id"]+"/scenario").text
        first["person"]["birth_year"] -= 1
        assert write(client, "one.yaml", first, original["revision"]).status_code == 200
    with client_for(database) as reopened:
        assert reopened.get("/api/plans/comparisons",params={"original":"one.yaml","alternative":"two.yaml"}).json() == [ids]
        assert reopened.get("/api/runs/"+ids["reference_id"]+"/scenario").text == before
        diff=reopened.get('/api/plans/comparisons/'+ids['reference_id']+'/inputs').json()
        assert diff['original_revision']==original['revision']
        assert diff['alternative_revision']==alternative['revision']
        assert [(item['path'],item['before'],item['after']) for item in diff['changes']]==[
            (['person','retirement_age'],57,59)]
        assert reopened.get('/api/plans/comparisons/'+ids['alternative_id']+'/inputs').status_code==404
        assert diff["input_basis"] == "effective"
        with sqlite3.connect(database) as conn:
            metadata = json.loads(conn.execute("SELECT metadata FROM runs WHERE id=?", (ids["reference_id"],)).fetchone()[0])
            metadata["engine_revision"] = "earlier-engine"
            conn.execute("UPDATE runs SET metadata=? WHERE id=?", (json.dumps(metadata), ids["reference_id"]))
        archived = reopened.get("/api/plans/comparisons/"+ids["reference_id"]+"/inputs").json()
        assert archived["input_basis"] == "saved_fields"
        assert {tuple(item["path"]) for item in archived["changes"]} == {
            ("person", "retirement_age"), ("assets", "Cash", "expected_return")}
