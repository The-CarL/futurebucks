"""Private SQLite run history and the planner's single simulation worker."""

from collections.abc import Iterator
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import multiprocessing as mp
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
import os
from pathlib import Path
import platform
import secrets
import sqlite3
import stat
from threading import RLock
from time import monotonic
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from futurebucks import __version__
from futurebucks.planner_analysis import AssumptionChange, PlannerResult, run_planner_analysis
from futurebucks.planner_purchases import PurchaseDecision
from futurebucks.scenarios import _user_data_root, yaml_to_scenario

Source = Literal["saved", "sample"]
RunStatus = Literal["queued", "running", "completed", "failed", "interrupted"]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str
    source: Source
    paths: int = Field(ge=10, le=100_000, strict=True)
    seed: int | None = Field(default=None, ge=0, le=2**53 - 1, strict=True)
    comparison: AssumptionChange | None = None
    revision: str | None = None


class RunSummary(RunRequest):
    id: str
    seed: int
    scenario_name: str
    created_at: datetime
    revision: str
    engine_revision: str
    status: RunStatus
    progress: int
    total: int
    error: str | None
    parent_id: str | None
    purchase_decision: PurchaseDecision | None


class RunDetail(RunSummary):
    result: PlannerResult | None


def history_path() -> Path:
    value = os.environ.get("FUTUREBUCKS_HISTORY_DB")
    if not value:
        return _user_data_root() / "history.sqlite3"
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("FUTUREBUCKS_HISTORY_DB must be an absolute path.")
    return path


@lru_cache(maxsize=1)
def engine_revision() -> str:
    """Identify the actual financial code, including local uncommitted revisions."""
    digest = sha256()
    for name in ("models", "simulation", "monte_carlo", "planner_analysis", "planner_health",
                 "planner_purchases", "household", "policy", "tax_engine"):
        digest.update(Path(__file__).with_name(f"{name}.py").read_bytes())
    digest.update(f"{platform.python_version()}|{version('numpy')}|{version('pydantic')}".encode())
    return f"{__version__}+{digest.hexdigest()[:16]}"


def revision_of(source_yaml: str) -> str:
    return sha256(source_yaml.encode()).hexdigest()


def _private_file(path: Path) -> None:
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise ValueError("The planner history must use regular files.")
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("The planner history must use regular files.")
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
    finally:
        os.close(fd)


class RunStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    @contextmanager
    def own_history(self) -> Iterator[None]:
        """Hold a crash-released lease so a second server cannot interrupt a live run."""
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lease_path = self.path.with_name(self.path.name + ".lock")
        _private_file(lease_path)
        with closing(sqlite3.connect(lease_path, timeout=0)) as lease:
            try:
                lease.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                raise RuntimeError("Another FutureBucks planner is using this history.") from exc
            _private_file(self.path)
            with self.connect() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS runs (
                        id TEXT PRIMARY KEY, owner TEXT NOT NULL, metadata TEXT NOT NULL,
                        source_yaml TEXT NOT NULL, status TEXT NOT NULL, progress INTEGER NOT NULL,
                        total INTEGER NOT NULL, error TEXT, result TEXT
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS runs_pending ON runs(owner, status)")
                conn.execute("CREATE TABLE IF NOT EXISTS planner_baseline (id INTEGER PRIMARY KEY, filename TEXT NOT NULL)")
                conn.execute("""CREATE TABLE IF NOT EXISTS named_comparisons (
                    reference_id TEXT PRIMARY KEY, alternative_id TEXT NOT NULL,
                    reference_source TEXT NOT NULL, reference_file TEXT NOT NULL,
                    alternative_source TEXT NOT NULL, alternative_file TEXT NOT NULL)""")
                conn.execute("""CREATE TABLE IF NOT EXISTS fixed_forecasts (
                    source TEXT NOT NULL, filename TEXT NOT NULL, data TEXT NOT NULL,
                    PRIMARY KEY(source,filename))""")
                conn.execute("""CREATE TABLE IF NOT EXISTS balance_observations (
                    source TEXT NOT NULL, filename TEXT NOT NULL, as_of TEXT NOT NULL,
                    assets REAL NOT NULL, liabilities REAL NOT NULL,
                    PRIMARY KEY(source,filename,as_of))""")
            yield

    def insert(self, request: RunRequest, scenario_name: str, source_yaml: str, owner: str,
               parent_id: str | None = None,
               decision: PurchaseDecision | None = None, *,
               transaction: sqlite3.Connection | None = None) -> RunSummary:
        total = request.paths * (2 if request.comparison is not None else 1)
        seed = secrets.randbits(53) if request.seed is None else request.seed
        run = RunSummary(**request.model_dump(exclude={"revision", "seed"}), id=uuid4().hex, seed=seed,
                         scenario_name=scenario_name, created_at=datetime.now(timezone.utc),
                         revision=revision_of(source_yaml), engine_revision=engine_revision(),
                         status="queued", progress=0, total=total, error=None,
                         parent_id=parent_id, purchase_decision=decision)
        with nullcontext(transaction) if transaction is not None else self.connect() as conn:
            conn.execute(
                """INSERT INTO runs(id, owner, metadata, source_yaml, status, progress, total)
                   VALUES (?, ?, ?, ?, 'queued', 0, ?)""",
                (run.id, owner, run.model_dump_json(), source_yaml, total),
            )
        return run

    @staticmethod
    def _summary(row: sqlite3.Row) -> RunSummary:
        return RunSummary.model_validate_json(row["metadata"]).model_copy(
            update={"status": row["status"], "progress": row["progress"], "error": row["error"]}
        )

    def list_runs(self) -> list[RunSummary]:
        with self.connect() as conn:
            return [self._summary(row) for row in conn.execute(
                "SELECT metadata, status, progress, error FROM runs ORDER BY rowid DESC"
            )]

    def detail(self, run_id: str) -> RunDetail | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT metadata, status, progress, error, result FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        result = PlannerResult.model_validate_json(row["result"]) if row["result"] else None
        return RunDetail(**self._summary(row).model_dump(), result=result)

    def source_yaml(self, run_id: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute("SELECT source_yaml FROM runs WHERE id = ?", (run_id,)).fetchone()
        return row[0] if row else None

    def claim(self, owner: str) -> tuple[RunSummary, str] | None:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """SELECT metadata, source_yaml FROM runs WHERE owner = ? AND status = 'queued'
                   ORDER BY rowid LIMIT 1""", (owner,),
            ).fetchone()
            if row is None:
                return None
            run = RunSummary.model_validate_json(row["metadata"])
            conn.execute("UPDATE runs SET status = 'running' WHERE id = ?", (run.id,))
            return run, row["source_yaml"]

    def progress(self, run_id: str, count: int) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE runs SET progress = ? WHERE id = ? AND status = 'running'",
                         (count, run_id))

    def complete(self, run_id: str, result: PlannerResult) -> None:
        with self.connect() as conn:
            conn.execute("""UPDATE runs SET status = 'completed', progress = total, result = ?
                            WHERE id = ? AND status = 'running'""", (result.model_dump_json(), run_id))

    def fail(self, run_id: str, reason: str) -> None:
        with self.connect() as conn:
            conn.execute("""UPDATE runs SET status = 'failed', error = ?
                            WHERE id = ? AND status = 'running'""", (reason, run_id))

    def interrupt(self, *, running_only: bool = False) -> None:
        statuses = ("running", "running") if running_only else ("running", "queued")
        reason = "The planner worker stopped before this run finished. Start a new run to retry."
        with self.connect() as conn:
            conn.execute("UPDATE runs SET status = 'interrupted', error = ? WHERE status IN (?, ?)",
                         (reason, *statuses))


def _work(path: Path, owner: str, receiver: Connection) -> None:
    with receiver:
        _consume_runs(RunStore(path), owner, receiver)


def _consume_runs(store: RunStore, owner: str, receiver: Connection) -> None:
    """A byte announces new work. EOF cancels on shutdown or an unexpected parent exit."""
    def stopping(*, wait: bool = False) -> bool:
        if wait:
            receiver.poll(None)
        while receiver.poll():
            try:
                receiver.recv_bytes()
            except EOFError:
                return True
        return False

    while not stopping():
        item = store.claim(owner)
        if item is None:
            if stopping(wait=True):
                return
            continue
        run, source_yaml = item
        last_write = monotonic()

        def report(count: int, total: int) -> None:
            nonlocal last_write
            if stopping():
                raise InterruptedError
            now = monotonic()
            if count == total or now - last_write >= 0.25:
                store.progress(run.id, count)
                last_write = now

        try:
            result = run_planner_analysis(yaml_to_scenario(source_yaml), run.paths, run.seed,
                                          run.comparison, report)
        except InterruptedError:
            return
        except (ValueError, ArithmeticError) as exc:
            store.fail(run.id, str(exc))
        except Exception:
            store.fail(run.id, "An unexpected simulation error interrupted this run.")
        else:
            store.complete(run.id, result)


class RunWorker:
    """One in-process coordinator and one spawned calculator per local server."""
    def __init__(self, store: RunStore):
        self.store = store
        self.owner = uuid4().hex
        self.context = mp.get_context("spawn")
        self.closed = False
        self.sender: Connection | None = None
        self.process: BaseProcess | None = None
        self.lock = RLock()

    def ensure(self) -> None:
        with self.lock:
            if self.closed:
                raise RuntimeError("The planner is shutting down.")
            if self.process is not None:
                if self.process.is_alive():
                    return
                self.process.join()
                self.process.close()
                self.process = None
                assert self.sender is not None
                self.sender.close()
                self.sender = None
                self.store.interrupt(running_only=True)
            receiver, sender = self.context.Pipe(duplex=False)
            process = self.context.Process(target=_work, args=(self.store.path, self.owner, receiver),
                                           daemon=True, name="futurebucks-simulation")
            try:
                process.start()
            except BaseException:
                sender.close()
                raise
            finally:
                receiver.close()
            self.sender = sender
            self.process = process

    def notify_queued(self) -> None:
        with self.lock:
            self.ensure()
            assert self.sender is not None
            try:
                self.sender.send_bytes(b".")
            except (BrokenPipeError, ConnectionResetError):
                # An exiting worker can lose its receiver before its sentinel is
                # ready. The next status poll will restart it with the saved queue.
                self.recover()

    def recover(self) -> None:
        """On the next poll, recover pending work after an unexpected child exit."""
        with self.lock:
            if self.process is not None and self.process.exitcode is not None:
                self.ensure()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.sender is not None:
                self.sender.close()
                self.sender = None
            if self.process is not None:
                self.process.join(3)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join()
                self.process.close()
                self.process = None
            self.store.interrupt()
