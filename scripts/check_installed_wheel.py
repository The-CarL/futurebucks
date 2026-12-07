"""Smoke-test the installed console script, sample and loopback server from a fresh directory."""

import json
import os
from pathlib import Path
from html.parser import HTMLParser
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from futurebucks.scenarios import copy_samples_to_scenarios, load_scenario
from futurebucks.simulation import run_simulation


class BrowserAssets(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.assets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        fields = dict(attrs)
        path = fields.get("src") if tag == "script" else fields.get("href") if tag == "link" else None
        if path and "/assets/" in path:
            self.assets.append(path)


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        os.environ["FUTUREBUCKS_SCENARIOS_DIR"] = str(Path(directory) / "plans")
        os.environ["FUTUREBUCKS_HISTORY_DB"] = str(Path(directory) / "history.sqlite3")
        copied = copy_samples_to_scenarios()
        assert copied == ["starter_household.yaml"]
        assert run_simulation(load_scenario(copied[0])).snapshots
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        launcher = Path(sys.executable).with_name("futurebucks")
        with subprocess.Popen(
            [str(launcher), "--headless", "--port", str(port)], cwd=directory
        ) as process:
            try:
                base = f"http://127.0.0.1:{port}"
                for _ in range(150):
                    if process.poll() is not None:
                        raise RuntimeError(f"Launcher exited with code {process.returncode}")
                    try:
                        with urlopen(base + "/api/health", timeout=1) as response:
                            if response.status == 200:
                                break
                    except URLError:
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError("Installed app did not become healthy")
                assets = BrowserAssets()
                with urlopen(base + "/") as response:
                    assets.feed(response.read().decode())
                assert any(path.endswith(".js") for path in assets.assets), "Missing browser entry point"
                for path in assets.assets:
                    with urlopen(base + "/" + path.lstrip("./")) as response:
                        assert response.status == 200 and response.read(1)
                request = Request(
                    base + "/api/runs",
                    data=json.dumps({"source": "sample", "filename": copied[0], "paths": 10, "seed": 42}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request) as response:
                    run_id = json.load(response)["id"]
                for _ in range(150):
                    with urlopen(f"{base}/api/runs/{run_id}") as response:
                        run = json.load(response)
                    if run["status"] == "completed":
                        assert run["result"]["baseline"]["completed"] == 10
                        return
                    if run["status"] in {"failed", "interrupted"}:
                        raise RuntimeError(f"Installed worker failed: {run['error']}")
                    time.sleep(0.1)
                raise RuntimeError("Installed worker did not finish the sample run")
            finally:
                process.terminate()


if __name__ == "__main__":
    main()
