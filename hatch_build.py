"""Build the packaged browser UI when creating a wheel or source distribution."""

import hashlib
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


def _has_bundle(bundle: Path) -> bool:
    index = bundle / "index.html"
    if not index.is_file() or not (bundle / "THIRD-PARTY-LICENSES.txt").is_file():
        return False
    # Vite emits absolute asset links with this project's default base.
    entries = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index.read_text(encoding="utf-8"))
    return any(entry.endswith(".js") for entry in entries) and all(
        (bundle / entry.lstrip("/")).is_file() for entry in entries
    )


def _frontend_digest(web: Path, bundle: Path) -> str:
    # Archive extractors need not preserve modification times. Check the
    # actual inputs and outputs, including the lazy-loaded Plotly chunk.
    inputs = [web / name for name in ("index.html", "vite.config.ts", "tsconfig.json", "package.json", "package-lock.json")]
    for directory in (web / "src", web / "public", web / "scripts"):
        inputs.extend(path for path in directory.rglob("*") if path.is_file())
    outputs = [bundle / "index.html", bundle / "THIRD-PARTY-LICENSES.txt",
               *(path for path in (bundle / "assets").rglob("*") if path.is_file())]
    digest = hashlib.sha256()
    for folder, files in ((web, inputs), (bundle, outputs)):
        for path in sorted(files):
            digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class PlannerBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "editable":
            return
        root = Path(self.root)
        web = root / "web"
        bundle = root / "src/futurebucks/web_dist"
        stamp = bundle / "build.sha256"
        if stamp.is_file() and _has_bundle(bundle):
            if stamp.read_text(encoding="ascii").strip() == _frontend_digest(web, bundle):
                return

        npm = shutil.which("npm")
        if npm is None:
            raise RuntimeError("Building the FutureBucks browser UI from source requires Node.js and npm.")
        lock = web / "package-lock.json"
        installed = web / "node_modules/.package-lock.json"
        if not installed.is_file() or installed.stat().st_mtime < lock.stat().st_mtime:
            subprocess.run([npm, "ci", "--include=dev", "--no-audit", "--no-fund"], cwd=web, check=True)
        subprocess.run([npm, "run", "build"], cwd=web, check=True)
        if not _has_bundle(bundle):
            raise RuntimeError("The frontend build did not produce the packaged index and its browser assets.")
        stamp.write_text(_frontend_digest(web, bundle) + "\n", encoding="ascii")
