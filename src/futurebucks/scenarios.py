"""Scenario loading, saving, and management."""

import errno
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import os
import secrets
import stat
import sys
import tempfile
from pathlib import Path
from pathlib import PureWindowsPath

import yaml

from futurebucks.models import Scenario


_YAML_SUFFIXES = {".yaml", ".yml"}
_SCENARIOS_DIR_ENV = "FUTUREBUCKS_SCENARIOS_DIR"
_WINDOWS_INVALID_FILENAME_CHARS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_STEMS = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_HAS_SECURE_DIR_FD = (
    os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
    and os.rename in os.supports_dir_fd
    and os.link in os.supports_dir_fd
    and os.listdir in os.supports_fd
)


def _validate_scenario_filename(filename: str, *, add_default_suffix: bool = False) -> str:
    """Return a safe scenario basename, optionally adding the default suffix."""
    if not isinstance(filename, str) or not filename or "\x00" in filename:
        raise ValueError("Scenario filename must be a non-empty string")

    path = Path(filename)
    windows_path = PureWindowsPath(filename)
    if (
        path.is_absolute()
        or windows_path.is_absolute()
        or path.name != filename
        or windows_path.name != filename
        or filename in {".", ".."}
    ):
        raise ValueError(f"Scenario filename must be a simple basename: {filename!r}")

    if not path.suffix and add_default_suffix:
        filename = f"{filename}.yaml"
        path = Path(filename)

    if path.suffix.lower() not in _YAML_SUFFIXES:
        raise ValueError("Scenario filename must end in .yaml or .yml")

    reserved_stem = filename.split(".", 1)[0].rstrip(" .").upper()
    if (
        any(character in _WINDOWS_INVALID_FILENAME_CHARS for character in filename)
        or filename.endswith((" ", "."))
        or reserved_stem in _WINDOWS_RESERVED_STEMS
    ):
        raise ValueError(f"Scenario filename is not portable or safe: {filename!r}")

    return filename


def _scenario_path(directory: Path, filename: str, *, add_default_suffix: bool = False) -> Path:
    """Build a path from a validated, unmodified basename."""
    safe_filename = _validate_scenario_filename(
        filename,
        add_default_suffix=add_default_suffix,
    )
    return directory / safe_filename


def _open_directory_fd(directory: Path, *, missing_ok: bool = False) -> int | None:
    """Open and pin a real directory without following its final component."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        directory_fd = os.open(directory, flags)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise FileNotFoundError(f"Scenario directory not found: {directory}") from None
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError(f"Scenario directory must not be a symlink: {directory}") from exc
        raise

    if not stat.S_ISDIR(os.fstat(directory_fd).st_mode):
        os.close(directory_fd)
        raise ValueError(f"Scenario root must be a directory: {directory}")
    return directory_fd


def _assert_safe_directory_path(directory: Path, *, missing_ok: bool = False) -> bool:
    """Fallback directory check for platforms without directory-fd operations."""
    try:
        mode = directory.lstat().st_mode
    except FileNotFoundError:
        if missing_ok:
            return False
        raise FileNotFoundError(f"Scenario directory not found: {directory}") from None
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        raise ValueError(f"Scenario root must be a real directory: {directory}")
    return True


def _secure_private_directory(directory: Path, *, create: bool) -> bool:
    """Create the private scenario root; operations harden their pinned descriptor."""
    if create:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return True
    return directory.exists()


def _yaml_filenames(directory: Path, *, make_private: bool = False) -> list[str]:
    """Return direct regular YAML basenames without following root/file symlinks."""
    if _HAS_SECURE_DIR_FD:
        directory_fd = _open_directory_fd(directory, missing_ok=True)
        if directory_fd is None:
            return []
        try:
            if make_private and hasattr(os, "fchmod"):
                os.fchmod(directory_fd, 0o700)
            filenames = []
            for filename in os.listdir(directory_fd):
                if Path(filename).suffix.lower() not in _YAML_SUFFIXES:
                    continue
                try:
                    _validate_scenario_filename(filename)
                except ValueError:
                    continue
                try:
                    mode = os.stat(
                        filename,
                        dir_fd=directory_fd,
                        follow_symlinks=False,
                    ).st_mode
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(mode):
                    filenames.append(filename)
            return sorted(filenames)
        finally:
            os.close(directory_fd)

    if not _assert_safe_directory_path(directory, missing_ok=True):
        return []
    if make_private and os.name != "nt":
        directory.chmod(0o700)
    filenames = []
    for entry in directory.iterdir():
        if (
            entry.suffix.lower() not in _YAML_SUFFIXES
            or entry.is_symlink()
            or not entry.is_file()
        ):
            continue
        try:
            _validate_scenario_filename(entry.name)
        except ValueError:
            continue
        filenames.append(entry.name)
    return sorted(filenames)


def _read_confined_file(
    filename: str,
    directory: Path,
    *,
    make_private: bool = False,
    pinned_directory: int | None = None,
) -> bytes:
    """Read a direct regular file relative to a pinned, non-symlink root."""
    safe_filename = _validate_scenario_filename(filename)
    filepath = directory / safe_filename

    if _HAS_SECURE_DIR_FD:
        directory_fd = os.dup(pinned_directory) if pinned_directory is not None else _open_directory_fd(directory)
        assert directory_fd is not None
        file_descriptor = -1
        try:
            if make_private and hasattr(os, "fchmod"):
                os.fchmod(directory_fd, 0o700)
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            try:
                file_descriptor = os.open(
                    safe_filename,
                    flags,
                    dir_fd=directory_fd,
                )
            except FileNotFoundError:
                raise FileNotFoundError(f"Scenario file not found: {filepath}") from None
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise ValueError(f"Scenario file must not be a symlink: {filepath}") from exc
                raise

            if not stat.S_ISREG(os.fstat(file_descriptor).st_mode):
                raise ValueError(f"Scenario file must be a regular file: {filepath}")
            if make_private and hasattr(os, "fchmod"):
                os.fchmod(file_descriptor, 0o600)
            with os.fdopen(file_descriptor, "rb") as scenario_file:
                file_descriptor = -1
                return scenario_file.read()
        finally:
            if file_descriptor >= 0:
                os.close(file_descriptor)
            os.close(directory_fd)

    _assert_safe_directory_path(directory)
    if make_private and os.name != "nt":
        directory.chmod(0o700)
    if filepath.is_symlink():
        raise ValueError(f"Scenario file must not be a symlink: {filepath}")
    try:
        with filepath.open("rb") as scenario_file:
            if not stat.S_ISREG(os.fstat(scenario_file.fileno()).st_mode):
                raise ValueError(f"Scenario file must be a regular file: {filepath}")
            if make_private and hasattr(os, "fchmod"):
                os.fchmod(scenario_file.fileno(), 0o600)
            return scenario_file.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Scenario file not found: {filepath}") from None


def _atomic_write_path(
    filepath: Path,
    content: bytes,
    *,
    overwrite: bool,
) -> bool:
    """Portable fallback for platforms without secure directory-fd operations."""
    _assert_safe_directory_path(filepath.parent)
    if os.name != "nt":
        filepath.parent.chmod(0o700)
    file_descriptor, temp_name = tempfile.mkstemp(
        dir=filepath.parent,
        prefix=".futurebucks-",
        suffix=".tmp",
    )
    temp_path = Path(temp_name)
    cleanup_path: Path | None = temp_path

    try:
        if hasattr(os, "fchmod"):
            os.fchmod(file_descriptor, 0o600)
        with os.fdopen(file_descriptor, "wb") as temp_file:
            file_descriptor = -1
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        if overwrite:
            os.replace(temp_path, filepath)
            cleanup_path = None
        else:
            try:
                os.link(temp_path, filepath)
            except FileExistsError:
                return False
            temp_path.unlink()
            cleanup_path = None
        return True
    finally:
        if file_descriptor >= 0:
            os.close(file_descriptor)
        if cleanup_path is not None:
            cleanup_path.unlink(missing_ok=True)


def _atomic_write(
    directory: Path,
    filename: str,
    content: bytes,
    *,
    overwrite: bool = True,
    pinned_directory: int | None = None,
) -> bool:
    """Atomically publish a private file relative to a pinned directory."""
    safe_filename = _validate_scenario_filename(filename)
    if not _HAS_SECURE_DIR_FD:
        return _atomic_write_path(
            directory / safe_filename,
            content,
            overwrite=overwrite,
        )

    directory_fd = os.dup(pinned_directory) if pinned_directory is not None else _open_directory_fd(directory)
    assert directory_fd is not None
    temp_name: str | None = None
    file_descriptor = -1

    try:
        if hasattr(os, "fchmod"):
            os.fchmod(directory_fd, 0o700)
        for _ in range(100):
            candidate = f".futurebucks-{secrets.token_hex(8)}.tmp"
            try:
                file_descriptor = os.open(
                    candidate,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=directory_fd,
                )
            except FileExistsError:
                continue
            temp_name = candidate
            break
        else:
            raise FileExistsError("Unable to allocate a unique scenario temp file")

        if hasattr(os, "fchmod"):
            os.fchmod(file_descriptor, 0o600)
        with os.fdopen(file_descriptor, "wb") as temp_file:
            file_descriptor = -1
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        if overwrite:
            os.rename(
                temp_name,
                safe_filename,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
        else:
            try:
                os.link(
                    temp_name,
                    safe_filename,
                    src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileExistsError:
                return False
            os.unlink(temp_name, dir_fd=directory_fd)
        temp_name = None
        os.fsync(directory_fd)
        return True
    finally:
        if file_descriptor >= 0:
            os.close(file_descriptor)
        if temp_name is not None:
            try:
                os.unlink(temp_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
        os.close(directory_fd)


def _source_checkout_root() -> Path | None:
    """Return the project root when this module is running from a source checkout."""
    module_path = Path(__file__).resolve()
    if len(module_path.parents) < 3:
        return None

    project_root = module_path.parents[2]
    expected_module = project_root / "src" / "futurebucks" / "scenarios.py"
    if (project_root / "pyproject.toml").is_file() and expected_module == module_path:
        return project_root
    return None


def _user_data_root() -> Path:
    """Return a platform-appropriate per-user data directory for installed builds."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "FutureBucks"

    if os.name == "nt":
        windows_data_root = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if windows_data_root:
            return Path(windows_data_root) / "FutureBucks"
        return Path.home() / "AppData" / "Local" / "FutureBucks"

    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home and Path(xdg_data_home).is_absolute():
        return Path(xdg_data_home) / "futurebucks"
    return Path.home() / ".local" / "share" / "futurebucks"


def get_scenarios_dir() -> Path:
    """Get the private, user-writable scenario directory.

    ``FUTUREBUCKS_SCENARIOS_DIR`` is an explicit override. Source checkouts keep
    their historical repository-local directory so existing private scenarios
    remain available; installed packages use the operating system's per-user
    application-data directory instead of attempting to write into site-packages.
    """
    configured_directory = os.environ.get(_SCENARIOS_DIR_ENV)
    if configured_directory:
        scenarios_dir = Path(configured_directory).expanduser()
        if not scenarios_dir.is_absolute():
            raise ValueError(f"{_SCENARIOS_DIR_ENV} must be an absolute path")
        return scenarios_dir

    checkout_root = _source_checkout_root()
    if checkout_root is not None:
        return checkout_root / "scenarios"
    return _user_data_root() / "scenarios"


def get_sample_scenarios_dir() -> Path:
    """Get the read-only sample directory bundled inside the package."""
    return Path(__file__).resolve().parent / "samples"


def list_scenarios() -> list[str]:
    """List all available scenario files.

    Returns:
        List of scenario file names (without path)
    """
    scenarios_dir = get_scenarios_dir()
    return _yaml_filenames(scenarios_dir, make_private=True)


def list_sample_scenarios() -> list[str]:
    """List all available sample scenario files.

    Returns:
        List of sample scenario file names (without path)
    """
    return _yaml_filenames(get_sample_scenarios_dir())


def load_scenario_document(filename: str, from_samples: bool = False) -> tuple[Scenario, str]:
    """Load a scenario from a YAML file.

    Args:
        filename: Name of the scenario file
        from_samples: If True, load from samples directory

    Returns:
        Loaded Scenario object

    Raises:
        FileNotFoundError: If scenario file doesn't exist
        ValueError: If scenario file is invalid
    """
    directory = get_sample_scenarios_dir() if from_samples else get_scenarios_dir()
    filepath = _scenario_path(directory, filename)
    content = _read_confined_file(
        filepath.name, directory, make_private=not from_samples
    ).decode("utf-8")
    data = yaml.safe_load(content)

    if data is None:
        raise ValueError(f"Empty scenario file: {filepath}")

    return Scenario.model_validate(data), content


def load_scenario(filename: str, from_samples: bool = False) -> Scenario:
    """Load validated scenario inputs from private or bundled storage."""
    scenario, _ = load_scenario_document(filename, from_samples)
    return scenario


class ScenarioRevisionConflict(ValueError):
    """The document no longer matches the version the editor opened."""


@contextmanager
def _scenario_write_lock(directory: Path) -> Iterator[int | None]:
    """Serialize revision checks and writes across planner instances and classic saves."""
    if sys.platform != "win32":
        import fcntl

        descriptor = _open_directory_fd(directory)
        assert descriptor is not None
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield descriptor
        finally:
            os.close(descriptor)
    else:
        import msvcrt

        _assert_safe_directory_path(directory)
        lock = directory / ".futurebucks-write.lock"
        if lock.is_symlink():
            raise ValueError("The scenario write lock must be a regular file.")
        with lock.open("a+b") as handle:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield None
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def save_scenario(
    scenario: Scenario,
    filename: str,
    *,
    overwrite: bool = True,
    source_yaml: str | None = None,
    expected_revision: str | None = None,
) -> Path:
    """Save a scenario to a YAML file.

    Args:
        scenario: Scenario to save
        filename: Name of the file to save to

    Returns:
        Path to saved file
    """
    scenarios_dir = get_scenarios_dir()
    filepath = _scenario_path(scenarios_dir, filename, add_default_suffix=True)
    _secure_private_directory(scenarios_dir, create=True)

    if source_yaml is None:
        source_yaml = scenario_to_yaml(scenario)
    elif yaml_to_scenario(source_yaml) != scenario:
        raise ValueError("Editor contents differ from the scenario being saved")
    with _scenario_write_lock(scenarios_dir) as descriptor:
        if expected_revision is not None:
            try:
                current = _read_confined_file(filepath.name, scenarios_dir, make_private=True, pinned_directory=descriptor)
            except FileNotFoundError:
                raise ScenarioRevisionConflict("The scenario was removed while you were editing it.") from None
            if sha256(current).hexdigest() != expected_revision:
                raise ScenarioRevisionConflict("The scenario changed since you opened it. Reopen it or save a new scenario.")
        if not _atomic_write(scenarios_dir, filepath.name, source_yaml.encode("utf-8"), overwrite=overwrite,
                             pinned_directory=descriptor):
            raise FileExistsError(f"{filepath.name} already exists. Choose another filename.")

    return filepath


def copy_samples_to_scenarios() -> list[str]:
    """Copy all sample scenarios to the scenarios directory.

    Returns:
        List of copied file names
    """
    sample_dir = get_sample_scenarios_dir()
    scenarios_dir = get_scenarios_dir()

    _secure_private_directory(scenarios_dir, create=True)
    copied = []

    for sample_filename in _yaml_filenames(sample_dir):
        try:
            content = _read_confined_file(sample_filename, sample_dir)
        except FileNotFoundError:
            # A sample may disappear between listing and opening it.
            continue
        if _atomic_write(
            scenarios_dir,
            sample_filename,
            content,
            overwrite=False,
        ):
            copied.append(sample_filename)

    return copied


def scenario_to_yaml(scenario: Scenario) -> str:
    """Convert a scenario to YAML string.

    Args:
        scenario: Scenario to convert

    Returns:
        YAML string representation
    """
    data = scenario.model_dump(exclude_none=True)
    return yaml.dump(data, default_flow_style=False, sort_keys=False)


def yaml_to_scenario(yaml_str: str) -> Scenario:
    """Parse a YAML string into a Scenario.

    Args:
        yaml_str: YAML string to parse

    Returns:
        Parsed Scenario object

    Raises:
        ValueError: If YAML is invalid
    """
    try:
        data = yaml.safe_load(yaml_str)
        if data is None:
            raise ValueError("Empty YAML content")
        return Scenario.model_validate(data)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML: {e}") from e


def delete_scenario(filename: str) -> bool:
    """Delete a scenario file.

    Args:
        filename: Name of scenario file to delete

    Returns:
        True if deleted, False if file didn't exist
    """
    scenarios_dir = get_scenarios_dir()
    safe_filename = _validate_scenario_filename(filename)
    if not _secure_private_directory(scenarios_dir, create=False):
        return False
    with _scenario_write_lock(scenarios_dir) as descriptor:
        return _unlink_scenario(scenarios_dir, safe_filename, descriptor)


def _unlink_scenario(scenarios_dir: Path, safe_filename: str, pinned_directory: int | None) -> bool:
    filepath = scenarios_dir / safe_filename
    if _HAS_SECURE_DIR_FD:
        directory_fd = os.dup(pinned_directory) if pinned_directory is not None else _open_directory_fd(scenarios_dir, missing_ok=True)
        if directory_fd is None:
            return False
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(directory_fd, 0o700)
            try:
                mode = os.stat(
                    safe_filename,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                ).st_mode
            except FileNotFoundError:
                return False
            if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
                raise ValueError(f"Scenario file must be a regular file: {filepath}")
            os.unlink(safe_filename, dir_fd=directory_fd)
            return True
        finally:
            os.close(directory_fd)

    if not _assert_safe_directory_path(scenarios_dir, missing_ok=True):
        return False
    try:
        mode = filepath.lstat().st_mode
    except FileNotFoundError:
        return False
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise ValueError(f"Scenario file must be a regular file: {filepath}")
    filepath.unlink()
    return True
