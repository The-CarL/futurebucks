"""P0 security and durability coverage for scenario persistence."""

import os
import stat
from pathlib import Path

import pytest

import futurebucks.scenarios as scenario_store
from futurebucks.models import Scenario


@pytest.fixture
def scenario() -> Scenario:
    return Scenario(
        name="Persistence test",
        person={"name": "Test Person", "birth_year": 1990},
    )


@pytest.fixture
def scenario_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    scenarios_dir = tmp_path / "scenarios"
    samples_dir = tmp_path / "samples"
    monkeypatch.setattr(scenario_store, "get_scenarios_dir", lambda: scenarios_dir)
    monkeypatch.setattr(scenario_store, "get_sample_scenarios_dir", lambda: samples_dir)
    return scenarios_dir, samples_dir


def test_explicit_scenario_directory_override_must_be_absolute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured_directory = tmp_path / "private-scenarios"
    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", str(configured_directory))

    assert scenario_store.get_scenarios_dir() == configured_directory

    monkeypatch.setenv("FUTUREBUCKS_SCENARIOS_DIR", "relative/scenarios")
    with pytest.raises(ValueError, match="must be an absolute path"):
        scenario_store.get_scenarios_dir()


def test_installed_package_uses_user_data_instead_of_package_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed_module = tmp_path / "site-packages" / "futurebucks" / "scenarios.py"
    user_data_root = tmp_path / "user-data" / "futurebucks"
    monkeypatch.delenv("FUTUREBUCKS_SCENARIOS_DIR", raising=False)
    monkeypatch.setattr(scenario_store, "__file__", str(installed_module))
    monkeypatch.setattr(scenario_store, "_user_data_root", lambda: user_data_root)

    assert scenario_store.get_scenarios_dir() == user_data_root / "scenarios"
    assert user_data_root / "scenarios" != installed_module.parent / "scenarios"


def test_public_sample_is_bundled_readable_and_schema_valid() -> None:
    assert "starter_household.yaml" in scenario_store.list_sample_scenarios()

    sample = scenario_store.load_scenario("starter_household.yaml", from_samples=True)

    assert sample.schema_version == 1
    assert sample.name == "Starter household"
    assert sample.description.startswith("Public example")


@pytest.mark.parametrize(
    "filename",
    [
        "/tmp/absolute.yaml",
        r"C:\absolute.yaml",
        "../traversal.yaml",
        "nested/scenario.yaml",
        r"nested\scenario.yaml",
        "scenario.json",
        "victim:stream.yaml",
        "safe::$DATA.yaml",
        "CON.yaml",
        "NUL.yml",
    ],
)
def test_public_file_operations_reject_unsafe_names(
    filename: str,
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, _ = scenario_dirs
    with pytest.raises(ValueError):
        scenario_store.save_scenario(scenario, filename)
    assert not scenarios_dir.exists()

    with pytest.raises(ValueError):
        scenario_store.load_scenario(filename)

    with pytest.raises(ValueError):
        scenario_store.load_scenario(filename, from_samples=True)

    with pytest.raises(ValueError):
        scenario_store.delete_scenario(filename)


def test_save_preserves_safe_basename_and_defaults_missing_suffix(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, _ = scenario_dirs

    explicit_path = scenario_store.save_scenario(scenario, "family.plan.yml")
    defaulted_path = scenario_store.save_scenario(scenario, "retirement-plan")

    assert explicit_path == scenarios_dir / "family.plan.yml"
    assert defaulted_path == scenarios_dir / "retirement-plan.yaml"
    assert scenario_store.load_scenario(explicit_path.name) == scenario
    assert scenario_store.load_scenario(defaulted_path.name) == scenario


def test_private_scenario_directory_is_restricted_to_current_user(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir(mode=0o755)

    scenario_store.save_scenario(scenario, "private.yaml")

    if os.name != "nt":
        assert stat.S_IMODE(scenarios_dir.stat().st_mode) == 0o700


def test_load_hardens_permissions_from_older_versions(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir()
    legacy_path = scenarios_dir / "legacy.yaml"
    legacy_path.write_text(scenario_store.scenario_to_yaml(scenario), encoding="utf-8")
    legacy_path.chmod(0o644)

    assert scenario_store.load_scenario(legacy_path.name) == scenario
    if os.name != "nt":
        assert stat.S_IMODE(legacy_path.stat().st_mode) == 0o600


@pytest.mark.skipif(
    not scenario_store._HAS_SECURE_DIR_FD,
    reason="secure atomic path uses directory-fd operations",
)
def test_save_is_atomic_and_private_for_create_and_overwrite(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenarios_dir, _ = scenario_dirs
    destination = scenario_store.save_scenario(scenario, "private.yaml")
    if os.name != "nt":
        assert stat.S_IMODE(destination.stat().st_mode) == 0o600

    destination.chmod(0o644)
    updated = scenario.model_copy(update={"name": "Updated scenario"})
    scenario_store.save_scenario(updated, destination.name)
    if os.name != "nt":
        assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert scenario_store.load_scenario(destination.name).name == "Updated scenario"

    original_content = destination.read_bytes()

    def fail_rename(
        source: str,
        target: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        assert src_dir_fd is not None
        assert src_dir_fd == dst_dir_fd
        if os.name != "nt":
            assert stat.S_IMODE(os.stat(source, dir_fd=src_dir_fd).st_mode) == 0o600
        assert target == destination.name
        raise OSError("simulated atomic publish failure")

    monkeypatch.setattr(scenario_store.os, "rename", fail_rename)
    with pytest.raises(OSError, match="simulated atomic publish failure"):
        scenario_store.save_scenario(
            updated.model_copy(update={"name": "Must not be partially written"}),
            destination.name,
        )

    assert destination.read_bytes() == original_content
    assert list(scenarios_dir.glob(".futurebucks-*.tmp")) == []


@pytest.mark.skipif(os.name == "nt", reason="PC_NAME_MAX is a POSIX filesystem contract")
def test_save_supports_a_destination_at_the_filesystem_name_limit(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir()
    name_max = os.pathconf(scenarios_dir, "PC_NAME_MAX")
    suffix = ".yaml"
    filename = f"{'a' * (name_max - len(suffix))}{suffix}"

    destination = scenario_store.save_scenario(scenario, filename)

    assert destination.name == filename
    assert scenario_store.load_scenario(filename) == scenario


@pytest.mark.skipif(
    not scenario_store._HAS_SECURE_DIR_FD,
    reason="directory fsync is part of the secure POSIX path",
)
@pytest.mark.parametrize("overwrite", [True, False])
def test_atomic_publish_syncs_file_then_directory(
    scenario_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    overwrite: bool,
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir()
    sync_events = []
    real_fsync = scenario_store.os.fsync

    def tracking_fsync(file_descriptor: int) -> None:
        mode = os.fstat(file_descriptor).st_mode
        sync_events.append("directory" if stat.S_ISDIR(mode) else "file")
        real_fsync(file_descriptor)

    monkeypatch.setattr(scenario_store.os, "fsync", tracking_fsync)

    assert scenario_store._atomic_write(
        scenarios_dir,
        "durable.yaml",
        b"name: durable\n",
        overwrite=overwrite,
    )
    assert sync_events == ["file", "directory"]


@pytest.mark.skipif(os.name == "nt", reason="requires reliable symlink creation")
def test_sample_copies_are_confined_private_and_do_not_overwrite(
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, samples_dir = scenario_dirs
    scenarios_dir.mkdir()
    samples_dir.mkdir()

    safe_sample = samples_dir / "safe.yaml"
    safe_content = b"name: safe sample\n"
    safe_sample.write_bytes(safe_content)
    safe_sample.chmod(0o644)

    existing_sample = samples_dir / "existing.yml"
    existing_sample.write_text("name: bundled sample\n", encoding="utf-8")
    existing_destination = scenarios_dir / existing_sample.name
    existing_destination.write_text("name: user scenario\n", encoding="utf-8")

    nested_dir = samples_dir / "nested"
    nested_dir.mkdir()
    (nested_dir / "ignored.yaml").write_text("name: nested\n", encoding="utf-8")

    outside_source = samples_dir.parent / "outside-source.yaml"
    outside_source.write_text("name: outside\n", encoding="utf-8")
    (samples_dir / "source-link.yaml").symlink_to(outside_source)

    escaped_target = samples_dir.parent / "outside-destination.yaml"
    (samples_dir / "dangling.yaml").write_text("name: dangling\n", encoding="utf-8")
    (scenarios_dir / "dangling.yaml").symlink_to(escaped_target)

    copied = scenario_store.copy_samples_to_scenarios()

    copied_path = scenarios_dir / safe_sample.name
    assert copied == [safe_sample.name]
    assert copied_path.read_bytes() == safe_content
    assert stat.S_IMODE(copied_path.stat().st_mode) == 0o600
    assert existing_destination.read_text(encoding="utf-8") == "name: user scenario\n"
    assert not escaped_target.exists()
    assert (scenarios_dir / "dangling.yaml").is_symlink()
    assert scenario_store.list_sample_scenarios() == [
        "dangling.yaml",
        "existing.yml",
        "safe.yaml",
    ]


@pytest.mark.skipif(os.name == "nt", reason="requires reliable symlink creation")
def test_load_refuses_scenario_symlinks(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir()
    outside = scenarios_dir.parent / "outside.yaml"
    outside.write_text(scenario_store.scenario_to_yaml(scenario), encoding="utf-8")
    link = scenarios_dir / "linked.yaml"
    link.symlink_to(outside)

    assert scenario_store.list_scenarios() == []
    with pytest.raises(ValueError, match="must not be a symlink"):
        scenario_store.load_scenario(link.name)


def test_portable_path_fallback_can_save_load_and_copy(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenarios_dir, samples_dir = scenario_dirs
    samples_dir.mkdir()
    (samples_dir / "sample.yaml").write_text(
        scenario_store.scenario_to_yaml(scenario),
        encoding="utf-8",
    )
    monkeypatch.setattr(scenario_store, "_HAS_SECURE_DIR_FD", False)

    destination = scenario_store.save_scenario(scenario, "portable.yaml")
    copied = scenario_store.copy_samples_to_scenarios()

    assert destination.exists()
    assert scenario_store.load_scenario(destination.name) == scenario
    assert copied == ["sample.yaml"]


@pytest.mark.skipif(os.name == "nt", reason="directory symlink semantics differ on Windows")
def test_symlinked_storage_roots_are_rejected(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
) -> None:
    scenarios_dir, samples_dir = scenario_dirs
    outside_scenarios = scenarios_dir.parent / "outside-scenarios"
    outside_samples = scenarios_dir.parent / "outside-samples"
    outside_scenarios.mkdir()
    outside_samples.mkdir()
    (outside_scenarios / "victim.yaml").write_text(
        scenario_store.scenario_to_yaml(scenario),
        encoding="utf-8",
    )
    (outside_samples / "sample.yaml").write_text(
        scenario_store.scenario_to_yaml(scenario),
        encoding="utf-8",
    )
    scenarios_dir.symlink_to(outside_scenarios, target_is_directory=True)
    samples_dir.symlink_to(outside_samples, target_is_directory=True)

    with pytest.raises(ValueError, match="must not be a symlink"):
        scenario_store.save_scenario(scenario, "new.yaml")
    with pytest.raises(ValueError, match="must not be a symlink"):
        scenario_store.load_scenario("victim.yaml")
    with pytest.raises(ValueError, match="must not be a symlink"):
        scenario_store.delete_scenario("victim.yaml")
    with pytest.raises(ValueError, match="must not be a symlink"):
        scenario_store.copy_samples_to_scenarios()

    assert not (outside_scenarios / "new.yaml").exists()
    assert (outside_scenarios / "victim.yaml").exists()


@pytest.mark.skipif(
    not scenario_store._HAS_SECURE_DIR_FD,
    reason="requires directory-fd operations",
)
def test_load_is_confined_when_root_path_is_swapped_after_open(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir()
    filename = "plan.yaml"
    (scenarios_dir / filename).write_text(
        scenario_store.scenario_to_yaml(scenario),
        encoding="utf-8",
    )

    outside = scenarios_dir.parent / "outside"
    outside.mkdir()
    outside_scenario = scenario.model_copy(update={"name": "Outside"})
    outside_content = scenario_store.scenario_to_yaml(outside_scenario)
    (outside / filename).write_text(outside_content, encoding="utf-8")
    pinned_root = scenarios_dir.parent / "pinned-original"

    real_open = scenario_store.os.open
    swapped = False

    def swapping_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal swapped
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        if not swapped and dir_fd is None and Path(path) == scenarios_dir:
            scenarios_dir.rename(pinned_root)
            scenarios_dir.symlink_to(outside, target_is_directory=True)
            swapped = True
        return descriptor

    monkeypatch.setattr(scenario_store.os, "open", swapping_open)

    loaded = scenario_store.load_scenario(filename)

    assert loaded.name == scenario.name
    assert (outside / filename).read_text(encoding="utf-8") == outside_content


@pytest.mark.skipif(
    not scenario_store._HAS_SECURE_DIR_FD,
    reason="requires directory-fd operations",
)
def test_delete_is_confined_when_root_path_is_swapped_after_open(
    scenario: Scenario,
    scenario_dirs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenarios_dir, _ = scenario_dirs
    scenarios_dir.mkdir()
    filename = "plan.yaml"
    scenario_yaml = scenario_store.scenario_to_yaml(scenario)
    (scenarios_dir / filename).write_text(scenario_yaml, encoding="utf-8")

    outside = scenarios_dir.parent / "outside-delete"
    outside.mkdir()
    outside_file = outside / filename
    outside_file.write_text(scenario_yaml, encoding="utf-8")
    pinned_root = scenarios_dir.parent / "pinned-delete-original"

    real_open = scenario_store.os.open
    swapped = False

    def swapping_open(path, flags, mode=0o777, *, dir_fd=None):
        nonlocal swapped
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        if not swapped and dir_fd is None and Path(path) == scenarios_dir:
            scenarios_dir.rename(pinned_root)
            scenarios_dir.symlink_to(outside, target_is_directory=True)
            swapped = True
        return descriptor

    monkeypatch.setattr(scenario_store.os, "open", swapping_open)

    assert scenario_store.delete_scenario(filename) is True
    assert not (pinned_root / filename).exists()
    assert outside_file.exists()
