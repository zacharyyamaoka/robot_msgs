"""Hardware folders (hwc/1, PEP 0003): load, hash, lock, verify, flatten.

A hardware folder is one robot's (or sub-assembly's) hardware description on disk: `hardware.py` exporting `HARDWARE`,
a `calibration/` slot, one sub-folder per child, and a generated `hardware.lock.json` pinning everything by hash.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from robot_msgs.control import (
    HardwareDescription,
    HardwareFolder,
    LockMismatch,
    folder_hash,
    load_hardware_folder,
    write_lock,
)
from robot_msgs.robot import RobotConfig

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hardware" / "two_joint"


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    """A private copy of the fixture to edit (the committed one is never touched)."""
    target = tmp_path / "two_joint"
    shutil.copytree(FIXTURE, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def test_the_committed_fixture_loads_and_verifies():
    folder = load_hardware_folder(FIXTURE)
    assert isinstance(folder, HardwareFolder)
    assert isinstance(folder.hardware, HardwareDescription) and folder.hardware.name == "two_joint"
    assert folder.content_hash.startswith("sha256:") and len(folder.content_hash) == len("sha256:") + 64
    assert [child.hardware.name for child in folder.children] == ["wrist"]
    assert folder.calibration_dir == FIXTURE / "calibration"
    lock = json.loads((FIXTURE / "hardware.lock.json").read_text())
    assert lock["format"] == "hwc-lock/1" and lock["content_hash"] == folder.content_hash
    assert lock["children"] == [{"name": "wrist", "path": "wrist", "version": "v1",
                                 "content_hash": folder.children[0].content_hash}]


def test_a_child_edit_is_refused_and_names_the_child(copy: Path):
    with (copy / "wrist" / "hardware.py").open("a") as handle:
        handle.write("\n# an edit\n")
    with pytest.raises(LockMismatch, match="wrist"):
        load_hardware_folder(copy)


def test_a_parent_edit_is_refused(copy: Path):
    with (copy / "hardware.py").open("a") as handle:
        handle.write("\n# an edit\n")
    with pytest.raises(LockMismatch, match="two_joint") as raised:
        load_hardware_folder(copy)
    assert isinstance(raised.value, ValueError)


def test_a_new_file_in_the_folder_changes_the_hash(copy: Path):
    before = folder_hash(copy)
    (copy / "notes.txt").write_text("a wiring note")
    assert folder_hash(copy) != before


def test_a_missing_lock_is_refused_unless_verify_is_off(copy: Path):
    (copy / "hardware.lock.json").unlink()
    with pytest.raises(LockMismatch, match="no hardware.lock.json"):
        load_hardware_folder(copy)
    assert load_hardware_folder(copy, verify=False).hardware.name == "two_joint"


def test_calibration_caches_and_dotfiles_do_not_change_the_hash(copy: Path):
    before = folder_hash(copy)
    (copy / "calibration" / "zero.json").write_text('{"shoulder": 0.1}')
    (copy / "calibration" / "README.md").write_text("rewritten")
    (copy / "wrist" / "calibration" / "zero.json").write_text("{}")
    (copy / "__pycache__").mkdir(exist_ok=True)
    (copy / "__pycache__" / "hardware.cpython-312.pyc").write_bytes(b"\0")
    (copy / ".DS_Store").write_bytes(b"\0")
    assert folder_hash(copy) == before
    load_hardware_folder(copy)  # still verifies


def test_the_hash_is_stable_across_runs_and_working_directories(copy: Path, tmp_path: Path):
    first = folder_hash(copy)
    assert folder_hash(copy) == first
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    script = "import sys; from robot_msgs.control import folder_hash; print(folder_hash(sys.argv[1]))"
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    out = subprocess.run([sys.executable, "-c", script, str(copy)], cwd=elsewhere, env=env, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == first
    relative = os.path.relpath(copy, elsewhere)
    out = subprocess.run([sys.executable, "-c", script, relative], cwd=elsewhere, env=env, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip() == first
    # a moved folder hashes the same: only relative paths and bytes are hashed
    moved = tmp_path / "moved" / "two_joint"
    shutil.copytree(copy, moved)
    assert folder_hash(moved) == first


def test_the_parent_hash_pins_the_child(copy: Path):
    parent_before, child_before = folder_hash(copy), folder_hash(copy / "wrist")
    (copy / "wrist" / "wiring.txt").write_text("swapped a connector")
    assert folder_hash(copy / "wrist") != child_before
    assert folder_hash(copy) != parent_before


def test_write_lock_relocks_children_first(copy: Path):
    with (copy / "wrist" / "hardware.py").open("a") as handle:
        handle.write("\n# an edit\n")
    lock = write_lock(copy)
    folder = load_hardware_folder(copy)
    assert lock["content_hash"] == folder.content_hash
    child_lock = json.loads((copy / "wrist" / "hardware.lock.json").read_text())
    assert child_lock["content_hash"] == folder.children[0].content_hash == lock["children"][0]["content_hash"]
    text = (copy / "hardware.lock.json").read_text()
    assert text == json.dumps(lock, indent=2, sort_keys=True) + "\n"


def test_flat_merges_the_children_components_and_builds_the_robot_config():
    folder = load_hardware_folder(FIXTURE)
    flat = folder.flat()
    assert [c.name for c in flat.components] == ["shoulder", "slide"]
    assert flat.children == () and flat.bus == "fdcanusb:TESTBUS"
    config = folder.robot_config()
    assert isinstance(config, RobotConfig) and config.name == "two_joint"
    assert config.joints.names == ("shoulder", "slide")
    assert config.joints.address("slide") == ("fdcanusb:TESTBUS", 2)
    assert (config.joints.joints["slide"].sign, config.joints.joints["slide"].offset_rad) == (-1.0, 0.1)
    assert config.transport("fdcanusb:TESTBUS") == "/dev/null"


def test_a_bus_disagreement_between_parent_and_child_raises(copy: Path):
    child = copy / "wrist" / "hardware.py"
    child.write_text(child.read_text().replace('bus="fdcanusb:TESTBUS"', 'bus="fdcanusb:OTHER"'))
    write_lock(copy)
    folder = load_hardware_folder(copy)
    with pytest.raises(ValueError, match="bus"):
        folder.flat()


def test_description_calls_the_folders_robot_description_or_is_none():
    folder = load_hardware_folder(FIXTURE)
    assert folder.description() == {"name": "two_joint", "nominal": True}
    assert folder.children[0].description() is None


def test_a_declared_child_without_a_folder_is_refused(copy: Path):
    shutil.rmtree(copy / "wrist")
    with pytest.raises(FileNotFoundError, match="wrist"):
        folder_hash(copy)


def test_the_cli_verifies_and_refuses(copy: Path):
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    command = [sys.executable, "-m", "robot_msgs.control.hardware_folder"]
    ok = subprocess.run([*command, "verify", str(copy)], env=env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert folder_hash(copy) in ok.stdout
    shown = subprocess.run([*command, "show", str(copy)], env=env, capture_output=True, text=True)
    assert shown.returncode == 0 and "shoulder" in shown.stdout and "slide" in shown.stdout
    (copy / "extra.txt").write_text("x")
    bad = subprocess.run([*command, "verify", str(copy)], env=env, capture_output=True, text=True)
    assert bad.returncode == 1 and "LockMismatch" in bad.stderr
    relocked = subprocess.run([*command, "lock", str(copy)], env=env, capture_output=True, text=True)
    assert relocked.returncode == 0
    assert subprocess.run([*command, "verify", str(copy)], env=env, capture_output=True).returncode == 0
