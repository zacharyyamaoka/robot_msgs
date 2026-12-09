"""Hardware folders — one robot's hardware description on disk, pinned by hash (hwc/1, PEP 0003).

    <folder>/hardware.py          HARDWARE: HardwareDescription (+ optional robot_description() -> the nominal description)
    <folder>/calibration/         the calibrated-values slot: README.md only in v1, never read, never hashed
    <folder>/<child>/             one hardware folder per name in HARDWARE.children
    <folder>/hardware.lock.json   generated (`write_lock`), never hand-edited

`folder_hash` is sha256 over the folder's own files (sorted by posix relpath, each fed as ``relpath\\0 bytes \\0``) and then,
per declared child in order, ``child:<name>\\0<child hash>\\0``: a parent pins its children transitively. `load_hardware_folder`
refuses (`LockMismatch`) a folder whose lock is missing or stale anywhere in the tree.

WHY a hash and not a version string (Zach, Daily Note 2026-12-09, "Finish Hardware Interface": "Any robot, I can describe it
in CAD, and then with 1 click you get a hardware interface"): a version string is only as honest as whoever bumped it; the
hash is the folder. The same hash is the remote fingerprint (sim2real's RemoteConfig.description), so a core serving a
different description is refused. WHY calibration/ is excluded: re-homing writes calibrated values all the time, and that
must never invalidate the description of what the hardware IS.

Stdlib only (hashlib, json, importlib). CLI: ``python -m robot_msgs.control.hardware_folder {show,lock,verify} <dir>``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from robot_msgs.control.hardware_description import HardwareDescription

if TYPE_CHECKING:
    from robot_msgs.robot import RobotConfig

LOCK_FORMAT = "hwc-lock/1"
LOCK_FILE = "hardware.lock.json"
CALIBRATION_DIR = "calibration"
HARDWARE_FILE = "hardware.py"


class LockMismatch(ValueError):
    """A hardware folder's lock is missing, or does not match what the folder (or one of its children) hashes to."""


@dataclass(frozen=True)
class HardwareFolder:
    """A loaded, (by default) verified hardware folder: its `path`, its `hardware` (`HARDWARE`), its `content_hash` and its
    loaded `children` in declared order."""

    path: Path
    hardware: HardwareDescription
    content_hash: str
    children: tuple[HardwareFolder, ...] = ()

    def flat(self) -> HardwareDescription:
        """`hardware` with its own and all its children's components (depth first, declared order), no children.

        Every bus must agree (hwc/1 is one bus per description): a child on another bus raises ValueError. Transports merge,
        the parent's entry winning; settings, backends, frame and sources are the parent's."""
        components = list(self.hardware.components)
        transports = {}
        for child in self.children:
            flat_child = child.flat()
            if flat_child.bus != self.hardware.bus:
                raise ValueError(f"hardware folder {self.hardware.name!r} is on bus {self.hardware.bus!r} but its child "
                                 f"{child.hardware.name!r} is on bus {flat_child.bus!r}; hwc/1 is one bus per description")
            components.extend(flat_child.components)
            transports.update(flat_child.transports)
        transports.update(self.hardware.transports)
        return replace(self.hardware, components=tuple(components), transports=transports, children=())

    def robot_config(self) -> RobotConfig:
        """`flat().robot_config()`: the RobotConfig over every joint of this folder and its children."""
        return self.flat().robot_config()

    def description(self) -> Any:
        """The folder's nominal robot description: its `hardware.py`'s `robot_description()` called, or None when it defines
        none. WHY a call, not a module attribute: building a description imports a description package, which loading a
        folder (hashing, verifying, the CLI) must not pay for."""
        build = getattr(_module(self.path), "robot_description", None)
        return build() if callable(build) else None

    @property
    def calibration_dir(self) -> Path:
        """``<path>/calibration``, the calibrated-values slot (never read in v1)."""
        return self.path / CALIBRATION_DIR


def folder_hash(path: str | os.PathLike[str]) -> str:
    """``"sha256:<64 hex>"`` over the folder's own files and then each declared child's hash (see the module docstring)."""
    root = Path(path).resolve()
    hardware = _load_hardware(root)
    return _hash(root, hardware.children, [folder_hash(_child_path(root, child)) for child in hardware.children])


def write_lock(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Write ``hardware.lock.json`` for the folder, its children's first (recursively); return the parent's lock."""
    root = Path(path).resolve()
    hardware = _load_hardware(root)
    children = []
    for child in hardware.children:
        child_lock = write_lock(_child_path(root, child))
        children.append({"name": child, "path": child, "version": child_lock["version"],
                         "content_hash": child_lock["content_hash"]})
    lock = {"format": LOCK_FORMAT, "name": hardware.name, "version": hardware.version,
            "content_hash": _hash(root, hardware.children, [entry["content_hash"] for entry in children]),
            "children": children}
    (root / LOCK_FILE).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
    return lock


def load_hardware_folder(path: str | os.PathLike[str], *, verify: bool = True) -> HardwareFolder:
    """Load the folder and its children; with `verify` (the default) refuse (`LockMismatch`) a missing lock, a stale own hash
    or a child whose hash is not the one the lock pins."""
    root = Path(path).resolve()
    hardware = _load_hardware(root)
    children = tuple(load_hardware_folder(_child_path(root, child), verify=verify) for child in hardware.children)
    content_hash = _hash(root, hardware.children, [child.content_hash for child in children])
    if verify:
        _verify(root, hardware, content_hash, children)
    return HardwareFolder(path=root, hardware=hardware, content_hash=content_hash, children=children)


# ------------------------------------------------------------------------------------------------------------ internals


def _verify(root: Path, hardware: HardwareDescription, content_hash: str, children: tuple[HardwareFolder, ...]) -> None:
    lock_path = root / LOCK_FILE
    if not lock_path.is_file():
        raise LockMismatch(f"hardware folder {hardware.name!r} at {root}: no {LOCK_FILE} (folder hashes to {content_hash}); "
                           f"run `python -m robot_msgs.control.hardware_folder lock {root}`")
    try:
        lock = json.loads(lock_path.read_text())
    except json.JSONDecodeError as error:
        raise LockMismatch(f"hardware folder {hardware.name!r} at {root}: {LOCK_FILE} is not JSON ({error})") from None
    if lock.get("format") != LOCK_FORMAT:
        raise LockMismatch(f"hardware folder {hardware.name!r} at {root}: lock format {lock.get('format')!r}, "
                           f"expected {LOCK_FORMAT!r}")
    locked_children = {entry.get("name"): entry for entry in lock.get("children", [])}
    for child in children:
        name = child.path.name
        locked = locked_children.get(name, {}).get("content_hash")
        if locked != child.content_hash:
            raise LockMismatch(f"hardware folder {hardware.name!r} at {root}: child {name!r} is locked at {locked}, but "
                               f"hashes to {child.content_hash}")
    if sorted(locked_children) != sorted(child.path.name for child in children):
        raise LockMismatch(f"hardware folder {hardware.name!r} at {root}: the lock pins children {sorted(locked_children)}, "
                           f"the folder declares {[child.path.name for child in children]}")
    if lock.get("content_hash") != content_hash:
        raise LockMismatch(f"hardware folder {hardware.name!r} at {root}: locked at {lock.get('content_hash')}, but hashes "
                           f"to {content_hash}")


def _hash(root: Path, children: tuple[str, ...], child_hashes: list[str]) -> str:
    digest = hashlib.sha256()
    for relpath in _own_files(root, children):
        digest.update(relpath.encode() + b"\0")
        digest.update((root / relpath).read_bytes())
        digest.update(b"\0")
    for child, child_hash in zip(children, child_hashes, strict=True):
        digest.update(f"child:{child}\0{child_hash}\0".encode())
    return f"sha256:{digest.hexdigest()}"


def _own_files(root: Path, children: tuple[str, ...]) -> list[str]:
    """The folder's own files as sorted posix relpaths: not the lock, calibration/, caches, dotfiles or child subtrees."""
    skipped_dirs = {CALIBRATION_DIR, "__pycache__", *children}
    found = []
    for directory, dirnames, filenames in os.walk(root):
        here = Path(directory).relative_to(root)
        # WHY prune by top-level name only for calibration and children: a nested folder that happens to be called
        # "calibration" deeper down is part of the description; caches and dotfiles are never.
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"
                       and not (here == Path(".") and d in skipped_dirs)]
        for filename in filenames:
            if filename.startswith(".") or filename.endswith(".pyc"):
                continue
            relpath = (here / filename).as_posix()
            if relpath == LOCK_FILE:
                continue
            found.append(relpath)
    return sorted(found)


def _child_path(root: Path, child: str) -> Path:
    path = root / child
    if not (path / HARDWARE_FILE).is_file():
        raise FileNotFoundError(f"hardware folder {root} declares child {child!r}, but {path / HARDWARE_FILE} does not exist")
    return path


def _module_name(root: Path) -> str:
    # WHY unique per absolute path: two folders both called hardware.py (a parent and its child, two robots) must never
    # share a sys.modules entry, or one robot's HARDWARE would answer for another's.
    return f"_robot_msgs_hardware_folder_{hashlib.sha256(str(root).encode()).hexdigest()[:16]}"


def _execute(root: Path) -> ModuleType:
    file = root / HARDWARE_FILE
    if not file.is_file():
        raise FileNotFoundError(f"{root} is not a hardware folder: no {HARDWARE_FILE}")
    name = _module_name(root)
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None:
        raise ImportError(f"cannot load {file}")
    module = importlib.util.module_from_spec(spec)
    # WHY compile the source ourselves instead of spec.loader.exec_module: no __pycache__ is written into the folder
    # (the committed folders stay clean), and an edit within the same second as the last load is never masked by a pyc.
    code = compile(file.read_bytes(), str(file), "exec")
    sys.modules[name] = module
    try:
        exec(code, module.__dict__)  # noqa: S102  the folder's own hardware.py, as importing it would
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _module(root: Path) -> ModuleType:
    found = sys.modules.get(_module_name(root))
    return found if found is not None else _execute(root)


def _load_hardware(root: Path) -> HardwareDescription:
    module = _execute(root)
    hardware = getattr(module, "HARDWARE", None)
    if not isinstance(hardware, HardwareDescription):
        raise TypeError(f"{root / HARDWARE_FILE} must export HARDWARE: HardwareDescription, got {type(hardware).__name__}")
    return hardware


# ------------------------------------------------------------------------------------------------------------------ CLI


def _show(folder: HardwareFolder, indent: str = "") -> None:
    hardware = folder.hardware
    print(f"{indent}{hardware.name} {hardware.version}  {folder.content_hash}  ({folder.path})")
    print(f"{indent}  bus {hardware.bus}" + (f" -> {hardware.transports[hardware.bus]}" if hardware.bus in hardware.transports
                                               else ""))
    for spec in hardware.components:
        stops = "" if spec.position_range is None else f"  range [{spec.position_range[0]:g}, {spec.position_range[1]:g}]"
        parts = ", ".join(f"{p.role}={p.part_id}" for p in spec.parts)
        print(f"{indent}  {spec.name:<16} can {spec.can_id:<3} sign {spec.sign:+d} offset {spec.offset_rad:g} {spec.kind}"
              f"{stops}{'  ' + parts if parts else ''}")
    if hardware.backends:
        print(f"{indent}  backends {', '.join(hardware.backends)}")
    for child in folder.children:
        _show(child, indent + "  ")


def main(argv: list[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="python -m robot_msgs.control.hardware_folder",
                                     description="Show, lock or verify a hwc/1 hardware folder (robot_msgs PEP 0003).")
    parser.add_argument("command", choices=("show", "lock", "verify"))
    parser.add_argument("folder")
    args = parser.parse_args(argv)
    try:
        if args.command == "lock":
            lock = write_lock(args.folder)
            print(f"locked {lock['name']} {lock['version']} {lock['content_hash']}")
            return 0
        folder = load_hardware_folder(args.folder, verify=args.command == "verify")
    except LockMismatch as error:
        print(f"LockMismatch: {error}", file=sys.stderr)
        return 1
    if args.command == "verify":
        print(f"OK {folder.hardware.name} {folder.hardware.version} {folder.content_hash}")
    else:
        _show(folder)
    return 0


__all__ = ["CALIBRATION_DIR", "LOCK_FILE", "LOCK_FORMAT", "HardwareFolder", "LockMismatch", "folder_hash",
           "load_hardware_folder", "write_lock"]


if __name__ == "__main__":
    # WHY through the package module: one LockMismatch / HardwareFolder class, whoever imports them.
    from robot_msgs.control.hardware_folder import main as _package_main

    raise SystemExit(_package_main())

