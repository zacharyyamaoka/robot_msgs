"""Hardware component contract v1 (hwc/1, PEP 0003) is FROZEN: its public surface must equal the committed golden.

The surface is, per contract name: its qualified name, its `inspect.signature`, and for a dataclass its fields (name, type,
default); per constant its value. Any edit to a field, a default, a parameter or a constant turns this red. A change to the
contract is hwc/2 and a new PEP, never an edit to tests/fixtures/contract_v1_surface.json.

Regenerate (only for hwc/2): ``python tests/test_contract_v1.py --write``.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from robot_msgs.control import component, hardware_description, hardware_folder, part_use, sample, verbs
from robot_msgs.control import component_spec
from robot_msgs.control.hardware_interface import HardwareInterface

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "contract_v1_surface.json"

# WHY an explicit list and not "everything public": the contract is what PEP 0003 names, so a helper added later beside it
# is not frozen by accident, and a contract name that disappears is a red test, not a silently shorter surface.
CONTRACT_OBJECTS: dict[str, Any] = {
    "PartUse": part_use.PartUse,
    "PART_ROLES": part_use.PART_ROLES,
    "ComponentSpec": component_spec.ComponentSpec,
    "COMPONENT_KINDS": component_spec.COMPONENT_KINDS,
    "HardwareDescription": hardware_description.HardwareDescription,
    "HardwareDescription.robot_config": hardware_description.HardwareDescription.robot_config,
    "HardwareDescription.component": hardware_description.HardwareDescription.component,
    "Sample": sample.Sample,
    "Sample.age_s": sample.Sample.age_s,
    "SAMPLE_CHANNELS": sample.SAMPLE_CHANNELS,
    "HardwareFolder": hardware_folder.HardwareFolder,
    "HardwareFolder.flat": hardware_folder.HardwareFolder.flat,
    "HardwareFolder.robot_config": hardware_folder.HardwareFolder.robot_config,
    "HardwareFolder.description": hardware_folder.HardwareFolder.description,
    "HardwareFolder.calibration_dir": hardware_folder.HardwareFolder.calibration_dir,
    "LockMismatch": hardware_folder.LockMismatch,
    "LOCK_FORMAT": hardware_folder.LOCK_FORMAT,
    "LOCK_FILE": hardware_folder.LOCK_FILE,
    "CALIBRATION_DIR": hardware_folder.CALIBRATION_DIR,
    "folder_hash": hardware_folder.folder_hash,
    "write_lock": hardware_folder.write_lock,
    "load_hardware_folder": hardware_folder.load_hardware_folder,
    "CONTRACT_VERSION": component.CONTRACT_VERSION,
    "STATE_UNITS": component.STATE_UNITS,
    "components": component.components,
    "samples": component.samples,
    "verbs.enable": verbs.enable,
    "verbs.disable": verbs.disable,
    "verbs.brake": verbs.brake,
    "verbs.zero": verbs.zero,
    "verbs.jog": verbs.jog,
    "verbs.home": verbs.home,
    "verbs.set_config": verbs.set_config,
    "HardwareInterface.from_hardware_folder": HardwareInterface.from_hardware_folder,
    "HardwareInterface.identity": HardwareInterface.identity,
    "HardwareInterface.rezero": HardwareInterface.rezero,
}


def _default(found: dataclasses.Field) -> str:
    if found.default is not dataclasses.MISSING:
        return repr(found.default)
    if found.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return f"factory:{getattr(found.default_factory, '__qualname__', repr(found.default_factory))}"
    return "required"


def describe(value: Any) -> dict[str, Any]:
    """One contract name's surface, as JSON-able data."""
    if isinstance(value, property):
        return {"kind": "property", "qualname": value.fget.__qualname__, "signature": str(inspect.signature(value.fget))}
    if inspect.isclass(value):
        entry: dict[str, Any] = {"kind": "class", "qualname": f"{value.__module__}.{value.__qualname__}",
                                 "bases": [f"{b.__module__}.{b.__qualname__}" for b in value.__bases__]}
        if dataclasses.is_dataclass(value):
            params = value.__dataclass_params__  # type: ignore[attr-defined]
            entry["frozen"] = params.frozen
            entry["fields"] = [{"name": f.name, "type": str(f.type), "default": _default(f), "init": f.init}
                               for f in dataclasses.fields(value)]
            entry["signature"] = str(inspect.signature(value))
        return entry
    if callable(value):
        return {"kind": "function", "qualname": f"{value.__module__}.{value.__qualname__}",
                "signature": str(inspect.signature(value))}
    return {"kind": "constant", "value": json.loads(json.dumps(value, sort_keys=True, default=_plain))}


def _plain(value: Any) -> Any:
    if isinstance(value, (tuple, frozenset, set)):
        return list(value)
    return dict(value)


def surface() -> dict[str, Any]:
    return {name: describe(value) for name, value in sorted(CONTRACT_OBJECTS.items())}


def test_contract_v1_surface_matches_the_frozen_golden():
    golden = json.loads(GOLDEN.read_text())
    now = surface()
    changed = sorted(name for name in set(golden) | set(now) if golden.get(name) != now.get(name))
    assert not changed, (f"hwc/1 is frozen (PEP 0003); these contract names changed: {changed}. A contract change is hwc/2 "
                         "and a new PEP, never an edit to the golden.")


def test_the_contract_version_is_hwc_1():
    assert component.CONTRACT_VERSION == "hwc/1"
    assert json.loads(GOLDEN.read_text())["CONTRACT_VERSION"] == {"kind": "constant", "value": "hwc/1"}


def test_the_contract_names_are_exported_from_robot_msgs_control():
    import robot_msgs.control as control

    for name in ("PartUse", "ComponentSpec", "HardwareDescription", "HardwareFolder", "LockMismatch", "Sample",
                 "CONTRACT_VERSION", "STATE_UNITS", "folder_hash", "write_lock", "load_hardware_folder", "components",
                 "samples", "verbs"):
        assert name in control.__all__ and hasattr(control, name), name


if __name__ == "__main__" and "--write" in sys.argv:
    GOLDEN.write_text(json.dumps(surface(), indent=2, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN}")
