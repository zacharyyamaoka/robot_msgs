"""LANGUAGE = "python"  # the one line a user writes; "cpp" runs the whole stack in C++.

The language line: one value switches each part of a robot stack between its Python reference and
its C++ twin, and records, per part, what was asked, what ran and why::

    from robot_msgs.language import Language

    LANGUAGE = "python"                                  # whole stack in C++: "cpp"
    # LANGUAGE = {"*": "cpp", "planner": "python"}       # one more entry per part
    # LANGUAGE = Language("cpp", strict=True)            # refuse to start if a part cannot run C++

    language = Language.of(LANGUAGE)
    jtc = language.build("jtc", JointTrajectoryController, start_trajectory, config)
    plan = language.choose("planner", plan_function).load()
    print(language.report(wiring))                       # asked, ran, why: per part
    (out / "languages.json").write_text(json.dumps(language.rows(wiring), indent=1))

A part's C++ twin is declared by its own package, in an ``[[implementations]]`` row of the
``robot-sdk.toml`` of that package's source checkout::

    [[implementations]]
    python        = "pkg.controllers:Controller"          # the reference; the lookup key
    cpp           = "pkg.controllers_cpp:ControllerCpp"   # or: cpp_arguments = { engine = "cpp" }
    cpp_available = "pkg.controllers_cpp:cpp_available"  # optional: "" or why C++ cannot run here
    parity        = "tests/test_cpp_parity*.py"           # relative to the robot-sdk.toml folder

Asked "cpp", the C++ side counts only when, in this order: the row exists, it names cpp or
cpp_arguments, a parity test names both sides, the twin has the reference's outside (read from
source) and cpp_available says it can run. The first check that fails is the part's ``why``.

Standard library only: the whole resolver runs without numpy and without the rest of robot_msgs.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import contextvars
import dataclasses
import functools
import glob
import hashlib
import importlib
import importlib.machinery
import importlib.util
import os
import re
import sys
import tomllib
import types
from collections.abc import Mapping
from pathlib import Path

__all__ = ["Choice", "Language", "NoImplementation", "find", "problems"]

_WORDS = ("python", "cpp")
_MANIFEST = "robot-sdk.toml"
# The package folder and up to three folders above it: <repo>/src/<pkg>, <repo>/src, <repo>, and
# one more for a checkout that nests its sources one level deeper.
_PARENTS_LOOKED_AT = 3
_LACKS = "the C++ implementation lacks: "
_SCRIPT = "__main__"


# --------------------------------------------------------------------------------------------
# The public record and refusal
# --------------------------------------------------------------------------------------------


class NoImplementation(LookupError):
    """Strict mode's refusal: a part asked for C++ cannot run it. Names the part, the reason and
    both fixes (name the part "python" on the line, or make its C++ side count)."""


class _RowPartial(functools.partial):
    """functools.partial of a cpp_arguments row. A keyword the row sets cannot be set again at
    the call: functools.partial lets the call win, which would build the Python engine while
    the record says C++ ran (a lie), so the clash is refused instead."""

    def __call__(self, /, *args, **kwargs):
        clash = sorted(set(kwargs) & set(self.keywords))
        if clash:
            raise TypeError(
                f"{', '.join(clash)} is set by the line ({_arguments_text(self.keywords)}) and "
                "again by this call; drop it from the call: the line decides what runs"
            )
        return super().__call__(*args, **kwargs)


@dataclasses.dataclass(frozen=True)
class Choice:
    """What runs for one part, decided once before the first tick.

    `language` is what actually runs ("python" or "cpp"); `target` is the "module:attribute"
    that is loaded (an absolute .so path for a like_keras block); `why` is one plain sentence;
    `parity` lists the parity test files that made C++ count; `arguments` are extra keyword
    arguments the row passes (a cpp_arguments row), read-only.
    """

    slot: str
    asked: str
    language: str
    target: str
    why: str
    parity: tuple[str, ...] = ()
    arguments: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        # WHY a read-only copy: the record and what load() builds must not change after the
        # choice is made ("the choice is made once"); a caller tidying the dict it was handed
        # would otherwise rewrite both while `language` kept saying cpp.
        object.__setattr__(self, "arguments", types.MappingProxyType(dict(self.arguments)))

    def load(self):
        """The callable to build with: the object `target` names, or a functools.partial of it
        with `arguments`. Never resolves again: a launcher hands a far process this Choice and
        that side builds exactly the target it was handed."""
        loaded = self.__dict__.get("_object")  # the reference object the caller passed, if any
        if loaded is None:
            loaded = _load_target(self.target)
        if self.arguments:
            return _RowPartial(loaded, **dict(self.arguments))
        return loaded


# --------------------------------------------------------------------------------------------
# The line
# --------------------------------------------------------------------------------------------


def _word(word: object, where: str) -> str:
    if word not in _WORDS:
        raise ValueError(f'{where} is {word!r}; a language on the line is "python" or "cpp"')
    return word  # type: ignore[return-value]


class Language:
    """The language line. `default` is what every part asks for; `parts` names single parts
    (keyword = slot name, or a dotted like_keras node path through `Language.of({...})`).

    Mixed mode (the default) runs the Python reference wherever C++ does not count and says why
    in the record; `strict=True` refuses instead, at that part's own call.
    """

    def __init__(self, default: str = "python", *, strict: bool = False, **parts: str):
        self._default = _word(default, "the line's default")
        self._parts = {key: _word(word, f"the line's {key!r}") for key, word in parts.items()}
        self._strict = bool(strict)
        self._records: dict[str, tuple[Choice, dict[str, str], str]] = {}
        self._built: dict[int, tuple[str, object]] = {}  # id(object) -> (slot, object)

    def __repr__(self) -> str:
        parts = "".join(f", {key!r}: {word!r}" for key, word in self._parts.items())
        strict = ", strict=True" if self._strict else ""
        return f"Language.of({{'*': {self._default!r}{parts}}}{strict})"

    @classmethod
    def of(cls, value, *, strict: bool | None = None) -> Language:
        """The line from what a user wrote: "python" | "cpp" | a mapping ("*" the default, a key
        per part; a dotted key is a node path and the nearest ancestor wins) | a Language |
        None (= "python"). strict=True turns strict on; None keeps the value's own."""
        if isinstance(value, Language):
            if strict is None or bool(strict) == value._strict:
                return value
            line = cls(value._default, strict=strict, **value._parts)  # the original's strict stays
            # WHY one shared record: it is the same line, asked with another strict. A copy
            # with an empty record would report every part the first one built as "bound
            # directly on the table, ran python" (contract 4: the choice is made once).
            line._records, line._built = value._records, value._built
            return line
        on = bool(strict)
        if value is None:
            return cls("python", strict=on)
        if isinstance(value, str):
            return cls(value, strict=on)
        if isinstance(value, Mapping):
            parts = dict(value)
            for key in parts:
                if not isinstance(key, str):
                    raise TypeError(f"a key on the line is a part's name, got {key!r}")
            default = parts.pop("*", "python")
            return cls(default, strict=on, **parts)
        raise TypeError(
            'the line is "python", "cpp", a mapping of part to language, a Language or None; '
            f"got {type(value).__name__}"
        )

    # -- what one part asks for --------------------------------------------------------------

    def _asked(self, slot: str) -> tuple[str, str]:
        """(word, key that decided it): the part's own key, else its nearest dotted ancestor,
        else "*"."""
        key = slot
        while True:
            if key in self._parts:
                return self._parts[key], key
            if "." not in key:
                return self._default, "*"
            key = key.rpartition(".")[0]

    # -- choose and build ---------------------------------------------------------------------

    def choose(self, slot: str, python, *, needs=None, args: tuple = (), kwargs=None) -> Choice:
        """Decides what runs for `slot` and records it. Never constructs or calls anything but
        the package's own cpp_available (with `args`/`kwargs`, the part's build arguments).

        `python` is the reference: a class, a function or "module:attribute". `needs` (a tuple
        of names or a typing.Protocol) narrows the same-outside check to what the slot uses.
        """
        kwargs = dict(kwargs or {})
        target, reference = _reference(python)
        asked, key = self._asked(slot)
        sums: dict[str, str] = {}
        if asked == "python":
            why = "the line says python" if key == "*" else f'{key}="python" on the line'
            choice = Choice(slot, asked, "python", target, why)
        else:
            with _reading():
                verdict = _resolve(target, needs=needs, args=tuple(args), kwargs=kwargs)
            if verdict.why is None:
                choice = Choice(
                    slot,
                    asked,
                    "cpp",
                    verdict.target,
                    verdict.counts,
                    tuple(verdict.parity),
                    dict(verdict.arguments),
                )
                sums = dict(verdict.sha256)
            elif self._strict:
                # WHY strict refuses at the part's own call, before anything is built: a speed
                # or parity number from a stack that silently ran Python is worse than no
                # number (Zach, 2026-12-02: "for the same inputs we get the same outputs").
                raise NoImplementation(_refusal(slot, verdict.why))
            else:
                # WHY never silent: mixed mode runs the reference, and the record says why, so
                # "asked cpp" is never mistaken for "ran cpp" (contract section 4).
                choice = Choice(slot, asked, "python", target, verdict.why)
        if reference is not None and choice.language == "python":
            object.__setattr__(choice, "_object", reference)  # load() hands back that object
        earlier = self._records.get(slot)
        if earlier is not None and _runs(earlier[0]) != _runs(choice):
            # WHY refused, never last-wins: one row per slot, so a second, different answer
            # would leave a part running that the record no longer mentions.
            before = earlier[0]
            raise ValueError(
                f"{slot} was already chosen to run {before.language} ({before.target}); "
                f"choosing it again would run {choice.language} ({choice.target}). The choice "
                "is made once per run: give the second part its own slot name"
            )
        self._records[slot] = (choice, sums, key)
        return choice

    def build(self, slot: str, python, *args, needs=None, **kwargs) -> object:
        """choose(...) then construct or call the chosen side with exactly these arguments.
        `needs` is for the line and is never passed on."""
        # WHY no try/except around the call: a C++ part that was chosen and then fails, fails.
        # Falling back on an exception would hide a broken twin behind a green run.
        built = self.choose(slot, python, needs=needs, args=args, kwargs=kwargs).load()(
            *args, **kwargs
        )
        self._built[id(built)] = (slot, built)
        return built

    # -- the record ---------------------------------------------------------------------------

    def rows(self, table=None) -> list[dict]:
        """One JSON-serialisable row per part. With a dataclass `table`, every field that was
        never offered to the line is a row too ("bound directly on the table"); a field whose
        value this line built or chose under another slot name is that part, not a new row."""
        fields = _table_fields(table)
        parts = list(self._records) + [name for name in fields if name not in self._records]
        used = {key for _, _, key in self._records.values()}
        used.update(self._asked(name)[1] for name in fields if name not in self._records)
        typos = sorted(key for key in self._parts if key not in used)
        if typos:
            raise ValueError(
                f"the line names {', '.join(typos)}, but no part has that name; "
                f"the parts are: {', '.join(parts) or '(none chosen yet)'}"
            )
        out = []
        for choice, sums, _ in self._records.values():
            out.append(_row(choice, sums))
        for name, value in fields.items():
            if name in self._records or self._chose(value):
                continue
            asked, _ = self._asked(name)
            if self._strict and asked != "python":
                raise NoImplementation(
                    f"{name}: bound directly on the table, never offered to the line, so it "
                    f"runs Python where {asked} was asked. Fix: build it through the line, or "
                    f'name it "python" on the line ({_python_fix(name)}).'
                )
            why = "bound directly on the table, never offered to the line"
            if asked == "python":
                why += "; the line says python for it"
            out.append(_row(Choice(name, asked, "python", _target_of(value), why), {}))
        return out

    def _chose(self, value) -> bool:
        """True when `value` is an object this line built, or the object one of its choices
        loads (matched by identity, never by name)."""
        if value is None:
            return False
        held = self._built.get(id(value))
        if held is not None and held[1] is value:
            return True
        for choice, _, _ in self._records.values():
            loaded = choice.__dict__.get("_object")
            if loaded is None:
                loaded = _loaded_already(choice.target)
            if loaded is None:
                continue
            if choice.arguments:
                if (
                    isinstance(value, functools.partial)
                    and value.func is loaded
                    and dict(value.keywords) == dict(choice.arguments)
                ):
                    return True
            elif value is loaded:
                return True
        return False

    def report(self, table=None) -> str:
        """The printed table. First line: "language: asked cpp; N of M parts ran C++"."""
        rows = self.rows(table)
        ran_cpp = sum(row["ran"] == "cpp" for row in rows)
        lines = [f"language: asked {self._default}; {ran_cpp} of {len(rows)} parts ran C++"]
        width = max((len(row["slot"]) for row in rows), default=0)
        for row in rows:
            lines.append(
                f"  {row['slot']:<{width}}  asked {row['asked']:<6}  ran {row['ran']:<6}  "
                f"{row['target']}  ({row['why']})"
            )
        return "\n".join(lines)


def _runs(choice: Choice) -> tuple:
    """What a choice makes run: two choices of one slot must agree on this."""
    return choice.language, choice.target, dict(choice.arguments)


def _python_fix(slot: str) -> str:
    return f'{slot}="python"' if slot.isidentifier() else f'{{"{slot}": "python"}}'


def _refusal(slot: str, why: str) -> str:
    return (
        f"{slot}: C++ was asked but does not count here: {why}. "
        f"Either name this part python on the line ({_python_fix(slot)}), or make its C++ side "
        f"count: a row in its package's {_MANIFEST} naming cpp or cpp_arguments, a parity test "
        "naming both sides, the same outside, and cpp_available saying it can run."
    )


def _row(choice: Choice, sums: Mapping[str, str]) -> dict:
    return {
        "slot": choice.slot,
        "asked": choice.asked,
        "ran": choice.language,
        "target": choice.target,
        "why": choice.why,
        "parity": list(choice.parity),
        "parity_sha256": dict(sums),
        "arguments": dict(choice.arguments),
        "as_asked": choice.language == choice.asked,
    }


def _table_fields(table) -> dict[str, object]:
    if table is None:
        return {}
    if not dataclasses.is_dataclass(table) or isinstance(table, type):
        raise TypeError(f"a table is a dataclass instance (one field per slot), got {table!r}")
    return {field.name: getattr(table, field.name) for field in dataclasses.fields(table)}


def _target_of(value) -> str:
    """"module:attribute" of what a field holds: a class or function by its own name (it is
    what runs), anything else by its type."""
    if isinstance(value, functools.partial):
        value = value.func
    if isinstance(
        value, (type, types.FunctionType, types.BuiltinFunctionType, types.MethodType)
    ):
        module = getattr(value, "__module__", None)
        qualname = getattr(value, "__qualname__", None)
        if isinstance(module, str) and isinstance(qualname, str):
            return f"{module}:{qualname}"
    kind = type(value)
    return f"{kind.__module__}:{kind.__qualname__}"


# --------------------------------------------------------------------------------------------
# References and targets
# --------------------------------------------------------------------------------------------


def _reference(python) -> tuple[str, object | None]:
    """("module:attribute", the object itself or None) for a class, a function or a string."""
    if isinstance(python, str):
        if ":" not in python:
            raise ValueError(f'a reference is "module:attribute", got {python!r}')
        return python, None
    module = getattr(python, "__module__", None)
    qualname = getattr(python, "__qualname__", None)
    if not isinstance(module, str) or not isinstance(qualname, str):
        raise TypeError(
            f'a reference is a class, a function or "module:attribute", got {python!r}'
        )
    return f"{module}:{qualname}", python


def _split(target: str) -> tuple[str, str]:
    module, sep, qualname = target.partition(":")
    if not sep or not module or not qualname:
        raise ValueError(f'a target is "module:attribute", got {target!r}')
    return module, qualname


def _load_target(target: str):
    if target.endswith(".so"):
        raise ValueError(
            f"{target} is a compiled block: like_keras loads a .so target, Choice.load does not"
        )
    module, qualname = _split(target)
    loaded = importlib.import_module(module)
    for name in qualname.split("."):
        loaded = getattr(loaded, name)
    return loaded


def _loaded_already(target: str):
    """The object `target` names if its module is already imported, else None (never imports)."""
    if target.endswith(".so") or ":" not in target:
        return None
    module, qualname = _split(target)
    loaded = sys.modules.get(module)
    for name in qualname.split("."):
        if loaded is None:
            return None
        loaded = getattr(loaded, name, None)
    return loaded


def _short(target: str) -> str:
    """The word a parity test uses for a side: the last name of "module:attribute"."""
    if target.endswith(".so"):
        return Path(target).stem.removeprefix("lib")
    return _split(target)[1].rpartition(".")[2]


# --------------------------------------------------------------------------------------------
# One reading: what a single choose/find/problems call parses is parsed once
# --------------------------------------------------------------------------------------------
# WHY per call and never across calls: a row, a parity file or a twin that changes on disk
# must change the next choice (nothing is cached between choices).

_READING: contextvars.ContextVar[dict | None] = contextvars.ContextVar("_READING", default=None)


@contextlib.contextmanager
def _reading():
    if _READING.get() is not None:
        yield
        return
    token = _READING.set({})
    try:
        yield
    finally:
        _READING.reset(token)


def _memo(kind: str, key, make):
    cache = _READING.get()
    if cache is None:
        return make()
    slot = (kind, key)
    if slot not in cache:
        cache[slot] = make()
    return cache[slot]


def _spec(module: str):
    """The module's spec, found WITHOUT importing it or its parents (importlib.util.find_spec
    on "a.b" imports "a"; importing a twin's package could load a C++ library early)."""
    return _memo("spec", module, lambda: _find_spec(module))


def _find_spec(module: str):
    loaded = sys.modules.get(module)
    if loaded is not None:
        spec = getattr(loaded, "__spec__", None)
        if spec is not None:
            return spec
        file = getattr(loaded, "__file__", None)  # a script run by path: __main__.__spec__ is None
        return importlib.util.spec_from_file_location(module, file) if file else None
    parent, _, _ = module.rpartition(".")
    if not parent:
        try:
            return importlib.util.find_spec(module)
        except (ImportError, ValueError):
            return None
    outer = _spec(parent)
    locations = getattr(outer, "submodule_search_locations", None) if outer else None
    if not locations:
        return None
    try:
        return importlib.machinery.PathFinder.find_spec(module, list(locations))
    except (ImportError, ValueError):
        return None


# --------------------------------------------------------------------------------------------
# Rows: robot-sdk.toml beside or above the package folder
# --------------------------------------------------------------------------------------------


def _package_folder(package: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(package.partition(".")[0])
    except (ImportError, ValueError):
        # WHY caught: a module run as a script (python cell.py, python -c, a notebook) is in
        # sys.modules with __spec__ None, and find_spec raises for it. Such a module is in no
        # package, so no robot-sdk.toml declares anything for it: new Python work.
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    if spec.origin and os.path.isfile(spec.origin):
        return Path(spec.origin).parent
    return None


def _manifest_for(package: str) -> tuple[Path | None, str]:
    """(path of robot-sdk.toml or None, why it is None)."""
    top = package.partition(".")[0]
    if top == _SCRIPT:
        return None, (
            f"no C++ implementation declared: it is written in the script being run "
            f"({_SCRIPT}), which belongs to no package, so no {_MANIFEST} is read for it"
        )
    folder = _package_folder(top)
    if folder is None:
        return None, f"the package {top} cannot be found, so no {_MANIFEST} is read for it"
    for candidate in [folder, *folder.parents][: _PARENTS_LOOKED_AT + 1]:
        if (candidate / _MANIFEST).is_file():
            return candidate / _MANIFEST, ""
    return None, (
        f"no {_MANIFEST} beside or up to {_PARENTS_LOOKED_AT} folders above the {top} package "
        f"folder ({folder.as_posix()}): only a source checkout declares C++ implementations"
    )


def _rows_in(manifest: Path) -> dict[str, dict]:
    """The [[implementations]] rows by their `python`. Two rows with one `python` are refused."""
    with manifest.open("rb") as file:
        data = tomllib.load(file)
    rows = data.get("implementations", [])
    if not isinstance(rows, list):
        raise ValueError(f"{manifest.as_posix()}: implementations is an array of tables")
    by_python: dict[str, dict] = {}
    for row in rows:
        python = row.get("python") if isinstance(row, dict) else None
        if not isinstance(python, str):
            raise ValueError(
                f"{manifest.as_posix()}: every [[implementations]] row needs python = "
                f'"module:attribute"'
            )
        if python in by_python:
            # WHY an error and never last-wins: two declarations of one part means one of them
            # is silently ignored, and nobody can tell which twin a run used.
            raise ValueError(
                f"{manifest.as_posix()} has two [[implementations]] rows with python = "
                f'"{python}" in {manifest.parent.name}; keep one'
            )
        by_python[python] = row
    return by_python


def _row_for(python: str) -> tuple[Path | None, str | None, dict, str]:
    """(manifest, the row's own `python` key or None, rows, why there is no manifest)."""
    manifest, missing = _manifest_for(_split(python)[0])
    if manifest is None:
        return None, None, {}, missing
    rows = _rows_in(manifest)
    if python in rows:
        return manifest, python, rows, ""
    return manifest, _same_part(python, rows, manifest), rows, ""


def _same_part(python: str, rows: Mapping[str, dict], manifest: Path) -> str | None:
    """The row whose `python` is another spelling of the same reference (a package's own
    re-export, "pkg:Mover" for "pkg.reference:Mover"), matched by its definition in source.
    WHY: one part must get one answer, whichever of its spellings the caller passes."""
    reference = _lookup_target(python)
    if not isinstance(reference, _Definition):
        return None
    matches = [
        key
        for key in rows
        if isinstance(found := _lookup_target(key), _Definition) and _same(found, reference)
    ]
    if len(matches) > 1:
        raise ValueError(
            f"{manifest.as_posix()} has {len(matches)} [[implementations]] rows for one part "
            f"({', '.join(matches)}); keep one"
        )
    return matches[0] if matches else None


# --------------------------------------------------------------------------------------------
# When C++ counts
# --------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _Verdict:
    why: str | None  # None when C++ counts
    target: str = ""
    counts: str = ""  # the one sentence recorded when C++ counts
    parity: list[str] = dataclasses.field(default_factory=list)
    sha256: dict[str, str] = dataclasses.field(default_factory=dict)
    arguments: dict[str, object] = dataclasses.field(default_factory=dict)


def _resolve(python: str, *, needs=None, args=(), kwargs=None) -> _Verdict:
    """Checks 1-5 for asking C++ of `python`; the first failing check is the why."""
    manifest, key, rows, missing = _row_for(python)
    if manifest is None:  # check 1: no file
        return _Verdict(missing)
    if key is None:  # check 1: no row
        return _Verdict(f"no C++ implementation declared in {manifest.as_posix()}")
    return _check_row(key, rows[key], manifest, needs=needs, args=args, kwargs=kwargs or {})


def _check_row(python, row, manifest, *, needs, args, kwargs, listing=False) -> _Verdict:
    where = f"{manifest.as_posix()}"
    has_cpp, has_arguments = "cpp" in row, "cpp_arguments" in row
    # check 2: something to run
    if not has_cpp and not has_arguments:
        return _Verdict(
            f"the row for {python} in {where} names neither cpp nor cpp_arguments, so there is "
            "no C++ side to run"
        )
    if has_cpp and has_arguments:
        return _Verdict(
            f"the row for {python} in {where} names both cpp and cpp_arguments; a row names "
            "exactly one"
        )
    if has_cpp:
        cpp, arguments = row["cpp"], {}
        if not isinstance(cpp, str):
            raise ValueError(f'{where}: cpp for {python} is "module:attribute" or a .so path')
        if cpp == python:
            return _Verdict(
                f"the row for {python} in {where} names the Python reference itself as cpp, so "
                "there is no C++ side to run"
            )
        if cpp.endswith(".so"):
            # WHY absolute: like_keras opens the library from wherever it runs; the row writes
            # it relative to the folder that holds robot-sdk.toml, as it writes parity.
            cpp = os.path.abspath(os.path.join(manifest.parent, cpp))
            sides = [_short(python), _short(cpp)]
        elif _short(python) == _short(cpp):
            # WHY the modules too: with one short name for both sides, a test of the Python
            # side alone would "name both".
            sides = list(dict.fromkeys([_short(python), _split(python)[0], _split(cpp)[0]]))
        else:
            sides = [_short(python), _short(cpp)]
    else:
        cpp, arguments = python, row["cpp_arguments"]
        if not isinstance(arguments, dict):
            raise ValueError(f"{where}: cpp_arguments for {python} is an inline table")
        if not arguments:
            return _Verdict(
                f"the row for {python} in {where} has an empty cpp_arguments, so the Python "
                "reference would run unchanged: there is no C++ side to run"
            )
        sides = [_short(python), *(v for v in arguments.values() if isinstance(v, str))]

    # check 3: a parity test exists and names both sides (read, never imported or run)
    parity, sums, parity_why = _parity(row.get("parity"), manifest, sides, python)
    if parity_why:
        return _Verdict(parity_why)

    # check 4: the same outside, read from source
    if has_cpp and not cpp.endswith(".so"):
        lacks = _lacks(python, cpp, needs)
        if lacks:
            return _Verdict(lacks)

    # check 5: the package says C++ can run here, for these arguments
    if has_cpp and cpp.endswith(".so") and not os.path.isfile(cpp):
        return _Verdict(f"the compiled block {cpp} named in {where} does not exist: build it")
    if row.get("cpp_available"):
        name = row["cpp_available"]
        try:
            available = _load_target(name)
        except (ImportError, AttributeError, ValueError) as error:
            if not listing:
                raise  # WHY: choose and find never hide a broken declaration behind Python
            return _Verdict(f"cpp_available = {name} cannot be loaded: {error}")
        # WHY no try/except around the call: cpp_available answers "" or a sentence; if it
        # raises, that is a broken check, and hiding it would turn a crash into a quiet run.
        reason = available(*args, **kwargs)
        if not isinstance(reason, str):
            raise TypeError(
                f'{name} answered {reason!r}; cpp_available returns "" when C++ can run here, '
                "else one sentence saying why not"
            )
        if reason:
            return _Verdict(reason)

    names = ", ".join(Path(file).name for file in parity)
    counts = (
        f"C++ counts: {cpp} is declared in {where}"
        + (f" with {_arguments_text(arguments)}" if arguments else "")
        + f" and held equal by {names}"
    )
    return _Verdict(None, cpp, counts, parity, sums, arguments)


def _arguments_text(arguments: Mapping[str, object]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in arguments.items())


def _parity(pattern, manifest: Path, sides: list[str], python: str):
    """(good files relative to the manifest folder, their sha256, why or "")."""
    if not isinstance(pattern, str) or not pattern.strip():
        return [], {}, (
            f"the row for {python} in {manifest.as_posix()} names no parity test, so nothing "
            "holds the two sides equal"
        )
    root = manifest.parent
    # WHY glob.escape: the checkout's own folder may hold glob characters ("cell [v2]"); only
    # the row's pattern is a pattern.
    matched = sorted(glob.glob(os.path.join(glob.escape(str(root)), pattern), recursive=True))
    matched = [path for path in matched if os.path.isfile(path)]
    if not matched:
        return [], {}, (
            f'no file matches parity = "{pattern}" beside {manifest.as_posix()}, so nothing '
            "holds the two sides equal"
        )
    good, sums, notes = [], {}, []
    for path in matched:
        data = Path(path).read_bytes()
        text = data.decode("utf-8", errors="replace")
        name = os.path.relpath(path, root)
        # WHY strings and comments are blanked first: a `def test_` line inside a docstring or
        # a comment is no test function. A lexer pass in re, not ast.parse: parsing every
        # parity file cost most of the start-up budget on the real checkouts.
        if not _TEST_FUNCTION.search(_STRINGS_AND_COMMENTS.sub(_keep_lines, text)):
            notes.append(f"{Path(path).name} has no def test_")
            continue
        unnamed = [side for side in sides if not _names(text, side)]
        if unnamed:
            notes.append(f"{Path(path).name} does not name {', '.join(unnamed)}")
            continue
        good.append(name)
        sums[name] = hashlib.sha256(data).hexdigest()
    if not good:
        return [], {}, (
            f'no parity test matching "{pattern}" holds a def test_ naming both '
            f"{' and '.join(sides)} as whole words ({'; '.join(notes)})"
        )
    return good, sums, ""


_TEST_FUNCTION = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+test_", re.MULTILINE)
# A comment, or a string literal (triple-quoted first), as Python's tokenizer reads them left
# to right: a quote inside a comment and a hash inside a string are both swallowed whole.
_STRINGS_AND_COMMENTS = re.compile(
    r"#[^\n]*"
    r'|[rRbBuUfF]{0,2}(?:"""[\s\S]*?"""' r"|'''[\s\S]*?'''"
    r'|"(?:\\.|[^"\\\n])*"' r"|'(?:\\.|[^'\\\n])*')"
)


def _keep_lines(match: re.Match) -> str:
    return "\n" * match.group().count("\n")


def _names(text: str, word: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text) is not None


# --------------------------------------------------------------------------------------------
# Check 4: the outside of each side, read from source with ast
# --------------------------------------------------------------------------------------------
# WHY source and not dir(): names assigned only in __init__ (self.active_name = ...) are invisible
# to dir(Class), and importing the twin to look would run a ctypes load before the line has
# decided it should run. A compiled twin with no source is the one case read with dir().


@dataclasses.dataclass(frozen=True)
class _Definition:
    module: str  # the module the definition sits in
    qualname: str
    node: ast.AST  # its ClassDef or FunctionDef
    info: _Module


@dataclasses.dataclass(frozen=True)
class _Missing:
    reason: str  # the name certainly does not exist


@dataclasses.dataclass(frozen=True)
class _Unreadable:
    reason: str  # the name may exist, but its outside cannot be read from source


_STANDARD = _Unreadable("the standard library")  # outside the comparison, and it exists
_BUILTIN_NAMES = frozenset(dir(builtins))
_DEPTH = 12


@dataclasses.dataclass
class _Module:
    name: str
    tree: ast.Module
    # local name -> ("def", node) | ("import", "dotted.origin") | ("alias", expr) | ("other", None)
    bindings: dict
    stars: list  # modules a `from x import *` reads


def _module(name: str) -> _Module | _Missing | _Unreadable:
    return _memo("module", name, lambda: _read_module(name))


def _read_module(name: str) -> _Module | _Missing | _Unreadable:
    spec = _spec(name)
    if spec is None:
        return _Missing(f"there is no module {name}")
    origin = spec.origin
    if not origin or not origin.endswith(".py") or not os.path.isfile(origin):
        return _Unreadable(f"{name} has no Python source")
    tree = ast.parse(Path(origin).read_text(encoding="utf-8"), filename=origin)
    is_package = os.path.basename(origin) == "__init__.py"
    package = name if is_package else name.rpartition(".")[0]
    info = _Module(name, tree, {}, [])
    _scan(tree.body, info, package, override=True)
    return info


def _scan(statements, info: _Module, package: str, *, override: bool) -> None:
    """Fills the module's bindings from its top-level statements, also inside if/try/with.
    The try body (and an if's first branch) wins over its except (else) branch, as it does at
    run time in the case that matters: an optional import with a fallback."""

    def bind(name: str, binding: tuple, first_wins: bool) -> None:
        if first_wins and name in info.bindings:
            return
        info.bindings[name] = binding

    first_wins = not override
    for node in statements:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bind(node.name, ("def", node), first_wins)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bind(alias.asname, ("import", alias.name), first_wins)
                else:
                    first = alias.name.partition(".")[0]
                    bind(first, ("import", first), first_wins)
        elif isinstance(node, ast.ImportFrom):
            source = node.module or ""
            if node.level:
                try:
                    source = importlib.util.resolve_name("." * node.level + source, package)
                except (ImportError, ValueError):
                    continue
            for alias in node.names:
                if alias.name == "*":
                    info.stars.append(source)
                else:
                    bind(alias.asname or alias.name, ("import", f"{source}.{alias.name}"), first_wins)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is None:
                continue  # a bare annotation binds nothing
            plain = (
                len(targets) == 1
                and isinstance(targets[0], ast.Name)
                and isinstance(value, (ast.Name, ast.Attribute))
                and not isinstance(node, ast.AugAssign)
            )
            if plain:
                bind(targets[0].id, ("alias", value), first_wins)
                continue
            for target in targets:
                for name in _bound_names(target):
                    bind(name, ("other", None), first_wins)
        elif isinstance(node, ast.If):
            _scan(node.body, info, package, override=override)
            _scan(node.orelse, info, package, override=False)
        elif isinstance(node, ast.Try):
            _scan(node.body, info, package, override=override)
            _scan(node.orelse, info, package, override=override)
            for handler in node.handlers:
                _scan(handler.body, info, package, override=False)
            _scan(node.finalbody, info, package, override=override)
        elif isinstance(node, (ast.With, ast.For)):
            _scan(node.body, info, package, override=override)


def _bound_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _bound_names(element)]
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return []


def _lookup_target(target: str):
    """The definition "module:qualname" names, following re-exports, star imports and plain
    aliases; else _Missing (it does not exist) or _Unreadable (it may, unread)."""
    module, qualname = _split(target)
    return _lookup(module, qualname.split("."), 0)


def _lookup(module: str, parts: list[str], depth: int):
    if depth > _DEPTH:
        return _Unreadable(f"{module}.{'.'.join(parts)} is re-exported too many times")
    if module == "builtins" or module.partition(".")[0] in sys.stdlib_module_names:
        return _STANDARD
    info = _module(module)
    if not isinstance(info, _Module):
        return info
    first, rest = parts[0], parts[1:]
    binding = info.bindings.get(first)
    if binding is None:
        for star in info.stars:
            found = _lookup(star, parts, depth + 1)
            if not isinstance(found, _Missing):
                return found
        if first in _BUILTIN_NAMES:
            return _STANDARD
        why = f"{module} defines no {first}"
        return _Unreadable(why) if info.stars else _Missing(why)
    kind, value = binding
    if kind == "import":
        return _dotted(".".join([value, *rest]), depth + 1)
    if kind == "alias":
        base = _expression(value, info, depth + 1)
        if not isinstance(base, str):
            return base
        return _dotted(".".join([base, *rest]), depth + 1)
    if kind == "other":
        return _Unreadable(f"{module}.{first} is assigned, not defined, so it is not read")
    node, qualname = value, [first]
    for name in rest:
        child = _member(node, name) if isinstance(node, ast.ClassDef) else None
        if child is None:
            return _Missing(f"{module}.{'.'.join(qualname)} defines no {name}")
        node = child
        qualname.append(name)
    return _Definition(module, ".".join(qualname), node, info)


def _expression(expr: ast.expr, info: _Module, depth: int):
    """The absolute dotted origin of a name or attribute expression in `info`'s module."""
    if depth > _DEPTH:
        return _Unreadable("an alias chain too long to follow")
    if isinstance(expr, ast.Subscript):  # Generic[T], Base[int]
        expr = expr.value
    attributes = []
    while isinstance(expr, ast.Attribute):
        attributes.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return _Unreadable(f"{ast.unparse(expr)} is computed, not named")
    name = expr.id
    binding = info.bindings.get(name)
    if binding is None:
        for star in info.stars:
            found = _lookup(star, [name], depth + 1)
            if isinstance(found, _Definition):
                base = f"{found.module}.{found.qualname}"
                break
            if found is _STANDARD:
                return _STANDARD
        else:
            if name in _BUILTIN_NAMES:
                return _STANDARD
            why = f"{info.name} defines no {name}"
            return _Unreadable(why) if info.stars else _Missing(why)
    elif binding[0] == "def":
        base = f"{info.name}.{name}"
    elif binding[0] == "import":
        base = binding[1]
    elif binding[0] == "alias":
        base = _expression(binding[1], info, depth + 1)
        if not isinstance(base, str):
            return base
    else:
        return _Unreadable(f"{info.name}.{name} is assigned, not defined, so it is not read")
    return ".".join([base, *reversed(attributes)])


def _dotted(dotted: str, depth: int):
    """"pkg.core.Controller" -> its definition, trying the longest module first."""
    parts = dotted.split(".")
    if parts[0] == "builtins" or parts[0] in sys.stdlib_module_names:
        return _STANDARD
    if parts[0] == _SCRIPT:
        if len(parts) < 2:
            return _Unreadable(f"{dotted} is a module")
        return _lookup(_SCRIPT, parts[1:], depth)
    for cut in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:cut])
        if _spec(module) is not None:
            return _lookup(module, parts[cut:], depth)
    return _Missing(f"no module holds {dotted}")


def _member(node: ast.ClassDef, name: str):
    found = None

    def look(statements):
        nonlocal found
        for statement in statements:
            if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if statement.name == name:
                    found = statement  # the last definition wins, as at run time
            elif isinstance(statement, ast.If):
                look(statement.body)
                look(statement.orelse)
            elif isinstance(statement, ast.Try):
                look(statement.body)
                look(statement.orelse)
                look(statement.finalbody)

    look(node.body)
    return found


def _base(base: ast.expr, owner: _Definition):
    origin = _expression(base, owner.info, 0)
    if not isinstance(origin, str):
        return origin
    return _dotted(origin, 1)


def _keeps_annotations(node: ast.ClassDef) -> bool:
    """A bare `name: type` in a class body is an attribute only for a dataclass-like class (and
    a member of a Protocol); elsewhere it is a note and the object has no such attribute."""

    def last(expr) -> str:
        if isinstance(expr, ast.Call):
            expr = expr.func
        if isinstance(expr, ast.Subscript):
            expr = expr.value
        if isinstance(expr, ast.Attribute):
            return expr.attr
        return expr.id if isinstance(expr, ast.Name) else ""

    if any(last(d) in ("dataclass", "define", "frozen", "mutable") for d in node.decorator_list):
        return True
    return any(
        last(b) in ("Protocol", "NamedTuple", "TypedDict", "BaseModel") for b in node.bases
    )


def _class_names(definition: _Definition, seen: set | None = None) -> tuple[set[str], list[str]]:
    """(every name a class shows from outside, the bases that could not be followed).

    Names: class attributes, methods, properties, nested classes, __slots__, self.x assignments
    in __init__ and in every method __init__ calls through self (transitively), and all of
    those inherited from bases whose source is readable (standard-library bases are not part of
    the outside)."""
    seen = set() if seen is None else seen
    key = (definition.module, definition.qualname)
    if key in seen:
        return set(), []
    seen.add(key)
    node = definition.node
    keeps = _keeps_annotations(node)
    names: set[str] = set()

    def body(statements):
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(statement.name)
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    names.update(_assigned(target, None))
                    if isinstance(target, ast.Name) and target.id == "__slots__":
                        names.update(_strings(statement.value))
            elif isinstance(statement, ast.AnnAssign):
                if statement.value is not None or keeps:
                    names.update(_assigned(statement.target, None))
            elif isinstance(statement, ast.If):
                body(statement.body)
                body(statement.orelse)
            elif isinstance(statement, ast.Try):
                body(statement.body)
                body(statement.orelse)
                body(statement.finalbody)
                for handler in statement.handlers:
                    body(handler.body)

    body(node.body)
    names |= _instance_names(definition)
    unreadable: list[str] = []
    for base in node.bases:
        parent = _base(base, definition)
        if parent is _STANDARD:
            continue
        if isinstance(parent, _Definition) and isinstance(parent.node, ast.ClassDef):
            more, bad = _class_names(parent, seen)
            names |= more
            unreadable += bad
        else:
            unreadable.append(f"{ast.unparse(base)} ({parent.reason})")
    return names, unreadable


def _strings(expr: ast.expr) -> set[str]:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return {expr.value}
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return {e.value for e in expr.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return set()


def _instance_names(definition: _Definition) -> set[str]:
    """self.x assigned in the class's own __init__ and in each method it calls as self.m(...),
    followed transitively (a real controller loads its trajectory in a helper __init__ calls)."""
    init = _member(definition.node, "__init__")
    if not isinstance(init, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return set()
    names: set[str] = set()
    queue = [(init, definition)]
    visited = {(definition.module, definition.qualname, "__init__")}
    while queue:
        function, owner = queue.pop()
        positional = function.args.posonlyargs + function.args.args
        if not positional:
            continue
        own = positional[0].arg
        for inner in ast.walk(function):
            if isinstance(inner, ast.Assign):
                for target in inner.targets:
                    names.update(_assigned(target, own))
            elif isinstance(inner, ast.AnnAssign):
                names.update(_assigned(inner.target, own))
            elif (
                isinstance(inner, ast.Call)
                and isinstance(inner.func, ast.Attribute)
                and isinstance(inner.func.value, ast.Name)
                and inner.func.value.id == own
            ):
                found = _method(definition, inner.func.attr)
                if found is None:
                    continue
                method, holder = found
                mark = (holder.module, holder.qualname, method.name)
                if mark not in visited:
                    visited.add(mark)
                    queue.append((method, holder))
    return names


def _method(definition: _Definition, name: str, depth: int = 0, seen: set | None = None):
    """(the method `name` as the class finds it, the class that defines it), own body first,
    then the readable bases in order; None when it is not found."""
    seen = set() if seen is None else seen
    key = (definition.module, definition.qualname)
    if depth > _DEPTH or key in seen:
        return None
    seen.add(key)
    own = _member(definition.node, name)
    if isinstance(own, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return own, definition
    for base in definition.node.bases:
        parent = _base(base, definition)
        if isinstance(parent, _Definition) and isinstance(parent.node, ast.ClassDef):
            found = _method(parent, name, depth + 1, seen)
            if found is not None:
                return found
    return None


def _assigned(target: ast.expr, own: str | None) -> set[str]:
    """Names a target binds: a plain name at class level (own=None), or self.<name> in a
    method (own = the name of its first parameter). Tuples are unpacked."""
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for element in target.elts:
            out |= _assigned(element, own)
        return out
    if isinstance(target, ast.Starred):
        return _assigned(target.value, own)
    if own is None and isinstance(target, ast.Name):
        return {target.id}
    if (
        own is not None
        and isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == own
    ):
        return {target.attr}
    return set()


def _same(first: _Definition, second: _Definition) -> bool:
    return (
        first.module == second.module
        and first.node.lineno == second.node.lineno
        and first.node.col_offset == second.node.col_offset
    )


def _lacks(python: str, cpp: str, needs) -> str:
    """"" when the twin has the reference's outside, else the sentence naming what it lacks."""
    reference = _lookup_target(python)
    twin = _lookup_target(cpp)
    if isinstance(twin, _Missing):
        # WHY a why and not a pass: a row naming a twin that is not there can never run C++,
        # so no gate (choose, find, problems) may call it counted.
        return f"the C++ implementation {cpp} does not exist: {twin.reason}"
    if not isinstance(reference, _Definition):
        return f"the outside of {python} cannot be read from source, so it cannot be compared"
    if isinstance(twin, _Definition) and _same(twin, reference):
        return f"{cpp} is the Python reference {python} itself, not a C++ implementation"
    if isinstance(reference.node, ast.ClassDef):
        if needs is not None:
            wanted = _needed(needs)
        else:
            names, unreadable = _class_names(reference)
            if unreadable:
                # WHY: dropping a base we cannot follow would drop its names without a word, and
                # a twin lacking an inherited method would count.
                return (
                    f"the outside of {python} cannot be read from source: its base "
                    f"{unreadable[0]} cannot be followed"
                )
            wanted = {name for name in names if not name.startswith("_")}
        if isinstance(twin, _Definition) and not isinstance(twin.node, ast.ClassDef):
            if _takes_no_arguments(twin.node):
                # A like_keras block's twin may be a zero-argument function returning a
                # component (lk.native(...)): its outside is the component's ports, which
                # like_keras checks on what it returns (contract 3 and 6).
                return ""
            return f"{cpp} is a function but {python} is a class, so their outsides differ"
        if isinstance(twin, _Definition):
            have = _class_names(twin)[0]
        else:
            loaded = _load_target(cpp)  # a compiled twin with no source: read with dir()
            if loaded is _load_target(python):
                return f"{cpp} is the Python reference {python} itself, not a C++ implementation"
            have = {name for name in dir(loaded)}
        have |= set(dir(object))
        missing = sorted(wanted - have)
        return _LACKS + ", ".join(missing) if missing else ""
    wanted = _parameters(reference.node)
    if not isinstance(twin, _Definition):
        return ""  # a compiled function: its parameters are not readable; parity holds it
    if isinstance(twin.node, ast.ClassDef):
        init = _member(twin.node, "__init__")
        have = _parameters(init, skip_first=True) if init else set()
    else:
        have = _parameters(twin.node)
    missing = [name for name in _ordered_parameters(reference.node) if name not in have]
    return _LACKS + ", ".join(missing) if missing else ""


# Dunder names a Protocol body can hold that are not part of what a slot calls.
_NOT_MEMBERS = frozenset(
    {
        "__init__", "__new__", "__slots__", "__doc__", "__module__", "__qualname__",
        "__annotations__", "__dict__", "__weakref__", "__init_subclass__",
        "__class_getitem__", "__subclasshook__", "__post_init__", "__match_args__",
        "__parameters__", "__orig_bases__", "__protocol_attrs__", "__abstractmethods__",
    }
)


def _is_member(name: str) -> bool:
    if not name.startswith("_"):
        return True
    return name.startswith("__") and name.endswith("__") and name not in _NOT_MEMBERS


def _needed(needs) -> set[str]:
    if isinstance(needs, str):
        return {needs}
    if isinstance(needs, type):
        protocol = _lookup_target(f"{needs.__module__}:{needs.__qualname__}")
        if not isinstance(protocol, _Definition):
            raise TypeError(f"needs={needs!r}: its members cannot be read from source")
        # WHY dunders count here: a callable Protocol's one member is __call__; dropping it
        # as private would check nothing at all.
        return {name for name in _class_names(protocol)[0] if _is_member(name)}
    return {str(name) for name in needs}


def _takes_no_arguments(node) -> bool:
    arguments = node.args
    positional = arguments.posonlyargs + arguments.args
    return len(arguments.defaults) == len(positional) and all(
        default is not None for default in arguments.kw_defaults
    )


def _ordered_parameters(node, *, skip_first: bool = False) -> list[str]:
    arguments = node.args
    positional = [a.arg for a in arguments.posonlyargs + arguments.args]
    if skip_first:
        positional = positional[1:]
    return positional + [a.arg for a in arguments.kwonlyargs]


def _parameters(node, *, skip_first: bool = False) -> set[str]:
    return set(_ordered_parameters(node, skip_first=skip_first))


# --------------------------------------------------------------------------------------------
# The package-level readers
# --------------------------------------------------------------------------------------------


def problems(package: str) -> list[str]:
    """Every [[implementations]] row of `package`'s robot-sdk.toml that does not count, one
    string each with its why; [] when every row counts or there are no rows."""
    with _reading():
        manifest, missing = _manifest_for(package)
        if manifest is None:
            # WHY a problem and not []: an empty list would read as "every row counts" for a
            # package whose declarations were never read at all.
            return [f"{package}: {missing}"]
        found = []
        for python, row in _rows_in(manifest).items():
            own, _ = _manifest_for(_split(python)[0])
            if own is None or not os.path.samefile(own, manifest):
                # WHY: the reader finds a part's rows from the first name of its python, so a
                # row here for another package's part is never read: a dead row, not a pass.
                read = own.as_posix() if own is not None else f"no {_MANIFEST}"
                found.append(
                    f"{python}: this row is never read: rows for {python} are read from "
                    f"{read}, the file of its own package"
                )
                continue
            verdict = _check_row(
                python, row, manifest, needs=None, args=(), kwargs={}, listing=True
            )
            if verdict.why is not None:
                found.append(f"{python}: {verdict.why}")
        return found


def find(python: str, language: str = "cpp") -> dict | None:
    """like_keras's entry point (group "like_keras.implementations"): the row for `python` as a
    plain dict {python, language, target, arguments, parity, why}. "target" is "" with "why"
    filled when the row exists but does not count; None when there is no row or no manifest.
    A .so target is an absolute path."""
    target, _ = _reference(python)
    word = _word(language, "find's language")
    if word == "python":
        return {"python": target, "language": "python", "target": target, "arguments": {},
                "parity": [], "why": "the line says python"}
    with _reading():
        manifest, key, rows, _missing = _row_for(target)
        if manifest is None or key is None:
            return None
        verdict = _check_row(key, rows[key], manifest, needs=None, args=(), kwargs={})
    if verdict.why is not None:
        return {"python": target, "language": word, "target": "", "arguments": {},
                "parity": [], "why": verdict.why}
    return {
        "python": target,
        "language": word,
        "target": verdict.target,
        "arguments": dict(verdict.arguments),
        "parity": list(verdict.parity),
        "why": verdict.counts,
    }
