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
import dataclasses
import functools
import glob
import hashlib
import importlib
import importlib.util
import os
import re
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

__all__ = ["Choice", "Language", "NoImplementation", "find", "problems"]

_WORDS = ("python", "cpp")
_MANIFEST = "robot-sdk.toml"
# The package folder and up to three folders above it: <repo>/src/<pkg>, <repo>/src, <repo>, and
# one more for a checkout that nests its sources one level deeper.
_PARENTS_LOOKED_AT = 3
_LACKS = "the C++ implementation lacks: "
_TEST_FUNCTION = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+test_", re.MULTILINE)


# --------------------------------------------------------------------------------------------
# The public record and refusal
# --------------------------------------------------------------------------------------------


class NoImplementation(LookupError):
    """Strict mode's refusal: a part asked for C++ cannot run it. Names the part, the reason and
    both fixes (name the part "python" on the line, or make its C++ side count)."""


@dataclasses.dataclass(frozen=True)
class Choice:
    """What runs for one part, decided once before the first tick.

    `language` is what actually runs ("python" or "cpp"); `target` is the "module:attribute"
    that is loaded; `why` is one plain sentence; `parity` lists the parity test files that made
    C++ count; `arguments` are extra keyword arguments the row passes (a cpp_arguments row).
    """

    slot: str
    asked: str
    language: str
    target: str
    why: str
    parity: tuple[str, ...] = ()
    arguments: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def load(self):
        """The callable to build with: the object `target` names, or a functools.partial of it
        with `arguments`. Never resolves again: a launcher hands a far process this Choice and
        that side builds exactly the target it was handed."""
        loaded = self.__dict__.get("_object")  # the reference object the caller passed, if any
        if loaded is None:
            loaded = _load_target(self.target)
        if self.arguments:
            return functools.partial(loaded, **dict(self.arguments))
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
            return cls(value._default, strict=strict, **value._parts)  # the original is unchanged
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
        self._records[slot] = (choice, sums, key)
        return choice

    def build(self, slot: str, python, *args, needs=None, **kwargs) -> object:
        """choose(...) then construct or call the chosen side with exactly these arguments.
        `needs` is for the line and is never passed on."""
        # WHY no try/except around the call: a C++ part that was chosen and then fails, fails.
        # Falling back on an exception would hide a broken twin behind a green run.
        return self.choose(slot, python, needs=needs, args=args, kwargs=kwargs).load()(
            *args, **kwargs
        )

    # -- the record ---------------------------------------------------------------------------

    def rows(self, table=None) -> list[dict]:
        """One JSON-serialisable row per part. With a dataclass `table`, every field that was
        never offered to the line is a row too ("bound directly on the table")."""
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
            if name in self._records:
                continue
            asked, _ = self._asked(name)
            if self._strict and asked != "python":
                raise NoImplementation(
                    f"{name}: bound directly on the table, never offered to the line, so it "
                    f"runs Python where {asked} was asked. Fix: build it through the line, or "
                    f'name it "python" on the line ({_python_fix(name)}).'
                )
            kind = type(value)
            target = f"{kind.__module__}:{kind.__qualname__}"
            why = "bound directly on the table, never offered to the line"
            if asked == "python":
                why += "; the line says python for it"
            out.append(_row(Choice(name, asked, "python", target, why), {}))
        return out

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


def _short(target: str) -> str:
    """The word a parity test uses for a side: the last name of "module:attribute"."""
    if target.endswith(".so"):
        return Path(target).stem.removeprefix("lib")
    return _split(target)[1].rpartition(".")[2]


# --------------------------------------------------------------------------------------------
# Rows: robot-sdk.toml beside or above the package folder
# --------------------------------------------------------------------------------------------


def _package_folder(package: str) -> Path | None:
    spec = importlib.util.find_spec(package.partition(".")[0])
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
    row: dict | None = None
    manifest: Path | None = None


def _resolve(python: str, *, needs=None, args=(), kwargs=None, available=True) -> _Verdict:
    """Checks 1-5 for asking C++ of `python`; the first failing check is the why."""
    manifest, missing = _manifest_for(_split(python)[0])
    if manifest is None:  # check 1: no file
        return _Verdict(missing)
    row = _rows_in(manifest).get(python)
    if row is None:  # check 1: no row
        why = f"no C++ implementation declared in {manifest.as_posix()}"
        return _Verdict(why, manifest=manifest)
    return _check_row(
        python, row, manifest, needs=needs, args=args, kwargs=kwargs or {}, available=available
    )


def _check_row(python, row, manifest, *, needs, args, kwargs, available) -> _Verdict:
    where = f"{manifest.as_posix()}"
    has_cpp, has_arguments = "cpp" in row, "cpp_arguments" in row
    # check 2: something to run
    if not has_cpp and not has_arguments:
        return _Verdict(
            f"the row for {python} in {where} names neither cpp nor cpp_arguments, so there is "
            "no C++ side to run",
            row=row, manifest=manifest,
        )
    if has_cpp and has_arguments:
        return _Verdict(
            f"the row for {python} in {where} names both cpp and cpp_arguments; a row names "
            "exactly one",
            row=row, manifest=manifest,
        )
    if has_cpp:
        cpp, arguments = row["cpp"], {}
        if not isinstance(cpp, str):
            raise ValueError(f'{where}: cpp for {python} is "module:attribute" or a .so path')
        sides = [_short(python), _short(cpp)]
    else:
        cpp, arguments = python, row["cpp_arguments"]
        if not isinstance(arguments, dict):
            raise ValueError(f"{where}: cpp_arguments for {python} is an inline table")
        sides = [_short(python), *(v for v in arguments.values() if isinstance(v, str))]

    # check 3: a parity test exists and names both sides (read, never imported or run)
    parity, sums, parity_why = _parity(row.get("parity"), manifest, sides, python)
    if parity_why:
        return _Verdict(parity_why, row=row, manifest=manifest)

    # check 4: the same outside, read from source
    if has_cpp and not cpp.endswith(".so"):
        lacks = _lacks(python, cpp, needs)
        if lacks:
            return _Verdict(lacks, row=row, manifest=manifest)

    # check 5: the package says C++ can run here, for these arguments
    if available and row.get("cpp_available"):
        # WHY no try/except: cpp_available answers "" or a sentence; if it raises, that is a
        # broken check, and hiding it would turn a crash into a quiet Python run.
        reason = _load_target(row["cpp_available"])(*args, **kwargs)
        if reason:
            return _Verdict(str(reason), row=row, manifest=manifest)

    names = ", ".join(Path(name).name for name in parity)
    counts = (
        f"C++ counts: {cpp} is declared in {where}"
        + (f" with {_arguments_text(arguments)}" if arguments else "")
        + f" and held equal by {names}"
    )
    return _Verdict(None, cpp, counts, parity, sums, arguments, row=row, manifest=manifest)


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
    matched = sorted(glob.glob(os.path.join(root, pattern), recursive=True))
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
        if not _TEST_FUNCTION.search(text):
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


def _names(text: str, word: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text) is not None


# --------------------------------------------------------------------------------------------
# Check 4: the outside of each side, read from source with ast
# --------------------------------------------------------------------------------------------
# WHY source and not dir(): names assigned only in __init__ (self.active_name = ...) are invisible
# to dir(Class), and importing the twin to look would run a ctypes load before the line has
# decided it should run. A compiled twin with no source is the one case read with dir().


def _lacks(python: str, cpp: str, needs) -> str:
    """"" when the twin has the reference's outside, else the sentence naming what it lacks."""
    reference = _definition(*_split(python))
    twin = _definition(*_split(cpp))
    if reference is None:
        return f"the outside of {python} cannot be read from source, so it cannot be compared"
    if isinstance(reference.node, ast.ClassDef):
        if needs is not None:
            wanted = _needed(needs)
        else:
            wanted = {name for name in _class_names(reference) if not name.startswith("_")}
        if twin is not None and not isinstance(twin.node, ast.ClassDef):
            return f"{cpp} is a function but {python} is a class, so their outsides differ"
        have = _compiled_names(cpp) if twin is None else _class_names(twin)
        missing = sorted(wanted - have)
        return _LACKS + ", ".join(missing) if missing else ""
    wanted = _parameters(reference.node)
    if twin is None:
        return ""  # a compiled function: its parameters are not readable; parity holds it
    if isinstance(twin.node, ast.ClassDef):
        init = _method(twin.node, "__init__")
        have = _parameters(init, skip_first=True) if init else set()
    else:
        have = _parameters(twin.node)
    missing = [name for name in _ordered_parameters(reference.node) if name not in have]
    return _LACKS + ", ".join(missing) if missing else ""


def _needed(needs) -> set[str]:
    if isinstance(needs, str):
        return {needs}
    if isinstance(needs, type):
        protocol = _definition(needs.__module__, needs.__qualname__)
        if protocol is None:
            raise TypeError(f"needs={needs!r}: its members cannot be read from source")
        return {name for name in _class_names(protocol) if not name.startswith("_")}
    return {str(name) for name in needs}


@dataclasses.dataclass(frozen=True)
class _Definition:
    module: str  # the module the definition sits in
    node: ast.AST  # its ClassDef or FunctionDef
    imports: dict  # that module's import table: local name -> dotted origin


def _source_file(module: str) -> str | None:
    if module == "__main__":  # a script's own classes: __main__ has no spec to find
        origin = getattr(sys.modules.get("__main__"), "__file__", None)
    else:
        spec = importlib.util.find_spec(module)
        origin = spec.origin if spec is not None else None
    if not origin or not origin.endswith(".py") or not os.path.isfile(origin):
        return None
    return origin


def _source_tree(module: str) -> ast.Module | None:
    origin = _source_file(module)
    if origin is None:
        return None
    return ast.parse(Path(origin).read_text(encoding="utf-8"), filename=origin)


def _import_table(module: str, tree: ast.Module) -> dict[str, str]:
    """Local name -> dotted origin ("pkg.core.Controller" or a module "pkg.core")."""
    origin = _source_file(module) or ""
    is_package = os.path.basename(origin) == "__init__.py"
    package = module if is_package else module.rpartition(".")[0]
    table: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    table[alias.asname] = alias.name
                else:
                    first = alias.name.partition(".")[0]
                    table[first] = first
        elif isinstance(node, ast.ImportFrom):
            source = node.module or ""
            if node.level:
                source = importlib.util.resolve_name("." * node.level + source, package)
            for alias in node.names:
                if alias.name != "*":
                    table[alias.asname or alias.name] = f"{source}.{alias.name}"
    return table


def _definition(module: str, qualname: str, depth: int = 0) -> _Definition | None:
    """The ClassDef or FunctionDef of module:qualname, following re-exports a few hops."""
    if depth > 4 or module.partition(".")[0] in sys.stdlib_module_names or module == "builtins":
        return None
    tree = _source_tree(module)
    if tree is None:
        return None
    imports = _import_table(module, tree)
    first, *rest = qualname.split(".")
    node = _top_definition(tree, first)
    if node is None:
        origin = imports.get(first)
        if origin is None:
            return None
        return _dotted_definition(".".join([origin, *rest]), depth + 1)
    for name in rest:
        node = next(
            (
                child
                for child in getattr(node, "body", [])
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name == name
            ),
            None,
        )
        if node is None:
            return None
    return _Definition(module, node, imports)


def _top_definition(tree: ast.Module, name: str):
    found = None
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == name:
                found = node  # the last definition wins, as at run time
    return found


def _dotted_definition(dotted: str, depth: int) -> _Definition | None:
    """"pkg.core.Controller" -> the definition, trying each split of module and attribute."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module, qualname = ".".join(parts[:cut]), ".".join(parts[cut:])
        if module.partition(".")[0] in sys.stdlib_module_names or module == "builtins":
            return None
        try:
            spec = importlib.util.find_spec(module)
        except ModuleNotFoundError:
            spec = None  # "pkg.core.Controller" is not a module: try a shorter one
        if spec is not None:
            return _definition(module, qualname, depth)
    return None


def _base_definition(base: ast.expr, owner: _Definition, depth: int) -> _Definition | None:
    if isinstance(base, ast.Subscript):  # Generic[T], Base[int]
        base = base.value
    dotted = []
    while isinstance(base, ast.Attribute):
        dotted.append(base.attr)
        base = base.value
    if not isinstance(base, ast.Name):
        return None
    dotted.append(base.id)
    first, *rest = reversed(dotted)
    origin = owner.imports.get(first)
    if origin is None:
        return _definition(owner.module, ".".join([first, *rest]), depth)
    return _dotted_definition(".".join([origin, *rest]), depth)


def _class_names(definition: _Definition, seen: set | None = None) -> set[str]:
    """Every name a class shows from outside: class attributes, methods, properties, nested
    classes, self.x assignments in __init__, and all of those inherited from bases whose source
    is readable (standard-library bases are not part of the outside)."""
    seen = set() if seen is None else seen
    key = (definition.module, id(definition.node))
    if key in seen:
        return set()
    seen.add(key)
    node = definition.node
    names: set[str] = set()

    def body(statements):
        for statement in statements:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(statement.name)
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    names.update(_assigned(target, None))
            elif isinstance(statement, ast.AnnAssign):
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
    init = _method(node, "__init__")
    if init is not None and (init.args.posonlyargs or init.args.args):
        own = (init.args.posonlyargs + init.args.args)[0].arg
        for inner in ast.walk(init):
            if isinstance(inner, ast.Assign):
                for target in inner.targets:
                    names.update(_assigned(target, own))
            elif isinstance(inner, ast.AnnAssign):
                names.update(_assigned(inner.target, own))
    for base in node.bases:
        parent = _base_definition(base, definition, 0)
        if parent is not None and isinstance(parent.node, ast.ClassDef):
            names |= _class_names(parent, seen)
    return names


def _assigned(target: ast.expr, own: str | None) -> set[str]:
    """Names a target binds: a plain name at class level (own=None), or self.<name> in
    __init__ (own = the name of __init__'s first parameter). Tuples are unpacked."""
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


def _method(node: ast.ClassDef, name: str):
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if statement.name == name:
                return statement
    return None


def _ordered_parameters(node, *, skip_first: bool = False) -> list[str]:
    arguments = node.args
    positional = [a.arg for a in arguments.posonlyargs + arguments.args]
    if skip_first:
        positional = positional[1:]
    return positional + [a.arg for a in arguments.kwonlyargs]


def _parameters(node, *, skip_first: bool = False) -> set[str]:
    return set(_ordered_parameters(node, skip_first=skip_first))


def _compiled_names(cpp: str) -> set[str]:
    """A twin with no Python source (a compiled extension module): its public names by dir()."""
    return {name for name in dir(_load_target(cpp)) if not name.startswith("_")}


# --------------------------------------------------------------------------------------------
# The package-level readers
# --------------------------------------------------------------------------------------------


def problems(package: str) -> list[str]:
    """Every [[implementations]] row of `package`'s robot-sdk.toml that does not count, one
    string each with its why; [] when every row counts or there are no rows."""
    manifest, missing = _manifest_for(package)
    if manifest is None:
        # WHY a problem and not []: an empty list would read as "every row counts" for a
        # package whose declarations were never read at all.
        return [f"{package}: {missing}"]
    found = []
    for python, row in _rows_in(manifest).items():
        verdict = _check_row(python, row, manifest, needs=None, args=(), kwargs={}, available=True)
        if verdict.why is not None:
            found.append(f"{python}: {verdict.why}")
    return found


def find(python: str, language: str = "cpp") -> dict | None:
    """like_keras's entry point (group "like_keras.implementations"): the row for `python` as a
    plain dict {python, language, target, arguments, parity, why}. "target" is "" with "why"
    filled when the row exists but does not count; None when there is no row or no manifest."""
    target, _ = _reference(python)
    word = _word(language, "find's language")
    if word == "python":
        return {"python": target, "language": "python", "target": target, "arguments": {},
                "parity": [], "why": "the line says python"}
    manifest, _missing = _manifest_for(_split(target)[0])
    if manifest is None:
        return None
    row = _rows_in(manifest).get(target)
    if row is None:
        return None
    verdict = _check_row(target, row, manifest, needs=None, args=(), kwargs={}, available=True)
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
