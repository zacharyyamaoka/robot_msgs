"""The language line: one value switches each part of a robot stack between Python and C++.

This file is the ruler for `robot_msgs.language` (src/robot_msgs/language.py). It was written
before the module existed and it is read-only for whoever builds the module: a test that cannot
pass is reported, never edited.

WHY (Zach, 2026-12-02): "With 1 click I want to be able to switch between running the code stack
in cpp or python ... for the same inputs we get the same outputs, and its faster". New algorithms
start in Python and stay there until their C++ twin is proven, so the switch must say, per part,
what was asked, what ran, and why.

How the tests are built: every test makes its own throwaway source checkout in `tmp_path` (a
package, its robot-sdk.toml, a tests/ folder with a parity file, a Python reference and a "C++"
twin that is plain Python standing in for a ctypes adapter). Every checkout has a unique package
name, so nothing the module caches can leak from one test into the next.

Run:
    PYTHONPATH=src python -m pytest tests/test_language.py -q -p no:cacheprovider
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
import types
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

# --------------------------------------------------------------------------------------------
# The throwaway checkout. "PKG" in any text below becomes the checkout's unique package name.
# --------------------------------------------------------------------------------------------

CORE = '''\
"""The base class every controller of this throwaway package shares."""


class Controller:
    def __init__(self):
        self.rate_hz = 500.0  # inherited, and only ever assigned here

    def describe(self):
        return type(self).__name__

    @property
    def settled(self):
        return True
'''

REFERENCE = '''\
"""The Python reference: what a wiring table names."""
from PKG.core import Controller

CALLS = []  # one (args, kwargs) per construction


class Mover(Controller):
    kind = "mover"

    def __init__(self, *args, **kwargs):
        super().__init__()
        CALLS.append((args, kwargs))
        self.active_name = "idle"  # only ever assigned here: dir(Mover) does not show it
        self._scratch = []  # private: no part of the outside

    def tick(self, state, dt):
        return ("python", state, dt)

    def submit(self, trajectory):
        return trajectory

    @property
    def time_remaining_s(self):
        return 0.0

    def _helper(self):
        return None
'''

# Every public name of the reference Mover and where it comes from. A reader that only looks at
# dir(Mover), or only at Mover's own body, misses some of them.
MOVER_NAMES = {
    "kind": "class attribute",
    "tick": "method",
    "submit": "method",
    "time_remaining_s": "property",
    "active_name": "assigned in __init__ only",
    "describe": "inherited method",
    "settled": "inherited property",
    "rate_hz": "assigned in the base class __init__ only",
}

TWIN = '''\
"""The C++ twin. Plain Python here, standing in for a ctypes adapter over a compiled library."""

CALLS = []  # one (args, kwargs) per construction
ASKED = []  # one (args, kwargs) per cpp_available call
IMPORT_STEP

def cpp_available(*args, **kwargs):
    ASKED.append((args, kwargs))
    AVAILABLE_STEP


class MoverCpp:
    implementation = "cpp"  # one name more than the reference has: more is fine, less is not

    def __init__(self, *args, **kwargs):
        CALLS.append((args, kwargs))
INIT_NAMES
        CONSTRUCTOR_STEP

NAMES
'''

# The twin's side of each public name: assigned in __init__ where the reference assigns it there,
# and at class level for the rest.
TWIN_INIT_NAMES = {
    "active_name": '        self.active_name = "idle"',
    "rate_hz": "        self.rate_hz = 500.0",
}
TWIN_NAMES = {
    "kind": '    kind = "mover"',
    "tick": '    def tick(self, state, dt):\n        return ("cpp", state, dt)',
    "submit": "    def submit(self, trajectory):\n        return trajectory",
    "describe": "    def describe(self):\n        return type(self).__name__",
    "time_remaining_s": "    @property\n    def time_remaining_s(self):\n        return 0.0",
    "settled": "    @property\n    def settled(self):\n        return True",
}
assert {*TWIN_NAMES, *TWIN_INIT_NAMES} == set(MOVER_NAMES)


def twin_source(
    *,
    lacking: Sequence[str] = (),
    reason: str = "",
    available_raises: str = "",
    constructor_raises: str = "",
    import_raises: str = "",
) -> str:
    """The twin module's source. `lacking`: public names of the reference it does not have.
    `reason`: what its cpp_available answers ("" = C++ can run here)."""
    assert set(lacking) <= set(MOVER_NAMES), lacking
    names = "\n\n".join(text for name, text in TWIN_NAMES.items() if name not in lacking)
    in_init = "\n".join(text for name, text in TWIN_INIT_NAMES.items() if name not in lacking)
    available = f"raise RuntimeError({available_raises!r})" if available_raises else None
    constructor = f"raise RuntimeError({constructor_raises!r})" if constructor_raises else None
    return (
        TWIN.replace("IMPORT_STEP", f"raise OSError({import_raises!r})" if import_raises else "")
        .replace("AVAILABLE_STEP", available or f"return {reason!r}")
        .replace("CONSTRUCTOR_STEP", constructor or "self.args, self.kwargs = args, kwargs")
        .replace("INIT_NAMES", in_init)
        .replace("NAMES", names)
    )


MOVER_PARITY = '''\
"""Holds the two sides equal. The gate only reads this file: one test function, both names."""
from PKG.reference import Mover
from PKG.twin import MoverCpp


def test_cpp_matches_python_line_for_line():
    assert MoverCpp().tick(1, 2)[1:] == Mover().tick(1, 2)[1:]
'''

MOVER_ROW = {
    "python": "PKG.reference:Mover",
    "cpp": "PKG.twin:MoverCpp",
    "parity": "tests/test_cpp_parity*.py",
}

PLANNER = '''\
"""A function slot: the Python reference."""

CALLS = []


def plan(start, goal, limits=None):
    CALLS.append((start, goal, limits))
    return ("python", start, goal)
'''


def planner_cpp_source(parameters: str = "start, goal, limits=None") -> str:
    return (
        '"""A function slot: the C++ twin (plain Python standing in for a ctypes call)."""\n\n'
        "CALLS = []\n\n\n"
        f"def plan_cpp({parameters}):\n"
        "    CALLS.append(1)\n"
        '    return "cpp"\n'
    )


PLAN_PARITY = '''\
from PKG.planner import plan
from PKG.planner_cpp import plan_cpp


def test_the_same_plan_from_both():
    assert plan_cpp(0, 1) and plan(0, 1)
'''

PLAN_ROW = {
    "python": "PKG.planner:plan",
    "cpp": "PKG.planner_cpp:plan_cpp",
    "parity": "tests/test_cpp_plan.py",
}

FACTORY = '''\
"""A part whose own factory takes the language (as a tree controller does with engine=)."""

CALLS = []  # the arguments each call received
ASKED = []  # one (args, kwargs) per cpp_available call
UNTICKABLE = "the C++ engine cannot tick Untickable: its leaves are Python"


def tree_controller(repo, tree, *, engine="python", engine_clock_timeout=False, robot=None):
    CALLS.append(
        {
            "repo": repo,
            "tree": tree,
            "engine": engine,
            "engine_clock_timeout": engine_clock_timeout,
            "robot": robot,
        }
    )
    return CALLS[-1]


def cpp_available(*args, **kwargs):
    ASKED.append((args, kwargs))
    return UNTICKABLE if "Untickable" in args else ""
'''

TREE_PARITY = '''\
from PKG.factory import tree_controller


def test_both_engines_give_the_same_statuses():
    python, cpp = (tree_controller("repo", "Tree", engine=word) for word in ("python", "cpp"))
    assert python["tree"] == cpp["tree"]
'''

TREE_ROW = {
    "python": "PKG.factory:tree_controller",
    "cpp_arguments": {"engine": "cpp", "engine_clock_timeout": True},
    "cpp_available": "PKG.factory:cpp_available",
    "parity": "tests/test_cpp_tree*.py",
}

RANKER = '''\
"""New Python work: no C++ twin and no row yet."""


def rank(items):
    return sorted(items)
'''

NEEDS = '''\
"""What one slot of a wiring table needs of whatever is bound to it."""
from typing import Protocol


class Ticks(Protocol):
    def tick(self, state, dt): ...


class Submits(Protocol):
    active_name: str

    def tick(self, state, dt): ...

    def submit(self, trajectory): ...
'''

MANIFEST_HEAD = """\
# What a real robot-sdk.toml also carries. The language reader leaves all of it alone.
schema = "robot-sdk-declaration/1"
role = "library"
layer = "leaf"
one_line = "A throwaway package for the language line's tests"

[links]
github = "https://example.invalid/PKG"

[[boxes]]
place = "mind.controllers"
name = "Mover"
symbol = "PKG.reference.Mover"
"""

# Where the package folder sits below the folder that holds robot-sdk.toml (the entry that goes
# on sys.path). "inside" is handled apart: there the package folder itself holds the file.
LAYOUTS = {
    "src": "src",  # <repo>/robot-sdk.toml and <repo>/src/<package>/: two folders up
    "flat": "",  # <repo>/robot-sdk.toml and <repo>/<package>/: one folder up
    "far": "a/b/c/d",  # five folders up: further than the reader looks
}

START = object()  # a build argument that is not JSON: it reaches the constructor, never the record
SLOT = "left_jtc"
LACKS = "the C++ implementation lacks: "
RECORD_KEYS = {"slot", "asked", "ran", "target", "why", "parity", "parity_sha256", "as_asked"}
# Where a robot_controllers source checkout sits on a development machine: beside this
# repository, or in the home folder.
REAL_CHECKOUTS = (
    Path(__file__).resolve().parents[2] / "robot_controllers",
    Path.home() / "robot_controllers",
)


def toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)  # a string or a number: JSON spells these the way TOML does


def toml_row(row: Mapping[str, object]) -> str:
    keys = "".join(f"{key} = {toml_value(value)}\n" for key, value in row.items())
    return f"\n[[implementations]]\n{keys}"


@dataclass(frozen=True)
class Repo:
    """One throwaway source checkout."""

    name: str  # the package's import name, unique per checkout
    root: Path  # the folder that holds (or would hold) robot-sdk.toml

    def target(self, tail: str) -> str:
        """ "reference:Mover" -> "<package>.reference:Mover"."""
        return f"{self.name}.{tail}"

    def module(self, name: str):
        return importlib.import_module(f"{self.name}.{name}")


@pytest.fixture
def language_module():
    """`robot_msgs.language`, imported per test so a missing module is one clear error each."""
    return importlib.import_module("robot_msgs.language")


@pytest.fixture
def make_repo(tmp_path, monkeypatch):
    """Builds throwaway checkouts and puts them on sys.path; takes them off again afterwards."""
    made: list[str] = []

    def write(path: Path, text: str, name: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.replace("PKG", name), encoding="utf-8")

    def make(
        modules: Mapping[str, str],
        *,
        rows: Sequence[Mapping[str, object]] = (),
        tests: Mapping[str, str] | None = None,
        manifest: bool = True,
        layout: str = "src",
    ) -> Repo:
        name = f"ruler_{uuid.uuid4().hex[:12]}"
        if layout == "inside":
            importable = tmp_path / f"site_{name}"
            root = package = importable / name
        else:
            root = tmp_path / name
            importable = root / LAYOUTS[layout]
            package = importable / name
        write(package / "__init__.py", '"""A throwaway package."""\n', name)
        for dotted, source in modules.items():
            *folders, leaf = dotted.split(".")
            folder = package
            for part in folders:
                folder = folder / part
                write(folder / "__init__.py", "", name)
            write(folder / f"{leaf}.py", source, name)
        for relative, text in (tests or {}).items():
            write(root / relative, text, name)
        if manifest:
            text = MANIFEST_HEAD + "".join(toml_row(row) for row in rows)
            write(root / "robot-sdk.toml", text, name)
        monkeypatch.syspath_prepend(str(importable))  # also clears the import system's caches
        made.append(name)
        return Repo(name, root)

    yield make
    for loaded in list(sys.modules):
        if loaded.partition(".")[0] in made:
            del sys.modules[loaded]


def mover_repo(make_repo, *, twin: str | None = None, rows=None, tests=None, **more) -> Repo:
    """One switchable part: the reference Mover, its twin MoverCpp, one row, one parity file.
    With no changes the row counts, so asking for C++ gets C++."""
    return make_repo(
        {"core": CORE, "reference": REFERENCE, "twin": twin_source() if twin is None else twin},
        rows=[MOVER_ROW] if rows is None else rows,
        tests={"tests/test_cpp_parity.py": MOVER_PARITY} if tests is None else tests,
        **more,
    )


def stack_repo(make_repo, *, modules=None, rows=None, without: Sequence[str] = ()) -> Repo:
    """A small stack: a class with a twin (Mover), a function with a twin (plan), a factory that
    takes the language as an argument (tree_controller) and a ranker that is Python only.
    `without`: parity files to leave out."""
    tests = {
        "tests/test_cpp_parity.py": MOVER_PARITY,
        "tests/test_cpp_plan.py": PLAN_PARITY,
        "tests/test_cpp_tree_conformance.py": TREE_PARITY,
    }
    assert set(without) <= set(tests), without
    return make_repo(
        {
            "core": CORE,
            "reference": REFERENCE,
            "twin": twin_source(),
            "planner": PLANNER,
            "planner_cpp": planner_cpp_source(),
            "factory": FACTORY,
            "ranker": RANKER,
            **(modules or {}),
        },
        rows=[MOVER_ROW, PLAN_ROW, TREE_ROW] if rows is None else rows,
        tests={path: text for path, text in tests.items() if path not in without},
    )


def wiring_of(**slots: object):
    """A cell's wiring table as a dataclass instance: one field per slot."""
    return dataclasses.make_dataclass("Wiring", list(slots))(**slots)


def by_slot(rows: list[dict]) -> dict[str, dict]:
    slots = [row["slot"] for row in rows]
    assert len(slots) == len(set(slots)), f"one row per part, got {slots}"
    return {row["slot"]: row for row in rows}


def lacking(why: str) -> set[str]:
    """The names in "the C++ implementation lacks: a, b, c"."""
    assert why.startswith(LACKS), why
    names = why[len(LACKS) :].split(", ")
    assert len(names) == len(set(names)), why
    return set(names)


def says_parity(why: str, pattern: str) -> bool:
    """The why of a failed parity check points at the parity test: by the word or by the file."""
    return "parity" in why.lower() or pattern in why


def fallback(language_module, repo: Repo, *, needs=None) -> str:
    """Asks for C++ for the Mover where C++ does not count, and returns the why.

    Mixed mode (the default): the Python reference runs and the row records why. Strict: the
    same reason is refused at the slot's own call, before anything is built."""
    reference, twin = repo.module("reference"), repo.module("twin")
    extra = {} if needs is None else {"needs": needs}

    language = language_module.Language("cpp")
    built = language.build(SLOT, reference.Mover, START, speed=0.25, **extra)
    assert type(built) is reference.Mover, "mixed mode runs the Python reference"
    assert reference.CALLS == [((START,), {"speed": 0.25})]
    assert twin.CALLS == []
    (row,) = language.rows()
    assert (row["slot"], row["asked"], row["ran"]) == (SLOT, "cpp", "python")
    assert row["as_asked"] is False
    assert row["target"] == repo.target("reference:Mover")
    why = row["why"]
    assert isinstance(why, str) and why.strip() and "\n" not in why, "never silent"

    choice = language_module.Language("cpp").choose(
        SLOT, reference.Mover, args=(START,), kwargs={"speed": 0.25}, **extra
    )
    assert (choice.slot, choice.asked, choice.language) == (SLOT, "cpp", "python")
    assert (choice.target, choice.why) == (repo.target("reference:Mover"), why)
    assert choice.parity == () and dict(choice.arguments) == {}
    assert choice.load() is reference.Mover

    strict = language_module.Language("cpp", strict=True)
    with pytest.raises(language_module.NoImplementation) as refusal:
        strict.build(SLOT, reference.Mover, START, speed=0.25, **extra)
    assert SLOT in str(refusal.value) and why in str(refusal.value)
    assert len(reference.CALLS) == 1 and twin.CALLS == [], "strict refuses before building"
    return why


# --------------------------------------------------------------------------------------------
# The module itself: one standard-library file, five public names
# --------------------------------------------------------------------------------------------


def test_the_module_is_one_file_in_robot_msgs_with_five_public_names(language_module):
    import robot_msgs

    path = Path(language_module.__file__)
    assert path == Path(robot_msgs.__file__).parent / "language.py"

    expected = {"Language", "Choice", "NoImplementation", "problems", "find"}
    defined = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            defined.update(target.id for target in targets if isinstance(target, ast.Name))
    assert {name for name in defined if not name.startswith("_")} == expected
    if hasattr(language_module, "__all__"):
        assert sorted(language_module.__all__) == sorted(expected)
    assert issubclass(language_module.NoImplementation, LookupError)


def test_the_signatures_are_the_contracts(language_module):
    required = inspect.Parameter.empty
    kinds = {
        inspect.Parameter.POSITIONAL_ONLY: "positional",
        inspect.Parameter.POSITIONAL_OR_KEYWORD: "positional",
        inspect.Parameter.KEYWORD_ONLY: "keyword",
        inspect.Parameter.VAR_POSITIONAL: "*",
        inspect.Parameter.VAR_KEYWORD: "**",
    }

    def shape(function, *, bound: bool = False) -> list[tuple]:
        """(name, kind, default) per parameter; *args and **kwargs by kind only."""
        parameters = list(inspect.signature(function).parameters.values())
        out = []
        for parameter in parameters[0 if bound else 1 :]:
            kind = kinds[parameter.kind]
            starred = kind in ("*", "**")
            out.append((kind,) if starred else (parameter.name, kind, parameter.default))
        return out

    Language, Choice = language_module.Language, language_module.Choice
    assert shape(Language, bound=True) == [
        ("default", "positional", "python"),
        ("strict", "keyword", False),
        ("**",),
    ]
    assert isinstance(inspect.getattr_static(Language, "of"), classmethod)
    assert shape(Language.of, bound=True) == [
        ("value", "positional", required),
        ("strict", "keyword", None),
    ]
    assert shape(Language.choose) == [
        ("slot", "positional", required),
        ("python", "positional", required),
        ("needs", "keyword", None),
        ("args", "keyword", ()),
        ("kwargs", "keyword", None),
    ]
    assert shape(Language.build) == [
        ("slot", "positional", required),
        ("python", "positional", required),
        ("*",),
        ("needs", "keyword", None),
        ("**",),
    ]
    assert shape(Language.rows) == [("table", "positional", None)]
    assert shape(Language.report) == [("table", "positional", None)]
    assert shape(Choice.load) == []
    assert shape(language_module.problems, bound=True) == [("package", "positional", required)]
    assert shape(language_module.find, bound=True) == [
        ("python", "positional", required),
        ("language", "positional", "cpp"),
    ]


def test_the_module_imports_only_the_standard_library(language_module):
    tree = ast.parse(Path(language_module.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):  # every import, also one hidden inside a function
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import reaches into the rest of robot_msgs"
            imported.add(node.module)
    assert imported, "no imports were read: the check itself would be blind"
    outside = sorted(n for n in imported if n.partition(".")[0] not in sys.stdlib_module_names)
    assert outside == []


# Runs in an interpreter that has the standard library and nothing else (-I: no PYTHONPATH and no
# user site; -S: no site-packages, so numpy cannot be imported even by accident). The file is
# loaded by path because `import robot_msgs` itself needs numpy; the resolver must not.
ALONE = """
import importlib.util
import sys

path, checkout, package = sys.argv[1:]
spec = importlib.util.spec_from_file_location("language_alone", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module  # dataclasses look their module up here
spec.loader.exec_module(module)

sys.path.insert(0, checkout)
language = module.Language("cpp")
built = language.build("jtc", package + ".reference:Mover", 1)
assert type(built).__name__ == "MoverCpp", language.rows()
assert module.find(package + ".reference:Mover")["target"] == package + ".twin:MoverCpp"
assert module.problems(package) == []
print(language.report())

known = {*sys.stdlib_module_names, "__main__", "language_alone", package}
foreign = sorted(name for name in sys.modules if name.partition(".")[0] not in known)
assert not foreign, foreign
assert "numpy" not in sys.modules and "robot_msgs" not in sys.modules
"""


def test_the_whole_resolver_runs_with_no_site_packages(language_module, make_repo):
    repo = mover_repo(make_repo)
    command = [sys.executable, "-I", "-S", "-B", "-c", ALONE]
    arguments = [language_module.__file__, str(repo.root / "src"), repo.name]
    done = subprocess.run(
        command + arguments, capture_output=True, text=True, check=False, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[0] == "language: asked cpp; 1 of 1 parts ran C++"


def test_a_choice_is_a_frozen_record(language_module):
    Choice = language_module.Choice
    assert dataclasses.is_dataclass(Choice)
    names = [field.name for field in dataclasses.fields(Choice)]
    assert names == ["slot", "asked", "language", "target", "why", "parity", "arguments"]

    choice = Choice("jtc", "cpp", "python", "json:dumps", "one plain sentence")
    assert choice.parity == () and dict(choice.arguments) == {}
    assert choice.load() is json.dumps
    with pytest.raises(dataclasses.FrozenInstanceError):
        choice.language = "cpp"


# --------------------------------------------------------------------------------------------
# What a user writes: the line
# --------------------------------------------------------------------------------------------


def test_python_is_the_default_and_one_word_switches_the_whole_stack(language_module, make_repo):
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    Language = language_module.Language

    for language, expected in (
        (Language(), reference.Mover),
        (Language("python"), reference.Mover),
        (Language("cpp"), twin.MoverCpp),
    ):
        assert type(language.build("jtc", reference.Mover)) is expected


def test_one_more_word_per_part(language_module, make_repo):
    repo = stack_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    planner, planner_cpp = repo.module("planner"), repo.module("planner_cpp")
    Language = language_module.Language

    language = Language("cpp", planner="python")
    jtc = language.choose("jtc", reference.Mover)
    plan = language.choose("planner", planner.plan)
    assert (jtc.asked, jtc.language, jtc.load()) == ("cpp", "cpp", twin.MoverCpp)
    assert (plan.asked, plan.language, plan.load()) == ("python", "python", planner.plan)

    language = Language("python", planner="cpp")  # the stable stack the other way round
    jtc = language.choose("jtc", reference.Mover)
    plan = language.choose("planner", planner.plan)
    assert (jtc.asked, jtc.language, jtc.load()) == ("python", "python", reference.Mover)
    assert (plan.asked, plan.language, plan.load()) == ("cpp", "cpp", planner_cpp.plan_cpp)


def test_of_reads_a_word_a_mapping_a_language_or_none(language_module, make_repo):
    repo = stack_repo(make_repo)
    reference, planner = repo.module("reference"), repo.module("planner")
    Language = language_module.Language

    def asked(value) -> tuple[str, str]:
        language = Language.of(value)
        assert isinstance(language, Language)
        jtc = language.choose("jtc", reference.Mover)
        return jtc.asked, language.choose("planner", planner.plan).asked

    assert asked("python") == ("python", "python")
    assert asked("cpp") == ("cpp", "cpp")
    assert asked(None) == ("python", "python")
    assert asked({"*": "cpp", "planner": "python"}) == ("cpp", "python")
    assert asked(types.MappingProxyType({"*": "python", "planner": "cpp"})) == ("python", "cpp")
    assert asked(Language("cpp", planner="python")) == ("cpp", "python")
    assert Language.of(None).choose("jtc", reference.Mover).why == "the line says python"


def test_of_dotted_keys_are_node_paths_and_the_nearest_ancestor_wins(language_module, make_repo):
    repo = mover_repo(make_repo)
    reference = repo.module("reference")
    line = {"*": "python", "arm": "cpp", "arm.io": "python", "arm.io.left.encoder": "cpp"}
    language = language_module.Language.of(line)

    def asked(slot: str) -> str:
        return language.choose(slot, reference.Mover).asked

    assert asked("base") == "python"  # no key of its own, no ancestor: "*"
    assert asked("arm") == "cpp"  # its own key
    assert asked("arm.motor") == "cpp"  # nearest ancestor: arm
    assert asked("arm.io") == "python"  # its own key
    assert asked("arm.io.left") == "python"  # nearest ancestor: arm.io, not arm
    assert asked("arm.io.left.encoder") == "cpp"  # its own key
    assert asked("arm.io.left.encoder.raw") == "cpp"  # nearest ancestor: arm.io.left.encoder
    assert asked("armature") == "python"  # sharing letters with "arm" is not descent
    assert len(language.rows()) == 8  # and every key on that line named a part: no ValueError


def test_of_strict_keyword_turns_strict_on_and_none_leaves_it_alone(language_module, make_repo):
    repo = mover_repo(make_repo, tests={})  # no parity file: C++ does not count for the Mover
    reference = repo.module("reference")
    Language, NoImplementation = language_module.Language, language_module.NoImplementation

    mixed = Language("cpp")
    strict_lines = (
        Language.of("cpp", strict=True),
        Language.of({"*": "cpp"}, strict=True),
        Language.of(mixed, strict=True),
        Language.of(Language("cpp", strict=True)),  # strict=None keeps what the value says
    )
    for language in strict_lines:
        with pytest.raises(NoImplementation):
            language.choose("jtc", reference.Mover)

    mixed_lines = (Language.of("cpp"), Language.of({"*": "cpp"}), Language.of("cpp", strict=False))
    for language in (*mixed_lines, Language.of(mixed), mixed):  # `mixed` itself was not changed
        assert language.choose("jtc", reference.Mover).language == "python"


BAD_LINES = {
    'Language("rust")': lambda Language: Language("rust"),
    'Language("c++")': lambda Language: Language("c++"),
    'Language("CPP")': lambda Language: Language("CPP"),
    'Language("")': lambda Language: Language(""),
    'Language("cpp", planner="c++")': lambda Language: Language("cpp", planner="c++"),
    'Language("python", strict=True, jtc="fast")': lambda Language: Language(
        "python", strict=True, jtc="fast"
    ),
    'Language.of("c++")': lambda Language: Language.of("c++"),
    'Language.of({"*": "fast"})': lambda Language: Language.of({"*": "fast"}),
    'Language.of({"*": "cpp", "arm.io": "java"})': lambda Language: Language.of(
        {"*": "cpp", "arm.io": "java"}
    ),
}


@pytest.mark.parametrize("line", list(BAD_LINES))
def test_a_word_that_is_not_python_or_cpp_is_refused_at_construction(language_module, line):
    with pytest.raises(ValueError):
        BAD_LINES[line](language_module.Language)


# --------------------------------------------------------------------------------------------
# choose and build
# --------------------------------------------------------------------------------------------


def test_asked_python_runs_the_reference_and_says_the_line_said_so(language_module, make_repo):
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    Language = language_module.Language

    language = Language("python")
    built = language.build("jtc", reference.Mover, START, speed=0.25)
    assert type(built) is reference.Mover
    assert reference.CALLS == [((START,), {"speed": 0.25})] and twin.CALLS == []

    choice = language.choose("spare", reference.Mover)
    assert (choice.slot, choice.asked, choice.language) == ("spare", "python", "python")
    assert choice.target == repo.target("reference:Mover")
    assert choice.why == "the line says python"
    assert choice.parity == () and dict(choice.arguments) == {}
    assert choice.load() is reference.Mover

    named = Language("cpp", jtc="python").choose("jtc", reference.Mover)
    assert (named.asked, named.language) == ("python", "python")
    assert named.why == 'jtc="python" on the line'
    dotted = Language.of({"*": "cpp", "arm.io": "python"}).choose("arm.io", reference.Mover)
    assert (dotted.language, dotted.why) == ("python", 'arm.io="python" on the line')


def test_asked_python_needs_no_robot_sdk_toml(language_module, make_repo):
    repo = mover_repo(make_repo, manifest=False)
    reference = repo.module("reference")
    choice = language_module.Language("python").choose("jtc", reference.Mover)
    assert (choice.language, choice.why) == ("python", "the line says python")
    assert choice.load() is reference.Mover


def test_build_constructs_the_twin_with_the_arguments_when_cpp_counts(language_module, make_repo):
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")

    language = language_module.Language("cpp")
    built = language.build("jtc", reference.Mover, START, 7, speed=0.25)
    assert type(built) is twin.MoverCpp
    assert twin.CALLS == [((START, 7), {"speed": 0.25})]
    assert reference.CALLS == []
    (row,) = language.rows()
    assert (row["slot"], row["asked"], row["ran"]) == ("jtc", "cpp", "cpp")
    assert row["as_asked"] is True
    assert row["target"] == repo.target("twin:MoverCpp")


def test_choose_records_the_choice_and_never_builds(language_module, make_repo):
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")

    language = language_module.Language("cpp")
    choice = language.choose("jtc", reference.Mover, args=(START,), kwargs={"speed": 0.25})
    assert isinstance(choice, language_module.Choice)
    assert (choice.slot, choice.asked, choice.language) == ("jtc", "cpp", "cpp")
    assert choice.target == repo.target("twin:MoverCpp")
    assert isinstance(choice.why, str) and choice.why.strip() and "\n" not in choice.why
    assert isinstance(choice.parity, tuple)
    assert [Path(name).name for name in choice.parity] == ["test_cpp_parity.py"]
    assert dict(choice.arguments) == {}
    assert choice.load() is twin.MoverCpp  # the class itself: nothing built yet
    assert reference.CALLS == [] and twin.CALLS == []

    (row,) = language.rows()  # recorded under its slot
    assert (row["slot"], row["ran"], row["target"]) == ("jtc", "cpp", choice.target)
    assert row["why"] == choice.why


@pytest.mark.parametrize("spelling", ["the class", "module:attribute"])
def test_the_reference_is_a_class_or_its_module_attribute_string(
    language_module, make_repo, spelling
):
    repo = mover_repo(make_repo)
    target = repo.target("reference:Mover")
    python = repo.module("reference").Mover if spelling == "the class" else target

    asked_python = language_module.Language("python").choose("jtc", python)
    assert asked_python.target == target
    asked_cpp = language_module.Language("cpp").choose("jtc", python)
    assert (asked_cpp.language, asked_cpp.target) == ("cpp", repo.target("twin:MoverCpp"))
    assert asked_cpp.load() is repo.module("twin").MoverCpp
    assert asked_python.load() is repo.module("reference").Mover


def test_a_function_slot_is_chosen_and_loaded_without_being_called(language_module, make_repo):
    repo = stack_repo(make_repo)
    planner, planner_cpp = repo.module("planner"), repo.module("planner_cpp")

    plan = language_module.Language("cpp").choose("planner", planner.plan).load()
    assert plan is planner_cpp.plan_cpp
    plan = language_module.Language("python").choose("planner", planner.plan).load()
    assert plan is planner.plan
    assert planner.CALLS == [] and planner_cpp.CALLS == []


def test_a_factory_row_passes_cpp_arguments_to_the_python_factory(language_module, make_repo):
    repo = stack_repo(make_repo)
    factory = repo.module("factory")
    target = repo.target("factory:tree_controller")
    wiring = object()

    language = language_module.Language("cpp")
    tree = language.build("tree", factory.tree_controller, "repo", "PickLoop", robot=wiring)
    assert tree == {
        "repo": "repo",
        "tree": "PickLoop",
        "engine": "cpp",
        "engine_clock_timeout": True,
        "robot": wiring,
    }
    assert len(factory.CALLS) == 1
    # cpp_available is asked with the part's build arguments, and not with cpp_arguments
    assert factory.ASKED == [(("repo", "PickLoop"), {"robot": wiring})]
    (row,) = language.rows()
    assert (row["ran"], row["target"], row["as_asked"]) == ("cpp", target, True)

    choice = language_module.Language("cpp").choose(
        "tree", factory.tree_controller, args=("repo", "PickLoop"), kwargs={"robot": wiring}
    )
    assert (choice.language, choice.target) == ("cpp", target)
    assert dict(choice.arguments) == {"engine": "cpp", "engine_clock_timeout": True}
    assert [Path(name).name for name in choice.parity] == ["test_cpp_tree_conformance.py"]
    loaded = choice.load()
    assert isinstance(loaded, functools.partial)
    assert loaded.func is factory.tree_controller
    assert loaded.keywords == {"engine": "cpp", "engine_clock_timeout": True}
    assert len(factory.CALLS) == 1, "choose and load never build"


def test_a_factory_row_that_runs_python_gets_no_cpp_arguments(language_module, make_repo):
    repo = stack_repo(make_repo)
    factory = repo.module("factory")
    Language = language_module.Language

    asked_python = Language("cpp", tree="python")
    tree = asked_python.build("tree", factory.tree_controller, "repo", "PickLoop")
    assert (tree["engine"], tree["engine_clock_timeout"]) == ("python", False)

    # the package itself says why C++ cannot run for this tree: mixed mode runs Python and says so
    mixed = Language("cpp")
    tree = mixed.build("tree", factory.tree_controller, "repo", "Untickable")
    assert (tree["engine"], tree["engine_clock_timeout"]) == ("python", False)
    (row,) = mixed.rows()
    assert (row["asked"], row["ran"], row["why"]) == ("cpp", "python", factory.UNTICKABLE)

    choice = Language("cpp").choose("tree", factory.tree_controller, args=("repo", "Untickable"))
    assert choice.load() is factory.tree_controller and dict(choice.arguments) == {}
    with pytest.raises(language_module.NoImplementation) as refusal:
        Language("cpp", strict=True).build("tree", factory.tree_controller, "repo", "Untickable")
    assert "tree" in str(refusal.value) and factory.UNTICKABLE in str(refusal.value)
    assert len(factory.CALLS) == 2, "strict refused before the factory was called"


# --------------------------------------------------------------------------------------------
# When C++ counts. Check 1: the package has a robot-sdk.toml with a row for this part
# --------------------------------------------------------------------------------------------


def test_check_1_no_robot_sdk_toml_runs_python_and_says_so(language_module, make_repo):
    repo = mover_repo(make_repo, manifest=False)  # what a part installed from a wheel looks like
    assert "robot-sdk.toml" in fallback(language_module, repo)


def test_check_1_a_robot_sdk_toml_too_far_above_the_package_is_not_read(
    language_module, make_repo
):
    repo = mover_repo(make_repo, layout="far")
    assert "robot-sdk.toml" in fallback(language_module, repo)


@pytest.mark.parametrize("layout", ["src", "flat", "inside"])
def test_check_1_the_file_is_found_beside_or_above_the_package_folder(
    language_module, make_repo, layout
):
    repo = mover_repo(make_repo, layout=layout)
    reference, twin = repo.module("reference"), repo.module("twin")
    language = language_module.Language("cpp")
    assert type(language.build("jtc", reference.Mover)) is twin.MoverCpp
    # `parity` is read relative to the folder that holds robot-sdk.toml
    parity = (repo.root / "tests" / "test_cpp_parity.py").read_bytes()
    assert hashlib.sha256(parity).hexdigest() in json.dumps(language.rows()[0]["parity_sha256"])


def test_check_1_the_file_is_found_from_the_first_name_of_the_reference(
    language_module, make_repo
):
    # The reference sits four packages deep. Walking up from its own folder never reaches the
    # repository; walking up from the top-level package folder does (src/<package>, src, repo).
    row = {**MOVER_ROW, "python": "PKG.deep.er.still.reference:Mover"}
    parity = MOVER_PARITY.replace("PKG.reference", "PKG.deep.er.still.reference")
    repo = make_repo(
        {"core": CORE, "deep.er.still.reference": REFERENCE, "twin": twin_source()},
        rows=[row],
        tests={"tests/test_cpp_parity.py": parity},
    )
    reference, twin = repo.module("deep.er.still.reference"), repo.module("twin")
    built = language_module.Language("cpp", strict=True).build("jtc", reference.Mover)
    assert type(built) is twin.MoverCpp


def test_check_1_no_row_for_this_part_is_the_normal_state_of_new_python_work(
    language_module, make_repo
):
    repo = mover_repo(make_repo, rows=[PLAN_ROW])  # a row, but for another part
    why = fallback(language_module, repo)
    assert why.startswith("no C++ implementation declared in ")
    assert why.endswith("/robot-sdk.toml") and repo.root.name in why


def test_two_rows_with_the_same_python_are_an_error_never_last_wins(language_module, make_repo):
    second = {**MOVER_ROW, "cpp": "PKG.twin:cpp_available"}
    repo = mover_repo(make_repo, rows=[MOVER_ROW, second])
    reference = repo.module("reference")
    target = repo.target("reference:Mover")

    readers = {
        "choose": lambda: language_module.Language("cpp").choose("jtc", reference.Mover),
        "problems": lambda: language_module.problems(repo.name),
        "find": lambda: language_module.find(target),
    }
    for name, read in readers.items():
        with pytest.raises(ValueError) as refusal:
            read()
        message = str(refusal.value)
        assert "robot-sdk.toml" in message and repo.root.name in message, name


# --------------------------------------------------------------------------------------------
# Check 2: the row has cpp or cpp_arguments
# --------------------------------------------------------------------------------------------


def test_check_2_a_row_with_neither_cpp_nor_cpp_arguments_does_not_count(
    language_module, make_repo
):
    row = {"python": MOVER_ROW["python"], "parity": MOVER_ROW["parity"]}
    repo = mover_repo(make_repo, rows=[row])
    why = fallback(language_module, repo)
    assert "C++" in why or "cpp" in why


def test_check_2_a_row_with_both_cpp_and_cpp_arguments_does_not_count(language_module, make_repo):
    # "exactly one of": such a row is refused or runs Python with a reason. It never runs C++.
    row = {**MOVER_ROW, "cpp_arguments": {"engine": "cpp"}}
    parity = MOVER_PARITY + '\nENGINE = "cpp"\n'  # names everything, whichever way it is read
    repo = mover_repo(make_repo, rows=[row], tests={"tests/test_cpp_parity.py": parity})
    reference, twin = repo.module("reference"), repo.module("twin")
    language = language_module.Language("cpp")
    try:
        built = language.build("jtc", reference.Mover)
    except ValueError:
        assert reference.CALLS == [] and twin.CALLS == []
    else:
        assert type(built) is reference.Mover
        (row,) = language.rows()
        assert row["ran"] == "python" and row["why"].strip()


# --------------------------------------------------------------------------------------------
# Check 3: parity. A file matches, holds a test function and names both sides as whole words
# --------------------------------------------------------------------------------------------


def test_check_3_a_row_without_a_parity_entry_does_not_count(language_module, make_repo):
    row = {"python": MOVER_ROW["python"], "cpp": MOVER_ROW["cpp"]}
    repo = mover_repo(make_repo, rows=[row])
    assert "parity" in fallback(language_module, repo).lower()


@pytest.mark.parametrize("pattern", ["tests/test_cpp_parity.py", "tests/test_cpp_parity*.py"])
def test_check_3_no_file_matches_the_parity_entry(language_module, make_repo, pattern):
    elsewhere = {"tests/test_something_else.py": MOVER_PARITY}  # right content, wrong file
    repo = mover_repo(make_repo, rows=[{**MOVER_ROW, "parity": pattern}], tests=elsewhere)
    assert says_parity(fallback(language_module, repo), pattern)


def test_check_3_a_matched_file_with_no_test_function_does_not_count(language_module, make_repo):
    helpers_only = (
        "from PKG.reference import Mover\n"
        "from PKG.twin import MoverCpp\n\n\n"
        "def both():\n"
        "    return Mover, MoverCpp\n"
    )
    repo = mover_repo(make_repo, tests={"tests/test_cpp_parity_helpers.py": helpers_only})
    assert says_parity(fallback(language_module, repo), MOVER_ROW["parity"])


@pytest.mark.parametrize("named, absent", [("MoverCpp", "Mover"), ("Mover", "MoverCpp")])
def test_check_3_the_parity_file_names_both_sides_as_whole_words(
    language_module, make_repo, named, absent
):
    # "MoverCpp" contains the letters of "Mover": naming is by whole word, so it names one side.
    module = "twin" if named == "MoverCpp" else "reference"
    one_sided = (
        f"from PKG.{module} import {named}\n\n\n"
        "def test_it_ticks():\n"
        f"    assert {named}().tick(1, 2)\n"
    )
    repo = mover_repo(make_repo, tests={"tests/test_cpp_parity.py": one_sided})
    assert says_parity(fallback(language_module, repo), MOVER_ROW["parity"])


def test_check_3_a_factory_rows_parity_names_every_string_in_cpp_arguments(
    language_module, make_repo
):
    row = {**TREE_ROW, "cpp_arguments": {"engine": "turbo", "engine_clock_timeout": True}}
    del row["cpp_available"]
    names_the_factory_only = (
        "from PKG.factory import tree_controller\n\n\n"
        "def test_it_builds():\n"
        '    assert tree_controller("repo", "Tree")\n'
    )
    names_both = names_the_factory_only + '    assert tree_controller("r", "T", engine="turbo")\n'
    files = {"factory": FACTORY}
    path = "tests/test_cpp_tree.py"
    counts = make_repo(files, rows=[row], tests={path: names_both})
    not_yet = make_repo(files, rows=[row], tests={path: names_the_factory_only})
    Language = language_module.Language

    tree = Language("cpp").build("tree", counts.module("factory").tree_controller, "repo", "T")
    assert (tree["engine"], tree["engine_clock_timeout"]) == ("turbo", True)

    language = Language("cpp")
    tree = language.build("tree", not_yet.module("factory").tree_controller, "repo", "T")
    assert (tree["engine"], tree["engine_clock_timeout"]) == ("python", False)
    (row,) = language.rows()
    assert row["ran"] == "python" and says_parity(row["why"], TREE_ROW["parity"])


def test_check_3_the_gate_reads_the_parity_file_and_never_imports_or_runs_it(
    language_module, make_repo
):
    poisoned = MOVER_PARITY + '\nraise SystemExit("the gate imported or ran the parity file")\n'
    repo = mover_repo(make_repo, tests={"tests/test_cpp_parity.py": poisoned})
    reference, twin = repo.module("reference"), repo.module("twin")
    language = language_module.Language("cpp", strict=True)
    assert type(language.build("jtc", reference.Mover)) is twin.MoverCpp
    assert language_module.problems(repo.name) == []
    assert language_module.find(repo.target("reference:Mover"))["target"]


def test_check_3_one_good_file_among_the_matches_is_enough(language_module, make_repo):
    unrelated = "def test_something_else():\n    assert True\n"
    tests = {
        "tests/test_cpp_parity.py": MOVER_PARITY,
        "tests/test_cpp_parity_other.py": unrelated,
    }
    repo = mover_repo(make_repo, tests=tests)
    reference, twin = repo.module("reference"), repo.module("twin")
    language = language_module.Language("cpp")
    assert type(language.build("jtc", reference.Mover)) is twin.MoverCpp
    (row,) = language.rows()
    assert "test_cpp_parity.py" in [Path(name).name for name in row["parity"]]


# --------------------------------------------------------------------------------------------
# Check 4: the same outside. Names are read from source, not from dir()
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(MOVER_NAMES), ids=lambda n: f"{n}: {MOVER_NAMES[n]}")
def test_check_4_a_public_name_the_twin_lacks_is_named(language_module, make_repo, name):
    repo = mover_repo(make_repo, twin=twin_source(lacking=(name,)))
    assert lacking(fallback(language_module, repo)) == {name}


def test_check_4_every_missing_name_is_listed(language_module, make_repo):
    missing = ("submit", "settled", "rate_hz", "active_name")
    repo = mover_repo(make_repo, twin=twin_source(lacking=missing))
    assert lacking(fallback(language_module, repo)) == set(missing)


def test_check_4_every_spelling_of_an_assignment_in_init_is_read(language_module, make_repo):
    reference = (
        "CALLS = []\n\n\n"
        "class Mover:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        CALLS.append((args, kwargs))\n"
        "        self.goal, self.tolerance = None, 0.01\n"
        "        self.elapsed_s: float = 0.0\n\n"
        "    def tick(self, state, dt):\n"
        "        return state\n"
    )
    twin = twin_source(lacking=tuple(name for name in MOVER_NAMES if name != "tick"))
    repo = make_repo(
        {"reference": reference, "twin": twin},
        rows=[MOVER_ROW],
        tests={"tests/test_cpp_parity.py": MOVER_PARITY},
    )
    assert lacking(fallback(language_module, repo)) == {"goal", "tolerance", "elapsed_s"}


def test_check_4_the_twin_has_a_name_by_init_property_or_inheritance_too(
    language_module, make_repo
):
    adapter = (
        '"""What every ctypes adapter of this throwaway package shares."""\n\n\n'
        "class Adapter:\n"
        "    def __init__(self):\n"
        "        self.rate_hz = 500.0\n\n"
        "    def describe(self):\n"
        "        return type(self).__name__\n\n"
        "    @property\n"
        "    def settled(self):\n"
        "        return True\n"
    )
    twin = (
        "from PKG.adapter import Adapter\n\n"
        "CALLS = []\n\n\n"
        "class MoverCpp(Adapter):\n"
        '    kind = "mover"\n\n'
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__()\n"
        "        CALLS.append((args, kwargs))\n"
        '        self.active_name = "idle"\n\n'
        "    def tick(self, state, dt):\n"
        "        return state\n\n"
        "    def submit(self, trajectory):\n"
        "        return trajectory\n\n"
        "    @property\n"
        "    def time_remaining_s(self):\n"
        "        return 0.0\n"
    )
    repo = make_repo(
        {"core": CORE, "reference": REFERENCE, "adapter": adapter, "twin": twin},
        rows=[MOVER_ROW],
        tests={"tests/test_cpp_parity.py": MOVER_PARITY},
    )
    reference = repo.module("reference")
    built = language_module.Language("cpp", strict=True).build("jtc", reference.Mover)
    assert type(built) is repo.module("twin").MoverCpp


def test_check_4_needs_as_a_tuple_narrows_the_check_to_exactly_those_names(
    language_module, make_repo
):
    twin_source_text = twin_source(lacking=("submit", "active_name", "describe", "kind"))
    repo = mover_repo(make_repo, twin=twin_source_text)
    reference, twin = repo.module("reference"), repo.module("twin")
    Language = language_module.Language

    whole_outside = Language("cpp").choose("jtc", reference.Mover)
    assert lacking(whole_outside.why) == {"submit", "active_name", "describe", "kind"}

    built = Language("cpp", strict=True).build("jtc", reference.Mover, START, needs=("tick",))
    assert type(built) is twin.MoverCpp
    assert twin.CALLS == [((START,), {})], "needs= is for the line, not for the constructor"

    narrowed = Language("cpp").choose("jtc", reference.Mover, needs=("tick", "submit"))
    assert narrowed.language == "python" and lacking(narrowed.why) == {"submit"}


def test_check_4_needs_as_a_protocol_narrows_the_check_to_its_members(language_module, make_repo):
    twin_source_text = twin_source(lacking=("submit", "active_name", "describe", "kind"))
    repo = make_repo(
        {"core": CORE, "reference": REFERENCE, "twin": twin_source_text, "needs": NEEDS},
        rows=[MOVER_ROW],
        tests={"tests/test_cpp_parity.py": MOVER_PARITY},
    )
    reference, twin, needs = repo.module("reference"), repo.module("twin"), repo.module("needs")

    # Submits has a method and an annotated member the twin lacks; `describe` and `kind` are
    # missing too, but the slot does not need them
    why = fallback(language_module, repo, needs=needs.Submits)
    assert lacking(why) == {"submit", "active_name"}

    strict = language_module.Language("cpp", strict=True)
    built = strict.build("jtc", reference.Mover, needs=needs.Ticks)
    assert type(built) is twin.MoverCpp


def test_check_4_a_function_twin_has_the_same_parameter_names(language_module, make_repo):
    renamed = {"planner_cpp": planner_cpp_source("start, target, limits=None")}
    repo = stack_repo(make_repo, modules=renamed)
    planner, planner_cpp = repo.module("planner"), repo.module("planner_cpp")
    Language = language_module.Language

    language = Language("cpp")
    choice = language.choose("path_planner", planner.plan)
    assert (choice.asked, choice.language) == ("cpp", "python")
    assert choice.target == repo.target("planner:plan") and choice.load() is planner.plan
    assert "goal" in choice.why, "the why names the parameter the C++ side lacks"
    with pytest.raises(language_module.NoImplementation) as refusal:
        Language("cpp", strict=True).choose("path_planner", planner.plan)
    assert "path_planner" in str(refusal.value) and choice.why in str(refusal.value)
    assert planner.CALLS == [] and planner_cpp.CALLS == []


# --------------------------------------------------------------------------------------------
# Check 5: the package's own cpp_available says C++ can run here, for these arguments
# --------------------------------------------------------------------------------------------

AVAILABLE_ROW = {**MOVER_ROW, "cpp_available": "PKG.twin:cpp_available"}


def test_check_5_cpp_available_gets_the_build_arguments_and_is_asked_once(
    language_module, make_repo
):
    repo = mover_repo(make_repo, rows=[AVAILABLE_ROW])
    reference, twin = repo.module("reference"), repo.module("twin")

    language = language_module.Language("cpp")
    built = language.build("jtc", reference.Mover, START, 7, speed=0.25, needs=("tick",))
    assert type(built) is twin.MoverCpp
    assert twin.ASKED == [((START, 7), {"speed": 0.25})]
    assert twin.CALLS == [((START, 7), {"speed": 0.25})]

    language.rows()
    language.report()
    assert len(twin.ASKED) == 1, "the choice is made once: the record never asks again"

    language.choose("spare", reference.Mover)  # choose with no arguments: asked with none
    assert twin.ASKED[1:] == [((), {})]
    language.choose("third", reference.Mover, args=(1, 2), kwargs={"gain": 3})
    assert twin.ASKED[2:] == [((1, 2), {"gain": 3})]
    assert len(twin.CALLS) == 1


def test_check_5_the_sentence_cpp_available_returns_is_the_why(language_module, make_repo):
    reason = "libmover is not built on this box: run make -C cpp"
    repo = mover_repo(make_repo, twin=twin_source(reason=reason), rows=[AVAILABLE_ROW])
    assert fallback(language_module, repo) == reason
    assert repo.module("twin").ASKED[0] == ((START,), {"speed": 0.25})


def test_the_first_failing_check_is_the_why(language_module, make_repo):
    reason = "no C++ compiler on this box"
    lacks_and_unavailable = twin_source(lacking=("submit",), reason=reason)
    Language = language_module.Language

    def why(repo: Repo) -> str:
        return Language("cpp").choose("jtc", repo.module("reference").Mover).why

    # parity (3) fails before the outside (4) and before availability (5)
    no_parity = mover_repo(make_repo, twin=lacks_and_unavailable, rows=[AVAILABLE_ROW], tests={})
    first = why(no_parity)
    assert says_parity(first, MOVER_ROW["parity"])
    assert not first.startswith(LACKS) and first != reason
    # the outside (4) fails before availability (5)
    lacks = mover_repo(make_repo, twin=lacks_and_unavailable, rows=[AVAILABLE_ROW])
    assert why(lacks) == LACKS + "submit"
    # availability (5) is the last thing asked
    unavailable = mover_repo(make_repo, twin=twin_source(reason=reason), rows=[AVAILABLE_ROW])
    assert why(unavailable) == reason


# --------------------------------------------------------------------------------------------
# The resolver never catches an exception to fall back
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("strict", [False, True], ids=["mixed", "strict"])
def test_a_chosen_cpp_constructor_that_raises_is_not_caught(language_module, make_repo, strict):
    boom = "libmover refused these joint limits"
    repo = mover_repo(make_repo, twin=twin_source(constructor_raises=boom))
    reference, twin = repo.module("reference"), repo.module("twin")

    language = language_module.Language("cpp", strict=strict)
    with pytest.raises(RuntimeError, match=boom):
        language.build("jtc", reference.Mover, START)
    assert reference.CALLS == [], "no fall back to the Python reference"
    assert twin.CALLS == [((START,), {})]
    assert [(row["slot"], row["ran"]) for row in language.rows()] == [("jtc", "cpp")]


def test_a_cpp_available_that_raises_is_not_caught(language_module, make_repo):
    boom = "the compiler crashed"
    repo = mover_repo(make_repo, twin=twin_source(available_raises=boom), rows=[AVAILABLE_ROW])
    reference, twin = repo.module("reference"), repo.module("twin")
    with pytest.raises(RuntimeError, match=boom):
        language_module.Language("cpp").build("jtc", reference.Mover, START)
    assert reference.CALLS == [] and twin.CALLS == []


def test_a_twin_module_that_cannot_be_imported_is_not_caught(language_module, make_repo):
    boom = "libmover.so: cannot open shared object file"
    repo = mover_repo(make_repo, twin=twin_source(import_raises=boom))
    reference = repo.module("reference")
    with pytest.raises(OSError, match="libmover.so"):
        language_module.Language("cpp").build("jtc", reference.Mover, START)
    assert reference.CALLS == [], "no fall back to the Python reference"


# --------------------------------------------------------------------------------------------
# Strict
# --------------------------------------------------------------------------------------------


def test_strict_names_the_part_the_reason_and_both_fixes(language_module, make_repo):
    repo = mover_repo(make_repo, twin=twin_source(lacking=("submit",)))
    reference, twin = repo.module("reference"), repo.module("twin")
    strict = language_module.Language("cpp", strict=True)
    reason = LACKS + "submit"

    for call in (strict.choose, strict.build):  # the slot's own call, whichever verb it uses
        with pytest.raises(language_module.NoImplementation) as refusal:
            call(SLOT, reference.Mover)
        message = str(refusal.value)
        assert SLOT in message and reason in message
        fixes = message.replace(reason, "")
        assert "python" in fixes, 'one fix: name the part "python" on the line'
        other = ("C++", "parity", "robot-sdk.toml")
        assert any(word in fixes for word in other), "the other fix: make the C++ side count"
    assert isinstance(refusal.value, LookupError)
    assert reference.CALLS == [] and twin.CALLS == []


def test_strict_lets_through_what_runs_as_asked(language_module, make_repo):
    repo = stack_repo(make_repo)
    reference, twin, ranker = repo.module("reference"), repo.module("twin"), repo.module("ranker")

    language = language_module.Language("cpp", strict=True, ranker="python")
    assert type(language.build("jtc", reference.Mover)) is twin.MoverCpp
    assert language.choose("ranker", ranker.rank).load() is ranker.rank  # no row, named python
    assert all(row["as_asked"] is True for row in language.rows())
    with pytest.raises(language_module.NoImplementation):
        language.choose("second_ranker", ranker.rank)  # no row, and the line asked for C++


# --------------------------------------------------------------------------------------------
# What a run records: rows() and report()
# --------------------------------------------------------------------------------------------


def test_rows_are_json_and_carry_what_was_asked_what_ran_and_why(language_module, make_repo):
    repo = stack_repo(make_repo)
    reference, planner, ranker = (repo.module(n) for n in ("reference", "planner", "ranker"))

    language = language_module.Language("cpp", planner="python")
    language.build("jtc", reference.Mover, START)  # C++ counts
    language.choose("planner", planner.plan)  # the line says python for this part
    language.choose("ranker", ranker.rank)  # no row: falls back
    rows = language.rows()

    assert json.loads(json.dumps(rows)), "rows() goes to languages.json as it is"
    assert len(rows) == 3
    for row in rows:
        assert RECORD_KEYS <= set(row)
        assert all(isinstance(row[key], str) for key in ("slot", "asked", "ran", "target", "why"))
        assert row["asked"] in ("python", "cpp") and row["ran"] in ("python", "cpp")
        assert row["why"].strip() and "\n" not in row["why"]
        assert isinstance(row["parity"], list)
        assert all(isinstance(name, str) for name in row["parity"])
        assert row["as_asked"] is (row["ran"] == row["asked"])

    record = by_slot(rows)
    jtc, plan, rank = record["jtc"], record["planner"], record["ranker"]
    assert (jtc["asked"], jtc["ran"], jtc["target"]) == ("cpp", "cpp", repo.target("twin:MoverCpp"))
    assert [Path(name).name for name in jtc["parity"]] == ["test_cpp_parity.py"]
    parity = (repo.root / "tests" / "test_cpp_parity.py").read_bytes()
    assert hashlib.sha256(parity).hexdigest() in json.dumps(jtc["parity_sha256"])

    assert (plan["asked"], plan["ran"], plan["as_asked"]) == ("python", "python", True)
    assert plan["target"] == repo.target("planner:plan")
    assert plan["why"] == 'planner="python" on the line'

    assert (rank["asked"], rank["ran"], rank["as_asked"]) == ("cpp", "python", False)
    assert rank["target"] == repo.target("ranker:rank")
    assert rank["why"].startswith("no C++ implementation declared in ")


def test_the_first_report_line_counts_the_parts_that_ran_cpp(language_module, make_repo):
    repo = stack_repo(make_repo)
    reference, planner, ranker = (repo.module(n) for n in ("reference", "planner", "ranker"))
    Language = language_module.Language

    language = Language.of({"*": "cpp", "planner": "python"})
    language.build("jtc", reference.Mover)
    language.choose("planner", planner.plan)
    language.choose("ranker", ranker.rank)
    report = language.report()
    assert isinstance(report, str)
    lines = report.splitlines()
    assert lines[0] == "language: asked cpp; 1 of 3 parts ran C++"
    for row in language.rows():  # the printed table: one line per part, with its why
        assert any(
            row["slot"] in line and row["asked"] in line and row["ran"] in line
            for line in lines[1:]
        ), row
        assert row["why"] in report

    everything = Language("cpp")
    everything.build("jtc", reference.Mover)
    everything.choose("planner", planner.plan)
    assert everything.report().splitlines()[0] == "language: asked cpp; 2 of 2 parts ran C++"

    nothing = Language("python")
    nothing.build("jtc", reference.Mover)
    nothing.choose("planner", planner.plan)
    assert nothing.report().splitlines()[0] == "language: asked python; 0 of 2 parts ran C++"


def test_with_a_table_every_field_is_a_row_offered_to_the_line_or_not(
    language_module, make_repo, tmp_path
):
    repo = stack_repo(make_repo)
    reference, planner, factory = (repo.module(n) for n in ("reference", "planner", "factory"))

    language = language_module.Language("cpp", planner="python")
    wiring = wiring_of(
        jtc=language.build("jtc", reference.Mover, START),
        tree=language.build("tree", factory.tree_controller, "repo", "PickLoop"),
        planner=language.choose("planner", planner.plan).load(),
        hw=object(),  # bound directly on the table: never offered to the line
        camera=object(),
        events=[],
    )
    language.choose("spare_jtc", reference.Mover)  # chosen through the line, no field: still a part

    rows = language.rows(wiring)
    record = by_slot(rows)
    assert set(record) == {"jtc", "tree", "planner", "hw", "camera", "events", "spare_jtc"}
    for slot in ("hw", "camera", "events"):
        row = record[slot]
        assert RECORD_KEYS <= set(row)
        assert (row["asked"], row["ran"], row["as_asked"]) == ("cpp", "python", False)
        assert "bound directly on the table" in row["why"]
    assert [record[slot]["ran"] for slot in ("jtc", "tree", "planner", "spare_jtc")] == [
        "cpp",
        "cpp",
        "python",
        "cpp",
    ]

    report = language.report(wiring)
    assert report.splitlines()[0] == "language: asked cpp; 3 of 7 parts ran C++"
    assert all(slot in report for slot in record)

    out = tmp_path / "languages.json"  # the separate file a run writes, as the contract spells it
    out.write_text(json.dumps(language.rows(wiring), indent=1))
    assert by_slot(json.loads(out.read_text())).keys() == record.keys()


def test_strict_refuses_a_field_never_offered_unless_the_line_names_it_python(
    language_module, make_repo
):
    repo = mover_repo(make_repo)
    reference = repo.module("reference")
    Language, NoImplementation = language_module.Language, language_module.NoImplementation

    language = Language("cpp", strict=True, hw="python")
    wiring = wiring_of(jtc=language.build("jtc", reference.Mover), hw=object(), camera=object())
    for record in (language.rows, language.report):
        with pytest.raises(NoImplementation) as refusal:
            record(wiring)
        assert "camera" in str(refusal.value) and "python" in str(refusal.value)

    language = Language("cpp", strict=True, hw="python", camera="python")
    wiring = wiring_of(jtc=language.build("jtc", reference.Mover), hw=object(), camera=object())
    record = by_slot(language.rows(wiring))
    assert set(record) == {"jtc", "hw", "camera"}
    for slot in ("hw", "camera"):
        row = record[slot]
        assert (row["asked"], row["ran"], row["as_asked"]) == ("python", "python", True)
    assert all(row["as_asked"] is True for row in record.values())
    assert language.report(wiring).splitlines()[0].endswith("; 1 of 3 parts ran C++")


def test_a_key_on_the_line_that_names_no_part_is_refused_listing_the_real_parts(
    language_module, make_repo
):
    repo = stack_repo(make_repo)
    reference, planner = repo.module("reference"), repo.module("planner")
    Language = language_module.Language

    language = Language("cpp", jct="python")  # a typo of jtc; construction and choosing accept it
    language.build("jtc", reference.Mover)
    language.choose("planner", planner.plan)
    for record in (language.rows, language.report):
        with pytest.raises(ValueError) as refusal:
            record()
        message = str(refusal.value)
        assert "jct" in message and "jtc" in message and "planner" in message

    language = Language("cpp", camra="python")  # with a table, its fields are real parts too
    wiring = wiring_of(jtc=language.build("jtc", reference.Mover), camera=object())
    for record in (language.rows, language.report):
        with pytest.raises(ValueError) as refusal:
            record(wiring)
        message = str(refusal.value)
        assert "camra" in message and "camera" in message and "jtc" in message


def test_a_key_that_named_a_part_is_never_called_a_typo(language_module, make_repo):
    repo = mover_repo(make_repo)
    reference = repo.module("reference")
    Language = language_module.Language

    # "*" is the default and "arm" is the ancestor that decided arm.io: both named a part
    language = Language.of({"*": "cpp", "arm": "python"})
    language.choose("arm.io", reference.Mover)
    language.choose("base", reference.Mover)
    record = by_slot(language.rows())
    assert (record["arm.io"]["asked"], record["base"]["asked"]) == ("python", "cpp")
    assert language.report().splitlines()[0] == "language: asked cpp; 1 of 2 parts ran C++"

    # a key that names a field of the table, bound directly, is a part too
    language = Language("cpp", hw="python")
    wiring = wiring_of(jtc=language.build("jtc", reference.Mover), hw=object())
    assert by_slot(language.rows(wiring))["hw"]["asked"] == "python"


def test_a_far_process_builds_exactly_the_target_it_is_handed(language_module, make_repo):
    # The launcher chooses and passes Choice.target; the far side loads that and never resolves
    # again. Here a second resolution would say python: this checkout has no parity file.
    repo = stack_repo(make_repo, without=["tests/test_cpp_parity.py"])
    twin, factory = repo.module("twin"), repo.module("factory")
    Choice = language_module.Choice

    handed = Choice("jtc", "cpp", "cpp", repo.target("twin:MoverCpp"), "chosen by the launcher")
    assert handed.load() is twin.MoverCpp

    arguments = {"engine": "cpp"}
    target = repo.target("factory:tree_controller")
    handed = Choice("tree", "cpp", "cpp", target, "chosen by the launcher", (), arguments)
    loaded = handed.load()
    assert isinstance(loaded, functools.partial) and loaded.func is factory.tree_controller
    assert loaded("repo", "PickLoop")["engine"] == "cpp"


# --------------------------------------------------------------------------------------------
# problems(package) and find(python, language)
# --------------------------------------------------------------------------------------------


def test_problems_lists_every_row_that_does_not_count_with_its_why(language_module, make_repo):
    renamed = {"planner_cpp": planner_cpp_source("start, target, limits=None")}
    repo = stack_repo(make_repo, modules=renamed, without=["tests/test_cpp_tree_conformance.py"])
    find = language_module.find

    found = language_module.problems(repo.name)
    assert isinstance(found, list) and all(isinstance(line, str) for line in found)
    assert len(found) == 2, found  # the Mover row counts and is not listed
    plan_why = find(repo.target("planner:plan"))["why"]
    tree_why = find(repo.target("factory:tree_controller"))["why"]
    assert plan_why and tree_why and plan_why != tree_why
    (plan_line,) = [line for line in found if plan_why in line]
    (tree_line,) = [line for line in found if tree_why in line]
    assert "plan" in plan_line and "tree_controller" in tree_line
    assert not any("Mover" in line for line in found)


def test_problems_is_empty_when_every_row_counts_or_there_are_none(language_module, make_repo):
    assert language_module.problems(stack_repo(make_repo).name) == []
    assert language_module.problems(mover_repo(make_repo, rows=[]).name) == []


def test_find_is_none_when_no_row_exists(language_module, make_repo):
    repo = stack_repo(make_repo)
    assert language_module.find(repo.target("ranker:rank")) is None
    assert language_module.find(repo.target("ranker:rank"), "cpp") is None
    no_manifest = mover_repo(make_repo, manifest=False)
    assert language_module.find(no_manifest.target("reference:Mover")) is None


def test_find_gives_the_full_dict_for_a_row_that_counts(language_module, make_repo):
    repo = stack_repo(make_repo)
    keys = {"python", "language", "target", "arguments", "parity", "why"}

    python = repo.target("reference:Mover")
    found = language_module.find(python)
    assert type(found) is dict and set(found) == keys
    assert json.dumps(found), "a plain dict: it crosses to like_keras as data"
    assert (found["python"], found["language"]) == (python, "cpp")
    assert found["target"] == repo.target("twin:MoverCpp")
    assert found["arguments"] == {}
    assert [Path(name).name for name in found["parity"]] == ["test_cpp_parity.py"]
    assert isinstance(found["why"], str)
    assert language_module.find(python, "cpp") == found

    factory = repo.target("factory:tree_controller")
    found = language_module.find(factory)
    assert set(found) == keys
    assert (found["python"], found["language"], found["target"]) == (factory, "cpp", factory)
    assert found["arguments"] == {"engine": "cpp", "engine_clock_timeout": True}
    assert [Path(name).name for name in found["parity"]] == ["test_cpp_tree_conformance.py"]


def test_find_gives_an_empty_target_and_the_why_for_a_row_that_does_not_count(
    language_module, make_repo
):
    repo = mover_repo(make_repo, twin=twin_source(lacking=("submit",)))
    python = repo.target("reference:Mover")
    found = language_module.find(python)
    assert type(found) is dict
    assert set(found) == {"python", "language", "target", "arguments", "parity", "why"}
    assert (found["python"], found["language"], found["target"]) == (python, "cpp", "")
    assert found["why"] == LACKS + "submit"


# --------------------------------------------------------------------------------------------
# The real repositories on this machine: shape only, never content
# --------------------------------------------------------------------------------------------


def test_problems_reads_this_repositorys_own_robot_sdk_toml(language_module):
    found = language_module.problems("robot_msgs")
    assert isinstance(found, list) and all(isinstance(line, str) for line in found)


def test_problems_reads_the_real_robot_controllers_checkout(language_module, monkeypatch):
    before = set(sys.modules)
    if importlib.util.find_spec("robot_controllers") is None:
        checkouts = [path for path in REAL_CHECKOUTS if (path / "robot-sdk.toml").is_file()]
        if not checkouts:
            # WHY a skip here and nowhere else: this one test reads a sibling checkout that only
            # exists on a development machine. The fixture has imported the module by now, so
            # the skip cannot hide a missing module.
            pytest.skip("no robot_controllers source checkout on this machine")
        monkeypatch.syspath_prepend(str(checkouts[0] / "src"))
    try:
        found = language_module.problems("robot_controllers")
    finally:
        for loaded in set(sys.modules) - before:
            if loaded.partition(".")[0] == "robot_controllers":
                del sys.modules[loaded]
    assert isinstance(found, list) and all(isinstance(line, str) for line in found)
