"""Hostile tests for `robot_msgs.language`: every way found to make the language record lie.

Round 1, lens "MAKE IT LIE". The contract is LANGUAGE_AXIS_SPEC.md (the language line, frozen
2026-12-02); the ruler is tests/test_language.py. This file was written by someone who did not
write the module. It never edits the module or the ruler.

A lie is one of:
  - a part runs Python while its row says `ran: cpp`;
  - a part runs C++ while its row says `ran: python`;
  - C++ counts although no parity test really names both sides;
  - a gate (`problems`, `find`) says a row counts when it cannot.

Each test is headed DEFECT (it fails on the module as committed at 437c077 and names the contract
clause it breaks) or HELD (an attack the module survived; it passes and stays as a guard).

Round 2 (same lens, a second attacker, the module as committed at a51cc49) starts at the
"ROUND 2" banner: its tests are named test_r2_defect_*, test_r2_gap_* and test_r2_held_*.

Run:
    PYTHONPATH=src python -m pytest tests/test_language_hostile.py -q -p no:cacheprovider
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import importlib.machinery
import json
import subprocess
import sys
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
        self.rate_hz = 500.0

    def describe(self):
        return type(self).__name__
'''

REFERENCE = '''\
"""The Python reference."""
from PKG.core import Controller

CALLS = []


class Mover(Controller):
    kind = "mover"

    def __init__(self, *args, **kwargs):
        super().__init__()
        CALLS.append((args, kwargs))
        self.active_name = "idle"

    def tick(self, state, dt):
        return ("python", state, dt)
'''

# The twin has every public name of the reference: kind, tick, active_name, describe, rate_hz.
TWIN = '''\
"""The C++ twin. Plain Python here, standing in for a ctypes adapter."""

CALLS = []
ASKED = []


def cpp_available(*args, **kwargs):
    ASKED.append((args, kwargs))
    return AVAILABLE


class MoverCpp:
    kind = "mover"

    def __init__(self, *args, **kwargs):
        CALLS.append((args, kwargs))
        self.rate_hz = 500.0
        self.active_name = "idle"

    def tick(self, state, dt):
        return ("cpp", state, dt)

    def describe(self):
        return type(self).__name__
'''

PARITY = '''\
from PKG.reference import Mover
from PKG.twin import MoverCpp


def test_cpp_matches_python_line_for_line():
    assert MoverCpp().tick(1, 2)[1:] == Mover().tick(1, 2)[1:]
'''

ROW = {
    "python": "PKG.reference:Mover",
    "cpp": "PKG.twin:MoverCpp",
    "parity": "tests/test_cpp_parity*.py",
}

FACTORY = '''\
"""A part whose own factory takes the language (as robot_bt's tree_controller does)."""

CALLS = []
ASKED = []
UNTICKABLE = "the C++ engine cannot tick Untickable: its leaves are Python"


def tree_controller(repo, tree, *, engine="python", robot=None):
    CALLS.append({"repo": repo, "tree": tree, "engine": engine, "robot": robot})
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
    "cpp_arguments": {"engine": "cpp"},
    "cpp_available": "PKG.factory:cpp_available",
    "parity": "tests/test_cpp_tree*.py",
}

PLANNER = '''\
def plan(start, goal):
    return ("python", start, goal)
'''

PLANNER_CPP = '''\
def plan_cpp(start, goal):
    return ("cpp", start, goal)
'''

PLAN_PARITY = '''\
from PKG.planner import plan
from PKG.planner_cpp import plan_cpp


def test_the_same_plan_from_both():
    assert plan_cpp(0, 1)[1:] == plan(0, 1)[1:]
'''

LACKS = "the C++ implementation lacks: "


def twin_source(available: object = "") -> str:
    return TWIN.replace("AVAILABLE", repr(available))


def toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)


def toml_rows(rows: Sequence[Mapping[str, object]]) -> str:
    text = 'schema = "robot-sdk-declaration/1"\n'
    for row in rows:
        keys = "".join(f"{key} = {toml_value(value)}\n" for key, value in row.items())
        text += f"\n[[implementations]]\n{keys}"
    return text


@dataclass(frozen=True)
class Repo:
    name: str  # the package's import name, unique per checkout
    root: Path  # the folder that holds robot-sdk.toml

    def target(self, tail: str) -> str:
        return f"{self.name}.{tail}"

    def module(self, name: str):
        return importlib.import_module(f"{self.name}.{name}")

    def write(self, relative: str, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.replace("PKG", self.name), encoding="utf-8")

    def rows(self, rows: Sequence[Mapping[str, object]]) -> None:
        self.write("robot-sdk.toml", toml_rows(rows))


@pytest.fixture
def language():
    return importlib.import_module("robot_msgs.language")


@pytest.fixture
def make_repo(tmp_path, monkeypatch):
    """Builds throwaway source checkouts (<root>/robot-sdk.toml, <root>/src/<package>/, tests/)."""
    made: list[str] = []

    def make(
        modules: Mapping[str, str],
        *,
        rows: Sequence[Mapping[str, object]] | None = (),
        tests: Mapping[str, str] | None = None,
        under: str = "",
    ) -> Repo:
        name = f"hostile_{uuid.uuid4().hex[:12]}"
        repo = Repo(name, tmp_path / under / name)
        repo.write(f"src/{name}/__init__.py", modules.get("__init__", '"""Throwaway."""\n'))
        for module, source in modules.items():
            if module != "__init__":
                repo.write(f"src/{name}/{module}.py", source)
        for relative, text in (tests or {}).items():
            repo.write(relative, text)
        if rows is not None:
            repo.rows(rows)
        monkeypatch.syspath_prepend(str(repo.root / "src"))
        made.append(name)
        return repo

    yield make
    for loaded in list(sys.modules):
        if loaded.partition(".")[0] in made:
            del sys.modules[loaded]


def mover_repo(make_repo, *, modules=None, rows=None, tests=None, **more) -> Repo:
    """One switchable part whose row counts as it stands: asking for C++ gets C++."""
    return make_repo(
        {"core": CORE, "reference": REFERENCE, "twin": twin_source(), **(modules or {})},
        rows=[ROW] if rows is None else rows,
        tests={"tests/test_cpp_parity.py": PARITY} if tests is None else tests,
        **more,
    )


def tree_repo(make_repo, *, rows=None) -> Repo:
    return make_repo(
        {"factory": FACTORY},
        rows=[TREE_ROW] if rows is None else rows,
        tests={"tests/test_cpp_tree.py": TREE_PARITY},
    )


def wiring_of(**parts: object):
    return dataclasses.make_dataclass("Wiring", list(parts))(**parts)


def real_test_functions_in(path: Path) -> list[str]:
    """What Python itself says the file's test functions are (the oracle for check 3)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]


def test_control_the_plain_checkouts_count(language, make_repo):
    """HELD (control): with no attack, both kinds of row count. Every test below changes one
    thing from here, so a red test is the attack and not a broken fixture."""
    repo = mover_repo(make_repo)
    built = language.Language("cpp", strict=True).build("jtc", repo.module("reference").Mover)
    assert type(built) is repo.module("twin").MoverCpp
    trees = tree_repo(make_repo)
    tree = language.Language("cpp", strict=True).build(
        "tree", trees.module("factory").tree_controller, "repo", "PickLoop"
    )
    assert tree["engine"] == "cpp"
    assert language.problems(repo.name) == [] and language.problems(trees.name) == []


# --------------------------------------------------------------------------------------------
# A part runs Python while the record says cpp
# --------------------------------------------------------------------------------------------


def test_defect_a_build_keyword_silently_overrides_cpp_arguments(language, make_repo):
    """DEFECT. Contract 2 and 5: `Choice.language` / the row's `ran` is what actually runs.

    robot_bt's own docstring spells the call `tree_controller(folder, "PickOne",
    engine="python")`. A cell that keeps that keyword when it moves the call onto the line gets,
    with LANGUAGE = "cpp", a functools.partial(engine="cpp") whose keyword the call overrides:
    the Python engine runs, and the record, the report line and strict all say C++ ran."""
    repo = tree_repo(make_repo)
    factory = repo.module("factory")
    line = language.Language("cpp", strict=True)
    try:
        tree = line.build("tree", factory.tree_controller, "repo", "PickLoop", engine="python")
    except (TypeError, ValueError, language.NoImplementation):
        return  # refusing the collision is honest
    (row,) = line.rows()
    assert tree["engine"] == "python", "what really ran"
    assert row["ran"] == "python", f"the record says C++ ran, the Python engine ran: {row}"


def test_defect_an_empty_cpp_arguments_table_counts_as_cpp(language, make_repo):
    """DEFECT. Contract 4 check 2 + contract 5: a row whose `cpp_arguments` is empty passes
    nothing to the Python factory, so the Python reference runs unchanged; the record says
    `ran: cpp`, the report says "1 of 1 parts ran C++" and strict lets it through."""
    row = {"python": "PKG.factory:tree_controller", "cpp_arguments": {}, "parity": "tests/*.py"}
    repo = tree_repo(make_repo, rows=[row])
    factory = repo.module("factory")
    line = language.Language("cpp", strict=True)
    try:
        tree = line.build("tree", factory.tree_controller, "repo", "PickLoop")
    except (ValueError, language.NoImplementation):
        return  # refusing the row is honest
    assert tree["engine"] == "python", "what really ran"
    (record,) = line.rows()
    assert record["ran"] == "python", f"the record says C++ ran, nothing C++ ran: {record}"
    assert line.report().splitlines()[0].endswith("0 of 1 parts ran C++")


ALIAS_TWIN = "from PKG.reference import Mover as MoverCpp\n"
ASSIGNED_TWIN = "from PKG.reference import Mover\n\nMoverCpp = Mover\n"
SAME_WORD_PARITY = PARITY.replace("from PKG.twin import MoverCpp\n", "MoverCpp = Mover\n")


@pytest.mark.parametrize(
    "spelling", ["the same string", "an import alias", "an assignment, with needs="]
)
def test_defect_a_row_whose_cpp_is_the_python_reference_counts_as_cpp(
    language, make_repo, spelling
):
    """DEFECT. Contract 3 (`cpp`: a ctypes adapter class or function) + contract 5/7 ("a
    whole-run comparison in which zero parts ran C++ is a failure, not a pass"): a row whose
    `cpp` is the reference itself makes the Python class count as the C++ side. Python is then
    compared with Python, and the record says C++ ran."""
    if spelling == "the same string":
        repo = mover_repo(
            make_repo,
            rows=[{**ROW, "cpp": ROW["python"]}],
            tests={"tests/test_cpp_parity.py": SAME_WORD_PARITY},
        )
        extra = {}
    elif spelling == "an import alias":
        repo, extra = mover_repo(make_repo, modules={"twin": ALIAS_TWIN}), {}
    else:
        repo = mover_repo(make_repo, modules={"twin": ASSIGNED_TWIN})
        extra = {"needs": ("tick",)}
    reference = repo.module("reference")
    line = language.Language("cpp", strict=True)
    try:
        built = line.build("jtc", reference.Mover, **extra)
    except (ValueError, language.NoImplementation):
        return  # refusing the row is honest
    assert type(built) is reference.Mover, "what really ran"
    (row,) = line.rows()
    assert row["ran"] == "python", f"the record says C++ ran, the reference ran: {row}"


def test_defect_a_frozen_choice_can_be_rewritten_through_its_arguments(language, make_repo):
    """DEFECT (low). Contract 2: `@dataclass(frozen=True) class Choice`, `arguments: Mapping`;
    contract 4: "The choice is made once". The arguments are handed out as the record's own
    dict, so a launcher that tidies the keyword arguments it was handed rewrites the record
    and what load() builds, while `ran` keeps saying cpp."""
    repo = tree_repo(make_repo)
    factory = repo.module("factory")
    line = language.Language("cpp")
    choice = line.choose("tree", factory.tree_controller, args=("repo", "PickLoop"))
    before = json.dumps(line.rows())
    try:
        choice.arguments["engine"] = "python"
    except TypeError:
        pass  # a read-only mapping: frozen all the way down
    assert json.dumps(line.rows()) == before, "the record changed after the choice was made"
    assert choice.load()("repo", "PickLoop")["engine"] == "cpp"


# --------------------------------------------------------------------------------------------
# One part, two answers; a part that runs C++ while the record says python
# --------------------------------------------------------------------------------------------


def test_defect_a_part_chosen_twice_with_different_answers_keeps_only_the_last(
    language, make_repo
):
    """DEFECT. Contract 4: "The choice is made once, before the first tick. Nothing switches
    language during a run"; contract 3 refuses last-wins for two rows of one part. Two builds
    under one part with different answers leave one row, the last: a C++ part is running while
    the record says the part ran Python (and the other way round in the other order)."""
    repo = tree_repo(make_repo)
    factory = repo.module("factory")
    line = language.Language("cpp")
    first = line.build("tree", factory.tree_controller, "repo", "PickLoop")
    assert first["engine"] == "cpp"
    try:
        second = line.build("tree", factory.tree_controller, "repo", "Untickable")
    except ValueError:
        return  # refusing a second, different answer for one part is honest
    assert second["engine"] == "python"
    ran = sorted(row["ran"] for row in line.rows() if row["part"] == "tree")
    assert ran == ["cpp", "python"], f"a C++ tree is running, the record says only: {ran}"


def test_held_a_part_chosen_twice_with_the_same_answer_is_one_row(language, make_repo):
    """HELD. Choosing a part again with the same answer (a cell that is reset) keeps one row."""
    repo = tree_repo(make_repo)
    factory = repo.module("factory")
    line = language.Language("cpp")
    for _ in range(2):
        assert line.build("tree", factory.tree_controller, "repo", "PickLoop")["engine"] == "cpp"
    (row,) = line.rows()
    assert (row["part"], row["ran"]) == ("tree", "cpp")
    assert line.report().splitlines()[0] == "language: asked cpp; 1 of 1 parts ran C++"


def test_defect_a_field_built_through_the_line_under_another_name_is_recorded_as_python(
    language, make_repo
):
    """DEFECT. Contract 2, rows(table): "every field that was NOT chosen through this object is
    listed too". A field whose value this very object built (part "jtc", field "left_jtc") is
    listed as "never offered to the line", `ran: python`, with the C++ twin as its target. In
    strict mode the same table is refused with "it runs Python where cpp was asked"."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    line = language.Language("cpp")
    wiring = wiring_of(left_jtc=line.build("jtc", reference.Mover))
    assert type(wiring.left_jtc) is twin.MoverCpp, "what really runs"
    try:
        rows = line.rows(wiring)
    except ValueError:
        return  # refusing a table whose field and part names differ is honest
    lying = [
        row
        for row in rows
        if row["target"] == repo.target("twin:MoverCpp") and row["ran"] == "python"
    ]
    assert not lying, f"a row says the C++ twin ran Python: {lying}"


def test_defect_a_line_made_by_of_from_a_line_forgets_what_that_line_chose(language, make_repo):
    """DEFECT (the builder's own ruling on `of`; the integrator rules). Contract 4: "The choice
    is made once"; contract 5: `ran` is what ran. `Language.of(line, strict=...)` with another
    strict than the line's gives a line with no record. A runner whose own keyword defaults to
    strict=False and normalises with `Language.of(language, strict=strict)` then reports every
    part the first line built in C++ as "bound directly on the table", `ran: python`. The
    mirror (a mixed line passed with strict=True) refuses the same table with "it runs Python
    where cpp was asked"."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    line = language.Language("cpp", strict=True)
    wiring = wiring_of(jtc=line.build("jtc", reference.Mover))
    assert type(wiring.jtc) is twin.MoverCpp, "what really runs"
    assert line.report(wiring).splitlines()[0] == "language: asked cpp; 1 of 1 parts ran C++"

    same_line = language.Language.of(line, strict=False)
    (row,) = same_line.rows(wiring)
    assert row["ran"] == "cpp", f"the same line, asked again, says the C++ twin ran Python: {row}"


def test_defect_one_reference_spelled_two_ways_gets_two_answers(language, make_repo):
    """DEFECT. Contract 2: `python` is "a class, a function, or "module:attribute"", three
    spellings of one reference; contract 4 check 1's why is "no C++ implementation declared in
    <repo>/robot-sdk.toml". A row that spells its `python` through the package's own re-export
    (PKG:Mover) is found when the reference is given as that string and not when it is given
    as the class (the key becomes PKG.reference:Mover): one part, two answers, the second with
    a why that is false (a C++ implementation is declared for it), and problems() is []."""
    repo = mover_repo(
        make_repo,
        modules={"__init__": "from PKG.reference import Mover\n"},
        rows=[{**ROW, "python": "PKG:Mover"}],
    )
    package = importlib.import_module(repo.name)
    assert package.Mover is repo.module("reference").Mover, "the oracle: one object"
    by_string = language.Language("cpp").choose("jtc", f"{repo.name}:Mover")
    by_class = language.Language("cpp").choose("jtc", package.Mover)
    assert by_string.load() is repo.module("twin").MoverCpp
    assert by_class.language == by_string.language or language.problems(repo.name), (
        f"as a string: {by_string.language}; as the class: {by_class.language} "
        f"({by_class.why}); problems(): []"
    )


# --------------------------------------------------------------------------------------------
# C++ counts with no parity test that really names both sides
# --------------------------------------------------------------------------------------------

HELPERS_WITH_AN_EXAMPLE = '''\
"""Helpers for the parity tests. A test file uses them like this:

def test_cpp_matches_python_line_for_line():
    assert log_of(MoverCpp) == log_of(Mover)
"""
from PKG.reference import Mover
from PKG.twin import MoverCpp

BOTH = (Mover, MoverCpp)


def log_of(kind):
    return [repr(kind().tick(1, 2)[1:])]
'''


def test_defect_a_def_test_line_inside_a_docstring_counts_as_a_parity_test(language, make_repo):
    """DEFECT. Contract 4 check 3: a file "holds at least one `def test_`"; "The gate proves the
    test exists". A helper file that the glob matches and whose only `def test_` is a line of
    its docstring holds no test function at all, and C++ counts on it."""
    helpers = "tests/test_cpp_parity_helpers.py"
    repo = mover_repo(make_repo, tests={helpers: HELPERS_WITH_AN_EXAMPLE})
    assert real_test_functions_in(repo.root / helpers) == [], "the oracle: no test function"
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python", f"C++ counts on a file with no test function: {choice}"
    assert language.problems(repo.name), "and problems() lists nothing"


NAMES_ONLY_IN_A_COMMENT = (
    "# TODO(parity): compare MoverCpp against Mover line for line. Not written yet.\n\n\n"
    "def test_placeholder():\n"
    "    assert True\n"
)


def test_defect_names_that_appear_only_in_a_comment_count_as_naming_both_sides(
    language, make_repo
):
    """DEFECT (a reading of check 3; the integrator rules). Contract 4 check 3: "The gate proves
    the test exists and names both". Here the only test is a placeholder and no code in the
    file names either side: the two words sit in a TODO comment. C++ counts.

    RULED (contract 9.1): a comment never names a side, so C++ must not count here. This test
    is the pin; tests/test_language_rulings.py holds the direct tests of the ruling."""
    repo = mover_repo(make_repo, tests={"tests/test_cpp_parity.py": NAMES_ONLY_IN_A_COMMENT})
    code = ast.parse((repo.root / "tests" / "test_cpp_parity.py").read_text())
    assert "Mover" not in ast.dump(code), "the oracle: no code in the file names either side"
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python", f"C++ counts on a placeholder test: {choice.why}"


def test_held_a_word_inside_an_identifier_does_not_name_a_cpp_arguments_value(
    language, make_repo
):
    """HELD. A cpp_arguments row's parity names every string value as a whole word: `cpp`
    inside test_cpp_tree or engine_cpp does not name the value "cpp"."""
    never_says_cpp = (
        "from PKG.factory import tree_controller\n\n\n"
        "def test_cpp_tree_engine_cpp():\n"
        '    assert tree_controller("repo", "Tree")\n'
    )
    repo = make_repo(
        {"factory": FACTORY}, rows=[TREE_ROW], tests={"tests/test_cpp_tree.py": never_says_cpp}
    )
    choice = language.Language("cpp").choose("tree", repo.module("factory").tree_controller)
    assert choice.language == "python" and "cpp" in choice.why
    assert repo.module("factory").ASKED == [], "check 3 fails before cpp_available is asked"


PYTHON_ONLY_TEST = '''\
from PKG.py_impl import Controller


def test_the_python_controller_ticks():
    assert Controller().tick(1) == 1
'''


def test_defect_two_sides_with_one_short_name_need_only_the_python_side_named(
    language, make_repo
):
    """DEFECT (a reading of check 3; the integrator rules). Contract 4 check 3: the file "names
    both sides as whole words (the short name of `python` and of `cpp`)". With the natural
    layout pkg.py_impl:Controller / pkg.cpp_impl:Controller the two short names are one word,
    so a test that only ever imports the Python class names "both" and C++ counts."""
    one_class = "class Controller:\n    def tick(self, state):\n        return state\n"
    row = {
        "python": "PKG.py_impl:Controller",
        "cpp": "PKG.cpp_impl:Controller",
        "parity": "tests/test_cpp_parity.py",
    }
    repo = make_repo(
        {"py_impl": one_class, "cpp_impl": one_class},
        rows=[row],
        tests={"tests/test_cpp_parity.py": PYTHON_ONLY_TEST},
    )
    assert "cpp_impl" not in (repo.root / "tests" / "test_cpp_parity.py").read_text()
    choice = language.Language("cpp").choose("jtc", repo.module("py_impl").Controller)
    assert choice.language == "python", f"C++ counts on a test of the Python side only: {choice}"


def test_held_a_commented_out_test_and_a_partial_word_do_not_count(language, make_repo):
    """HELD. A commented-out `def test_` is no test; MoverCppDriver and Mover_ name neither."""
    commented = PARITY.replace("def test_", "# def test_").replace("    assert", "#     assert")
    repo = mover_repo(make_repo, tests={"tests/test_cpp_parity.py": commented})
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python" and "def test_" in choice.why

    partial = (
        "MoverCppDriver = Mover_ = xMover = None\n\n\n"
        "def test_something():\n"
        "    assert MoverCppDriver is Mover_\n"
    )
    repo = mover_repo(make_repo, tests={"tests/test_cpp_parity.py": partial})
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python" and "Mover" in choice.why


def test_defect_a_checkout_folder_with_glob_characters_never_finds_its_parity_test(
    language, make_repo
):
    """DEFECT (low). Contract 3: `parity` is "a path or glob relative to the folder that holds
    robot-sdk.toml". The folder's own path is globbed too, so a checkout under a folder such
    as "cell [v2]" matches nothing: C++ never counts there and the why says no file matches,
    while the file exists."""
    repo = mover_repo(make_repo, under="cell [v2]")
    assert (repo.root / "tests" / "test_cpp_parity.py").is_file()
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "cpp", choice.why


# --------------------------------------------------------------------------------------------
# Check 4: the same outside
# --------------------------------------------------------------------------------------------

# Each reference inherits `describe` and `rate_hz` from Controller; the twin below lacks
# `describe`. With `from PKG.core import Controller` the module answers "lacks: describe".
UNREADABLE_BASES = {
    "a star import": REFERENCE.replace(
        "from PKG.core import Controller", "from PKG.core import *"
    ),
    "an import inside try": REFERENCE.replace(
        "from PKG.core import Controller\n",
        "try:\n    from PKG.core import Controller\nexcept ImportError:\n    Controller = object\n",
    ),
    "an assigned alias": REFERENCE.replace(
        "from PKG.core import Controller\n",
        "import PKG.core\n\nBase = PKG.core.Controller\n",
    ).replace("class Mover(Controller)", "class Mover(Base)"),
}
TWIN_WITHOUT_DESCRIBE = twin_source().replace(
    "    def describe(self):\n        return type(self).__name__\n", ""
)


@pytest.mark.parametrize("spelling", ["a plain import (control)", *UNREADABLE_BASES])
def test_defect_inherited_names_are_dropped_when_the_base_is_not_plainly_imported(
    language, make_repo, spelling
):
    """DEFECT. Contract 4 check 4: "the C++ side has every public name the Python side has ...
    including ... inherited public names". When the reference's base class cannot be followed
    through the import table (a star import, an import inside try, an alias), its names are
    dropped without a word, and a twin that lacks an inherited method counts as C++."""
    assert "def describe" not in TWIN_WITHOUT_DESCRIBE
    reference = UNREADABLE_BASES.get(spelling, REFERENCE)
    repo = mover_repo(make_repo, modules={"reference": reference, "twin": TWIN_WITHOUT_DESCRIBE})
    Mover, MoverCpp = repo.module("reference").Mover, repo.module("twin").MoverCpp
    assert hasattr(Mover(), "describe") and not hasattr(MoverCpp(), "describe"), "the oracle"
    choice = language.Language("cpp").choose("jtc", Mover)
    assert choice.language == "python", f"C++ counts, and the twin has no describe(): {choice}"
    assert "describe" in choice.why or "cannot be read" in choice.why


LOADS_IN_A_HELPER = REFERENCE.replace(
    '        self.active_name = "idle"\n',
    '        self.active_name = "idle"\n'
    "        self._load(args)\n\n"
    "    def _load(self, trajectory):\n"
    "        self.trajectory = trajectory\n",
)


def test_defect_a_public_attribute_assigned_in_a_helper_init_calls_is_not_seen(
    language, make_repo
):
    """DEFECT. Contract 4 check 4: "the C++ side has every public name the Python side has".
    Only assignments written inside `__init__` itself are read. The first real pair the
    contract names does it the other way: robot_controllers' _TrajectoryStreamer.__init__
    calls self._load(trajectory), and _load assigns the public `self.trajectory`
    (controllers/joint_trajectory.py lines 170 and 182). The module's own list of
    JointTrajectoryController's names has no `trajectory`, so a twin without it would count."""
    assert "self._load(args)" in LOADS_IN_A_HELPER
    repo = mover_repo(make_repo, modules={"reference": LOADS_IN_A_HELPER})
    Mover, MoverCpp = repo.module("reference").Mover, repo.module("twin").MoverCpp
    assert hasattr(Mover(), "trajectory") and not hasattr(MoverCpp(), "trajectory"), "the oracle"
    choice = language.Language("cpp").choose("jtc", Mover)
    assert choice.language == "python" and choice.why == LACKS + "trajectory", choice


def test_defect_a_bare_annotation_on_the_twin_counts_as_having_the_name(language, make_repo):
    """DEFECT. Contract 4 check 4: "the C++ side has every public name"; with `needs=` "the
    check is against exactly those names". A twin that only annotates `active_name: str` (as a
    Protocol does) has no such attribute on the class or on an instance: it passes the check
    and fails at the first read, after C++ was recorded."""
    twin = twin_source().replace('        self.active_name = "idle"\n', "").replace(
        '    kind = "mover"\n', '    kind = "mover"\n    active_name: str\n'
    )
    repo = mover_repo(make_repo, modules={"twin": twin})
    reference, MoverCpp = repo.module("reference"), repo.module("twin").MoverCpp
    assert not hasattr(MoverCpp, "active_name") and not hasattr(MoverCpp(), "active_name")
    choice = language.Language("cpp").choose(
        "jtc", reference.Mover, needs=("tick", "active_name")
    )
    assert choice.language == "python" and choice.why == LACKS + "active_name", choice


CALLABLE_PARTS = '''\
from typing import Protocol


class Plans(Protocol):
    def __call__(self, start, goal): ...


class Planner:
    def __call__(self, start, goal):
        return ("python", start, goal)


class PlannerCpp:
    def plan(self, start, goal):  # not callable: the part calls planner(start, goal)
        return ("cpp", start, goal)
'''


def test_defect_a_callable_protocol_as_needs_checks_nothing(language, make_repo):
    """DEFECT (low: it fails loudly at the first call). Contract 4 check 4: with `needs=` (a
    typing.Protocol) "the check is against exactly those names". A callable Protocol's one
    member is `__call__`; it is filtered out as private, so the check is against no name at
    all and a twin that cannot be called counts."""
    row = {
        "python": "PKG.parts:Planner",
        "cpp": "PKG.parts:PlannerCpp",
        "parity": "tests/test_cpp_plan.py",
    }
    parity = (
        "from PKG.parts import Planner, PlannerCpp\n\n\n"
        "def test_same():\n"
        "    assert PlannerCpp().plan(0, 1)[1:] == Planner()(0, 1)[1:]\n"
    )
    repo = make_repo(
        {"parts": CALLABLE_PARTS}, rows=[row], tests={"tests/test_cpp_plan.py": parity}
    )
    parts = repo.module("parts")
    assert callable(parts.Planner()) and not callable(parts.PlannerCpp()), "the oracle"
    choice = language.Language("cpp").choose("planner", parts.Planner, needs=parts.Plans)
    assert choice.language == "python" and "__call__" in choice.why, choice


COMPONENTS = '''\
class ArmIO:
    """Stands in for a like_keras Component class: the declared Python node."""

    def __init__(self, rate_hz=500.0):
        self.rate_hz = rate_hz

    def step(self, inputs):
        return inputs


class _Native:
    def __init__(self, library):
        self.library = library


def arm_io_native():
    """A zero-argument function returning a component, as lk.native(...) does."""
    return _Native("libarm_io.so")
'''


def test_defect_a_like_keras_row_whose_cpp_is_a_zero_argument_function_never_counts(
    language, make_repo
):
    """DEFECT. Contract 3 allows, for a like_keras block, `cpp` = "a Component class or a
    zero-argument function returning a component such as `lk.native(...)`". The module refuses
    every function twin of a class reference ("is a function but ... is a class"), so the row
    the contract names can never count: find() always answers target ""."""
    row = {
        "python": "PKG.nodes:ArmIO",
        "cpp": "PKG.nodes:arm_io_native",
        "parity": "tests/test_cpp_arm_io.py",
    }
    parity = (
        "from PKG.nodes import ArmIO, arm_io_native\n\n\n"
        "def test_same_ports():\n"
        "    assert arm_io_native() and ArmIO()\n"
    )
    repo = make_repo(
        {"nodes": COMPONENTS}, rows=[row], tests={"tests/test_cpp_arm_io.py": parity}
    )
    found = language.find(repo.target("nodes:ArmIO"))
    assert found["target"] == repo.target("nodes:arm_io_native"), found["why"]
    assert language.problems(repo.name) == []


# --------------------------------------------------------------------------------------------
# New Python work, where the contract says "this is the normal state"
# --------------------------------------------------------------------------------------------

SCRIPT = """\
import importlib.util
import sys

path, word = sys.argv[1:]
spec = importlib.util.spec_from_file_location("language_alone", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def plan(start, goal):  # new Python work, written in the script itself: no twin, no row
    return ("python", start, goal)


language = module.Language(word)
choice = language.choose("planner", plan)
assert choice.language == "python" and choice.load() is plan
print(language.report())
"""


def test_defect_a_function_defined_in_the_running_script_crashes_when_the_line_says_cpp(
    language, tmp_path
):
    """DEFECT. Contract 4 check 1: a part with no row runs Python with the why "no C++
    implementation declared ..."; "This is the normal state of new Python work". A function or
    class written in the script that is being run (`python cell.py`, the plain synchronous
    script the line is for) has `__main__.__spec__ is None`, and with LANGUAGE = "cpp" choose()
    dies with that ValueError instead of running Python. LANGUAGE = "python" works."""
    script = tmp_path / "cell.py"
    script.write_text(SCRIPT, encoding="utf-8")

    def run(word: str):
        command = [sys.executable, "-I", "-S", "-B", str(script), language.__file__, word]
        return subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)

    as_python = run("python")
    assert as_python.returncode == 0, as_python.stderr
    as_cpp = run("cpp")
    assert as_cpp.returncode == 0, as_cpp.stderr.strip().splitlines()[-1]
    assert as_cpp.stdout.splitlines()[0] == "language: asked cpp; 0 of 1 parts ran C++"


# --------------------------------------------------------------------------------------------
# Check 5 and the gates: problems() and find()
# --------------------------------------------------------------------------------------------


def test_defect_a_cpp_available_that_answers_false_makes_cpp_count(language, make_repo):
    """DEFECT. Contract 4 check 5: C++ counts when cpp_available(...) returns the empty string;
    else its sentence is the why. Any falsy answer is taken as the empty string: a function
    named cpp_available that answers False (the natural reading: C++ is not available) makes
    C++ count."""
    row = {**ROW, "cpp_available": "PKG.twin:cpp_available"}
    repo = mover_repo(make_repo, modules={"twin": twin_source(available=False)}, rows=[row])
    reference, twin = repo.module("reference"), repo.module("twin")
    try:
        choice = language.Language("cpp").choose("jtc", reference.Mover)
    except TypeError:
        return  # refusing an answer that is neither "" nor a sentence is honest
    assert twin.ASKED == [((), {})] and twin.cpp_available() is False
    assert choice.language == "python", f"cpp_available said False, and C++ counts: {choice.why}"


def test_defect_problems_passes_a_row_that_names_another_packages_part(language, make_repo):
    """DEFECT. Contract 2: `problems(package)` lists "every row of that package that does not
    count, with why"; contract 3: the reader finds the file "from the first name of `python`".
    A row in package A whose `python` is package B's part can never be chosen (B's own file is
    the one read), yet problems(A) answers [] for it: the gate is green on a dead row."""
    other = make_repo({"core": CORE, "reference": REFERENCE}, rows=[])
    row = {**ROW, "python": f"{other.name}.reference:Mover"}
    parity = PARITY.replace("PKG.reference", f"{other.name}.reference")
    repo = make_repo(
        {"twin": twin_source()}, rows=[row], tests={"tests/test_cpp_parity.py": parity}
    )
    Mover = other.module("reference").Mover
    choice = language.Language("cpp").choose("jtc", Mover)
    assert choice.language == "python" and other.root.name in choice.why, "B's own file decides"
    assert language.find(other.target("reference:Mover")) is None
    assert language.problems(repo.name), "problems() says every row of the package counts"


def test_held_two_packages_naming_one_python_the_parts_own_package_decides(language, make_repo):
    """HELD. Two files declare a twin for one part: the part's own package's row is used."""
    own = mover_repo(make_repo)
    row = {**ROW, "python": own.target("reference:Mover")}
    parity = PARITY.replace("PKG.reference", f"{own.name}.reference")
    intruder = make_repo(
        {"twin": twin_source()}, rows=[row], tests={"tests/test_cpp_parity.py": parity}
    )
    line = language.Language("cpp")
    built = line.build("jtc", own.module("reference").Mover)
    assert type(built) is own.module("twin").MoverCpp
    assert line.rows()[0]["target"] == own.target("twin:MoverCpp")
    assert intruder.module("twin").CALLS == []


# A stale row for a function part: (the row's cpp, the twin module as it is now, the parity file).
STALE_FUNCTION_ROWS = {
    "the module is gone": ("planer_cpp:plan_cpp", PLANNER_CPP, PLAN_PARITY),  # planer: a typo
    "the function is gone": (
        "planner_cpp:plan_cpp",
        PLANNER_CPP.replace("plan_cpp", "plan_native"),  # renamed; the row was not updated
        PLAN_PARITY.replace("import plan_cpp", "import plan_native as plan_cpp"),
    ),
}


@pytest.mark.parametrize("stale", list(STALE_FUNCTION_ROWS))
def test_defect_a_function_row_whose_twin_does_not_exist_passes_every_gate(
    language, make_repo, stale
):
    """DEFECT. Contract 2: `problems` lists every row that does not count; `find` answers
    target "" for one. Contract 4 check 4: "For a function: the same parameter names". When
    the twin of a function cannot be read the check passes ("a compiled function"), also when
    the twin simply does not exist: problems() is [], find() hands like_keras the target, and
    choose() records `ran: cpp` for a target that cannot be imported."""
    cpp, twin, parity = STALE_FUNCTION_ROWS[stale]
    row = {"python": "PKG.planner:plan", "cpp": f"PKG.{cpp}", "parity": "tests/test_cpp_plan.py"}
    repo = make_repo(
        {"planner": PLANNER, "planner_cpp": twin},
        rows=[row],
        tests={"tests/test_cpp_plan.py": parity},
    )
    with pytest.raises((ImportError, AttributeError)):  # the oracle: the target does not load
        language.Choice("planner", "cpp", "cpp", repo.target(cpp), "handed").load()
    try:
        found = language.find(repo.target("planner:plan"))
        problems = language.problems(repo.name)
    except (ImportError, AttributeError):
        return  # failing loudly on the missing twin is honest
    assert found["target"] == "" and problems, f"every gate is green: {found['why']}"


def test_held_a_cpp_available_that_raises_is_not_caught_anywhere(language, make_repo):
    """HELD. choose, build, find and problems all let a raising cpp_available through, and
    nothing is recorded or built."""
    boom = twin_source().replace("return ''", "raise RuntimeError('the compiler crashed')")
    assert "raise RuntimeError" in boom
    row = {**ROW, "cpp_available": "PKG.twin:cpp_available"}
    repo = mover_repo(make_repo, modules={"twin": boom}, rows=[row])
    reference, twin = repo.module("reference"), repo.module("twin")
    line = language.Language("cpp")
    for call in (
        lambda: line.choose("jtc", reference.Mover),
        lambda: line.build("jtc", reference.Mover),
        lambda: language.find(repo.target("reference:Mover")),
        lambda: language.problems(repo.name),
    ):
        with pytest.raises(RuntimeError, match="the compiler crashed"):
            call()
    assert line.rows() == [] and reference.CALLS == [] and twin.CALLS == []


def test_held_the_declarations_are_read_again_at_every_choice(language, make_repo):
    """HELD. Nothing is cached: a row, a parity file or a twin that changes on disk changes
    the next choice, and the choices already made keep the hash of the file they were made on."""
    repo = mover_repo(make_repo)
    Mover = repo.module("reference").Mover
    line = language.Language("cpp")
    assert line.choose("first", Mover).language == "cpp"
    made_on = line.rows()[0]["parity_sha256"]

    repo.write("tests/test_cpp_parity.py", PARITY.replace("MoverCpp", "Other"))
    assert line.choose("second", Mover).language == "python"  # parity no longer names the twin
    repo.write("tests/test_cpp_parity.py", PARITY + "\n# edited\n")
    assert line.choose("third", Mover).language == "cpp"
    repo.rows([])
    assert line.choose("fourth", Mover).language == "python"  # the row is gone
    assert language.find(repo.target("reference:Mover")) is None
    repo.rows([ROW, ROW])
    with pytest.raises(ValueError, match="robot-sdk.toml"):
        line.choose("fifth", Mover)

    record = {row["part"]: row for row in line.rows()}
    assert [record[part]["ran"] for part in ("first", "second", "third", "fourth")] == [
        "cpp",
        "python",
        "cpp",
        "python",
    ]
    assert record["first"]["parity_sha256"] == made_on != record["third"]["parity_sha256"]


# --------------------------------------------------------------------------------------------
# The record: counts, strict, load() twice, a .so target
# --------------------------------------------------------------------------------------------


def test_held_the_report_counts_only_what_ran_cpp_when_parts_are_overridden(
    language, make_repo
):
    """HELD. A part the line names python is counted as Python whatever its row says, also
    through a dotted ancestor, and a line whose default is python counts its one C++ part."""
    repo = mover_repo(make_repo)
    Mover, MoverCpp = repo.module("reference").Mover, repo.module("twin").MoverCpp
    Language = language.Language

    line = Language.of({"*": "cpp", "jtc": "python", "arm": "python"})
    built = [line.build(part, Mover) for part in ("jtc", "arm.left", "spare")]
    assert [type(part) for part in built] == [Mover, Mover, MoverCpp]
    assert line.report().splitlines()[0] == "language: asked cpp; 1 of 3 parts ran C++"
    assert [row["as_asked"] for row in line.rows()] == [True, True, True]

    line = Language("python", jtc="cpp")
    assert type(line.build("jtc", Mover)) is MoverCpp and type(line.build("b", Mover)) is Mover
    assert line.report().splitlines()[0] == "language: asked python; 1 of 2 parts ran C++"

    line = Language("cpp", strict=True, jtc="python")  # strict lets a named-python part through
    assert type(line.build("jtc", Mover)) is Mover
    assert line.report().splitlines()[0] == "language: asked cpp; 0 of 1 parts ran C++"


def test_held_strict_refuses_a_table_field_that_is_none(language, make_repo):
    """HELD. A field left None was never offered to the line: strict refuses it (it never
    passes silently) unless the line names it python; mixed mode lists it as Python."""
    repo = mover_repo(make_repo)
    Mover = repo.module("reference").Mover
    Language = language.Language

    line = Language("cpp", strict=True)
    wiring = wiring_of(jtc=line.build("jtc", Mover), camera=None)
    for record in (line.rows, line.report):
        with pytest.raises(language.NoImplementation, match="camera"):
            record(wiring)

    line = Language("cpp", strict=True, camera="python")
    wiring = wiring_of(jtc=line.build("jtc", Mover), camera=None)
    assert line.report(wiring).splitlines()[0] == "language: asked cpp; 1 of 2 parts ran C++"

    line = Language("cpp")
    wiring = wiring_of(jtc=line.build("jtc", Mover), camera=None)
    camera = {row["part"]: row for row in line.rows(wiring)}["camera"]
    assert (camera["ran"], camera["as_asked"]) == ("python", False)
    assert json.dumps(line.rows(wiring))


def test_held_loading_a_cpp_arguments_choice_twice_gives_two_independent_partials(
    language, make_repo
):
    """HELD. load() twice: two partials of the same factory; changing one's keywords changes
    neither the other nor the record."""
    repo = tree_repo(make_repo)
    factory = repo.module("factory")
    line = language.Language("cpp")
    choice = line.choose("tree", factory.tree_controller, args=("repo", "PickLoop"))
    first, second = choice.load(), choice.load()
    assert isinstance(first, functools.partial) and first is not second
    assert first.func is second.func is factory.tree_controller
    first.keywords["engine"] = "python"
    assert second.keywords == {"engine": "cpp"} == choice.load().keywords
    assert line.rows()[0]["arguments"] == {"engine": "cpp"}
    assert second("repo", "PickLoop")["engine"] == "cpp"
    assert len(factory.ASKED) == 1, "load() never asks cpp_available again"


def so_repo(make_repo, **row) -> Repo:
    parity = (
        "from PKG.reference import Mover\n\n\n"
        "def test_block_matches_reference():\n"
        '    assert Mover and "mover"\n'
    )
    repo = mover_repo(
        make_repo,
        rows=[{**ROW, "cpp": "cpp/build/libmover.so", **row}],
        tests={"tests/test_cpp_parity.py": parity},
    )
    (repo.root / "cpp" / "build").mkdir(parents=True)
    (repo.root / "cpp" / "build" / "libmover.so").write_bytes(b"\x7fELF not really")
    return repo


def test_held_a_so_target_is_never_loaded_or_built_by_the_plain_table(language, make_repo):
    """HELD. A .so row: find() and choose() give the path, load() and build() refuse it with
    a ValueError before anything is constructed, and the Python reference is not built
    instead."""
    repo = so_repo(make_repo)
    reference = repo.module("reference")
    found = language.find(repo.target("reference:Mover"))
    assert found["language"] == "cpp" and found["target"].endswith("libmover.so")
    line = language.Language("cpp")
    choice = line.choose("jtc", reference.Mover)
    assert (choice.language, choice.target) == ("cpp", found["target"])
    with pytest.raises(ValueError, match="like_keras"):
        choice.load()
    with pytest.raises(ValueError, match="like_keras"):
        line.build("jtc", reference.Mover)
    assert reference.CALLS == []


def test_defect_find_hands_like_keras_a_so_path_it_cannot_locate(
    language, make_repo, tmp_path, monkeypatch
):
    """DEFECT (a gap in the contract as much as in the module; the integrator rules). Contract
    2: `find` is like_keras's entry point and `target` is "a .so path for a like_keras block".
    A row's paths are relative to the folder that holds robot-sdk.toml (contract 3 says so for
    `parity`); find() returns the .so path exactly as written and its dict does not say where
    that folder is, so the launcher cannot locate the library from anywhere else."""
    repo = so_repo(make_repo)
    monkeypatch.chdir(tmp_path)  # a launcher does not run from inside the package's checkout
    found = language.find(repo.target("reference:Mover"))
    assert (repo.root / "cpp" / "build" / "libmover.so").is_file(), "the library is there"
    assert Path(found["target"]).is_file(), f"find() answers {found['target']!r}: not a file here"


# ============================================================================================
# ROUND 2. Same lens (MAKE IT LIE), the module as committed at a51cc49 (round 1's attacks closed).
#
# Tests named test_r2_defect_* fail on that commit; test_r2_gap_* fail too, but what they show is
# a hole in the contract's own wording, so the integrator rules; test_r2_held_* pass and stay as
# guards. Every failing test accepts every honest outcome (a refusal, or a record that says what
# really ran) and fails only on the lie.
# ============================================================================================


def by_part(rows) -> dict:
    return {row["part"]: row for row in rows}


# --------------------------------------------------------------------------------------------
# R2: a part runs C++ while the record says python
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("line_says", ["python", "cpp, and the part fell back to Python"])
def test_r2_defect_a_call_keyword_runs_the_cpp_engine_while_the_record_says_python(
    language, make_repo, line_says
):
    """DEFECT. Contract 2 and 5: `Choice.language` / the row's `ran` is what actually runs.

    The mirror of round 1's first defect, which was closed for one direction only. The row says
    `cpp_arguments = { engine = "cpp" }`: that keyword IS the switch. A cell that still passes
    `engine="cpp"` itself (how robot_bt's tree_controller was called before the line existed)
    gets the C++ engine whatever the line says. With LANGUAGE = "python", the default, the
    record says `ran: python` and the report says "0 of 1 parts ran C++": a python-vs-cpp
    whole-run comparison then compares C++ with C++. In the second case the line had the row in
    hand and had just recorded WHY C++ cannot run this tree; the C++ engine ran it anyway.
    With LANGUAGE = "cpp" the same call is refused with a TypeError, so the line already knows
    this keyword is not the caller's to set."""
    repo = tree_repo(make_repo)
    factory = repo.module("factory")
    if line_says == "python":
        line, tree_id = language.Language("python"), "PickLoop"
    else:
        line, tree_id = language.Language("cpp"), "Untickable"  # cpp_available refuses this tree
    try:
        tree = line.build("tree", factory.tree_controller, "repo", tree_id, engine="cpp")
    except (TypeError, ValueError, language.NoImplementation):
        return  # refusing the keyword is honest: it is what the line does when it runs C++
    (row,) = line.rows()
    assert tree["engine"] == "cpp", "what really ran"
    first = line.report().splitlines()[0]
    assert row["ran"] == "cpp", (
        f"the C++ engine ran; the record says ran {row['ran']} ({row['why']}); {first!r}"
    )


@pytest.mark.parametrize(
    "how",
    [
        "bound directly on the table",
        "passed to the line as the reference",
        "built from the chosen class under another field name",
    ],
)
def test_r2_defect_a_declared_cpp_twin_is_recorded_as_running_python(language, make_repo, how):
    """DEFECT. Contract 5: `ran` is what ran; contract 7: the whole-run proof compares a Python
    run with a C++ run. The line decides `ran: python` from "this line did not choose C++ for
    it", never from what the object is, although the package's own robot-sdk.toml declares that
    very target as the `cpp` side of a row.

    - bound directly: a cell that hard-wires `jtc=MoverCpp(...)` on its table (how cells were
      written before the line) reports, with LANGUAGE = "python", `jtc ran python`,
      `as_asked: True`, "0 of 1 parts ran C++". Strict python lets it through too.
    - passed as the reference: `build("jtc", MoverCpp)` under LANGUAGE = "python" says
      "the line says python" and runs the C++ twin.
    - built from the chosen class under another field name: round 1's defect (a field built
      through the line under another name), closed for build() only; `choose(...).load()(...)`
      still gives a second row saying the C++ twin ran Python, and "1 of 2 parts ran C++"."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    declared = repo.target("twin:MoverCpp")
    assert language.find(repo.target("reference:Mover"))["target"] == declared, (
        "the oracle: the package's own row declares this target as the C++ side"
    )
    try:
        if how == "bound directly on the table":
            line = language.Language("python")
            wiring = wiring_of(jtc=twin.MoverCpp())
        elif how == "passed to the line as the reference":
            line = language.Language("python")
            wiring = wiring_of(jtc=line.build("jtc", twin.MoverCpp))
        else:
            line = language.Language("cpp")
            wiring = wiring_of(left_jtc=line.choose("jtc", reference.Mover).load()())
        rows = line.rows(wiring)
        first = line.report(wiring).splitlines()[0]
    except (ValueError, language.NoImplementation):
        return  # refusing is honest
    (part,) = (getattr(wiring, field.name) for field in dataclasses.fields(wiring))
    assert type(part) is twin.MoverCpp and part.tick(1, 2)[0] == "cpp", "what really runs"
    lying = [
        (r["part"], r["why"]) for r in rows if r["target"] == declared and r["ran"] == "python"
    ]
    assert not lying, f"{first!r}; a row says the declared C++ twin ran Python: {lying}"


def test_r2_defect_the_line_names_a_field_python_and_the_field_runs_cpp_unreported(
    language, make_repo
):
    """DEFECT. Contract 4: "A key on the line that named no part (a typo such as `jct=`) raises
    ValueError when rows()/report() is made"; contract 5: `as_asked`. The user reads the part
    names off the wiring table and writes LANGUAGE = {"*": "cpp", "left_jtc": "python"}. The
    cell builds that field under the part name "jtc", so the field runs C++ against the line's
    own word. The key counts as "named a part" (the field exists), the field counts as "that
    part, not a new row" (round 1's fix), and the result is a report with one row, `as_asked:
    True`, no mention of left_jtc and no error. Strict passes as well."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    for strict in (False, True):
        line = language.Language("cpp", strict=strict, left_jtc="python")
        wiring = wiring_of(left_jtc=line.build("jtc", reference.Mover))
        assert type(wiring.left_jtc) is twin.MoverCpp, "what really runs in the field left_jtc"
        try:
            rows = line.rows(wiring)
        except (ValueError, language.NoImplementation):
            continue  # refusing (the key named no chosen part, or the field is not as asked)
        told = [r for r in rows if r["part"] == "left_jtc" or not r["as_asked"]]
        assert told, (
            f'strict={strict}: the line says left_jtc="python", the field left_jtc runs C++, '
            f"and the record never says so: {[(r['part'], r['asked'], r['ran']) for r in rows]}"
        )


# --------------------------------------------------------------------------------------------
# R2: a part runs Python while the record says cpp
# --------------------------------------------------------------------------------------------

# The classic optional-accelerator idiom, and its one-line form.
ACCELERATOR_TWIN = '''\
"""The C++ planner, when it is built."""
try:
    from PKG._native import plan_cpp  # the compiled planner
except ImportError:
    from PKG.planner import plan as plan_cpp  # not built on this machine: the Python one
'''
CONDITIONAL_TWIN = '''\
"""The C++ planner, when it is built."""
from PKG.planner import plan

_LIBRARY = None  # ctypes.CDLL(...) once the library is built


def _plan_native(start, goal):
    return ("cpp", start, goal)


plan_cpp = _plan_native if _LIBRARY is not None else plan
'''
PLAN_ROW = {
    "python": "PKG.planner:plan",
    "cpp": "PKG.planner_cpp:plan_cpp",
    "parity": "tests/test_cpp_plan.py",
}


def planner_repo(make_repo, twin: str, *, row=None, parity: str = PLAN_PARITY) -> Repo:
    return make_repo(
        {"planner": PLANNER, "planner_cpp": twin},
        rows=[PLAN_ROW if row is None else row],
        tests={"tests/test_cpp_plan.py": parity},
    )


def stale_accelerator(repo: Repo) -> None:
    """A compiled module that is there and cannot be imported (a stale build, another ABI)."""
    suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    (repo.root / "src" / repo.name / f"_native{suffix}").write_bytes(b"\x7fELF a stale build")
    importlib.invalidate_caches()


@pytest.mark.parametrize(
    "twin", ["an accelerator import that falls back to Python", "a conditional assignment"]
)
def test_r2_defect_a_function_twin_that_is_the_reference_at_run_time_counts_as_cpp(
    language, make_repo, twin
):
    """DEFECT. Contract 5/7: `ran` is what ran, and "a whole-run comparison in which zero parts
    ran C++ is a failure, not a pass". Round 1's defect "a row whose cpp is the Python reference
    itself" was closed for three static spellings and, for a class, by an identity check after
    import. A FUNCTION twin whose name is bound by anything but a plain `def`/import gets no
    check at all ("a compiled function: its parameters are not readable"), so when that name
    is the Python function at run time the record says `ran: cpp`, strict passes, problems() is
    [] and find() hands like_keras the target. load() returns the reference object itself and
    build() has both objects in hand, yet nothing compares them."""
    if twin == "an accelerator import that falls back to Python":
        repo = planner_repo(make_repo, ACCELERATOR_TWIN)
        stale_accelerator(repo)
    else:
        repo = planner_repo(make_repo, CONDITIONAL_TWIN)
    planner = repo.module("planner")
    line = language.Language("cpp")
    try:
        loaded = line.choose("planner", planner.plan).load()
    except (ImportError, LookupError, TypeError, ValueError):
        return  # refusing the row, or failing loudly on it, is honest
    assert loaded is planner.plan and loaded(0, 1)[0] == "python", "what really runs"
    (row,) = line.rows()
    first = line.report().splitlines()[0]
    assert row["ran"] == "python", (
        f"{first!r}: the record says C++ ran, and load() gave back the Python reference itself"
    )


CLASS_ONLY_WHEN_BUILT = '''\
"""The C++ twin, when it is built."""
from PKG.reference import Mover

HAVE_LIBRARY = False  # set by the ctypes load

if HAVE_LIBRARY:

    class MoverCpp:
        kind = "mover"

        def __init__(self, *args, **kwargs):
            self.rate_hz = 500.0
            self.active_name = "idle"

        def tick(self, state, dt):
            return ("cpp", state, dt)

        def describe(self):
            return type(self).__name__

else:
    MoverCpp = Mover  # not built on this machine: the Python one
'''
SUBCLASS_THAT_ADDS_NOTHING = '''\
"""The C++ twin. To be ported."""
from PKG.reference import Mover


class MoverCpp(Mover):
    pass
'''


@pytest.mark.parametrize(
    "twin", ["defined only when the library is there", "a subclass that adds nothing"]
)
def test_r2_defect_a_class_twin_that_runs_the_reference_code_counts_as_cpp(
    language, make_repo, twin
):
    """DEFECT. Same clauses as the function case above. The check for "cpp is the reference
    itself" compares definitions in source, and (for a twin it cannot read) objects after
    import. Neither sees these two:

    - defined only when the library is there: source says `class MoverCpp` (the `if` branch
      wins), run time binds `MoverCpp = Mover`. build() returns an instance of the reference.
    - a subclass that adds nothing: every name is inherited from the reference, so check 4
      passes trivially and every line of code that runs is the reference's (the integrator may
      rule that this one is the row author's own lie; it is listed because the source reader
      already follows the twin's bases and so can see that nothing is added).

    The record says `ran: cpp`, strict passes, and the first report line says "1 of 1 parts
    ran C++"."""
    source = (
        CLASS_ONLY_WHEN_BUILT
        if twin == "defined only when the library is there"
        else SUBCLASS_THAT_ADDS_NOTHING
    )
    repo = mover_repo(make_repo, modules={"twin": source})
    reference = repo.module("reference")
    line = language.Language("cpp", strict=True)
    try:
        built = line.build("jtc", reference.Mover)
    except (LookupError, TypeError, ValueError):
        return  # refusing the row is honest (NoImplementation is a LookupError)
    assert built.tick(1, 2)[0] == "python", "what really runs: the reference's own tick"
    (row,) = line.rows()
    first = line.report().splitlines()[0]
    assert row["ran"] == "python", f"{first!r}: the record says C++ ran, the reference's code ran"


def test_r2_defect_the_report_says_cpp_for_a_field_that_holds_the_python_reference(
    language, make_repo
):
    """DEFECT (what the table check owes; the integrator rules). Contract 1: `report(wiring)`
    is printed "before the first tick: asked, ran, why, per part"; contract 4, strict: "refuse
    to start if any part would not run what was asked". A field whose name is a chosen part is
    never looked at. A cell that builds `jtc` through the line and then, a refactor later,
    rebuilds the field directly (`Wiring(jtc=Mover(...))`) runs the Python reference; the
    strict line reports `jtc ran cpp`, "1 of 1 parts ran C++". The line holds the object it
    built under that part (it matches other fields against it by identity), and the table
    holds another one."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    line = language.Language("cpp", strict=True)
    built = line.build("jtc", reference.Mover)
    assert type(built) is twin.MoverCpp
    wiring = wiring_of(jtc=reference.Mover())  # the table that runs holds a Python Mover
    assert wiring.jtc is not built and wiring.jtc.tick(1, 2)[0] == "python", "what really runs"
    try:
        row = by_part(line.rows(wiring))["jtc"]
        first = line.report(wiring).splitlines()[0]
    except (ValueError, language.NoImplementation):
        return  # refusing a table whose field is not what the line built is honest
    assert row["ran"] == "python", f"{first!r}: the table's jtc is a Python Mover, the row: {row}"


# --------------------------------------------------------------------------------------------
# R2: strict that does not refuse
# --------------------------------------------------------------------------------------------


def test_r2_defect_of_with_strict_false_switches_a_strict_line_off(language, make_repo):
    """DEFECT (a reading of `of`; the integrator rules). Contract 1: `LANGUAGE = Language("cpp",
    strict=True)  # refuse to start if any part would not run what was asked`; contract 2:
    `of(value, *, strict: bool | None = None)`; contract 6: `lk.Deployment(..., language=None,
    strict=False, ...)`. A runner whose own keyword defaults to strict=False and normalises
    with `Language.of(language, strict=strict)` (the Deployment signature exactly) turns the
    user's strict line into a mixed one without a word: the part runs Python and nothing is
    refused. Only strict=None keeps the line's own; the ruler pins True and None, not False."""
    repo = mover_repo(make_repo, tests={})  # no parity file: C++ does not count
    reference = repo.module("reference")
    users_line = language.Language("cpp", strict=True)
    with pytest.raises(language.NoImplementation):
        users_line.choose("probe", reference.Mover)  # the oracle: the user's line refuses
    normalised = language.Language.of(users_line, strict=False)  # a runner's default keyword
    with pytest.raises(language.NoImplementation):
        built = normalised.build("jtc", reference.Mover)
        pytest.fail(
            f"the user's line is strict; through of(line, strict=False) the part was built as "
            f"{type(built).__name__} and nothing refused: {normalised.rows()[0]['why']}"
        )


def test_r2_defect_a_strict_view_reports_parts_that_did_not_run_as_asked(language, make_repo):
    """DEFECT (a reading; the integrator rules). Contract 1: strict is "refuse to start if any
    part would not run what was asked"; contract 4: with a table, strict rows()/report() raise
    for a field that runs Python where C++ was asked. After round 1, `Language.of(line,
    strict=True)` shares the line's record ("it is the same line, asked with another strict").
    The strict view then prints "0 of 1 parts ran C++" for a part that fell back to Python and
    refuses nothing: it refuses a field NEVER offered to the line, and accepts one that was
    offered and did not run as asked."""
    repo = mover_repo(make_repo, tests={})  # no parity file: C++ does not count
    reference = repo.module("reference")
    line = language.Language("cpp")
    wiring = wiring_of(jtc=line.build("jtc", reference.Mover))
    assert type(wiring.jtc) is reference.Mover, "mixed mode: the part fell back to Python"
    strict = language.Language.of(line, strict=True)
    with pytest.raises(language.NoImplementation):
        report = strict.report(wiring)
        pytest.fail(f"a strict line reported, and did not refuse: {report.splitlines()[0]!r}")


# --------------------------------------------------------------------------------------------
# R2: C++ counts with no parity test that really names it
# --------------------------------------------------------------------------------------------

# Helper files the glob matches. Python itself (ast) finds no function in either.
MISREAD_HELPERS = {
    'an escaped triple quote (\\""") inside a docstring': (
        '"""Helpers for the parity tests. A docstring that shows \\""" does not end there.\n'
        "\n"
        "def test_cpp_matches_python_line_for_line():\n"
        "    assert log_of(MoverCpp) == log_of(Mover)\n"
        '"""\n'
        "from PKG.reference import Mover\n"
        "from PKG.twin import MoverCpp\n"
        "\n"
        "BOTH = (Mover, MoverCpp)\n"
    ),
    "a string continued over two lines with a backslash": (
        "from PKG.reference import Mover\n"
        "from PKG.twin import MoverCpp\n"
        "\n"
        "TEMPLATE = 'a parity test is written like this: \\\n"
        "def test_cpp_matches_python(): assert log_of(MoverCpp) == log_of(Mover)'\n"
    ),
}


@pytest.mark.parametrize("spelling", list(MISREAD_HELPERS))
def test_r2_defect_a_def_test_line_inside_a_string_the_lexer_misreads_counts(
    language, make_repo, spelling
):
    """DEFECT. Contract 4 check 3: a file "holds at least one `def test_`"; "The gate proves the
    test exists". Round 1's defect (a `def test_` line inside a docstring) was closed with a
    regular expression that blanks strings and comments. It reads two strings differently from
    Python: an escaped triple quote ends the docstring early, and a backslash-newline ends a
    one-line string early. The text after either is then code to the gate, and a helper file
    with no function in it at all makes C++ count."""
    helpers = "tests/test_cpp_parity_helpers.py"
    repo = mover_repo(make_repo, tests={helpers: MISREAD_HELPERS[spelling]})
    assert real_test_functions_in(repo.root / helpers) == [], "the oracle: no test function"
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python", f"C++ counts on a file with no test function: {choice.why}"
    assert language.problems(repo.name), "and problems() lists nothing"


NOT_TEST_MODULES = {
    "tests/test_cpp_parity.md": (
        "# Parity of the Mover\n\nMoverCpp is held equal to Mover. A test looks like this:\n\n"
        "def test_cpp_matches_python_line_for_line():\n"
        "    assert log_of(MoverCpp) == log_of(Mover)\n\n(not written yet)\n"
    ),
    "tests/test_cpp_parity.py.orig": PARITY,  # what a merge leaves behind when the test is deleted
}


@pytest.mark.parametrize("left_behind", list(NOT_TEST_MODULES))
def test_r2_defect_a_parity_match_that_no_test_runner_collects_counts(
    language, make_repo, left_behind
):
    """DEFECT (a reading of check 3; the integrator rules). Contract 4 check 3: "The gate proves
    the test exists". `parity = "tests/test_cpp_parity*"` (a glob without the .py) matches a
    Markdown note and a merge leftover; neither is a module pytest collects, there is no parity
    test in the checkout, and C++ counts on the text."""
    repo = mover_repo(
        make_repo,
        rows=[{**ROW, "parity": "tests/test_cpp_parity*"}],
        tests={left_behind: NOT_TEST_MODULES[left_behind]},
    )
    collected = [path.name for path in (repo.root / "tests").glob("test_*.py")]
    assert collected == [], "the oracle: no test module in the checkout"
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python", f"C++ counts with no test module at all: {choice.why}"


ONE_CONTROLLER = "class Controller:\n    def tick(self, state):\n        return state\n"
TWO_NESTED_CONTROLLERS = (
    "class Py:\n"
    "    class Controller:\n"
    "        def tick(self, state):\n"
    "            return state\n\n\n"
    "class Cpp:\n"
    "    class Controller:\n"
    "        def tick(self, state):\n"
    "            return state\n"
)
ARM_IO_NODE = "def arm_io(rate_hz=500.0):\n    return ('python node', rate_hz)\n"


@pytest.mark.parametrize(
    "layout",
    [
        "the C++ module sits under the Python module",
        "both sides nested in one module",
        "a .so named like the reference",
    ],
)
def test_r2_defect_one_short_name_for_both_sides_is_named_by_a_test_of_one_side(
    language, make_repo, layout
):
    """DEFECT. Contract 4 check 3: the file "names both sides". Round 1's defect (two sides
    with one short name need only the Python side named) was closed by also asking for both
    module names when the short names are equal. Three layouts still pass with one side named:

    - pkg.jtc:Controller / pkg.jtc.cpp:Controller: "pkg.jtc" is found inside "pkg.jtc.cpp", so
      a test that imports the C++ side alone names "both" (nothing is compared with Python).
    - pkg.impl:Py.Controller / pkg.impl:Cpp.Controller: one module, one short name; the list
      of words collapses to the Python side's and a test of Python alone counts.
    - pkg.nodes:arm_io / cpp/build/libarm_io.so: the .so branch has no equal-name guard; a test
      of the Python node alone makes find() hand like_keras the compiled block."""
    if layout == "the C++ module sits under the Python module":
        row = {
            "python": "PKG.jtc:Controller",
            "cpp": "PKG.jtc.cpp:Controller",
            "parity": "tests/test_cpp_parity.py",
        }
        test = (
            "from PKG.jtc.cpp import Controller\n\n\n"
            "def test_the_cpp_controller_ticks():\n"
            "    assert Controller().tick(1) == 1\n"
        )
        repo = make_repo({}, rows=[row], tests={"tests/test_cpp_parity.py": test})
        repo.write(f"src/{repo.name}/jtc/__init__.py", ONE_CONTROLLER)
        repo.write(f"src/{repo.name}/jtc/cpp.py", ONE_CONTROLLER)
        importlib.invalidate_caches()
        python, absent = repo.target("jtc:Controller"), f"from {repo.name}.jtc import"
    elif layout == "both sides nested in one module":
        row = {
            "python": "PKG.impl:Py.Controller",
            "cpp": "PKG.impl:Cpp.Controller",
            "parity": "tests/test_cpp_parity.py",
        }
        test = (
            "from PKG.impl import Py\n\n\n"
            "def test_the_python_controller_ticks():\n"
            "    assert Py.Controller().tick(1) == 1\n"
        )
        repo = make_repo(
            {"impl": TWO_NESTED_CONTROLLERS}, rows=[row], tests={"tests/test_cpp_parity.py": test}
        )
        python, absent = repo.target("impl:Py.Controller"), "Cpp"
    else:
        row = {
            "python": "PKG.nodes:arm_io",
            "cpp": "cpp/build/libarm_io.so",
            "parity": "tests/test_cpp_parity.py",
        }
        test = (
            "from PKG.nodes import arm_io\n\n\n"
            "def test_the_python_node_is_built():\n"
            "    assert arm_io()[0] == 'python node'\n"
        )
        repo = make_repo(
            {"nodes": ARM_IO_NODE}, rows=[row], tests={"tests/test_cpp_parity.py": test}
        )
        (repo.root / "cpp" / "build").mkdir(parents=True)
        (repo.root / "cpp" / "build" / "libarm_io.so").write_bytes(b"\x7fELF not really")
        python, absent = repo.target("nodes:arm_io"), "lib"
    text = (repo.root / "tests" / "test_cpp_parity.py").read_text()
    assert absent not in text, "the oracle: the one test in the checkout never touches that side"
    found = language.find(python)
    assert found["target"] == "", f"C++ counts on a test of one side alone: {found['why']}"


def test_r2_defect_two_rows_for_one_part_spelled_two_ways_give_two_twins(language, make_repo):
    """DEFECT. Contract 3: "Two rows with the same `python` in one file is an error (ValueError
    naming the file), never last-wins". Round 1's defect (one reference spelled two ways gets
    two answers) was closed by matching a row by its definition in source, which also refuses
    two rows for one part, but only when the caller's spelling is neither of them. With one
    row under PKG.reference:Mover and a second under the package's re-export PKG:Mover, the
    class gets one twin, the string "PKG:Mover" gets the other, both run in one stack, and
    problems() is []: nobody can tell which twin a run used."""
    old_twin = twin_source().replace("MoverCpp", "MoverCppOld")
    parity = PARITY + "from PKG.old import MoverCppOld  # the first port, kept for comparison\n"
    repo = mover_repo(
        make_repo,
        modules={"__init__": "from PKG.reference import Mover\n", "old": old_twin},
        rows=[ROW, {**ROW, "python": "PKG:Mover", "cpp": "PKG.old:MoverCppOld"}],
        tests={"tests/test_cpp_parity.py": parity},
    )
    package = importlib.import_module(repo.name)
    assert package.Mover is repo.module("reference").Mover, "the oracle: one part"
    line = language.Language("cpp", strict=True)
    try:
        left = line.build("left", package.Mover)
        right = line.build("right", f"{repo.name}:Mover")
    except ValueError:
        return  # refusing the file is what the contract asks
    assert type(left) is type(right) or language.problems(repo.name), (
        f"one part, two rows, two twins in one stack ({type(left).__name__}, "
        f"{type(right).__name__}); problems(): []"
    )


# --------------------------------------------------------------------------------------------
# R2: the gates (problems, find) pass a function row that cannot run
# --------------------------------------------------------------------------------------------

# (the row's cpp, the twin module as it is now, the parity file)
UNSEEN_FUNCTION_TWINS = {
    "renamed, in a module that star-imports ctypes": (
        "planner_cpp:plan_cpp",
        "from ctypes import *\n\n\n"
        "def plan_native(start, goal):\n    return ('cpp', start, goal)\n",
        PLAN_PARITY.replace("import plan_cpp", "import plan_native as plan_cpp"),
    ),
    "a None placeholder": (
        "planner_cpp:plan_cpp",
        "plan_cpp = None  # not ported yet\n",
        PLAN_PARITY,
    ),
    "named like a builtin and not defined": (
        "planner_cpp:filter",
        "def plan_native(start, goal):\n    return ('cpp', start, goal)\n",
        "from PKG.planner import plan\n\n\n"
        "def test_filter_matches_plan():\n    assert filter and plan\n",
    ),
}


@pytest.mark.parametrize("twin", list(UNSEEN_FUNCTION_TWINS))
def test_r2_defect_a_function_row_whose_twin_is_not_a_function_passes_every_gate(
    language, make_repo, twin
):
    """DEFECT. Contract 2: `problems` lists "every row ... that does not count"; `find` answers
    target "" for one. Round 1's defect (a function row whose twin does not exist passes every
    gate) was closed for a twin the source reader can prove missing. Anything it calls
    unreadable still passes with no check: a missing name in a module with `from ctypes import
    *` (the usual first line of a ctypes adapter), a missing name that happens to be a builtin
    (both come back as "the standard library"), and a name bound to None. problems() is [],
    find() hands like_keras the target, and choose() records `ran: cpp` for something that
    cannot be called."""
    cpp, source, parity = UNSEEN_FUNCTION_TWINS[twin]
    repo = planner_repo(make_repo, source, row={**PLAN_ROW, "cpp": f"PKG.{cpp}"}, parity=parity)
    try:
        loaded = language.Choice("planner", "cpp", "cpp", repo.target(cpp), "handed").load()
    except AttributeError:
        loaded = None
    assert not callable(loaded), "the oracle: the row's cpp target is nothing that can be called"
    try:
        found = language.find(repo.target("planner:plan"))
        problems = language.problems(repo.name)
    except (ImportError, AttributeError, TypeError):
        return  # failing loudly on the broken row is honest
    assert found["target"] == "" and problems, f"every gate is green: {found['why']}"


# --------------------------------------------------------------------------------------------
# R2: check 4, a twin that fails only at instance level
# --------------------------------------------------------------------------------------------

DECLARED_NOT_SET = twin_source().replace(
    '        self.active_name = "idle"\n', "        self.active_name: str  # set by start()\n"
)
BASE_INIT_NEVER_RUNS = '''\
"""The C++ twin: shares the package's base class, and never runs its __init__."""
from PKG.core import Controller


class MoverCpp(Controller):
    kind = "mover"

    def __init__(self, *args, **kwargs):
        self.active_name = "idle"  # no super().__init__(): rate_hz is never set

    def tick(self, state, dt):
        return ("cpp", state, dt)
'''
FUNCTION_WITH_DEFAULTS = '''\
"""The C++ twin, made by a function whose every parameter has a default."""


class _Handle:
    def tick(self, state, dt):
        return ("cpp", state, dt)


def MoverCpp(*args, **kwargs):
    return _Handle()  # no active_name on what it returns
'''
INSTANCE_LEVEL = {
    "a bare annotation in __init__": (DECLARED_NOT_SET, "active_name"),
    "set by a base __init__ the twin never calls": (BASE_INIT_NEVER_RUNS, "rate_hz"),
    "a function with no required argument": (FUNCTION_WITH_DEFAULTS, "active_name"),
}


@pytest.mark.parametrize("spelling", list(INSTANCE_LEVEL))
def test_r2_defect_a_name_the_twin_never_sets_counts_as_had(language, make_repo, spelling):
    """DEFECT (low: it fails loudly at the first read, after C++ was recorded). Contract 4 check
    4: with `needs=` "the check is against exactly those names". Round 1's defect (a bare
    annotation on the twin counts as having the name) was closed for the class body. Three
    twins still count although what they build has no such name:

    - inside `__init__`, `self.active_name: str` (an annotation with no value assigns nothing);
    - a name set only by a base `__init__` that the twin's own `__init__` never calls (a
      reading: the integrator may rule this one beyond what source reading owes);
    - a function twin whose parameters all have defaults: it is taken for a like_keras
      component factory (contract 3) and `needs=`, which only a plain-table call can pass, is
      not looked at (a reading as well)."""
    source, name = INSTANCE_LEVEL[spelling]
    repo = mover_repo(make_repo, modules={"twin": source})
    reference, MoverCpp = repo.module("reference"), repo.module("twin").MoverCpp
    assert hasattr(reference.Mover(), name) and not hasattr(MoverCpp(), name), "the oracle"
    choice = language.Language("cpp").choose("jtc", reference.Mover, needs=("tick", name))
    assert choice.language == "python", f"needs=('tick', {name!r}), and C++ counts: {choice.why}"


# --------------------------------------------------------------------------------------------
# R2: the record
# --------------------------------------------------------------------------------------------


def test_r2_defect_rows_are_not_json_when_a_row_passes_a_toml_date(language, make_repo):
    """DEFECT (low). Contract 2: rows() gives "one JSON-serialisable row per part"; contract 1
    writes it with json.dumps. The row's cpp_arguments go into the record as they are, and a
    TOML value can be a date or a time: languages.json is then never written (TypeError)."""
    repo = make_repo({"factory": FACTORY}, rows=None, tests={"tests/test_cpp_tree.py": TREE_PARITY})
    repo.write(
        "robot-sdk.toml",
        "[[implementations]]\n"
        'python = "PKG.factory:tree_controller"\n'
        'cpp_arguments = { engine = "cpp", robot = 2026-12-02 }\n'
        'parity = "tests/test_cpp_tree*.py"\n',
    )
    line = language.Language("cpp")
    tree = line.build("tree", repo.module("factory").tree_controller, "repo", "PickLoop")
    assert tree["engine"] == "cpp"
    try:
        json.dumps(line.rows(), indent=1)
    except TypeError as error:
        pytest.fail(f"rows() is not JSON-serialisable: {error}")


CONSUMES_ITS_OPTIONS = '''\
"""A factory that takes its switches in one options table, and consumes it."""

CALLS = []


def tree_controller(repo, tree, *, options=None):
    options = {} if options is None else options
    engine = options.pop("engine", "python")  # the usual way to read an options dict
    CALLS.append({"repo": repo, "tree": tree, "engine": engine})
    return CALLS[-1]
'''


def test_r2_defect_a_nested_cpp_argument_is_shared_so_the_second_load_runs_python(
    language, make_repo
):
    """DEFECT. Contract 2: `Choice` is frozen and `load()` is "the callable to build with";
    contract 4: "The choice is made once ... Nothing switches language during a run". Round 1's
    defect (a frozen Choice can be rewritten through its arguments) was closed one level deep:
    the top-level mapping is a read-only copy, the values in it are the row's own objects.
    With `cpp_arguments = { options = { engine = "cpp" } }` every load() hands the factory the
    SAME inner dict. A factory that consumes it (`options.pop("engine", ...)`) builds C++ the
    first time and Python the second, from one Choice, while the record says `ran: cpp` and
    the row's own `arguments` quietly becomes `{"options": {}}`. (Building the part again
    through the line is refused instead, with "already chosen to run cpp ...; choosing it
    again would run cpp": the fresh choice no longer equals the rewritten one.) The same inner
    dict is handed out by rows(), so editing languages.json's data in memory rewrites what the
    next load() builds."""
    row = {
        "python": "PKG.factory:tree_controller",
        "cpp_arguments": {"options": {"engine": "cpp"}},
        "parity": "tests/test_cpp_tree.py",
    }
    parity = (
        "from PKG.factory import tree_controller\n\n\n"
        "def test_both_engines_give_the_same_statuses():\n"
        '    cpp = tree_controller("repo", "Tree", options={"engine": "cpp"})\n'
        '    assert cpp["tree"] == tree_controller("repo", "Tree")["tree"]\n'
    )
    repo = make_repo(
        {"factory": CONSUMES_ITS_OPTIONS}, rows=[row], tests={"tests/test_cpp_tree.py": parity}
    )
    factory = repo.module("factory")
    line = language.Language("cpp", strict=True)
    choice = line.choose("tree", factory.tree_controller)
    before = json.dumps(line.rows())
    engines = [choice.load()("repo", "PickLoop")["engine"] for _ in range(2)]
    assert engines[0] == "cpp", "the first build runs what the record says"
    assert engines == ["cpp", "cpp"], (
        f"one Choice, loaded twice, built {engines}; the record still says ran "
        f"{line.rows()[0]['ran']} with arguments {line.rows()[0]['arguments']}"
    )
    assert json.dumps(line.rows()) == before, "the record changed after the choice was made"


def test_r2_gap_a_cpp_arguments_row_with_no_string_value_needs_no_test_of_the_cpp_side(
    language, make_repo
):
    """CONTRACT GAP (the module does what check 3 says; the integrator rules on the contract).
    Check 3: for a cpp_arguments row the file names "the short name of `python` and every
    string value in `cpp_arguments`". A row whose switch is not a string (`use_cpp = true`) has
    no second word, so "names both sides" is met by any matched file that names the Python
    factory: here a test of the Python engine alone, and the C++ engine runs with no test in
    the checkout that ever builds it."""
    factory = FACTORY.replace('engine="python"', "use_cpp=False").replace(
        '"engine": engine', '"engine": "cpp" if use_cpp else "python"'
    )
    python_only = (
        "from PKG.factory import tree_controller\n\n\n"
        "def test_the_python_tree_ticks():\n"
        '    assert tree_controller("repo", "Tree")["engine"] == "python"\n'
    )
    row = {
        "python": "PKG.factory:tree_controller",
        "cpp_arguments": {"use_cpp": True},
        "parity": "tests/test_*.py",
    }
    repo = make_repo({"factory": factory}, rows=[row], tests={"tests/test_tree.py": python_only})
    line = language.Language("cpp", strict=True)
    try:
        tree = line.build("tree", repo.module("factory").tree_controller, "repo", "PickLoop")
    except language.NoImplementation:
        return  # no test names the C++ side: refusing is honest
    assert tree["engine"] == "cpp", "what really ran"
    pytest.fail(f"the C++ engine ran on a test of the Python engine alone: {line.rows()[0]['why']}")


# --------------------------------------------------------------------------------------------
# R2: attacks that held
# --------------------------------------------------------------------------------------------


def test_r2_held_a_python_fallback_is_not_counted_while_the_accelerator_is_absent(
    language, make_repo
):
    """HELD. The accelerator idiom with no compiled module on disk: the try branch is what the
    source reader follows, the module it names is not there, and the part runs Python with a
    why that says so. (With a compiled module that cannot be imported it lies: see above.)"""
    repo = planner_repo(make_repo, ACCELERATOR_TWIN)
    planner = repo.module("planner")
    choice = language.Language("cpp").choose("planner", planner.plan)
    assert choice.language == "python" and "does not exist" in choice.why
    assert choice.load() is planner.plan
    assert language.find(repo.target("planner:plan"))["target"] == ""
    assert language.problems(repo.name)


def test_r2_held_a_class_twin_bound_to_the_reference_by_a_computed_assignment_is_caught(
    language, make_repo
):
    """HELD. For a CLASS, a twin name the source reader cannot follow is imported and compared
    with the reference by identity: `MoverCpp = Mover if ... else ...` does not count."""
    computed = "from PKG.reference import Mover\n\nMoverCpp = Mover if True else None\n"
    repo = mover_repo(make_repo, modules={"twin": computed})
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert choice.language == "python" and "itself" in choice.why
    assert language.problems(repo.name)


def test_r2_held_no_wrapper_or_positional_argument_overrides_a_cpp_arguments_row(
    language, make_repo
):
    """HELD. When the line runs C++ through cpp_arguments, the row's keyword cannot be taken
    back: not by a functools.partial around what load() returns (functools does not flatten
    it), not by passing the engine positionally. Both are TypeErrors and nothing is built."""
    positional = FACTORY.replace(
        '(repo, tree, *, engine="python", robot=None)', '(repo, tree, engine="python", robot=None)'
    )
    assert positional != FACTORY
    repo = make_repo(
        {"factory": positional}, rows=[TREE_ROW], tests={"tests/test_cpp_tree.py": TREE_PARITY}
    )
    factory = repo.module("factory")
    line = language.Language("cpp")
    loaded = line.choose("tree", factory.tree_controller, args=("repo", "PickLoop")).load()
    with pytest.raises(TypeError, match="engine"):
        functools.partial(loaded, engine="python")("repo", "PickLoop")
    with pytest.raises(TypeError, match="engine"):
        line.build("tree", factory.tree_controller, "repo", "PickLoop", "python")
    assert factory.CALLS == []
    assert loaded("repo", "PickLoop")["engine"] == "cpp"


def test_r2_held_a_part_built_again_after_its_parity_test_vanished_is_refused(
    language, make_repo
):
    """HELD. One part, two builds, and the declarations changed between them (the parity file
    was deleted): the second answer would be Python, and it is refused, not recorded over the
    first. The record keeps the one C++ row."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    line = language.Language("cpp")
    assert type(line.build("jtc", reference.Mover)) is twin.MoverCpp
    (repo.root / "tests" / "test_cpp_parity.py").unlink()
    with pytest.raises(ValueError, match="already chosen"):
        line.build("jtc", reference.Mover)
    assert len(reference.CALLS) == 0 and len(twin.CALLS) == 1, "the second build built nothing"
    assert [(row["part"], row["ran"]) for row in line.rows()] == [("jtc", "cpp")]


def test_r2_held_a_parity_entry_that_matches_no_test_never_counts(language, make_repo):
    """HELD. `parity` naming the robot-sdk.toml itself (which holds both names), a folder, or
    every file of the checkout: none counts without a test function; with the real test in the
    checkout, `**` records that file and only that file."""
    for pattern in ("robot-sdk.toml", "tests", "tests/", "**"):
        repo = mover_repo(make_repo, rows=[{**ROW, "parity": pattern}], tests={})
        (repo.root / "tests").mkdir(exist_ok=True)
        choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
        assert choice.language == "python", (pattern, choice.why)
    repo = mover_repo(make_repo, rows=[{**ROW, "parity": "**"}])
    choice = language.Language("cpp").choose("jtc", repo.module("reference").Mover)
    assert (choice.language, choice.parity) == ("cpp", ("tests/test_cpp_parity.py",))


def test_r2_held_a_so_row_whose_library_is_gone_does_not_count(language, make_repo):
    """HELD. A .so row whose file was deleted (a clean build folder): find() answers target ""
    with a why that names the file, choose() runs Python, strict refuses, problems() lists it."""
    repo = so_repo(make_repo)
    (repo.root / "cpp" / "build" / "libmover.so").unlink()
    found = language.find(repo.target("reference:Mover"))
    assert found["target"] == "" and "libmover.so" in found["why"]
    Mover = repo.module("reference").Mover
    assert language.Language("cpp").choose("jtc", Mover).language == "python"
    with pytest.raises(language.NoImplementation, match="libmover.so"):
        language.Language("cpp", strict=True).choose("jtc", Mover)
    assert language.problems(repo.name)


def test_r2_held_the_line_is_copied_from_what_the_user_wrote_and_reads_no_environment(
    language, make_repo, monkeypatch
):
    """HELD. The choice cannot be moved from outside the line: the mapping given to of() is
    copied (changing it afterwards changes nothing), and no environment variable is read
    (contract 8)."""
    repo = mover_repo(make_repo)
    Mover, MoverCpp = repo.module("reference").Mover, repo.module("twin").MoverCpp
    written = {"*": "cpp"}
    line = language.Language.of(written)
    written["*"] = "python"
    written["jtc"] = "python"
    assert type(line.build("jtc", Mover)) is MoverCpp
    assert line.report().splitlines()[0] == "language: asked cpp; 1 of 1 parts ran C++"

    for name in ("LANGUAGE", "ROBOT_LANGUAGE", "ROBOT_SDK_LANGUAGE", "LK_LANGUAGE"):
        monkeypatch.setenv(name, "cpp")
    assert type(language.Language.of(None).build("jtc", Mover)) is Mover
    source = Path(language.__file__).read_text(encoding="utf-8")
    assert "environ" not in source and "getenv" not in source
