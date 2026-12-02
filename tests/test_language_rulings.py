"""The rulings after the attack rounds: what section 9 of the language line's contract says.

`tests/test_language.py` is the ruler for sections 1 to 8 of the contract (the language line,
LANGUAGE_AXIS_SPEC.md, frozen 2026-12-02). Two attack rounds (tests/test_language_hostile.py and
tests/test_language_real_repos.py) then found readings the contract did not state; section 9
rules on each and amends the sections above it. This file says what section 9 says, one ruling
per group of tests, each named `test_ruling_<number>_...`.

It was written before the module did all of it, and it is read-only for whoever builds the
module: a test that cannot pass is reported, never edited.

Where each ruling is pinned:

    1   a comment never names a side                     here, and the hostile file's
                                                         test_defect_names_that_appear_only_in_a_comment_...
    2   a cpp_arguments row with no string value         here, and test_r2_gap_a_cpp_arguments_row_...
    3   strict only turns on                             test_r2_defect_of_with_strict_false_switches_...
    4   strict and rows()                                here, and test_r2_defect_a_strict_view_reports_...
    5   a subclass twin that defines none of the outside here, and test_r2_defect_a_class_twin_that_runs_...
    6   parity files are test files                      here, and test_r2_defect_a_parity_match_that_no_...
    7   rows(table) reports what the table holds         here, and three test_r2_defect_* table tests
    8   a library path is a key                          here, and test_r2_find_answers_for_every_node_key_...
    9   a manifest that cannot be read raises            here
    10  find() never raises for a part it cannot locate  here
    11  known limits, written in the module docstring    here
    12  the tree engine row is temporary                 nothing in the module changes; no test
    13  language is its own dimension                    the ruler's signature and Choice-field tests
    14  the parity gate stops at the first file that     here; the real-repo tests' parity oracle is
        counts (smallest first)                          amended to it

The last group (test_packaging_...) holds what ships with the module: the version, the entry
point like_keras loads, and docs/language.md, whose runnable examples are run.

How the tests are built: as in the ruler, every test makes its own throwaway source checkout in
`tmp_path` with a unique package name, so nothing the module reads can leak between tests.

Run:
    PYTHONPATH=src python -m pytest tests/test_language_rulings.py -q -p no:cacheprovider
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tokenize
import tomllib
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

PARITY_FILE = "tests/test_cpp_parity.py"
ROW = {
    "python": "PKG.reference:Mover",
    "cpp": "PKG.twin:MoverCpp",
    "parity": "tests/test_cpp_parity*.py",
}
NO_ROW_WHY = "no C++ implementation declared"


def toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{k} = {toml_value(v)}" for k, v in value.items()) + " }"
    return json.dumps(value)  # a string or a number: JSON spells these the way TOML does


def toml_rows(rows: Sequence[Mapping[str, object]]) -> str:
    text = 'schema = "robot-sdk-declaration/1"\n'
    for row in rows:
        keys = "".join(f"{key} = {toml_value(value)}\n" for key, value in row.items())
        text += f"\n[[implementations]]\n{keys}"
    return text


@dataclass(frozen=True)
class Repo:
    """One throwaway source checkout: <root>/robot-sdk.toml, <root>/src/<package>/, tests/."""

    name: str  # the package's import name, unique per checkout
    root: Path  # the folder that holds robot-sdk.toml

    @property
    def manifest(self) -> Path:
        return self.root / "robot-sdk.toml"

    def target(self, tail: str) -> str:
        return f"{self.name}.{tail}"

    def module(self, name: str):
        return importlib.import_module(f"{self.name}.{name}")

    def write(self, relative: str, content: str | bytes) -> Path:
        """Writes text or raw bytes (a file that is no valid text) with PKG replaced."""
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content.replace(b"PKG", self.name.encode()))
        else:
            path.write_text(content.replace("PKG", self.name), encoding="utf-8")
        return path


@pytest.fixture
def language():
    return importlib.import_module("robot_msgs.language")


@pytest.fixture
def throwaway_packages():
    """Names of the packages a test made importable; they are forgotten again afterwards."""
    made: list[str] = []
    yield made
    for loaded in list(sys.modules):
        if loaded.partition(".")[0] in made:
            del sys.modules[loaded]


@pytest.fixture
def make_repo(tmp_path, monkeypatch, throwaway_packages):
    def make(
        modules: Mapping[str, str],
        *,
        rows: Sequence[Mapping[str, object]] = (),
        tests: Mapping[str, str | bytes] | None = None,
        manifest: str | bytes | None = None,
    ) -> Repo:
        """`manifest`: the robot-sdk.toml exactly as given, instead of one made from `rows`."""
        name = f"ruling_{uuid.uuid4().hex[:12]}"
        repo = Repo(name, tmp_path / name)
        repo.write(f"src/{name}/__init__.py", '"""Throwaway."""\n')
        for module, source in modules.items():
            repo.write(f"src/{name}/{module}.py", source)
        for relative, text in (tests or {}).items():
            repo.write(relative, text)
        repo.write("robot-sdk.toml", toml_rows(rows) if manifest is None else manifest)
        monkeypatch.syspath_prepend(str(repo.root / "src"))  # also clears the import caches
        throwaway_packages.append(name)
        return repo

    return make


def mover_repo(make_repo, *, modules=None, rows=None, tests=None, **more) -> Repo:
    """One switchable part whose row counts as it stands: asking for C++ gets C++."""
    return make_repo(
        {"core": CORE, "reference": REFERENCE, "twin": TWIN, **(modules or {})},
        rows=[ROW] if rows is None else rows,
        tests={PARITY_FILE: PARITY} if tests is None else tests,
        **more,
    )


def wiring_of(**parts: object):
    """A cell's wiring table as a dataclass instance: one field per part."""
    return dataclasses.make_dataclass("Wiring", list(parts))(**parts)


def by_part(rows: list[dict]) -> dict[str, dict]:
    parts = [row["part"] for row in rows]
    assert len(parts) == len(set(parts)), f"one row per part, got {parts}"
    return {row["part"]: row for row in rows}


def whole_word(word: str) -> str:
    return rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])"


def kinds_of_token_naming(path: Path, word: str) -> set[str]:
    """How `path` names `word`, as Python's own tokenizer reads the file: "NAME" (a NAME token
    that is the word), "STRING" (a STRING token holding it as a whole word), "COMMENT" (a
    COMMENT token holding it as a whole word). Raises what tokenize raises for a file it cannot
    read. This is ruling 1 written a second time, with nothing shared with the module."""
    kinds = set()
    with path.open("rb") as file:
        for token in tokenize.tokenize(file.readline):
            if token.type == tokenize.NAME and token.string == word:
                kinds.add("NAME")
            elif token.type == tokenize.STRING and re.search(whole_word(word), token.string):
                kinds.add("STRING")
            elif token.type == tokenize.COMMENT and re.search(whole_word(word), token.string):
                kinds.add("COMMENT")
    return kinds


def sides_said_unnamed(why: str) -> set[str]:
    """The words a why lists straight after "does not name": the sides the parity test does
    not name."""
    assert "does not name" in why, f"the why does not say which side the parity test lacks: {why}"
    listed = re.match(r"[^;:()]*", why.rpartition("does not name")[2]).group()
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", listed))


def runs_python(language, repo: Repo, *, part: str = "jtc") -> str:
    """Asks for C++ for the Mover where C++ must not count, through every door, and returns the
    why: mixed mode runs the Python reference and says why, strict refuses with the same reason,
    find() gives an empty target, and problems() lists the row."""
    reference, target = repo.module("reference"), repo.target("reference:Mover")
    line = language.Language("cpp")
    built = line.build(part, reference.Mover)
    (row,) = line.rows()
    assert type(built) is reference.Mover and row["ran"] == "python", (
        f"C++ counts where it must not: {row['why']}"
    )
    why = row["why"]
    assert (row["asked"], row["as_asked"], row["parity"]) == ("cpp", False, [])
    assert isinstance(why, str) and why.strip() and "\n" not in why, "never silent"
    with pytest.raises(language.NoImplementation) as refusal:
        language.Language("cpp", strict=True).choose(part, reference.Mover)
    assert part in str(refusal.value) and why in str(refusal.value)
    found = language.find(target)
    assert (found["target"], found["why"]) == ("", why)
    assert any(why in problem for problem in language.problems(repo.name))
    return why


# --------------------------------------------------------------------------------------------
# Ruling 1. A comment never names a side: a NAME token does, and so does a whole word inside a
# STRING token. A parity file tokenize cannot read does not count.
# --------------------------------------------------------------------------------------------

# name of the case -> (the parity file, sides named in code, sides named only in a comment)
NAMED_ONLY_IN_A_COMMENT = {
    "the C++ side": (
        "from PKG.reference import Mover\n\n\n"
        "def test_the_reference_ticks():\n"
        "    assert Mover().tick(1, 2)  # TODO: compare MoverCpp line for line\n",
        ["Mover"],
        ["MoverCpp"],
    ),
    "the Python side": (
        "from PKG.twin import MoverCpp\n\n\n"
        "def test_the_twin_ticks():\n"
        "    assert MoverCpp().tick(1, 2)  # TODO: compare with Mover line for line\n",
        ["MoverCpp"],
        ["Mover"],
    ),
    "both sides, in a commented-out comparison": (
        "def test_cpp_matches_python_line_for_line():\n"
        "    # assert MoverCpp().tick(1, 2)[1:] == Mover().tick(1, 2)[1:]\n"
        "    assert True\n",
        [],
        ["Mover", "MoverCpp"],
    ),
}


@pytest.mark.parametrize("commented", list(NAMED_ONLY_IN_A_COMMENT))
def test_ruling_1_a_side_named_only_in_a_comment_is_not_named(language, make_repo, commented):
    """WHY (contract 9.1): a commented-out comparison is the likeliest accidental pass, and the
    gate's one job is that the record never says C++ ran on a part with no test that touches
    both sides."""
    parity, in_code, in_a_comment_only = NAMED_ONLY_IN_A_COMMENT[commented]
    repo = mover_repo(make_repo, tests={PARITY_FILE: parity})
    for side in in_a_comment_only:
        assert kinds_of_token_naming(repo.root / PARITY_FILE, side) == {"COMMENT"}, "the oracle"
    for side in in_code:
        assert "NAME" in kinds_of_token_naming(repo.root / PARITY_FILE, side), "the oracle"

    unnamed = sides_said_unnamed(runs_python(language, repo))
    assert set(in_a_comment_only) <= unnamed, "the why names each side the test does not name"
    assert not set(in_code) & unnamed, "and no side that code in the test does name"


NAMED_BY_A_NAME_TOKEN = {
    "imported and called": PARITY,
    "an attribute of its module": (
        "import PKG.reference\n"
        "import PKG.twin\n\n\n"
        "def test_cpp_matches_python_line_for_line():\n"
        "    cpp, python = PKG.twin.MoverCpp(), PKG.reference.Mover()\n"
        "    assert cpp.tick(1, 2)[1:] == python.tick(1, 2)[1:]\n"
    ),
    "beside a comment that names both as well": (
        "# Holds MoverCpp equal to Mover.\n" + PARITY
    ),
}


@pytest.mark.parametrize("spelling", list(NAMED_BY_A_NAME_TOKEN))
def test_ruling_1_a_name_token_names_a_side(language, make_repo, spelling):
    repo = mover_repo(make_repo, tests={PARITY_FILE: NAMED_BY_A_NAME_TOKEN[spelling]})
    for side in ("Mover", "MoverCpp"):
        kinds = kinds_of_token_naming(repo.root / PARITY_FILE, side)
        assert "NAME" in kinds and "STRING" not in kinds, "the oracle: named by NAME tokens only"

    line = language.Language("cpp", strict=True)
    built = line.build("jtc", repo.module("reference").Mover)
    assert type(built) is repo.module("twin").MoverCpp
    assert line.rows()[0]["parity"] == [PARITY_FILE]


NAMED_INSIDE_A_STRING = {
    "two string literals": (
        "import importlib\n\n"
        'SIDES = {"python": ("PKG.reference", "Mover"), "cpp": ("PKG.twin", "MoverCpp")}\n\n\n'
        "def built(word):\n"
        "    module, name = SIDES[word]\n"
        "    return getattr(importlib.import_module(module), name)()\n\n\n"
        "def test_cpp_matches_python_line_for_line():\n"
        '    assert built("cpp").tick(1, 2)[1:] == built("python").tick(1, 2)[1:]\n'
    ),
    "two module:attribute targets": (
        'TARGETS = ("PKG.reference:Mover", "PKG.twin:MoverCpp")\n\n\n'
        "def test_cpp_matches_python_line_for_line(load):\n"
        "    python, cpp = (load(target)() for target in TARGETS)\n"
        "    assert cpp.tick(1, 2)[1:] == python.tick(1, 2)[1:]\n"
    ),
    "the file's docstring": (
        '"""Holds MoverCpp equal to Mover: the same ticks give the same lines."""\n'
        "from PKG import parity_kit\n\n\n"
        "def test_cpp_matches_python_line_for_line():\n"
        '    assert parity_kit.log_of("cpp") == parity_kit.log_of("python")\n'
    ),
}


@pytest.mark.parametrize("spelling", list(NAMED_INSIDE_A_STRING))
def test_ruling_1_a_whole_word_inside_a_string_names_a_side(language, make_repo, spelling):
    """A real parity file reaches its two sides by name (a recorder handed "module:attribute",
    a docstring that says what is held equal), so a string names a side as a NAME token does."""
    repo = mover_repo(make_repo, tests={PARITY_FILE: NAMED_INSIDE_A_STRING[spelling]})
    for side in ("Mover", "MoverCpp"):
        kinds = kinds_of_token_naming(repo.root / PARITY_FILE, side)
        assert kinds == {"STRING"}, "the oracle: named inside STRING tokens only"

    line = language.Language("cpp", strict=True)
    built = line.build("jtc", repo.module("reference").Mover)
    assert type(built) is repo.module("twin").MoverCpp
    assert line.rows()[0]["parity"] == [PARITY_FILE]


NAMED_ONLY_INSIDE_A_LONGER_WORD = {
    "longer identifiers": (
        "from PKG.drivers import MoverCppDriver, Mover_v2, xMover\n\n\n"
        "def test_Mover_against_MoverCpp_drivers():\n"
        "    assert MoverCppDriver and Mover_v2 and xMover\n"
    ),
    "longer words inside strings": (
        'LOGS = ("MoverCppDriver.log", "the_Mover_log", "xMoverCpp")\n\n\n'
        "def test_the_logs_are_named():\n"
        "    assert LOGS\n"
    ),
}


@pytest.mark.parametrize("spelling", list(NAMED_ONLY_INSIDE_A_LONGER_WORD))
def test_ruling_1_part_of_a_longer_word_names_no_side(language, make_repo, spelling):
    repo = mover_repo(make_repo, tests={PARITY_FILE: NAMED_ONLY_INSIDE_A_LONGER_WORD[spelling]})
    for side in ("Mover", "MoverCpp"):
        assert kinds_of_token_naming(repo.root / PARITY_FILE, side) == set(), "the oracle"

    assert {"Mover", "MoverCpp"} <= sides_said_unnamed(runs_python(language, repo))


# Each file holds the good parity test, both names in code, and one thing Python cannot read.
NOT_READABLE_PYTHON = {
    "a bracket never closed": PARITY.encode() + b"\n\nCASES = [\n    (1, 2),\n",
    "a triple-quoted string never closed": PARITY.encode() + b'\n\nNOTES = """never closed\n',
    "a dedent to no earlier level": (
        PARITY.encode() + b"\n\ndef test_again():\n        assert MoverCpp\n    assert Mover\n"
    ),
    "an encoding line that names no codec": b"# -*- coding: no-such-codec -*-\n" + PARITY.encode(),
}


@pytest.mark.parametrize("broken", list(NOT_READABLE_PYTHON))
def test_ruling_1_a_parity_file_tokenize_cannot_read_does_not_count(language, make_repo, broken):
    """A file Python cannot read is no test a runner collects, whatever words it holds."""
    repo = mover_repo(make_repo, tests={PARITY_FILE: NOT_READABLE_PYTHON[broken]})
    path = repo.root / PARITY_FILE
    with pytest.raises((tokenize.TokenError, SyntaxError)):  # the oracle: tokenize itself
        kinds_of_token_naming(path, "Mover")
    with pytest.raises(SyntaxError):  # and Python cannot compile it either
        compile(path.read_bytes(), str(path), "exec")

    why = runs_python(language, repo)
    assert f"{path.name} is not readable Python" in why, why


def test_ruling_1_an_unreadable_file_beside_a_good_one_is_left_out_of_the_record(
    language, make_repo
):
    broken = "tests/test_cpp_parity_broken.py"
    repo = mover_repo(
        make_repo,
        tests={PARITY_FILE: PARITY, broken: NOT_READABLE_PYTHON["a bracket never closed"]},
    )
    line = language.Language("cpp", strict=True)
    built = line.build("jtc", repo.module("reference").Mover)
    assert type(built) is repo.module("twin").MoverCpp, "one good file is enough"
    (row,) = line.rows()
    assert row["parity"] == [PARITY_FILE], "only a file that counts is recorded"
    assert set(row["parity_sha256"]) == {PARITY_FILE}
    assert language.find(repo.target("reference:Mover"))["parity"] == [PARITY_FILE]


# --------------------------------------------------------------------------------------------
# Ruling 2. A cpp_arguments row with no string value: the parity file names the short name of
# `python` and every KEY of cpp_arguments.
# --------------------------------------------------------------------------------------------

FLAG_FACTORY = '''\
"""A part whose own factory takes the language as a flag, not as a word."""

CALLS = []


def tree_controller(repo, tree, *, use_cpp=False, threads=1):
    CALLS.append({"tree": tree, "engine": "cpp" if use_cpp else "python", "threads": threads})
    return CALLS[-1]
'''
FLAG_ROW = {
    "python": "PKG.factory:tree_controller",
    "cpp_arguments": {"use_cpp": True, "threads": 4},  # no value is a string
    "parity": "tests/test_cpp_tree.py",
}
PYTHON_ENGINE_ONLY = (
    "from PKG.factory import tree_controller\n\n\n"
    "def test_the_tree_ticks():\n"
    '    assert tree_controller("repo", "Tree")["engine"] == "python"\n'
)
# name of the case -> (the parity file, the keys of cpp_arguments it names)
FLAG_PARITY = {
    "the factory alone": (PYTHON_ENGINE_ONLY, []),
    "the factory and one key": (
        PYTHON_ENGINE_ONLY + '    assert tree_controller("repo", "Tree", use_cpp=True)\n',
        ["use_cpp"],
    ),
    "the factory and every key": (
        PYTHON_ENGINE_ONLY + '    assert tree_controller("repo", "Tree", use_cpp=True, threads=4)\n',
        ["use_cpp", "threads"],
    ),
}


@pytest.mark.parametrize("names", list(FLAG_PARITY))
def test_ruling_2_a_row_with_no_string_value_needs_every_key_named(language, make_repo, names):
    """WHY (contract 9.2): `{ use_cpp = true }` has no word for the C++ side, so a test of the
    Python engine alone would "name both sides"; the keys are the only words the row gives."""
    parity, named_keys = FLAG_PARITY[names]
    repo = make_repo(
        {"factory": FLAG_FACTORY}, rows=[FLAG_ROW], tests={"tests/test_cpp_tree.py": parity}
    )
    factory = repo.module("factory")
    line = language.Language("cpp")
    tree = line.build("tree", factory.tree_controller, "repo", "PickLoop")
    (row,) = line.rows()

    if set(named_keys) == set(FLAG_ROW["cpp_arguments"]):
        assert (row["ran"], tree["engine"], tree["threads"]) == ("cpp", "cpp", 4), row["why"]
        assert row["arguments"] == {"use_cpp": True, "threads": 4}
        assert row["parity"] == ["tests/test_cpp_tree.py"]
        return
    never_named = set(FLAG_ROW["cpp_arguments"]) - set(named_keys)
    assert (row["ran"], tree["engine"], tree["threads"]) == ("python", "python", 1), (
        f"the C++ engine ran on a test that never names {sorted(never_named)}"
    )
    unnamed = sides_said_unnamed(row["why"])
    assert never_named <= unnamed
    assert not {"tree_controller", *named_keys} & unnamed
    with pytest.raises(language.NoImplementation):
        language.Language("cpp", strict=True).choose("tree", factory.tree_controller)


# --------------------------------------------------------------------------------------------
# Ruling 4. On a strict line rows() and report() raise NoImplementation for any row that is not
# as asked. (Ruling 3, strict only turns on, is pinned in the hostile file.)
# --------------------------------------------------------------------------------------------


def test_ruling_4_a_strict_line_refuses_to_report_a_part_that_fell_back(language, make_repo):
    repo = mover_repo(make_repo, tests={})  # no parity test: C++ does not count
    reference = repo.module("reference")
    mixed = language.Language("cpp")
    wiring = wiring_of(jtc=mixed.build("jtc", reference.Mover))
    (row,) = mixed.rows(wiring)
    assert (row["asked"], row["ran"], row["as_asked"]) == ("cpp", "python", False)
    assert mixed.report(wiring).splitlines()[0] == "language: asked cpp; 0 of 1 parts ran C++"

    strict = language.Language.of(mixed, strict=True)  # the same line, asked strict
    for record in (strict.rows, strict.report):
        for table in ((), (wiring,)):
            with pytest.raises(language.NoImplementation) as refusal:
                record(*table)
            assert "jtc" in str(refusal.value), "the refusal names the part"


def test_ruling_4_a_strict_line_refuses_a_table_that_holds_the_other_side(language, make_repo):
    """Rulings 4 and 7 together: the table's field is recorded as what it holds, that row is
    not as asked, and a strict line refuses it."""
    repo = mover_repo(make_repo)
    reference, twin = repo.module("reference"), repo.module("twin")
    strict = language.Language("cpp", strict=True)
    assert type(strict.build("jtc", reference.Mover)) is twin.MoverCpp
    assert [row["as_asked"] for row in strict.rows()] == [True], "without the table: as asked"

    wiring = wiring_of(jtc=reference.Mover())  # the table that runs holds a Python Mover
    for record in (strict.rows, strict.report):
        with pytest.raises(language.NoImplementation) as refusal:
            record(wiring)
        assert "jtc" in str(refusal.value)


# --------------------------------------------------------------------------------------------
# Ruling 5. A twin that subclasses the reference and defines none of its outside does not count.
# --------------------------------------------------------------------------------------------

SUBCLASS_TWINS = {
    "an empty body": "class MoverCpp(Mover):\n    pass\n",
    "only private names": (
        "class MoverCpp(Mover):\n"
        "    _library = None\n\n"
        "    def _handle(self):\n"
        "        return self._library\n"
    ),
    "only a name the reference does not have": (
        'class MoverCpp(Mover):\n    implementation = "cpp"\n'
    ),
}


@pytest.mark.parametrize("body", list(SUBCLASS_TWINS))
def test_ruling_5_a_subclass_twin_that_defines_none_of_the_outside_does_not_count(
    language, make_repo, body
):
    """WHY (contract 9.5): every name a caller uses is inherited, so the reference's code is all
    that runs, and the record would say C++ ran."""
    twin = '"""The C++ twin. To be ported."""\nfrom PKG.reference import Mover\n\n\n'
    repo = mover_repo(make_repo, modules={"twin": twin + SUBCLASS_TWINS[body]})
    assert repo.module("twin").MoverCpp().tick(1, 2)[0] == "python", "what would really run"

    why = runs_python(language, repo)
    assert "subclass" in why and "MoverCpp" in why, why


# --------------------------------------------------------------------------------------------
# Ruling 6. Parity files are test files: only test_*.py and *_test.py matches count.
# --------------------------------------------------------------------------------------------

EVERY_PYTHON_FILE = {**ROW, "parity": "tests/*.py"}


@pytest.mark.parametrize(
    "name, counts",
    [
        ("test_mover_parity.py", True),
        ("mover_parity_test.py", True),
        ("mover_parity.py", False),
        ("mover_parity_tests.py", False),
        ("testing_the_mover.py", False),
        ("conftest.py", False),
    ],
)
def test_ruling_6_only_a_test_module_counts_as_a_parity_file(language, make_repo, name, counts):
    """Every file here holds the good parity test; only its name differs."""
    repo = mover_repo(make_repo, rows=[EVERY_PYTHON_FILE], tests={f"tests/{name}": PARITY})
    if not counts:
        assert name in runs_python(language, repo), "the why names the file that is no test"
        return
    line = language.Language("cpp", strict=True)
    built = line.build("jtc", repo.module("reference").Mover)
    assert type(built) is repo.module("twin").MoverCpp
    assert line.rows()[0]["parity"] == [f"tests/{name}"]


def test_ruling_6_a_helper_module_beside_the_test_is_left_out_of_the_record(language, make_repo):
    repo = mover_repo(
        make_repo,
        rows=[EVERY_PYTHON_FILE],
        tests={PARITY_FILE: PARITY, "tests/parity_kit.py": PARITY},
    )
    line = language.Language("cpp", strict=True)
    line.build("jtc", repo.module("reference").Mover)
    (row,) = line.rows()
    assert row["parity"] == [PARITY_FILE] and set(row["parity_sha256"]) == {PARITY_FILE}


# --------------------------------------------------------------------------------------------
# Ruling 7. rows(table) reports what the table holds.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("word", ["python", "cpp"])
def test_ruling_7_a_field_never_offered_that_is_a_declared_cpp_twin_ran_cpp(
    language, make_repo, word
):
    """A cell that hard-wires `jtc=MoverCpp(...)` on its table (how cells were written before
    the line) runs C++ whatever the line says: the package's own row declares that class as the
    C++ side, so the record says cpp."""
    repo = mover_repo(make_repo)
    twin = repo.module("twin")
    line = language.Language(word)
    wiring = wiring_of(jtc=twin.MoverCpp(), hw=object())
    assert wiring.jtc.tick(1, 2)[0] == "cpp", "what really runs"

    record = by_part(line.rows(wiring))
    jtc, hw = record["jtc"], record["hw"]
    assert (jtc["asked"], jtc["ran"], jtc["as_asked"]) == (word, "cpp", word == "cpp")
    assert jtc["target"] == repo.target("twin:MoverCpp")
    assert "bound directly on the table" in jtc["why"]
    assert hw["ran"] == "python" and "bound directly on the table" in hw["why"]
    assert line.report(wiring).splitlines()[0] == f"language: asked {word}; 1 of 2 parts ran C++"


# name of the case -> (the line's word, what the line builds, what the table holds instead)
OTHER_SIDE_ON_THE_TABLE = {
    "the line chose C++ and the table holds the Python reference": ("cpp", "cpp", "python"),
    "the line chose Python and the table holds the C++ twin": ("python", "python", "cpp"),
}


@pytest.mark.parametrize("case", list(OTHER_SIDE_ON_THE_TABLE))
def test_ruling_7_a_field_named_after_a_part_is_recorded_as_what_it_holds(
    language, make_repo, case
):
    """A cell builds `jtc` through the line and, a refactor later, rebuilds the field directly:
    the row for `jtc` says what the table that runs holds, not what the line chose."""
    word, line_builds, table_holds = OTHER_SIDE_ON_THE_TABLE[case]
    repo = mover_repo(make_repo)
    kinds = {"python": repo.module("reference").Mover, "cpp": repo.module("twin").MoverCpp}
    targets = {"python": repo.target("reference:Mover"), "cpp": repo.target("twin:MoverCpp")}
    line = language.Language(word)
    built = line.build("jtc", kinds["python"])
    assert type(built) is kinds[line_builds]

    as_built = by_part(line.rows(wiring_of(jtc=built)))["jtc"]
    assert (as_built["ran"], as_built["target"], as_built["as_asked"]) == (
        line_builds,
        targets[line_builds],
        True,
    ), "control: the table holds what the line built"

    wiring = wiring_of(jtc=kinds[table_holds]())
    assert wiring.jtc.tick(1, 2)[0] == table_holds, "what really runs"
    row = by_part(line.rows(wiring))["jtc"]
    assert (row["asked"], row["ran"], row["as_asked"]) == (word, table_holds, False)
    assert row["target"] == targets[table_holds]
    ran_cpp = int(table_holds == "cpp")
    first = line.report(wiring).splitlines()[0]
    assert first == f"language: asked {word}; {ran_cpp} of 1 parts ran C++"


# --------------------------------------------------------------------------------------------
# Ruling 8. A library path is a key: choose() records ran cpp with that path, find() is None.
# --------------------------------------------------------------------------------------------


@pytest.fixture
def library(tmp_path) -> str:
    """The absolute path of a compiled block, as like_keras keys a node it declares native."""
    path = tmp_path / "build" / "kpi" / "libarm_controller.so"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x7fELF not really")
    assert path.is_absolute()
    return str(path)


@pytest.mark.parametrize("word", ["cpp", "python"])
def test_ruling_8_choose_given_a_library_path_records_ran_cpp_with_that_path(
    language, library, word
):
    """The part IS a compiled block, so C++ runs whatever the line says, and the record says so."""
    line = language.Language(word)
    choice = line.choose("cell.arm", library)
    assert (choice.part, choice.asked, choice.language) == ("cell.arm", word, "cpp")
    assert choice.target == library and choice.why.strip()
    (row,) = line.rows()
    assert (row["asked"], row["ran"], row["target"]) == (word, "cpp", library)
    assert row["as_asked"] is (word == "cpp")
    assert line.report().splitlines()[0] == f"language: asked {word}; 1 of 1 parts ran C++"


def test_ruling_8_a_strict_python_line_refuses_a_part_that_is_a_library(language, library):
    """Strict: "refuse to start if any part would not run what was asked", at the part's own
    call or when the record is made."""
    strict = language.Language("python", strict=True)
    with pytest.raises(language.NoImplementation) as refusal:
        strict.choose("cell.arm", library)
        strict.rows()
    assert "cell.arm" in str(refusal.value)


@pytest.mark.parametrize("word", ["cpp", "python"])
def test_ruling_8_find_given_a_library_path_is_none(language, library, word):
    assert language.find(library) is None
    assert language.find(library, word) is None


# --------------------------------------------------------------------------------------------
# Ruling 9. A manifest that cannot be read raises under either word: ValueError naming the file.
# --------------------------------------------------------------------------------------------

MALFORMED_MANIFESTS = {
    "a table header never closed": (
        'schema = "robot-sdk-declaration/1"\n\n'
        '[[implementations\npython = "PKG.reference:Mover"\ncpp = "PKG.twin:MoverCpp"\n'
    ),
    "a string never closed": (
        '[[implementations]]\npython = "PKG.reference:Mover\ncpp = "PKG.twin:MoverCpp"\n'
    ),
    "a key written twice": (
        '[[implementations]]\npython = "PKG.reference:Mover"\npython = "PKG.reference:Mover"\n'
    ),
    "bytes that are not UTF-8": b'schema = "robot-sdk-declaration/1"\none_line = "caf\xe9"\n',
}


@pytest.mark.parametrize("word", ["python", "cpp"])
@pytest.mark.parametrize("malformed", list(MALFORMED_MANIFESTS))
def test_ruling_9_a_malformed_manifest_raises_naming_the_file(
    language, make_repo, malformed, word
):
    """WHY (contract 9.9): a malformed robot-sdk.toml is a packaging bug; the line does not
    guess around it, also not when it would have run Python anyway."""
    repo = mover_repo(make_repo, manifest=MALFORMED_MANIFESTS[malformed])
    with pytest.raises(ValueError):  # the oracle: Python's own TOML reader refuses the file
        tomllib.loads(repo.manifest.read_bytes().decode("utf-8"))
    reference = repo.module("reference")

    line = language.Language(word)
    for call in (line.choose, line.build):
        with pytest.raises(ValueError) as refusal:
            call("jtc", reference.Mover)
        message = str(refusal.value)
        assert "robot-sdk.toml" in message and repo.root.name in message, (
            f"under {word!r} the error does not name the file: {message!r}"
        )
    assert reference.CALLS == [], "nothing was built"
    assert line.rows() == [], "and nothing was recorded"

    with pytest.raises(ValueError) as refusal:
        language.find(repo.target("reference:Mover"))
    assert "robot-sdk.toml" in str(refusal.value) and repo.root.name in str(refusal.value)


# --------------------------------------------------------------------------------------------
# Ruling 10. find() never raises for a part it cannot locate: it is "no row".
# --------------------------------------------------------------------------------------------

NESTED_PART = "class Part:\n    def tick(self):\n        return 1\n"


@pytest.fixture
def nested_checkout(tmp_path, monkeypatch, throwaway_packages):
    """The smallest tree that shows the reported `KeyError: 'kpi'`: a checkout whose package
    holds a NAMESPACE sub-package (a folder with no __init__.py), nothing of it imported yet.

        <checkout>/robot-sdk.toml           (no row for the part)
        <checkout>/src/<package>/__init__.py  (left out when the package is a namespace too)
        <checkout>/src/<package>/inner/part.py
    """

    def make(parent: str) -> str:
        package = f"ruling_{uuid.uuid4().hex[:12]}"
        checkout = tmp_path / package
        inner = checkout / "src" / package / "inner"
        inner.mkdir(parents=True)
        if parent == "a regular package":
            (checkout / "src" / package / "__init__.py").write_text('"""Throwaway."""\n')
        (inner / "part.py").write_text(NESTED_PART, encoding="utf-8")
        (checkout / "robot-sdk.toml").write_text(toml_rows([]), encoding="utf-8")
        monkeypatch.syspath_prepend(str(checkout / "src"))
        throwaway_packages.append(package)
        assert package not in sys.modules, "the parent is not imported"
        return package

    return make


def answer_of(call, asked: str, *, may_refuse: tuple = ()):
    """What `call` answers. Any exception but the refusals in `may_refuse` is the defect: it is
    reported in plain words, with what was asked."""
    try:
        return call()
    except may_refuse:
        raise
    except Exception as error:  # noqa: BLE001 - the whole point is that nothing else escapes
        pytest.fail(
            f"{asked} raised {type(error).__name__}: {error}; a part that cannot be located "
            "is no row (contract 9.10)"
        )


def assert_no_row(language, key: str) -> None:
    """`key` names a part the reader cannot locate: find() answers None, the line runs Python
    and says no C++ implementation is declared, and a strict line refuses."""
    assert answer_of(lambda: language.find(key), f"find({key!r})") is None
    assert answer_of(lambda: language.find(key, "cpp"), f"find({key!r}, 'cpp')") is None

    line = language.Language("cpp")
    choice = answer_of(lambda: line.choose("part", key), f"choose('part', {key!r})")
    assert (choice.asked, choice.language, choice.target) == ("cpp", "python", key)
    assert choice.why.startswith(NO_ROW_WHY), choice.why
    assert [(row["ran"], row["why"]) for row in line.rows()] == [("python", choice.why)]

    with pytest.raises(language.NoImplementation) as refusal:
        answer_of(
            lambda: language.Language("cpp", strict=True).choose("part", key),
            f"a strict choose('part', {key!r})",
            may_refuse=(language.NoImplementation,),
        )
    assert "part" in str(refusal.value) and choice.why in str(refusal.value)

    python = answer_of(
        lambda: language.Language("python").choose("part", key), "choose under python"
    )
    assert (python.language, python.target) == ("python", key)


@pytest.mark.parametrize("parent", ["a regular package", "a namespace package"])
@pytest.mark.parametrize("module", ["part", "no_such_module"])
def test_ruling_10_a_namespace_sub_package_whose_parent_is_not_imported_is_no_row(
    language, nested_checkout, parent, module
):
    """The reported case. Reading `<package>.inner.<module>` from source without importing
    `<package>` made importlib look the parent up in sys.modules: `KeyError: '<package>'`."""
    package = nested_checkout(parent)
    key = f"{package}.inner.{module}:Part"
    assert_no_row(language, key)
    assert package not in sys.modules, "and deciding imported nothing"

    if module == "part":  # the part is real: mixed mode hands back the very class
        loaded = language.Language("cpp").choose("part", key).load()
        assert loaded.__name__ == "Part" and loaded().tick() == 1


def test_ruling_10_a_module_that_cannot_be_found_is_no_row(language, make_repo):
    repo = mover_repo(make_repo)
    nowhere = f"no_such_package_{uuid.uuid4().hex[:12]}"
    for key in (
        f"{nowhere}.controllers:Mover",  # no package of that name on the path at all
        repo.target("no_such_module:Mover"),  # a real package, no such module in it
        repo.target("no_such_folder.reference:Mover"),  # nor such a sub-package
    ):
        assert_no_row(language, key)


# --------------------------------------------------------------------------------------------
# Ruling 11. The two known limits are written in the module docstring.
# --------------------------------------------------------------------------------------------


def test_ruling_11_the_module_docstring_has_a_known_limits_section_naming_both(language):
    """Not fixed here, so a reader must be told: (1) two rows for one part where one is a
    re-export renamed with `as`; (2) a twin bound differently in `if` / `else` is checked
    against the class read from source."""
    lines = (language.__doc__ or "").splitlines()
    headings = [number for number, line in enumerate(lines) if re.match(r"\s*Known limits\b", line)]
    assert headings, 'the module docstring has no line that starts with the heading "Known limits"'
    limits = "\n".join(lines[headings[0] + 1 :])

    assert re.search(r"\bre-exports?\b", limits), "limit 1: a re-export ..."
    assert re.search(whole_word("as"), limits), "... renamed with `as`"
    assert re.search(r"\brows?\b", limits), "... gives two rows for one part"
    assert re.search(whole_word("if"), limits) and re.search(whole_word("else"), limits), (
        "limit 2: a twin bound differently in `if` / `else`"
    )
    assert re.search(r"\bsource\b", limits), "... is checked against the class read from source"


# --------------------------------------------------------------------------------------------
# Ruling 14 (2026-12-02 13:30). The parity gate stops at the first file that counts: matched test
# files are tried smallest first, a cheap byte search rules out a file that cannot name both
# sides, and the first file that tokenizes and names both (with a def test_) makes C++ count; no
# further file is tokenized. Choice.parity and the row's parity name that ONE file.
# --------------------------------------------------------------------------------------------

# Three parity files that all count, padded so the order by size is the REVERSE of the order by
# name: the smallest is the one a sort by name would try last.
# WHY each file opens with its own first line: the `tokenized` spy tells files apart by the first
# line the tokenizer reads. With one shared first line a module that tokenized all three passed.
COUNTING_BY_SIZE = {
    "tests/test_cpp_parity_a.py": "# parity file a\n" + PARITY + "\n\n" + "PADDING = 1\n" * 40,
    "tests/test_cpp_parity_b.py": "# parity file b\n" + PARITY + "\n\n" + "PADDING = 1\n" * 20,
    "tests/test_cpp_parity_c.py": "# parity file c\n" + PARITY,
}
SMALLEST_COUNTING = "tests/test_cpp_parity_c.py"

# The smallest file of all, which tokenize chokes on (a bracket and a triple-quoted string never
# closed) and which holds neither side's name: the byte search alone must rule it out.
CHOKES_TOKENIZE = b'CASES = [\n    (1,\nNOTES = """never closed\n'
CHOKING_FILE = "tests/test_cpp_parity_0.py"


@pytest.fixture
def tokenized(monkeypatch) -> list[bytes]:
    """The first line of every file Python's tokenizer is asked to read while the test runs.
    Each read starts with tokenize.detect_encoding (tokenize.tokenize calls it too), so wrapping
    it sees every file, whichever tokenizer entry the module uses."""
    seen: list[bytes] = []
    real = tokenize.detect_encoding

    def spy(readline):
        first = readline()
        seen.append(first)
        replay = iter([first])
        return real(lambda: next(replay, None) or readline())

    monkeypatch.setattr(tokenize, "detect_encoding", spy)
    return seen


def first_lines_of(repo: Repo, names) -> dict[bytes, str]:
    return {(repo.root / name).read_bytes().splitlines(keepends=True)[0]: name for name in names}


def test_ruling_14_with_three_files_that_count_parity_names_only_the_smallest(
    language, make_repo, tokenized
):
    """WHY (ruling 14): the gate's claim is "a test that names both sides exists"; one file
    proves it, and start-up must stay cheap with ten parts on a line."""
    repo = mover_repo(make_repo, tests=COUNTING_BY_SIZE)
    sizes = {name: (repo.root / name).stat().st_size for name in COUNTING_BY_SIZE}
    assert min(sizes, key=sizes.get) == SMALLEST_COUNTING == max(sizes), "the fixture's order"
    for name in COUNTING_BY_SIZE:  # the oracle: each file on its own would count
        for side in ("Mover", "MoverCpp"):
            assert "NAME" in kinds_of_token_naming(repo.root / name, side)
    del tokenized[:]  # what the oracle read is not what the module read
    digest = hashlib.sha256((repo.root / SMALLEST_COUNTING).read_bytes()).hexdigest()

    line = language.Language("cpp", strict=True)
    choice = line.choose("jtc", repo.module("reference").Mover)
    assert choice.language == "cpp"
    assert choice.parity == (SMALLEST_COUNTING,), f"ruling 14: one file, the smallest: {choice.parity}"
    (row,) = line.rows()
    assert row["parity"] == [SMALLEST_COUNTING]
    assert row["parity_sha256"] == {SMALLEST_COUNTING: digest}
    found = language.find(repo.target("reference:Mover"))
    assert found["parity"] == [SMALLEST_COUNTING]

    lines = first_lines_of(repo, COUNTING_BY_SIZE)
    read = [lines[first] for first in tokenized if first in lines]
    assert set(read) == {SMALLEST_COUNTING}, (
        f"ruling 14: no file is tokenized after the first that counts; tokenized {read}"
    )


def test_ruling_14_a_file_that_cannot_count_is_never_tokenized_even_when_smallest(
    language, make_repo, tokenized
):
    repo = mover_repo(make_repo, tests={**COUNTING_BY_SIZE, CHOKING_FILE: CHOKES_TOKENIZE})
    choking = repo.root / CHOKING_FILE
    assert choking.stat().st_size < min(
        (repo.root / name).stat().st_size for name in COUNTING_BY_SIZE
    ), "the fixture: the file that cannot count is the smallest of all"
    assert b"Mover" not in choking.read_bytes(), "the fixture: it names no side, even as bytes"
    with pytest.raises((tokenize.TokenError, SyntaxError)):  # the oracle: tokenize chokes on it
        kinds_of_token_naming(choking, "Mover")
    del tokenized[:]

    line = language.Language("cpp")
    choice = line.choose("jtc", repo.module("reference").Mover)
    assert choice.language == "cpp", choice.why
    assert CHOKES_TOKENIZE.splitlines(keepends=True)[0] not in tokenized, (
        "the file that cannot name both sides was handed to the tokenizer; the byte search "
        "must rule it out first"
    )
    assert choice.parity == (SMALLEST_COUNTING,), f"ruling 14: one file, the smallest: {choice.parity}"
    assert line.rows()[0]["parity"] == [SMALLEST_COUNTING]


def test_ruling_14_a_smallest_file_that_names_a_side_only_in_a_comment_gives_way_to_the_next(
    language, make_repo
):
    """The byte search lets a comment-only file through (its bytes hold both names); tokenize
    then rules it out, and the next file by size is tried."""
    commented = "tests/test_cpp_parity_0.py"
    only_in_a_comment = NAMED_ONLY_IN_A_COMMENT["both sides, in a commented-out comparison"][0]
    repo = mover_repo(make_repo, tests={**COUNTING_BY_SIZE, commented: only_in_a_comment})
    assert (repo.root / commented).stat().st_size < (repo.root / SMALLEST_COUNTING).stat().st_size

    line = language.Language("cpp", strict=True)
    choice = line.choose("jtc", repo.module("reference").Mover)
    assert choice.parity == (SMALLEST_COUNTING,)
    assert line.rows()[0]["parity_sha256"] == {
        SMALLEST_COUNTING: hashlib.sha256((repo.root / SMALLEST_COUNTING).read_bytes()).hexdigest()
    }


def test_ruling_14_with_no_file_counting_the_why_names_the_side_nobody_names(
    language, make_repo
):
    """Every file names the Python side and none names the C++ side: no file counts, and the
    why says which side is missing (the nearest miss), never only that nothing matched."""
    without_twin = (
        "from PKG.reference import Mover\n\n\n"
        "def test_the_reference_ticks():\n"
        "    assert Mover().tick(1, 2)\n"
    )
    files = {
        "tests/test_cpp_parity_a.py": without_twin + "\n" + "PADDING = 1\n" * 20,
        "tests/test_cpp_parity_b.py": without_twin,
        CHOKING_FILE: CHOKES_TOKENIZE,
    }
    repo = mover_repo(make_repo, tests=files)
    why = runs_python(language, repo)
    unnamed = sides_said_unnamed(why)
    assert "MoverCpp" in unnamed, why
    assert "Mover" not in unnamed, f"every file names Mover in code, yet the why says not: {why}"


# --------------------------------------------------------------------------------------------
# Packaging: the version, the entry point like_keras loads, and docs/language.md
# --------------------------------------------------------------------------------------------

FENCED_BLOCK = re.compile(r"^```(\w+)[^\n]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
FIRST_REPORT_LINE = re.compile(r"language: asked (python|cpp); \d+ of \d+ parts ran C\+\+")


def checkout_of(language) -> Path:
    """The source checkout the module under test lives in (<checkout>/src/robot_msgs/language.py)."""
    return Path(language.__file__).resolve().parents[2]


def project_of(language) -> dict:
    """pyproject.toml's [project] table, read from the file: the environment's installed
    metadata can be older than the checkout."""
    pyproject = checkout_of(language) / "pyproject.toml"
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]


def language_doc(language) -> str:
    doc = checkout_of(language) / "docs" / "language.md"
    assert doc.is_file(), f"{doc} does not exist: the language line has no page of its own yet"
    return doc.read_text(encoding="utf-8")


def fenced(text: str, kind: str) -> list[str]:
    return [body for name, body in FENCED_BLOCK.findall(text) if name == kind]


def test_packaging_the_version_agrees_in_both_places_and_is_0_21_or_later(language):
    """WHY "or later" and not one literal: `robot_msgs.language` arrived in 0.21.0 (an additive
    change, so the minor version moved; main took 0.19 and 0.20 while it was built). A test that
    pins one version is broken by the next unrelated release, which is what happened to 0.19."""
    import robot_msgs

    declared, imported = project_of(language)["version"], robot_msgs.__version__
    assert declared == imported, f"pyproject.toml says {declared}, robot_msgs.__version__ {imported}"
    major, minor = (int(number) for number in imported.split(".")[:2])
    assert (major, minor) >= (0, 21), f"robot_msgs.language needs 0.21.0 or later, this is {imported}"


def test_packaging_like_keras_finds_the_line_through_its_entry_point(language):
    points = project_of(language)["entry-points"]["like_keras.implementations"]
    assert points == {"robot_msgs": "robot_msgs.language:find"}
    module, _, name = points["robot_msgs"].partition(":")
    assert getattr(importlib.import_module(module), name) is language.find


def test_packaging_the_doc_shows_the_line_a_row_and_the_first_report_line(language):
    text = language_doc(language)
    assert 'LANGUAGE = "python"' in text, "THE LINE, as a user writes it"
    assert FIRST_REPORT_LINE.search(text), 'the first printed line: "language: asked cpp; N of M parts ran C++"'

    shown = [block for block in fenced(text, "toml") if "[[implementations]]" in block]
    assert shown, "docs/language.md shows no ```toml block holding an [[implementations]] row"
    for block in shown:
        rows = tomllib.loads(block)["implementations"]
        assert rows, block
        for row in rows:  # each row shown is one a package could paste (contract section 3)
            assert isinstance(row.get("python"), str) and ":" in row["python"], row
            assert isinstance(row.get("parity"), str) and row["parity"], row
            assert ("cpp" in row) != ("cpp_arguments" in row), f"exactly one of cpp / cpp_arguments: {row}"


def test_packaging_every_doc_block_marked_runs_executes(language, tmp_path):
    """A ```python block whose first line is the comment `# runs` is an example a reader can
    paste and run as it stands; each is run here in a fresh interpreter, so the page cannot
    drift from the module."""
    blocks = [
        block for block in fenced(language_doc(language), "python")
        if block.lstrip().startswith("# runs")
    ]
    assert blocks, "docs/language.md has no ```python block that starts with `# runs`"

    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment["PYTHONPATH"] = str(checkout_of(language) / "src")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for number, block in enumerate(blocks, start=1):
        done = subprocess.run(
            [sys.executable, "-c", block],
            capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=120,
        )
        assert done.returncode == 0, (
            f"`# runs` block {number} of docs/language.md does not run:\n{block}\n{done.stderr[-2000:]}"
        )
