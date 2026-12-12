"""The language line against the real repositories on this machine (attack round 1).

`tests/test_language.py` is the ruler: throwaway packages, one clause at a time. This file points
`robot_msgs.language` at the code a robot stack really runs (robot_controllers, robot_bt,
robot_skills, like_keras, read-only) and checks what the line answers against what is true there.

WHY (Zach, 2026-12-02): "With 1 click I want to be able to switch between running the code stack
in cpp or python ... for the same inputs we get the same outputs". A switch that is right on
fixtures and wrong on the two parts that exist (the joint trajectory controller and the tree
controller) is not a switch.

How a real checkout gets its rows without being edited: each test stages a throwaway checkout in
`tmp_path` (a copy of the real robot-sdk.toml plus the `[[implementations]]` rows the contract
shows, `src/` and `tests/` as links to the real folders) and runs a fresh interpreter with the
staged `src/` first on the path. WHY a fresh interpreter: `importlib.util.find_spec` answers from
`sys.modules` once a package is imported, and bytecode is switched off there so nothing is
written into a checkout a peer is working in.

What is true is taken from an oracle the resolver does not share: the public names of the BUILT
objects (`dir()` of a constructed Python controller and of a constructed C++ one), the package's
own `cpp_available()`, `hashlib` over the real parity files.

Tests marked `OTHER_REPOSITORY` reproduce a break whose fix is not in robot_msgs (the real
function the contract's row names has another signature, or does not exist yet). They are xfail
so this lane's run stays readable; `--runxfail` shows the failure.

Run:
    PYTHONPATH=src python -m pytest tests/test_language_real_repos.py -q -p no:cacheprovider -rxs
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path

import pytest

from robot_msgs import language

SRC = Path(language.__file__).resolve().parents[1]  # the src/ the module under test lives in
HOME = Path.home()
# Where the real source checkouts sit on a development machine (the ruler's REAL_CHECKOUTS rule).
ROBOT_CONTROLLERS = HOME / "robot_controllers"  # main
ROBOT_CONTROLLERS_PORT = HOME / "robot_controllers_wt_cpp_jtc"  # branch cpp/jtc-v2: the C++ port
ROBOT_BT = HOME / "robot_bt"
ROBOT_SKILLS = HOME / "robot_skills"
LIKE_KERAS = HOME / "like_keras"
JTC_CHECKOUTS = {"main": ROBOT_CONTROLLERS, "cpp-jtc-v2": ROBOT_CONTROLLERS_PORT}

START_UP_BUDGET_MS = 50.0  # choose() runs once per part at start-up
LACKS = "the C++ implementation lacks: "
MARK = "@@RESULT@@"

JTC = "robot_controllers.controllers.joint_trajectory:JointTrajectoryController"
JTC_CPP = "robot_controllers.controllers.joint_trajectory_cpp:JointTrajectoryControllerCpp"
JTC_AVAILABLE = "robot_controllers.controllers.joint_trajectory_cpp:cpp_available"
TREE = "robot_behaviour_tree.cpp_controller:tree_controller"

# The rows exactly as the contract (section 3) shows them.
JTC_ROW = f"""
[[implementations]]
python        = "{JTC}"
cpp           = "{JTC_CPP}"
cpp_available = "{JTC_AVAILABLE}"
parity        = "tests/test_cpp_parity*.py"
"""
TREE_ROW = f"""
[[implementations]]
python        = "{TREE}"
cpp_arguments = {{ engine = "cpp", engine_clock_timeout = true }}
cpp_available = "robot_behaviour_tree.cpp_controller:cpp_available"
parity        = "tests/test_cpp_*.py"
"""

OTHER_REPOSITORY = pytest.mark.xfail(
    strict=False,
    reason="reproduced on the real checkout; the fix is in that repository, not in robot_msgs",
)


# --------------------------------------------------------------------------------------------
# Staging a real checkout, and running a probe in a fresh interpreter
# --------------------------------------------------------------------------------------------


def real(checkout: Path) -> Path:
    """The checkout, or a skip: these tests read sibling checkouts of a development machine."""
    if not (checkout / "robot-sdk.toml").is_file():
        pytest.skip(f"no source checkout at {checkout} on this machine")
    return checkout.resolve()


def without_rows(text: str) -> str:
    """robot-sdk.toml text with any [[implementations]] tables it already holds dropped, so the
    staged copy holds exactly the rows a test writes (two rows for one part are refused)."""
    kept, dropping = [], False
    for line in text.splitlines():
        if line.strip().startswith("["):
            dropping = line.strip().startswith("[[implementations]]")
        if not dropping:
            kept.append(line)
    return "\n".join(kept) + "\n"


def stage(folder: Path, checkout: Path, rows: str, links=("src", "tests")) -> Path:
    """A throwaway checkout: the real robot-sdk.toml plus `rows`; the real folders as links."""
    folder.mkdir(parents=True)
    for name in links:
        (folder / name).symlink_to(checkout / name, target_is_directory=True)
    manifest = without_rows((checkout / "robot-sdk.toml").read_text(encoding="utf-8"))
    (folder / "robot-sdk.toml").write_text(manifest + rows, encoding="utf-8")
    return folder


PRELUDE = '''
import json, sys, time
OUT = {}

def attempt(label, call):
    """Run one step; an exception is a recorded answer, so one break does not hide the rest."""
    try:
        OUT[label] = call()
    except BaseException as error:
        OUT[label] = {"raised": type(error).__name__, "message": str(error)}
    return OUT[label]

def record(choice):
    return {"part": choice.part, "asked": choice.asked, "language": choice.language,
            "target": choice.target, "why": choice.why, "parity": list(choice.parity),
            "arguments": dict(choice.arguments)}

def timed(label, call):
    started = time.perf_counter()
    attempt(label, call)
    OUT[label + "_ms"] = (time.perf_counter() - started) * 1e3
'''
FINISH = f'\nprint("\\n{MARK}" + json.dumps(OUT, default=repr))\n'


def run_probe(code: str, *, paths, cwd: Path, argv=(), env=None, python=sys.executable) -> dict:
    """Run `code` in a fresh interpreter: this checkout's robot_msgs first, then `paths`."""
    full = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    full["PYTHONPATH"] = os.pathsep.join(str(path) for path in (SRC, *paths))
    full["PYTHONDONTWRITEBYTECODE"] = "1"  # never a .pyc into a checkout a peer is working in
    full.update(env or {})
    done = subprocess.run(
        [python, "-c", PRELUDE + code + FINISH, *(str(value) for value in argv)],
        capture_output=True, text=True, env=full, cwd=cwd, timeout=300,
    )
    _, found, result = done.stdout.rpartition(MARK)
    assert done.returncode == 0 and found, (
        f"the probe died before it could answer:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"
    )
    return json.loads(result)


def raised(answer) -> str:
    """"" when a probe step answered, else "ErrorType: message"."""
    if isinstance(answer, dict) and "raised" in answer:
        return f"{answer['raised']}: {answer['message']}"
    return ""


# The tokens whose text can name a side (contract 9.1); from 3.12 an f-string's text is
# FSTRING_MIDDLE tokens.
STRING_TOKENS = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}


def names_every_word_in_code(path: Path, words) -> bool:
    """True when `path` holds a `def test_...` and names every word as a NAME token or as a
    whole word inside a string, as Python's own tokenizer reads it; comments never count and a
    file tokenize cannot read never counts (contract 9.1)."""
    try:
        with path.open("rb") as file:
            tokens = list(tokenize.tokenize(file.readline))
    except (tokenize.TokenError, SyntaxError, UnicodeDecodeError, LookupError):
        return False
    names = [token.string for token in tokens if token.type == tokenize.NAME]
    strings = "\n".join(token.string for token in tokens if token.type in STRING_TOKENS)
    has_test = any(
        word == "def" and following.startswith("test_")
        for word, following in zip(names, names[1:])
    )
    return has_test and all(
        word in names
        or re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", strings)
        for word in words
    )


def parity_oracle(checkout: Path, pattern: str, words) -> dict[str, str]:
    """Every file matching `pattern` that COULD make C++ count (a test module holding a test
    function that names every word in code), with its sha256: the contract's check 3 written a
    second time, with nothing shared with the module."""
    good = {}
    for path in sorted(checkout.glob(pattern)):
        is_test_module = path.name.startswith("test_") or path.name.endswith("_test.py")
        if path.is_file() and is_test_module and names_every_word_in_code(path, words):
            name = path.relative_to(checkout).as_posix()
            good[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return good


def assert_records_the_smallest_file_that_counts(
    checkout: Path, oracle: dict[str, str], parity: list[str], sums: dict[str, str]
) -> None:
    """Ruling 14: the gate stops at the first file that counts, trying the smallest first, so
    the record names exactly ONE file of the oracle, one of the smallest, with its own digest.
    WHY amended (2026-12-02): this used to pin every matching file; one file proves the claim
    "a test that names both sides exists", and start-up must stay cheap."""
    assert oracle, "the real checkout holds a parity test naming both sides"
    assert len(parity) == 1, f"ruling 14: the record names one parity file, not {parity}"
    sizes = {name: (checkout / name).stat().st_size for name in oracle}
    smallest = {name for name, size in sizes.items() if size == min(sizes.values())}
    assert parity[0] in smallest, (
        f"ruling 14: {parity[0]} is not the smallest file that counts ({sorted(smallest)})"
    )
    assert sums == {parity[0]: oracle[parity[0]]}


# --------------------------------------------------------------------------------------------
# robot_controllers: the joint trajectory controller and its C++ twin
# --------------------------------------------------------------------------------------------

JTC_PROBE = '''
import numpy as np
import robot_msgs
from robot_msgs import language as L
from robot_msgs.sensor import JointState
from robot_msgs.trajectory import JointTrajectory
from robot_controllers.controllers.joint_trajectory import (
    JointTrajectoryConfig, JointTrajectoryController)

KEY, CPP_MODULE = sys.argv[1], "robot_controllers.controllers.joint_trajectory_cpp"
OUT["robot_msgs"] = robot_msgs.__file__
OUT["reference_file"] = sys.modules[JointTrajectoryController.__module__].__file__

def trajectory():
    return JointTrajectory(
        t=np.array([0.0, 0.05, 0.1, 0.2]), joint_names=("a", "b"),
        positions=np.array([[0.0, 0.0], [0.1, 0.2], [0.2, 0.4], [0.25, 0.5]]),
        velocities=np.array([[0.0, 0.0], [1.0, 2.0], [1.0, 2.0], [0.0, 0.0]]))

# 1. The one call a start-up makes for this part, timed, before anything else has run.
line = L.Language("cpp")
timed("full", lambda: record(line.choose("jtc", JointTrajectoryController)))
OUT["adapter_imported_by_choose"] = CPP_MODULE in sys.modules
attempt("rows", lambda: line.rows())
attempt("report", lambda: line.report())
attempt("strict", lambda: record(
    L.Language("cpp", strict=True).choose("jtc", JointTrajectoryController)))
OUT["adapter_imported_by_strict"] = CPP_MODULE in sys.modules
attempt("find", lambda: L.find(KEY))
attempt("problems", lambda: L.problems("robot_controllers"))

# 2. needs=: a tuple of names, then the real pick loop's own Protocol for its jtc part.
NEEDED = ("tick", "trajectory")
OUT["needed"] = list(NEEDED)
attempt("needs_names", lambda: record(
    L.Language("cpp").choose("jtc", JointTrajectoryController, needs=NEEDED)))

def with_the_pick_loops_protocol():
    from robot_skills.pick_loop.bt_parts import Jtc
    members = getattr(Jtc, "__protocol_attrs__", None)
    if members is None:
        members = set(vars(Jtc)) | set(getattr(Jtc, "__annotations__", {}))
    OUT["protocol_members"] = sorted(name for name in members if not name.startswith("_"))
    started = time.perf_counter()
    choice = L.Language("cpp").choose("jtc", JointTrajectoryController, needs=Jtc)
    OUT["needs_protocol_ms"] = (time.perf_counter() - started) * 1e3
    return record(choice)
attempt("needs_protocol", with_the_pick_loops_protocol)

# 3. The oracle: what the BUILT objects show. Built last, so step 1 saw a process in which the
#    C++ adapter had not been imported yet.
def built_names():
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp
    python = JointTrajectoryController(trajectory(), JointTrajectoryConfig())
    cpp = JointTrajectoryControllerCpp(trajectory(), JointTrajectoryConfig())
    public = lambda thing: sorted(name for name in dir(thing) if not name.startswith("_"))
    return {"python": public(python), "cpp": public(cpp)}
attempt("built", built_names)

# 4. Through the line, both words: the same trajectory, the same states, every command as text.
def through_the_line(word):
    line = L.Language(word)
    built = line.build("jtc", JointTrajectoryController, trajectory(), JointTrajectoryConfig())
    state = JointState(name=("b", "a"), position=[0.0, 0.0])
    lines = []
    for step in range(30):
        command, _ = built.tick(state, 0.01)
        fields = []
        for name in ("position", "velocity", "feedforward_effort", "max_effort"):
            value = getattr(command, name)
            fields.append(None if value is None else [float(x).hex() for x in value])
        lines.append([list(command.name), fields, built.status])
    return {"type": type(built).__name__, "rows": line.rows(), "lines": lines}
attempt("run_python", lambda: through_the_line("python"))
attempt("run_cpp", lambda: through_the_line("cpp"))
'''


@pytest.fixture(scope="module")
def jtc_facts(tmp_path_factory):
    """What the line answers about the real JTC in one checkout, and what is true there."""
    cache: dict = {}

    def facts(name: str, *, row: str | None = None, fresh: bool = False) -> dict:
        key = (name, row)
        if key not in cache or fresh:
            checkout = real(JTC_CHECKOUTS[name])
            if row is None:
                # The contract's row. Its optional cpp_available line is kept only where the
                # function it names exists: neither checkout defines one today (see the
                # OTHER_REPOSITORY test below, which keeps the line).
                adapter = "src/robot_controllers/controllers/joint_trajectory_cpp.py"
                source = (checkout / adapter).read_text(encoding="utf-8")
                has_available = re.search(r"^def cpp_available\b", source, re.MULTILINE)
                written = JTC_ROW if has_available else JTC_ROW.replace(
                    f'cpp_available = "{JTC_AVAILABLE}"\n', "")
            else:
                written = row
            folder = tmp_path_factory.mktemp(f"robot_controllers_{name}")
            staged = stage(folder / "checkout", checkout, written)
            paths = [staged / "src"]
            if (ROBOT_SKILLS / "src").is_dir():
                paths.append(ROBOT_SKILLS.resolve() / "src")
            cache[key] = run_probe(JTC_PROBE, paths=paths, cwd=folder, argv=[JTC])
            cache[key]["staged"] = str(staged)
            cache[key]["checkout"] = str(checkout)
        return cache[key]

    return facts


def built_or_skip(facts: dict) -> tuple[set[str], set[str]]:
    """(public names of the built Python JTC, of the built C++ JTC), or a skip when this machine
    cannot build the C++ one (no compiler): then there is no oracle to hold the line against."""
    broken = raised(facts["built"])
    if broken:
        pytest.skip(f"the real controllers cannot be built here, so there is no oracle: {broken}")
    return set(facts["built"]["python"]), set(facts["built"]["cpp"])


def lacking(why: str) -> set[str]:
    """The names a "the C++ implementation lacks: a, b, c" sentence lists (in any order)."""
    assert why.startswith(LACKS), why
    return {name.strip() for name in why[len(LACKS):].split(",")}


def truly_missing(needed: set[str], cpp_names: set[str]) -> set[str]:
    """What the built C++ twin really lacks of `needed`: empty means C++ must count."""
    return needed - cpp_names


def assert_says(answer: dict, missing: set[str]) -> None:
    """The line's answer for one part is the truth: C++ exactly when nothing is missing, else
    Python with a why that lists exactly the missing names."""
    assert not raised(answer), raised(answer)
    if missing:
        assert answer["language"] == "python", f"C++ ran although it lacks {sorted(missing)}"
        assert lacking(answer["why"]) == missing, answer["why"]
    else:
        assert answer["language"] == "cpp", answer["why"]


def test_the_probe_runs_this_checkouts_module_against_the_staged_checkout(jtc_facts):
    facts = jtc_facts("main")
    assert Path(facts["robot_msgs"]).resolve() == SRC / "robot_msgs" / "__init__.py"
    assert str(SRC).startswith(str(Path(__file__).resolve().parents[1]))
    assert facts["reference_file"].startswith(facts["staged"]), "the staged robot-sdk.toml is read"


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_asked_cpp_the_jtc_runs_what_the_built_twins_show(jtc_facts, checkout):
    """At main the C++ twin lacks submit, cancel_pending, predicted_state, time_remaining_s,
    pending, drain_events and the instance attribute active_name, so Python runs and the why
    lists exactly those; where the port has landed, C++ counts. Held against dir() of the built
    objects, so this stays true as the port moves."""
    facts = jtc_facts(checkout)
    python_names, cpp_names = built_or_skip(facts)
    missing = truly_missing(python_names, cpp_names)
    answer = facts["full"]
    assert_says(answer, missing)
    assert answer["asked"] == "cpp"
    if missing:
        assert answer["target"] == JTC and answer["parity"] == []
        assert facts["find"]["target"] == "" and lacking(facts["find"]["why"]) == missing
        (line,) = facts["problems"]
        assert "JointTrajectoryController" in line and answer["why"] in line
    else:
        assert answer["target"] == JTC_CPP
        assert facts["find"]["target"] == JTC_CPP and facts["problems"] == []


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_the_jtc_record_says_what_ran_and_carries_the_real_parity_files(jtc_facts, checkout):
    facts = jtc_facts(checkout)
    (row,) = facts["rows"]
    ran_cpp = row["ran"] == "cpp"
    assert facts["report"].splitlines()[0] == (
        f"language: asked cpp; {int(ran_cpp)} of 1 parts ran C++"
    )
    assert (row["part"], row["asked"], row["as_asked"]) == ("jtc", "cpp", ran_cpp)
    assert json.dumps(facts["rows"])
    if ran_cpp:
        oracle = parity_oracle(
            Path(facts["checkout"]), "tests/test_cpp_parity*.py",
            ["JointTrajectoryController", "JointTrajectoryControllerCpp"],
        )
        assert_records_the_smallest_file_that_counts(
            Path(facts["checkout"]), oracle, row["parity"], row["parity_sha256"]
        )
    else:
        assert row["parity"] == [] and row["parity_sha256"] == {}


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_strict_refuses_the_jtc_exactly_when_cpp_does_not_count(jtc_facts, checkout):
    facts = jtc_facts(checkout)
    python_names, cpp_names = built_or_skip(facts)
    if not truly_missing(python_names, cpp_names):
        assert facts["strict"]["language"] == "cpp"
        return
    assert facts["strict"]["raised"] == "NoImplementation"
    message = facts["strict"]["message"]
    assert "jtc" in message and facts["full"]["why"] in message and 'jtc="python"' in message
    # "before anything is built": deciding by reading source never imported the ctypes adapter,
    # so no compiler ran and no library was loaded for a part that then runs Python.
    assert facts["adapter_imported_by_choose"] is False
    assert facts["adapter_imported_by_strict"] is False


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_the_line_builds_the_real_jtc_and_both_words_send_the_same_commands(jtc_facts, checkout):
    """Zach: "for the same inputs we get the same outputs". Thirty ticks through each word,
    every command as float.hex text; the cpp word must have really built the C++ twin."""
    facts = jtc_facts(checkout)
    python_names, cpp_names = built_or_skip(facts)
    python, cpp = facts["run_python"], facts["run_cpp"]
    assert not raised(python) and not raised(cpp), (raised(python), raised(cpp))
    assert python["type"] == "JointTrajectoryController"
    assert [row["ran"] for row in python["rows"]] == ["python"]
    if truly_missing(python_names, cpp_names):
        assert cpp["type"] == "JointTrajectoryController", "mixed mode ran the reference"
        assert [row["ran"] for row in cpp["rows"]] == ["python"]
        return
    assert cpp["type"] == "JointTrajectoryControllerCpp"
    assert [row["ran"] for row in cpp["rows"]] == ["cpp"]
    differing = [n for n, (a, b) in enumerate(zip(python["lines"], cpp["lines"])) if a != b]
    assert differing == [] and len(cpp["lines"]) == 30


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_needs_a_name_both_built_twins_have_is_not_called_lacking(jtc_facts, checkout):
    """DEFECT. Contract 4.4: with needs=, "the check is against exactly those names". Both real
    controllers have `tick` and `trajectory` once built (`trajectory` is assigned by `_load`,
    which `__init__` calls), so needs=("tick", "trajectory") must count. The reader only looks
    at assignments written inside `__init__` itself and answers "lacks: trajectory"."""
    facts = jtc_facts(checkout)
    _, cpp_names = built_or_skip(facts)
    assert_says(facts["needs_names"], truly_missing(set(facts["needed"]), cpp_names))


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_the_pick_loops_own_jtc_protocol_as_needs_matches_the_built_twins(jtc_facts, checkout):
    """DEFECT (the same root, on the real table). robot_skills' CellWiring types its `jtc` part
    with the Protocol `robot_skills.pick_loop.bt_parts.Jtc`; that is the `needs=` a real cell
    passes. The line must run C++ exactly when the built C++ twin has every member of it, and
    otherwise name exactly the members it lacks. `trajectory` is a member."""
    facts = jtc_facts(checkout)
    answer = facts["needs_protocol"]
    if raised(answer).startswith(("ModuleNotFoundError", "ImportError")):
        pytest.skip(f"robot_skills is not importable here: {raised(answer)}")
    assert not raised(answer), raised(answer)
    _, cpp_names = built_or_skip(facts)
    members = set(facts["protocol_members"])
    assert {"submit", "tick", "trajectory", "active_name"} <= members, "the real Protocol was read"
    assert_says(answer, truly_missing(members, cpp_names))


@OTHER_REPOSITORY
@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_the_contracts_jtc_row_word_for_word_resolves_on_the_real_checkout(jtc_facts, checkout):
    """OTHER REPOSITORY (robot_controllers). The contract's row names
    `joint_trajectory_cpp:cpp_available`. No such function exists at main or on cpp/jtc-v2, so
    as soon as checks 1 to 4 pass (needs=("tick",) at main; the whole outside on the port) the
    line dies with AttributeError instead of answering. The row cannot be pasted as shown until
    robot_controllers grows that function."""
    facts = jtc_facts(checkout, row=JTC_ROW)
    narrowed = run_probe(
        NARROW_PROBE, paths=[Path(facts["staged"]) / "src"], cwd=Path(facts["staged"]).parent
    )
    assert not raised(narrowed["tick_only"]), raised(narrowed["tick_only"])
    assert narrowed["tick_only"]["language"] == "cpp"


NARROW_PROBE = '''
from robot_msgs import language as L
from robot_controllers.controllers.joint_trajectory import JointTrajectoryController
attempt("tick_only", lambda: record(
    L.Language("cpp").choose("jtc", JointTrajectoryController, needs=("tick",))))
'''


# --------------------------------------------------------------------------------------------
# robot_bt: the tree controller, whose own factory selects the engine (a cpp_arguments row)
# --------------------------------------------------------------------------------------------

TREE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<root BTCPP_format="4">
  <BehaviorTree ID="T">
    <Sequence><Check/><Work/></Sequence>
  </BehaviorTree>
</root>
"""

BT_PROBE = '''
from pathlib import Path
from robot_msgs import language as L
from robot_behaviour_tree import cpp_controller
from robot_behaviour_tree.cpp_controller import LeafSpec, Scripted, tree_controller

KEY, FOLDER = sys.argv[1], sys.argv[2]

def scripted():
    leaves = [LeafSpec("Check", kind="condition"), LeafSpec("Work")]
    return Scripted(leaves, {"Work": "RUNNING,RUNNING,SUCCESS"})

# 1. The one call a start-up makes for this part, timed, before the library was ever loaded.
line = L.Language("cpp")
timed("choice", lambda: record(line.choose("tree", tree_controller)))
attempt("rows", lambda: line.rows())
attempt("report", lambda: line.report())
try:  # the package's own answer, asked directly: check 5's oracle
    OUT["available"] = cpp_controller.cpp_available()
except TypeError:  # should robot_bt come to require the tree's arguments
    OUT["available"] = cpp_controller.cpp_available(FOLDER, "T")
attempt("find", lambda: L.find(KEY))
attempt("problems", lambda: L.problems("robot_bt"))
attempt("strict", lambda: record(L.Language("cpp", strict=True).choose("tree", tree_controller)))

# 2. What load() hands back really passes: the C++ controller swapped for a recorder, and
#    cpp_available answering "" whatever is built here, so this holds on any machine.
def what_load_passes():
    seen = {}
    class Recorder:
        engine = "recorder"
        def __init__(self, repo, tree_id, **options):
            seen.update(repo=str(repo), tree_id=tree_id, options=dict(sorted(options.items())))
    real = cpp_controller.CppTreeController, cpp_controller.cpp_available
    cpp_controller.CppTreeController = Recorder
    cpp_controller.cpp_available = lambda *args, **kwargs: ""
    try:
        choice = L.Language("cpp").choose("tree", tree_controller)
        built = choice.load()(FOLDER, "T", keep_rows=7)
    finally:
        cpp_controller.CppTreeController, cpp_controller.cpp_available = real
    return {"choice": record(choice), "built": type(built).__name__, **seen}
attempt("load_passes", what_load_passes)

# 3. The python word, and the same tree ticked by each word (the cpp word through
#    choose().load(), so this step does not depend on how cpp_available is called).
def ticked(word):
    line = L.Language(word)
    built = line.choose("tree", tree_controller).load()(FOLDER, "T", scripted=scripted())
    statuses = [built.tick_once(0.1 * tick) for tick in range(5)]
    return {"type": type(built).__name__, "engine": built.engine, "statuses": statuses,
            "rows": line.rows()}
attempt("ticked_python", lambda: ticked("python"))
attempt("ticked_cpp", lambda: ticked("cpp"))

# 4. The contract's own line (section 1): build() with the tree's arguments.
def the_contracts_line():
    line = L.Language("cpp")
    built = line.build("tree", tree_controller, FOLDER, "T", scripted=scripted())
    return {"type": type(built).__name__, "engine": built.engine, "rows": line.rows()}
attempt("contract_line", the_contracts_line)

# 5. A caller keyword that collides with the row's cpp_arguments. cpp_available is made to
#    take the build arguments and answer "" so that only the collision is under test.
def colliding_keyword():
    real = cpp_controller.cpp_available
    cpp_controller.cpp_available = lambda *args, **kwargs: ""
    try:
        line = L.Language("cpp")
        built = line.build("tree", tree_controller, FOLDER, "T", engine="python",
                           scripted=scripted())
    finally:
        cpp_controller.cpp_available = real
    return {"type": type(built).__name__, "engine": built.engine, "rows": line.rows()}
attempt("collision", colliding_keyword)
'''


@pytest.fixture(scope="module")
def tree_facts(tmp_path_factory):
    cache: dict = {}

    def facts(*, env: tuple = (), row: str = TREE_ROW, fresh: bool = False) -> dict:
        key = (env, row)
        if key not in cache or fresh:
            checkout = real(ROBOT_BT)
            folder = tmp_path_factory.mktemp("robot_bt")
            staged = stage(folder / "checkout", checkout, row)
            trees = folder / "trees"
            (trees / "subtrees").mkdir(parents=True)
            (trees / "leaves").mkdir()
            (trees / "subtrees" / "T.xml").write_text(TREE_XML, encoding="utf-8")
            cache[key] = run_probe(
                BT_PROBE, paths=[staged / "src"], cwd=folder, argv=[TREE, trees], env=dict(env)
            )
            cache[key].update(staged=str(staged), checkout=str(checkout), trees=str(trees))
        return cache[key]

    return facts


TREE_ARGUMENTS = {"engine": "cpp", "engine_clock_timeout": True}


def test_the_tree_controller_row_counts_exactly_when_robot_bt_says_cpp_can_run(tree_facts):
    facts = tree_facts()
    choice, available = facts["choice"], facts["available"]
    assert not raised(choice), raised(choice)
    if available:
        assert (choice["language"], choice["why"]) == ("python", available)
        assert choice["arguments"] == {} and facts["find"]["target"] == ""
        return
    assert (choice["asked"], choice["language"], choice["target"]) == ("cpp", "cpp", TREE)
    assert choice["arguments"] == TREE_ARGUMENTS
    oracle = parity_oracle(
        Path(facts["checkout"]), "tests/test_cpp_*.py", ["tree_controller", "cpp"]
    )
    assert oracle, "robot_bt holds a conformance test naming tree_controller and cpp"
    (row,) = facts["rows"]
    assert_records_the_smallest_file_that_counts(
        Path(facts["checkout"]), oracle, row["parity"], row["parity_sha256"]
    )
    assert choice["parity"] == row["parity"]
    assert row["arguments"] == TREE_ARGUMENTS and row["as_asked"] is True
    assert facts["report"].splitlines()[0] == "language: asked cpp; 1 of 1 parts ran C++"
    found = facts["find"]
    assert (found["target"], found["arguments"]) == (TREE, TREE_ARGUMENTS)
    assert found["parity"] == row["parity"] and facts["problems"] == []


def test_the_tree_row_without_a_built_library_runs_python_and_says_how_to_build_it(tree_facts):
    """Check 5 on the real package: robot_bt's own sentence is the why, word for word."""
    facts = tree_facts(env=(("ROBOT_BT_CPP_LIB", "/nonexistent/librobot_bt_cpp.so"),))
    available, choice = facts["available"], facts["choice"]
    assert "build.sh" in available, "robot_bt names its one build command"
    assert (choice["language"], choice["target"], choice["why"]) == ("python", TREE, available)
    assert choice["arguments"] == {} and choice["parity"] == []
    assert facts["strict"]["raised"] == "NoImplementation"
    assert "tree" in facts["strict"]["message"] and available in facts["strict"]["message"]
    assert facts["find"]["target"] == "" and facts["find"]["why"] == available
    (line,) = facts["problems"]
    assert "tree_controller" in line and available in line
    python = facts["ticked_cpp"]  # asked cpp, ran the Python engine, and says so
    assert (python["type"], python["engine"]) == ("PythonTreeController", "python")
    assert [(row["asked"], row["ran"], row["why"]) for row in python["rows"]] == [
        ("cpp", "python", available)
    ]


def test_load_hands_back_tree_controller_with_engine_cpp_and_the_rows_other_arguments(tree_facts):
    """The row's cpp_arguments reach the real factory: it took its C++ branch, and
    engine_clock_timeout=True arrived with the caller's own keyword beside it."""
    passed = tree_facts()["load_passes"]
    assert not raised(passed), raised(passed)
    assert passed["choice"]["language"] == "cpp" and passed["choice"]["arguments"] == TREE_ARGUMENTS
    assert passed["built"] == "Recorder", "tree_controller dispatched on engine='cpp'"
    assert passed["tree_id"] == "T" and passed["repo"] == tree_facts()["trees"]
    assert passed["options"] == {"engine_clock_timeout": True, "keep_rows": 7}


def test_the_python_word_builds_robot_bts_own_engine_with_no_extra_arguments(tree_facts):
    python = tree_facts()["ticked_python"]
    assert not raised(python), raised(python)
    assert (python["type"], python["engine"]) == ("PythonTreeController", "python")
    (row,) = python["rows"]
    assert (row["asked"], row["ran"], row["arguments"]) == ("python", "python", {})
    assert row["why"] == "the line says python" and row["target"] == TREE


def test_the_cpp_word_really_ticks_behaviortree_cpp_and_answers_as_the_python_word(tree_facts):
    facts = tree_facts()
    if facts["available"]:
        pytest.skip(f"the C++ tree controller cannot run here: {facts['available']}")
    python, cpp = facts["ticked_python"], facts["ticked_cpp"]
    assert not raised(cpp), raised(cpp)
    assert (cpp["type"], cpp["engine"]) == ("CppTreeController", "cpp")
    assert [row["ran"] for row in cpp["rows"]] == ["cpp"]
    assert cpp["statuses"] == python["statuses"]
    assert cpp["statuses"][:3] == ["RUNNING", "RUNNING", "SUCCESS"]


@OTHER_REPOSITORY
def test_the_contracts_own_tree_line_builds_against_the_real_robot_bt(tree_facts):
    """OTHER REPOSITORY (robot_bt). Contract section 1 writes
    `language.build("tree", tree_controller, repo, "PickLoopContingent", robot=wiring)` and
    section 3 says cpp_available is "called as f(*args, **kwargs) with the part's build
    arguments". The real `robot_bt.cpp_controller.cpp_available()` takes no arguments, so the
    contract's own line raises TypeError on the real package, while find() and problems() (which
    call it with none) say the row is fine. robot_bt's function has to take the tree's arguments
    (and answer for a tree whose leaves the C++ engine cannot tick)."""
    facts = tree_facts()
    built = facts["contract_line"]
    assert not raised(built), raised(built)
    assert built["engine"] == ("python" if facts["available"] else "cpp")


def test_a_callers_keyword_cannot_silently_undo_the_rows_cpp_arguments(tree_facts):
    """DEFECT. The record must say what actually ran (contract 2: `language` is "what actually
    runs"; 5: `ran`). Choice.load() is a bare functools.partial, and a call-time keyword beats
    a partial's own: `build("tree", tree_controller, repo, "T", engine="python")` on a cpp line
    builds robot_bt's PYTHON engine while the row says ran cpp with engine='cpp'. The real
    CellWiring carries an `engine` field, so this is one careless migration away. Refusing the
    collision or letting the row win are both fine; a record that lies is not."""
    collision = tree_facts()["collision"]
    if raised(collision):  # refused, or the row won and the C++ engine is not built here
        refusals = ("TypeError", "ValueError", "CppUnavailable", "CppStale")
        assert collision["raised"] in refusals, raised(collision)
        return
    (row,) = collision["rows"]
    ran_engine = {"PythonTreeController": "python", "CppTreeController": "cpp"}[collision["type"]]
    assert row["ran"] == ran_engine, (
        f"the record says ran {row['ran']} ({row['why']}) but a {collision['type']} was built"
    )


def test_problems_lists_a_row_whose_cpp_available_cannot_be_loaded(tmp_path):
    """DEFECT (low; a ruling may be wanted). problems() is "every row of that package that does
    not count, with why". A row naming a cpp_available that does not exist cannot count, but
    problems() raises AttributeError instead of listing it, which also hides every other row of
    the package. The contract's own robot_controllers row is such a row today."""
    checkout = real(ROBOT_BT)
    row = TREE_ROW.replace("cpp_controller:cpp_available", "cpp_controller:not_written_yet")
    staged = stage(tmp_path / "checkout", checkout, row)
    code = (
        "from robot_msgs import language as L\n"
        'attempt("problems", lambda: L.problems("robot_bt"))'
    )
    found = run_probe(code, paths=[staged / "src"], cwd=tmp_path)["problems"]
    assert not raised(found), f"problems() raised instead of listing the row: {raised(found)}"
    assert len(found) == 1 and TREE in found[0] and "not_written_yet" in found[0]


PAIR_PROBE = '''
from robot_msgs import language as L
from robot_behaviour_tree import cpp_controller
from robot_behaviour_tree.cpp_controller import (
    CppTreeController, LeafSpec, PythonTreeController, Scripted)
OUT["available"] = cpp_controller.cpp_available()
attempt("find", lambda: L.find(sys.argv[1]))
def built():
    scripted = lambda: Scripted([LeafSpec("Check", kind="condition"), LeafSpec("Work")])
    public = lambda thing: sorted(name for name in dir(thing) if not name.startswith("_"))
    return {"python": public(PythonTreeController(sys.argv[2], "T", scripted=scripted())),
            "cpp": public(CppTreeController(sys.argv[2], "T", scripted=scripted()))}
attempt("built", built)
'''


def test_a_second_real_pair_the_two_tree_controller_classes_read_from_source(tmp_path):
    """Check 4 on a pair the contract does not show: robot_bt's PythonTreeController and
    CppTreeController as a `cpp` row. What the source reader says the C++ class lacks is what
    the built objects show (today: repo and simulator)."""
    checkout = real(ROBOT_BT)
    python = "robot_behaviour_tree.cpp_controller:PythonTreeController"
    row = f"""
[[implementations]]
python = "{python}"
cpp    = "robot_behaviour_tree.cpp_controller:CppTreeController"
parity = "tests/test_cpp_*.py"
"""
    staged = stage(tmp_path / "checkout", checkout, row)
    trees = tmp_path / "trees"
    (trees / "subtrees").mkdir(parents=True)
    (trees / "leaves").mkdir()
    (trees / "subtrees" / "T.xml").write_text(TREE_XML, encoding="utf-8")
    facts = run_probe(PAIR_PROBE, paths=[staged / "src"], cwd=tmp_path, argv=[python, trees])
    if facts["available"]:
        pytest.skip(f"the C++ tree controller cannot be built here: {facts['available']}")
    assert not raised(facts["built"]), raised(facts["built"])
    truly_lacks = sorted(set(facts["built"]["python"]) - set(facts["built"]["cpp"]))
    found = facts["find"]
    assert not raised(found), raised(found)
    if truly_lacks:
        assert (found["target"], found["why"]) == ("", LACKS + ", ".join(truly_lacks))
    else:
        assert found["target"] == "robot_behaviour_tree.cpp_controller:CppTreeController"


TABLE_PROBE = '''
import dataclasses
from robot_msgs import language as L
from robot_skills.pick_loop import bt_functions
from robot_skills.pick_loop.bt_parts import CellWiring

class Device:
    """A stand-in for a device the cell wires in."""

function = bt_functions.is_held  # a real module-level function standing in for a function part
values = {field.name: Device() for field in dataclasses.fields(CellWiring)}
values.update(rank=function, trees={"PickOne": "<root/>"}, engine="python")
wiring = CellWiring(**values)
from robot_skills.pick_loop.bt_parts import DEVICE_PARTS, FUNCTION_PARTS, LOOP_PARTS
OUT["parts"] = [*DEVICE_PARTS, *FUNCTION_PARTS, *LOOP_PARTS]
OUT["function"] = f"{function.__module__}:{function.__qualname__}"
OUT["device"] = f"{Device.__module__}:{Device.__qualname__}"
line = L.Language("cpp")
attempt("rows", lambda: line.rows(wiring))
attempt("report", lambda: line.report(wiring))
'''


def test_a_function_bound_directly_on_the_real_table_is_recorded_by_its_own_name(tmp_path):
    """DEFECT (low). robot_skills' CellWiring (the real wiring table) binds seven of its parts
    as plain functions (detect, rank, build_waypoints, ...). rows(table) lists a field never
    offered to the line with target = the TYPE of its value: right for a device (its class),
    but for a function that is "builtins:function", seven times. `target` is "module:attribute"
    of what runs (contract 2); the function's own module and name are right there."""
    checkout = real(ROBOT_SKILLS)
    facts = run_probe(TABLE_PROBE, paths=[checkout / "src"], cwd=tmp_path)
    rows = facts["rows"]
    assert not raised(rows), raised(rows)
    by_part = {row["part"]: row for row in rows}
    assert set(facts["parts"]) <= set(by_part), "a row for every part the real table names"
    for part in facts["parts"]:
        assert by_part[part]["ran"] == "python" and "bound directly" in by_part[part]["why"]
    assert by_part["jtc"]["target"] == facts["device"], "a device is recorded by its class"
    assert by_part["rank"]["target"] == facts["function"], (
        f"a function part is recorded as {by_part['rank']['target']!r}"
    )


LEAF_PROBE = '''
from robot_msgs import language as L
from robot_behaviour_tree.repo import Repo

repo = Repo.load(sys.argv[1])
leaf = repo.leaves["IsHomed"]
tick = leaf.module.tick
OUT["module"] = tick.__module__
line = L.Language("cpp")
timed("choice", lambda: record(line.choose("leaf.IsHomed", tick)))
OUT["loads_the_leaf"] = line.choose("leaf.IsHomed", tick).load() is tick
attempt("report", lambda: line.report())
attempt("strict", lambda: record(L.Language("cpp", strict=True).choose("leaf.IsHomed", tick)))
attempt("named", lambda: record(
    L.Language.of({"*": "cpp", "leaf": "python"}).choose("leaf.IsHomed", tick)))
'''


def test_a_real_tree_leaf_offered_to_the_line_runs_python_and_says_why(tmp_path):
    """"A part is ... one leaf" (contract 1). robot_bt loads a leaf file as a module that is in
    no package and not on the path (`robot_bt_leaf_<name>`), so there is nothing to read a row
    from: asked cpp, the leaf's own tick function runs, with a why; strict refuses by name; and
    one dotted key names every leaf Python."""
    checkout = real(ROBOT_BT)
    if not (checkout / "leaves" / "is_homed.py").is_file():
        pytest.skip("this robot_bt checkout has no leaves/is_homed.py")
    facts = run_probe(LEAF_PROBE, paths=[checkout / "src"], cwd=tmp_path, argv=[checkout])
    choice = facts["choice"]
    assert not raised(choice), raised(choice)
    assert facts["module"].startswith("robot_bt_leaf_")
    assert (choice["asked"], choice["language"]) == ("cpp", "python") and choice["why"]
    assert facts["module"] in choice["why"], "the why names what could not be found"
    assert facts["loads_the_leaf"] is True
    assert facts["report"].splitlines()[0] == "language: asked cpp; 0 of 1 parts ran C++"
    assert facts["strict"]["raised"] == "NoImplementation"
    assert "leaf.IsHomed" in facts["strict"]["message"]
    assert facts["named"]["why"] == 'leaf="python" on the line'
    assert facts["choice_ms"] <= START_UP_BUDGET_MS


# --------------------------------------------------------------------------------------------
# Start-up cost: choose() runs once per part
# --------------------------------------------------------------------------------------------


PARTS = ["jtc at main", "jtc on the port", "jtc with the Protocol", "tree"]


@pytest.mark.parametrize("part", PARTS)
def test_choose_is_fast_enough_to_run_once_per_part_at_start_up(jtc_facts, tree_facts, part):
    """The FIRST call for a part, in a process that has imported the part and nothing more (a
    start-up makes exactly that call), on the real sources: manifest, parity files, both
    classes. The best of three fresh processes, so a busy machine is not called a defect."""

    def measure(fresh: bool) -> float:
        if part == "tree":
            return tree_facts(fresh=fresh)["choice_ms"]
        name = "main" if part == "jtc at main" else "cpp-jtc-v2"
        facts = jtc_facts(name, fresh=fresh)
        if part == "jtc with the Protocol":
            if "needs_protocol_ms" not in facts:
                broken = raised(facts["needs_protocol"])
                pytest.skip(f"robot_skills is not importable here: {broken}")
            return facts["needs_protocol_ms"]
        return facts["full_ms"]

    took = measure(fresh=False)
    for _ in range(2):
        if took <= START_UP_BUDGET_MS:
            break
        took = min(took, measure(fresh=True))
    assert took <= START_UP_BUDGET_MS, f"{part}: choose() took {took:.1f} ms"


# --------------------------------------------------------------------------------------------
# A plain synchronous script: new Python work written in the script itself
# --------------------------------------------------------------------------------------------

SCRIPT = '''
"""A cell's script. The stack is asked for C++; the planner is new and lives right here."""
import json
import sys

from robot_msgs.language import Language, NoImplementation, find

LANGUAGE = "cpp"                                     # THE LINE


def plan(start, goal):                               # new Python work: no C++ twin yet
    return [start, goal]


class Ranker:
    def __init__(self, gain=1.0):
        self.gain = gain


out = {}
try:
    found = {"answer": find("__main__:Ranker")}      # what like_keras asks for a block defined here
except Exception as error:
    found = {"raised": type(error).__name__, "message": str(error)}
try:
    language = Language.of(LANGUAGE, strict=(sys.argv[1] == "strict"))
    choice = language.choose("planner", plan)
    ranker = language.build("ranker", Ranker, gain=2.0)
    out = {"planner": [choice.language, choice.why, choice.load() is plan],
           "ranker": [type(ranker).__name__, ranker.gain],
           "first_line": language.report().splitlines()[0]}
except Exception as error:
    out = {"raised": type(error).__name__, "message": str(error),
           "refusal": isinstance(error, NoImplementation)}
out["find"] = found
print("@@RESULT@@" + json.dumps(out))
'''


def run_script(tmp_path: Path, mode: str) -> dict:
    script = tmp_path / "cell.py"
    script.write_text(SCRIPT, encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run(
        [sys.executable, str(script), mode], capture_output=True, text=True, env=env, cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.rpartition(MARK)[2])


def test_a_part_written_in_the_script_itself_runs_python_when_the_stack_is_asked_for_cpp(tmp_path):
    """DEFECT. Contract 4.1: no row for a part "is the normal state of new Python work", and in
    mixed mode "the Python reference runs and the row carries the why". robot_msgs was chosen
    because "a plain synchronous script" can import it. A function or class defined in that
    script (run as `python cell.py`, so its module is `__main__` and has no spec) makes
    choose() raise `ValueError: __main__.__spec__ is None` the moment the line says "cpp"."""
    out = run_script(tmp_path, "mixed")
    assert "raised" not in out, f"{out.get('raised')}: {out.get('message')}"
    language_word, why, is_the_function = out["planner"]
    assert language_word == "python" and why and is_the_function
    assert out["ranker"] == ["Ranker", 2.0]
    assert out["first_line"] == "language: asked cpp; 0 of 2 parts ran C++"


def test_strict_refuses_a_part_written_in_the_script_itself_by_name(tmp_path):
    """DEFECT (the same root). Strict's refusal is NoImplementation naming the part and both
    fixes; for a part defined in `__main__` it is a bare ValueError about `__spec__`."""
    out = run_script(tmp_path, "strict")
    assert out.get("raised") == "NoImplementation", f"{out.get('raised')}: {out.get('message')}"
    assert "planner" in out["message"] and 'planner="python"' in out["message"]


def test_find_answers_none_for_a_block_defined_in_the_script_itself(tmp_path):
    """DEFECT (the same root, through like_keras's door). find() is "None when no row exists".
    A like_keras example run as `python cell.py` declares its components in `__main__`, so
    their key is "__main__:Name"; find() raises ValueError for it instead of answering None."""
    found = run_script(tmp_path, "mixed")["find"]
    assert "raised" not in found, f"{found.get('raised')}: {found.get('message')}"
    assert found["answer"] is None


# --------------------------------------------------------------------------------------------
# like_keras: the two forms of `cpp` the contract gives a like_keras block
# --------------------------------------------------------------------------------------------

EMPTY = "kpi.tasks.empty.empty:Empty"  # a real Component; build/kpi/libempty.so is its C++ twin
LK_PROBE = '''
import os
from robot_msgs import language as L
attempt("find", lambda: L.find(sys.argv[1]))
OUT["cwd"] = os.getcwd()
'''


def staged_like_keras(tmp_path: Path, row: str) -> Path:
    checkout = real(LIKE_KERAS)
    if not (checkout / "kpi" / "tasks" / "empty" / "empty.py").is_file():
        pytest.skip("this like_keras checkout has no kpi/tasks/empty/empty.py")
    return stage(tmp_path / "checkout", checkout, row, links=("src", "tests", "kpi", "build"))


def test_a_so_target_is_handed_to_like_keras_as_a_path_it_can_load(tmp_path):
    """DEFECT. A like_keras block's `cpp` may be a .so path (contract 2: `target` is "a .so path
    for a like_keras block"), and "the far side builds exactly that and never resolves a second
    time" (contract 4). The row's path is written relative to the robot-sdk.toml folder, as
    `parity` is; find() hands it back as written, so from any other working directory the target
    names no file and the dict carries nothing to anchor it."""
    library = "build/kpi/libempty.so"
    staged = staged_like_keras(tmp_path, f"""
[[implementations]]
python = "{EMPTY}"
cpp    = "{library}"
parity = "tests/test_native_facilities.py"
""")
    if not (staged / library).is_file():
        pytest.skip(f"{library} is not built in this like_keras checkout")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    facts = run_probe(LK_PROBE, paths=[staged / "src", staged], cwd=elsewhere, argv=[EMPTY])
    found = facts["find"]
    assert not raised(found), raised(found)
    assert found["target"].endswith("libempty.so"), found
    assert found["parity"] == ["tests/test_native_facilities.py"]
    target = Path(found["target"])
    assert target.is_absolute() and target.is_file(), (
        f"find() handed like_keras {found['target']!r}; from {facts['cwd']} that is not a file"
    )


def test_a_zero_argument_function_returning_a_component_can_be_a_blocks_cpp(tmp_path):
    """DEFECT (the contract disagrees with itself; the code picked the reading that disables the
    form). Contract 3: `cpp` is, "for a like_keras block a Component class or a zero-argument
    function returning a component such as `lk.native(...)`". Check 4 as built refuses every
    such row: "... is a function but ... is a class, so their outsides differ". A function
    cannot show a class's names; like_keras checks the ports of what it returns (contract 6)."""
    staged = staged_like_keras(tmp_path, f"""
[[implementations]]
python = "{EMPTY}"
cpp    = "lk_twins:empty_native"
parity = "parity/test_cpp_empty.py"
""")
    twins = tmp_path / "twins"
    twins.mkdir()
    (twins / "lk_twins.py").write_text(
        '"""C++ twins of like_keras blocks: zero-argument functions returning a component."""\n'
        "import pathlib\n\n"
        "import like_keras as lk\n\n"
        'LIBRARY = pathlib.Path(__file__).resolve().parent / "libempty.so"\n\n\n'
        "def empty_native():\n"
        '    return lk.native(LIBRARY, config={"gain": 1.0})\n',
        encoding="utf-8",
    )
    (staged / "parity").mkdir()
    (staged / "parity" / "test_cpp_empty.py").write_text(
        # WHY both sides are imported and used (contract 9.1): a comment never names a side;
        # this file used to name Empty and empty_native in a comment only.
        "from kpi.tasks.empty.empty import Empty\n"
        "from lk_twins import empty_native\n\n\n"
        "def test_empty_native_steps_as_Empty():\n"
        "    assert Empty is not None and empty_native is not None\n",
        encoding="utf-8",
    )
    facts = run_probe(LK_PROBE, paths=[staged / "src", staged, twins], cwd=tmp_path, argv=[EMPTY])
    found = facts["find"]
    assert not raised(found), raised(found)
    assert found["target"] == "lk_twins:empty_native", found["why"]


# --------------------------------------------------------------------------------------------
# Every real checkout, and the Python the real repositories run
# --------------------------------------------------------------------------------------------

SWEEP_PROBE = '''
from robot_msgs import language as L
before = set(sys.modules)
for package in sys.argv[1:]:
    timed(package, lambda: L.problems(package))
OUT["imported"] = sorted(name for name in set(sys.modules) - before
                         if name.partition(".")[0] in sys.argv[1:])
'''


def test_problems_reads_every_real_checkout_without_importing_or_slowing(tmp_path):
    """problems() over every robot-sdk.toml beside this repository: a list of strings each time,
    no package imported just to read its declarations, and no call near the start-up budget."""
    core = HOME / "bam_ws" / "src" / "core"
    declares: dict[str, bool] = {}  # package -> its robot-sdk.toml already holds rows
    paths: dict[Path, None] = {}
    for manifest in sorted(core.glob("*/robot-sdk.toml")) if core.is_dir() else []:
        source = manifest.parent / "src"
        has_rows = bool(tomllib.loads(manifest.read_text(encoding="utf-8")).get("implementations"))
        for package in sorted(source.glob("*/__init__.py")) if source.is_dir() else []:
            if package.parent.name != "robot_msgs":  # this checkout's own is first on the path
                declares[package.parent.name] = has_rows
                paths[source] = None
    if not declares:
        pytest.skip("no robot-sdk source checkouts beside this repository")
    facts = run_probe(SWEEP_PROBE, paths=paths, cwd=tmp_path, argv=list(declares))
    for package, has_rows in declares.items():
        found = facts[package]
        assert not raised(found), f"problems({package!r}): {raised(found)}"
        assert isinstance(found, list) and all(isinstance(line, str) for line in found)
        if not has_rows:
            assert found == [], f"{package} declares no rows, so it has no problems"
            assert package not in facts["imported"], f"reading {package}'s rows imported it"
            assert facts[package + "_ms"] <= START_UP_BUDGET_MS, package


@pytest.mark.parametrize("checkout", [ROBOT_CONTROLLERS, ROBOT_SKILLS], ids=lambda p: p.name)
def test_the_ruler_passes_under_the_python_the_real_repositories_run(checkout, tmp_path):
    """The real checkouts' own environments are Python 3.14; the module is written on 3.12.
    The whole ruler, run by that interpreter, on this checkout's module."""
    python = checkout / ".venv" / "bin" / "python"
    if not python.is_file():
        pytest.skip(f"{checkout} has no .venv on this machine")
    probe = subprocess.run([str(python), "-c", "import pytest"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip(f"{python} has no pytest")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")
    ruler = Path(__file__).with_name("test_language.py")
    done = subprocess.run(
        [str(python), "-m", "pytest", str(ruler), "-q", "-p", "no:cacheprovider",
         "--basetemp", str(tmp_path / "ruler")],
        capture_output=True, text=True, env=env, cwd=ruler.parents[1], timeout=600,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


# ============================================================================================
# Attack round 2
# ============================================================================================
# What round 1 left standing, pointed at more of the real code: robot_bt's own call shape for
# its two engines, the wiring table robot_skills really declares, the second C++ controller on
# robot_controllers' port branch (the one the real pick-loop cell builds), like_keras's own key
# for a node of its reference cell, and a Choice crossing to another process.
#
# A test whose docstring starts with DEFECT fails on the commit it was written against
# (a51cc49). The others are attacks that held.

BRANCHING = "robot_controllers.controllers.branching_jtc:BranchingJointTrajectoryController"
BRANCHING_CPP = (
    "robot_controllers.controllers.branching_jtc_cpp:BranchingJointTrajectoryControllerCpp"
)
ARM = "kpi.tasks.arm_cell.arm_controller_py:ArmControllerPy"
# The contract's JTC row without its optional cpp_available line: neither checkout defines
# that function yet (the OTHER_REPOSITORY test above keeps the line).
JTC_ROW_THAT_RESOLVES = JTC_ROW.replace(f'cpp_available = "{JTC_AVAILABLE}"\n', "")
BOTH_CONTROLLER_ROWS = JTC_ROW_THAT_RESOLVES + f"""
[[implementations]]
python = "{BRANCHING}"
cpp    = "{BRANCHING_CPP}"
parity = "tests/test_cpp_parity*.py"
"""


def tree_folder(folder: Path) -> Path:
    """A tree folder robot_bt can load, holding the one tree `T`."""
    trees = folder / "trees"
    (trees / "subtrees").mkdir(parents=True)
    (trees / "leaves").mkdir()
    (trees / "subtrees" / "T.xml").write_text(TREE_XML, encoding="utf-8")
    return trees


def fastest(measure, tries: int = 3) -> float:
    """The best of up to `tries` fresh processes, so a busy machine is not called a defect."""
    took = measure()
    for _ in range(tries - 1):
        if took <= START_UP_BUDGET_MS:
            break
        took = min(took, measure())
    return took


# --------------------------------------------------------------------------------------------
# robot_bt: the call sites the real package has
# --------------------------------------------------------------------------------------------

BT2_PROBE = '''
import base64, copy, dataclasses, pickle
from robot_msgs import language as L
from robot_behaviour_tree import cpp_controller
from robot_behaviour_tree.cpp_controller import LeafSpec, Scripted, tree_controller

KEY, FOLDER = sys.argv[1], sys.argv[2]

class Recorder:
    """Stands in for robot_bt's C++ controller while cpp_available answers "", so every step
    below is the same on a machine where the C++ library is not built."""
    engine = "cpp"
    def __init__(self, repo, tree_id, **options):
        self.options = {key: value for key, value in sorted(options.items()) if key != "scripted"}

def with_cpp_recorded(call):
    real = cpp_controller.CppTreeController, cpp_controller.cpp_available
    cpp_controller.CppTreeController = Recorder
    cpp_controller.cpp_available = lambda *args, **kwargs: ""
    try:
        return call()
    finally:
        cpp_controller.CppTreeController, cpp_controller.cpp_available = real

def scripted():
    return Scripted([LeafSpec("Check", kind="condition"), LeafSpec("Work")],
                    {"Work": "RUNNING,RUNNING,SUCCESS"})

def what_was_built(line, built):
    return {"type": type(built).__name__, "engine": built.engine,
            "options": getattr(built, "options", None), "rows": line.rows(),
            "first_line": line.report().splitlines()[0]}

# 1. The line says python for the tree; the call site still carries the selector the real
#    CellWiring has a field for (`engine`).
def the_call_site_says_cpp(line_value):
    line = L.Language.of(line_value)
    built = line.build("tree", tree_controller, FOLDER, "T", engine="cpp")
    return what_was_built(line, built)
attempt("python_word_engine_cpp",
        lambda: with_cpp_recorded(lambda: the_call_site_says_cpp("python")))
attempt("tree_python_engine_cpp",
        lambda: with_cpp_recorded(lambda: the_call_site_says_cpp({"*": "cpp", "tree": "python"})))

# 2. robot_bt's own call shape: ONE call site hands engine_clock_timeout to either engine.
def one_call_site(word):
    line = L.Language(word)
    built = line.build("tree", tree_controller, FOLDER, "T", engine_clock_timeout=True,
                       scripted=scripted())
    return what_was_built(line, built)
attempt("call_site_python", lambda: with_cpp_recorded(lambda: one_call_site("python")))
attempt("call_site_cpp", lambda: with_cpp_recorded(lambda: one_call_site("cpp")))

# 3. A Choice made here, for a far process to build.
def chosen():
    line = L.Language("cpp")
    choice = line.choose("tree", tree_controller)
    OUT["chosen"] = record(choice)
    OUT["chosen_row"] = line.rows()[0]
    return choice
choice = with_cpp_recorded(chosen)
attempt("pickled", lambda: base64.b64encode(pickle.dumps(choice)).decode())
attempt("deep_copied", lambda: record(copy.deepcopy(choice)))
attempt("as_dict", lambda: dataclasses.asdict(choice))
'''

FAR_PROBE = '''
import base64, pickle
from robot_msgs import language as L
from robot_behaviour_tree import cpp_controller

KEY, FOLDER, PICKLED, ROW = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
attempt("row_on_this_side", lambda: L.find(KEY))

class Recorder:
    engine = "cpp"
    def __init__(self, repo, tree_id, **options):
        self.options = dict(sorted(options.items()))
cpp_controller.CppTreeController = Recorder

def built_from(choice):
    built = choice.load()(FOLDER, "T", keep_rows=3)
    return {"type": type(built).__name__, "options": built.options}
if PICKLED:
    attempt("from_pickle", lambda: built_from(pickle.loads(base64.b64decode(PICKLED))))
attempt("from_row", lambda: built_from(L.Choice(
    ROW["part"], ROW["asked"], ROW["ran"], ROW["target"], ROW["why"], tuple(ROW["parity"]),
    ROW["arguments"])))
'''


@pytest.fixture(scope="module")
def tree_r2(tmp_path_factory):
    """Round 2's answers about the real tree controller, from the contract's own row."""
    cache: dict = {}

    def facts() -> dict:
        if not cache:
            checkout = real(ROBOT_BT)
            folder = tmp_path_factory.mktemp("robot_bt_r2")
            staged = stage(folder / "checkout", checkout, TREE_ROW)
            trees = tree_folder(folder)
            cache.update(
                run_probe(BT2_PROBE, paths=[staged / "src"], cwd=folder, argv=[TREE, trees])
            )
            cache.update(staged=str(staged), trees=str(trees), checkout=str(checkout))
        return cache

    return facts


@pytest.mark.parametrize("line", ["python_word", "tree_python"])
def test_r2_the_record_says_what_ran_when_the_call_site_still_says_engine_cpp(tree_r2, line):
    """DEFECT (round 1's lying record, the other way round). The line says python for the tree
    (`"python"`, or `{"*": "cpp", "tree": "python"}` to debug the tree in Python), and the call
    site still passes the selector the row declares: `build("tree", tree_controller, repo, "T",
    engine="cpp")`. robot_skills' real CellWiring has an `engine` field, so `engine=wiring.engine`
    is the call a migrated cell makes. robot_bt's factory then builds its C++ controller while
    the record and the first printed line say Python ran ("0 of 1 parts ran C++").

    Contract 2 and 5: `language`/`ran` is "what actually runs". Contract 7: the whole-run proof
    compares a python run with a cpp run, so a "python" run that ticked the C++ tree makes that
    comparison C++ against C++ and it passes having proved nothing. Round 1 closed this only
    where C++ counts (the collision is refused there); refusing here too, or recording what
    ran, are both fine."""
    answer = tree_r2()[f"{line}_engine_cpp"]
    if raised(answer):  # refused: the line decides what runs
        assert answer["raised"] in ("TypeError", "ValueError"), raised(answer)
        return
    (row,) = answer["rows"]
    assert answer["type"] == "Recorder", "robot_bt's factory took its C++ branch"
    assert row["ran"] == answer["engine"], (
        f"robot_bt built its {answer['engine']} controller, and the record says ran "
        f"{row['ran']} ({row['why']}); first line: {answer['first_line']!r}"
    )


def test_r2_one_call_site_passing_engine_clock_timeout_runs_under_both_words(tree_r2):
    """DEFECT. robot_bt's Python controller takes `engine_clock_timeout` on purpose ("taken
    here so one call site can switch engines", cpp_controller.py) and its conformance kit
    passes it to both engines from one call. The contract's row sets the same keyword
    (`cpp_arguments = { engine = "cpp", engine_clock_timeout = true }`). So this one call,
    `build("tree", tree_controller, repo, "T", engine_clock_timeout=True)`, builds under
    LANGUAGE = "python" and raises TypeError under LANGUAGE = "cpp", although the call and the
    row agree on the value: changing the one line breaks a script that ran.

    Contract 1: "One line switches a robot stack between Python and C++". A keyword that
    disagrees with the row must be refused (round 1); one that agrees with it is no collision.
    The same call must do the same kind of thing under both words: build under both, or be
    refused under both."""
    facts = tree_r2()
    python, cpp = facts["call_site_python"], facts["call_site_cpp"]
    assert bool(raised(python)) == bool(raised(cpp)), (
        f"the same call under the python word: {raised(python) or 'built ' + python['type']}; "
        f"under the cpp word: {raised(cpp) or 'built ' + cpp['type']}"
    )
    if raised(cpp):
        return
    assert (python["type"], cpp["type"]) == ("PythonTreeController", "Recorder")
    assert cpp["options"] == {"engine_clock_timeout": True}
    assert [row["ran"] for row in python["rows"] + cpp["rows"]] == ["python", "cpp"]


def test_r2_a_choice_is_handed_to_a_far_process_that_builds_exactly_that(tree_r2, tmp_path):
    """DEFECT. Contract 4: for a part placed in another process "the launcher chooses ... the
    far side builds exactly that and never resolves a second time"; Choice.load's own docstring:
    "a launcher hands a far process this Choice". robot_bt's WorkerCall takes any
    concurrent.futures executor, and a process pool hands its arguments over by pickle. A
    Choice cannot be pickled since `arguments` became a mappingproxy (every Choice, also one
    with no arguments): `TypeError: cannot pickle 'mappingproxy' object`.

    The launcher chooses on a checkout that declares the row; the far side is the real
    robot_bt checkout, which declares none, and must build the C++ controller with the row's
    arguments from the Choice alone."""
    facts = tree_r2()
    pickled = facts["pickled"]
    assert not raised(pickled), f"the launcher cannot hand the Choice over: {raised(pickled)}"
    far = run_probe(
        FAR_PROBE, paths=[Path(facts["checkout"]) / "src"], cwd=tmp_path,
        argv=[TREE, facts["trees"], pickled, json.dumps(facts["chosen_row"])],
    )
    assert not raised(far["from_pickle"]), raised(far["from_pickle"])
    assert far["from_pickle"] == {
        "type": "Recorder", "options": {"engine_clock_timeout": True, "keep_rows": 3},
    }


@pytest.mark.parametrize("how", ["deep_copied", "as_dict"])
def test_r2_a_choice_can_be_copied_and_turned_into_a_dict(tree_r2, how):
    """DEFECT (the same root). Choice is a frozen dataclass (contract 2), and the two things a
    caller does with a record, `copy.deepcopy(choice)` and `dataclasses.asdict(choice)` (the
    obvious way to send it as JSON), both raise `cannot pickle 'mappingproxy' object`."""
    facts = tree_r2()
    assert not raised(facts[how]), raised(facts[how])
    assert facts[how] == facts["chosen"]


def test_r2_a_far_side_builds_the_same_controller_from_the_launchers_row(tree_r2, tmp_path):
    """HELD. What does cross today: the JSON row. A Choice built by hand from the launcher's
    `rows()` row loads tree_controller with the row's cpp_arguments on a side that declares no
    row, without reading any robot-sdk.toml again."""
    facts = tree_r2()
    far = run_probe(
        FAR_PROBE, paths=[Path(facts["checkout"]) / "src"], cwd=tmp_path,
        argv=[TREE, facts["trees"], "", json.dumps(facts["chosen_row"])],
    )
    assert json.loads(json.dumps(facts["chosen_row"])) == facts["chosen_row"]
    assert not raised(far["from_row"]), raised(far["from_row"])
    assert far["from_row"] == {
        "type": "Recorder", "options": {"engine_clock_timeout": True, "keep_rows": 3},
    }


# --------------------------------------------------------------------------------------------
# The real wiring table (robot_skills CellWiring) holding the real joint trajectory controller
# --------------------------------------------------------------------------------------------

TABLE2_PROBE = '''
import dataclasses
import numpy as np
from robot_msgs import language as L
from robot_msgs.trajectory import JointTrajectory
from robot_controllers.controllers.joint_trajectory import (
    JointTrajectoryConfig, JointTrajectoryController)
from robot_skills.pick_loop.bt_parts import CellWiring

def trajectory():
    return JointTrajectory(
        t=np.array([0.0, 0.05, 0.1, 0.2]), joint_names=("a", "b"),
        positions=np.array([[0.0, 0.0], [0.1, 0.2], [0.2, 0.4], [0.25, 0.5]]),
        velocities=np.array([[0.0, 0.0], [1.0, 2.0], [1.0, 2.0], [0.0, 0.0]]))

class Device:
    """A stand-in for a part the cell wires in."""

def table(**parts):
    values = {field.name: Device() for field in dataclasses.fields(CellWiring)}
    values.update(trees={}, engine="python", **parts)
    return CellWiring(**values)

# 1. "One more entry per part": the user names the table's own field; the script named the
#    part something else when it built the part.
def the_line_names_the_tables_field():
    line = L.Language.of({"*": "cpp", "jtc": "python"})
    jtc = line.build("arm", JointTrajectoryController, trajectory(), JointTrajectoryConfig())
    OUT["built_under_arm"] = type(jtc).__name__
    wiring = table(jtc=jtc)
    return {"rows": line.rows(wiring), "first_line": line.report(wiring).splitlines()[0]}
attempt("line_names_field", the_line_names_the_tables_field)

# 2. The package's declared C++ twin, bound on the table without the line.
def twin():
    from robot_controllers.controllers.joint_trajectory_cpp import JointTrajectoryControllerCpp
    return JointTrajectoryControllerCpp(trajectory(), JointTrajectoryConfig())
attempt("twin_builds", lambda: type(twin()).__name__)
def the_twin_bound_directly():
    line = L.Language("cpp")
    wiring = table(jtc=twin())
    return {"rows": line.rows(wiring), "first_line": line.report(wiring).splitlines()[0]}
attempt("twin_bound_directly", the_twin_bound_directly)
'''


@pytest.fixture(scope="module")
def table_r2(tmp_path_factory):
    cache: dict = {}

    def facts(name: str) -> dict:
        if name not in cache:
            checkout, skills = real(JTC_CHECKOUTS[name]), real(ROBOT_SKILLS)
            folder = tmp_path_factory.mktemp(f"table_{name}")
            staged = stage(folder / "checkout", checkout, JTC_ROW_THAT_RESOLVES)
            cache[name] = run_probe(
                TABLE2_PROBE, paths=[staged / "src", skills / "src"], cwd=folder
            )
        return cache[name]

    return facts


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_r2_a_line_key_naming_a_real_table_field_is_not_silently_ignored(table_r2, checkout):
    """DEFECT. The line is `{"*": "cpp", "jtc": "python"}`: `jtc` is the name of the part on
    robot_skills' real CellWiring ("a part is one field of a cell's wiring table"). The script
    built that controller as `build("arm", JointTrajectoryController, ...)` and put it on the
    table's `jtc` field. The key then decides nothing (part `arm` asks "*", so C++ is asked, and
    on the port branch the C++ controller is what the table holds), and `rows(wiring)` raises
    nothing: no row is named `jtc`, the part is listed as `arm asked cpp`.

    Contract 4: "A key on the line that named no part (a typo such as `jct=`) raises ValueError
    when rows()/report() is made, listing the real parts." The round-1 rule "a field holding
    what this line built under another name is that part" drops the `jtc` row but still counts
    the key as used. Either the ValueError, or a `jtc` row that was asked python."""
    answer = table_r2(checkout)["line_names_field"]
    if raised(answer):
        assert answer["raised"] == "ValueError" and "jtc" in answer["message"], raised(answer)
        return
    by_part = {row["part"]: row for row in answer["rows"]}
    built = table_r2(checkout)["built_under_arm"]
    assert "jtc" in by_part and by_part["jtc"]["asked"] == "python", (
        f'the line says jtc="python"; the table\'s jtc field holds a {built} recorded as '
        f"arm asked {by_part['arm']['asked']} ran {by_part['arm']['ran']}, no row is named "
        f"jtc, and nothing was raised ({answer['first_line']})"
    )


@pytest.mark.parametrize("checkout", list(JTC_CHECKOUTS))
def test_r2_the_declared_cpp_twin_on_the_real_table_is_not_recorded_as_python(table_r2, checkout):
    """DEFECT (the contract's own model is short here: it assumes a part never offered to the
    line is Python). The cell binds `JointTrajectoryControllerCpp(...)` on CellWiring.jtc
    itself, as code written before the line does (robot_controllers' registry has had a
    `joint_trajectory_controller_cpp` entry all along). robot_controllers' robot-sdk.toml
    declares that class as the `cpp` of a row, so the line can know what it is. The row reads
    `jtc asked cpp ran python ...joint_trajectory_cpp:JointTrajectoryControllerCpp` and the
    first line "0 of 15 parts ran C++": a `ran` that contradicts the `target` beside it.

    Contract 5: `ran` is what ran, and the first line exists "so a speed number from a
    mostly-Python cpp run cannot be misread"; here a C++ controller's speed is booked to
    Python."""
    facts = table_r2(checkout)
    if raised(facts["twin_builds"]):
        pytest.skip(f"the C++ controller cannot be built here: {raised(facts['twin_builds'])}")
    answer = facts["twin_bound_directly"]
    assert not raised(answer), raised(answer)
    row = {row["part"]: row for row in answer["rows"]}["jtc"]
    assert row["target"] == JTC_CPP
    assert row["ran"] == "cpp", (
        f"the table holds a {facts['twin_builds']} and its row says ran {row['ran']} "
        f"({row['why']}); first line: {answer['first_line']!r}"
    )


# --------------------------------------------------------------------------------------------
# robot_controllers' port branch: the second real pair, the one the pick-loop cell builds
# --------------------------------------------------------------------------------------------

BRANCHING_PROBE = '''
from robot_msgs import language as L
from robot_controllers.controllers.branching_jtc import BranchingJointTrajectoryController

KEY, CPP_MODULE = sys.argv[1], "robot_controllers.controllers.branching_jtc_cpp"
line = L.Language("cpp")
timed("choice", lambda: record(line.choose("jtc", BranchingJointTrajectoryController)))
OUT["adapter_imported_by_choose"] = CPP_MODULE in sys.modules
attempt("rows", lambda: line.rows())
attempt("find", lambda: L.find(KEY))
attempt("problems", lambda: L.problems("robot_controllers"))

def built_names():
    from robot_controllers.controllers.branching_jtc_cpp import (
        BranchingJointTrajectoryControllerCpp)
    public = lambda thing: sorted(name for name in dir(thing) if not name.startswith("_"))
    return {"python": public(BranchingJointTrajectoryController()),
            "cpp": public(BranchingJointTrajectoryControllerCpp())}
attempt("built", built_names)

def through_the_line(word):
    line = L.Language(word)
    built = line.build("jtc", BranchingJointTrajectoryController)  # the real cell's call
    return {"type": type(built).__name__, "status": built.status, "message": built.message,
            "rows": line.rows()}
attempt("run_python", lambda: through_the_line("python"))
attempt("run_cpp", lambda: through_the_line("cpp"))
'''


@pytest.fixture(scope="module")
def branching_facts(tmp_path_factory):
    cache: dict = {}

    def facts(*, fresh: bool = False) -> dict:
        if not cache or fresh:
            checkout = real(ROBOT_CONTROLLERS_PORT)
            adapter = checkout / "src/robot_controllers/controllers/branching_jtc_cpp.py"
            if not adapter.is_file():
                pytest.skip(f"{checkout} has no C++ branching controller")
            folder = tmp_path_factory.mktemp("robot_controllers_branching")
            staged = stage(folder / "checkout", checkout, BOTH_CONTROLLER_ROWS)
            answers = run_probe(
                BRANCHING_PROBE, paths=[staged / "src"], cwd=folder, argv=[BRANCHING]
            )
            cache.clear()
            cache.update(answers, staged=str(staged), checkout=str(checkout))
        return cache

    return facts


def test_r2_the_branching_controller_runs_what_its_built_twins_show(branching_facts):
    """HELD. The second real pair: BranchingJointTrajectoryController and its C++ twin on
    cpp/jtc-v2 (the controller pick_loop_agent's cell builds). What the source reader decides is
    what dir() of the two BUILT controllers shows, the parity files are the real ones that name
    both, and deciding did not import the ctypes adapter."""
    facts = branching_facts()
    python_names, cpp_names = built_or_skip(facts)
    missing = truly_missing(python_names, cpp_names)
    choice = facts["choice"]
    assert_says(choice, missing)
    assert facts["adapter_imported_by_choose"] is False
    if missing:
        assert facts["find"]["target"] == "" and lacking(facts["find"]["why"]) == missing
        return
    oracle = parity_oracle(
        Path(facts["checkout"]), "tests/test_cpp_parity*.py",
        ["BranchingJointTrajectoryController", "BranchingJointTrajectoryControllerCpp"],
    )
    (row,) = facts["rows"]
    assert_records_the_smallest_file_that_counts(
        Path(facts["checkout"]), oracle, row["parity"], row["parity_sha256"]
    )
    assert choice["parity"] == row["parity"]
    assert (choice["target"], facts["find"]["target"]) == (BRANCHING_CPP, BRANCHING_CPP)
    assert not [line for line in facts["problems"] if "Branching" in line]


def test_r2_the_real_cells_own_call_builds_each_side_with_no_arguments(branching_facts):
    """HELD. pick_loop_agent's cell builds `BranchingJointTrajectoryController()` with no
    arguments. Through the line that one call builds the reference under "python" and the C++
    twin under "cpp" (where it counts), both idle with the same message."""
    facts = branching_facts()
    python_names, cpp_names = built_or_skip(facts)
    python, cpp = facts["run_python"], facts["run_cpp"]
    assert not raised(python) and not raised(cpp), (raised(python), raised(cpp))
    assert python["type"] == "BranchingJointTrajectoryController"
    assert [row["ran"] for row in python["rows"]] == ["python"]
    if truly_missing(python_names, cpp_names):
        assert cpp["type"] == "BranchingJointTrajectoryController"
        assert [row["ran"] for row in cpp["rows"]] == ["python"]
        return
    assert cpp["type"] == "BranchingJointTrajectoryControllerCpp"
    assert [row["ran"] for row in cpp["rows"]] == ["cpp"]
    assert (cpp["status"], cpp["message"]) == (python["status"], python["message"])


def test_r2_choosing_the_branching_controller_fits_the_start_up_budget(branching_facts):
    """HELD. The first choose() for the part the real cell builds: two 600-line modules, their
    shared base and three parity files, in a process that had imported only the reference."""
    took = fastest(lambda: branching_facts(fresh=True)["choice_ms"])
    assert took <= START_UP_BUDGET_MS, f"choose() took {took:.1f} ms"


REGISTRY_PROBE = '''
from pathlib import Path
from robot_msgs import language as L
from robot_controllers import CONTROLLERS
from robot_controllers.bench.plant import ServoPlant

manifest = Path(sys.argv[1])
timed("no_rows", lambda: record(L.Language("cpp").choose("plant", ServoPlant)))
targets = sorted({spec.target for spec in CONTROLLERS
                  if spec.target and spec.target.startswith("robot_controllers.")
                  and not spec.target.rpartition(":")[2].endswith("Cpp")})
rows = "".join(
    f'\\n[[implementations]]\\npython = "{target}"\\n'
    f'cpp = "{target.replace(":", "_cpp:")}Cpp"\\nparity = "tests/test_cpp_parity*.py"\\n'
    for target in targets)
manifest.write_text(manifest.read_text(encoding="utf-8") + rows, encoding="utf-8")
OUT["rows"] = targets
timed("every_controller_has_a_row", lambda: record(L.Language("cpp").choose("plant", ServoPlant)))
'''


def test_r2_a_new_python_part_is_chosen_in_budget_when_every_controller_has_a_row(tmp_path):
    """HELD, with a number worth knowing. Zach's end state is "most things in cpp and then the
    new things in python". A part with NO row is matched against every row of its package by
    reading each row's module from source (so another spelling of one part finds its row),
    so its choose() costs more with every row the package declares: here about 3 ms without
    rows and 15 to 20 ms once each controller in robot_controllers' own registry has one. Inside
    the budget for this package; it grows with the rows (25 ms more for one row whose reference
    sits in an 80 kB module such as robot_skills.pick_loop.loop)."""
    checkout = ROBOT_CONTROLLERS_PORT if (ROBOT_CONTROLLERS_PORT / "robot-sdk.toml").is_file() \
        else ROBOT_CONTROLLERS
    checkout = real(checkout)
    seen: list[dict] = []

    def measure() -> float:
        staged = stage(tmp_path / f"try{len(seen)}" / "checkout", checkout, "")
        seen.append(run_probe(
            REGISTRY_PROBE, paths=[staged / "src"], cwd=tmp_path, argv=[staged / "robot-sdk.toml"]
        ))
        return seen[-1]["every_controller_has_a_row_ms"]

    took = fastest(measure)
    facts = seen[-1]
    assert len(facts["rows"]) >= 4, "the registry lists the package's controllers"
    for label in ("no_rows", "every_controller_has_a_row"):
        assert not raised(facts[label]), raised(facts[label])
        assert facts[label]["language"] == "python"
        assert facts[label]["why"].startswith("no C++ implementation declared in ")
    assert took <= START_UP_BUDGET_MS, f"choose() took {took:.1f} ms with {len(facts['rows'])} rows"


# --------------------------------------------------------------------------------------------
# like_keras: the keys its own reference cell gives, and its one real Python / C++ pair
# --------------------------------------------------------------------------------------------

LK2_PROBE = '''
from robot_msgs import language as L

def set_up():
    import like_keras as lk
    from kpi.tasks.arm_cell.arm_controller_py import ArmControllerPy
    from kpi.tasks.arm_cell.cell import CONFIG, LIBRARY, pick_cell
    try:
        from like_keras.deployment import _impl as key_of
    except ImportError:  # like_keras's rule for a node's key, written out
        def key_of(node):
            kind = type(node)
            return getattr(kind, "_lk_impl", f"{kind.__module__}:{kind.__qualname__}")
    return lk, ArmControllerPy, CONFIG, LIBRARY, pick_cell, key_of

ready = attempt("set_up", lambda: bool(set_up()))
OUT["library_built"] = False
if ready is True:
    lk, ArmControllerPy, CONFIG, LIBRARY, pick_cell, key_of = set_up()
    OUT["library"], OUT["library_built"] = str(LIBRARY), LIBRARY.is_file()
if OUT["library_built"]:
    # 1. like_keras's reference cell (kpi/tasks/arm_cell/cell.py): the arm is declared native.
    cell = pick_cell(lk.native(LIBRARY, config=CONFIG))
    OUT["keys"] = {name: key_of(getattr(cell, name)) for name in ("arm", "targets", "planner")}
    for name, key in OUT["keys"].items():
        attempt("find " + name, lambda: L.find(key))
    # 2. The same pair through the plain line: a factory function and its function twin.
    def through_the_line(word):
        line = L.Language(word)
        arm = line.build("arm", ArmControllerPy, config=CONFIG)
        return {"type": type(arm).__name__, "key": key_of(arm),
                "bases": [base.__name__ for base in type(arm).__mro__], "rows": line.rows()}
    attempt("arm_python", lambda: through_the_line("python"))
    attempt("arm_cpp", lambda: through_the_line("cpp"))
    # 3. The key like_keras has for the Python arm, and the row asked for by that key.
    OUT["python_arm_key"] = key_of(ArmControllerPy(config=CONFIG))
    attempt("find_by_like_keras_key", lambda: L.find(OUT["python_arm_key"]))
    attempt("find_by_name", lambda: L.find(sys.argv[1]))
'''


@pytest.fixture(scope="module")
def lk_r2(tmp_path_factory):
    cache: dict = {}

    def facts() -> dict:
        if not cache:
            checkout = real(LIKE_KERAS)
            if not (checkout / "kpi" / "tasks" / "arm_cell" / "cell.py").is_file():
                pytest.skip("this like_keras checkout has no kpi/tasks/arm_cell")
            folder = tmp_path_factory.mktemp("like_keras_r2")
            staged = stage(folder / "checkout", checkout, f"""
[[implementations]]
python = "{ARM}"
cpp    = "kpi_twins:arm_controller"
parity = "kpi/consumer/test_consumer.py"
""", links=("src", "tests", "kpi", "build"))
            twins = folder / "twins"
            twins.mkdir()
            (twins / "kpi_twins.py").write_text(
                '"""The C++ side of like_keras\'s arm controller: the reference\'s parameter."""\n'
                "import like_keras as lk\n"
                "from kpi.tasks.arm_cell.cell import LIBRARY\n\n\n"
                "def arm_controller(config):\n"
                "    return lk.native(LIBRARY, config=config)\n",
                encoding="utf-8",
            )
            cache.update(run_probe(
                LK2_PROBE, paths=[staged / "src", staged, twins], cwd=folder, argv=[ARM]
            ))
        if raised(cache["set_up"]):
            pytest.skip(f"like_keras cannot be imported here: {raised(cache['set_up'])}")
        if not cache["library_built"]:
            pytest.skip("build/kpi/libarm_controller.so is not built in this like_keras checkout")
        return cache

    return facts


def test_r2_find_answers_for_every_node_key_of_like_keras_reference_cell(lk_r2):
    """DEFECT. like_keras asks the finder about a node by "the component's existing
    module:qualname (`_impl`)" (contract 6), and find() answers "None when no row exists"
    (contract 2). In like_keras's own reference cell (`pick_cell(lk.native(LIBRARY, ...))`,
    kpi/tasks/arm_cell/cell.py) the arm is declared native, and like_keras's key for a native
    node is the library's path (`_lk_impl = os.fspath(path)`, component.py). No row has that
    key, so the answer is None; find() raises `ValueError: a reference is "module:attribute"`
    instead, which would take describe()/start() down for every cell that already holds one C++
    block the moment `language=` is passed. (`Language.choose(node_path, key)` raises the
    same.)"""
    facts = lk_r2()
    keys = facts["keys"]
    assert keys["arm"].endswith("libarm_controller.so"), "like_keras keys a native node by path"
    for name, key in keys.items():
        found = facts["find " + name]
        assert not raised(found), f"find({key!r}) for node {name}: {raised(found)}"
        assert found is None, f"no row is declared for {key}"


def test_r2_the_plain_line_switches_like_keras_real_arm_pair(lk_r2):
    """HELD. like_keras's one real pair, `ArmControllerPy(config)` and libarm_controller.so, as a
    function row (`cpp` is a function with the reference's parameter that returns
    `lk.native(...)`), held equal by the real kpi/consumer/test_consumer.py: "python" builds the
    Python System, "cpp" builds the native block, and the record says which."""
    facts = lk_r2()
    python, cpp = facts["arm_python"], facts["arm_cpp"]
    assert not raised(python) and not raised(cpp), (raised(python), raised(cpp))
    assert python["type"] == "System" and "_Native" not in python["bases"]
    assert [(row["ran"], row["target"]) for row in python["rows"]] == [("python", ARM)]
    assert "_Native" in cpp["bases"] and cpp["key"].endswith("libarm_controller.so")
    (row,) = cpp["rows"]
    assert (row["ran"], row["target"]) == ("cpp", "kpi_twins:arm_controller")
    assert row["parity"] == ["kpi/consumer/test_consumer.py"]
    found = facts["find_by_name"]
    assert found["target"] == "kpi_twins:arm_controller" and found["parity"] == row["parity"]


@OTHER_REPOSITORY
def test_r2_like_keras_key_for_its_python_arm_reaches_the_arms_row(lk_r2):
    """OTHER REPOSITORY / CONTRACT (section 6). like_keras's one real Python / C++ pair cannot be
    reached by the key the contract names. `ArmControllerPy` is a factory FUNCTION that returns
    a plain `lk.System("arm_controller")`, so `_impl` of the Python arm is
    "like_keras.system:System" (the same for every System a function builds), and its native
    side's key is a path. A row keyed `kpi.tasks.arm_cell.arm_controller_py:ArmControllerPy`
    (which find() resolves by name, see the test above) is never asked for by like_keras."""
    facts = lk_r2()
    assert facts["python_arm_key"] == ARM, facts["python_arm_key"]
    assert not raised(facts["find_by_like_keras_key"]) and facts["find_by_like_keras_key"]


def test_r2_robot_msgs_registers_find_for_like_keras(tmp_path):
    """HELD. pyproject.toml names `robot_msgs.language:find` in the group like_keras loads, and
    that name is the function this file tests."""
    project = tomllib.loads((SRC.parent / "pyproject.toml").read_text(encoding="utf-8"))
    points = project["project"]["entry-points"]["like_keras.implementations"]
    assert points == {"robot_msgs": "robot_msgs.language:find"}
    module, _, name = points["robot_msgs"].partition(":")
    assert module == language.__name__ and getattr(language, name) is language.find


# --------------------------------------------------------------------------------------------
# Sweeps over everything the real packages define
# --------------------------------------------------------------------------------------------

PROTOCOL_PROBE = '''
import importlib, pkgutil, warnings
warnings.simplefilter("ignore")
from robot_msgs import language as L
from blank_part.reference import Reference

LACKS = "the C++ implementation lacks: "
OUT["checked"], OUT["wrong"] = [], {}
for package in sys.argv[1:]:
    try:
        root = importlib.import_module(package)
    except Exception:
        continue
    modules = [root]
    for found in pkgutil.walk_packages(root.__path__, package + "."):
        if found.name.rpartition(".")[2] == "__main__":
            continue
        try:
            modules.append(importlib.import_module(found.name))
        except BaseException:
            pass  # an optional dependency this interpreter does not have
    for module in modules:
        for value in list(vars(module).values()):
            if not (isinstance(value, type) and value.__module__ == module.__name__
                    and getattr(value, "_is_protocol", False)):
                continue
            name = f"{value.__module__}:{value.__qualname__}"
            members = set(value.__protocol_attrs__) - set(dir(object))
            try:
                choice = L.Language("cpp").choose("part", Reference, needs=value)
            except Exception as error:
                OUT["wrong"][name] = f"{type(error).__name__}: {error}"
                continue
            if choice.language == "cpp":
                read = set()
            elif choice.why.startswith(LACKS):
                read = {word.strip() for word in choice.why[len(LACKS):].split(",")}
            else:
                OUT["wrong"][name] = choice.why
                continue
            OUT["checked"].append(name)
            if read != members:
                OUT["wrong"][name] = {"not read": sorted(members - read),
                                      "invented": sorted(read - members)}
'''


def test_r2_every_real_protocol_given_as_needs_is_read_as_typing_reads_it(tmp_path):
    """HELD. `needs=` on a real cell is a Protocol from the real code (CellWiring types each
    part with one). Every Protocol robot_controllers, robot_bt, robot_skills and robot_msgs
    define, given as `needs=` against a twin that has nothing: the names the line says the twin
    lacks are exactly typing's own `__protocol_attrs__`."""
    blank = tmp_path / "blank"
    package = blank / "src" / "blank_part"
    package.mkdir(parents=True)
    (blank / "tests").mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "reference.py").write_text("class Reference:\n    pass\n", encoding="utf-8")
    (package / "twin.py").write_text("class Blank:\n    pass\n", encoding="utf-8")
    (blank / "tests" / "test_parity.py").write_text(
        # WHY both sides are imported and used (contract 9.1): a comment never names a side;
        # this file used to name Reference and Blank in a comment only.
        "from blank_part.reference import Reference\n"
        "from blank_part.twin import Blank\n\n\n"
        "def test_parity():\n"
        "    assert Reference is not Blank\n",
        encoding="utf-8",
    )
    (blank / "robot-sdk.toml").write_text(
        '[[implementations]]\npython = "blank_part.reference:Reference"\n'
        'cpp = "blank_part.twin:Blank"\nparity = "tests/test_parity.py"\n', encoding="utf-8",
    )
    packages = {"robot_controllers": ROBOT_CONTROLLERS, "robot_bt": ROBOT_BT,
                "robot_skills": ROBOT_SKILLS}
    paths = [blank / "src"] + [
        checkout.resolve() / "src" for checkout in packages.values() if (checkout / "src").is_dir()
    ]
    if len(paths) == 1:
        pytest.skip("no robot-sdk source checkouts beside this repository")
    facts = run_probe(PROTOCOL_PROBE, paths=paths, cwd=tmp_path, argv=[*packages, "robot_msgs"])
    assert facts["wrong"] == {}
    assert len(facts["checked"]) >= 10, facts["checked"]
    if (ROBOT_SKILLS / "src").is_dir():
        assert "robot_skills.pick_loop.bt_parts:Jtc" in facts["checked"]


CALLABLES_PROBE = '''
import importlib, inspect, pkgutil, warnings
warnings.simplefilter("ignore")
from robot_msgs import language as L

OUT["asked"], OUT["wrong"] = 0, []
for package in sys.argv[1:]:
    try:
        root = importlib.import_module(package)
    except Exception:
        continue
    modules = [root]
    for found in pkgutil.walk_packages(root.__path__, package + "."):
        if found.name.rpartition(".")[2] == "__main__":
            continue
        try:
            modules.append(importlib.import_module(found.name))
        except BaseException:
            pass  # an optional dependency this interpreter does not have
    for module in modules:
        for value in list(vars(module).values()):
            if getattr(value, "__module__", None) != module.__name__:
                continue
            if not (isinstance(value, type) or inspect.isfunction(value)):
                continue
            key = f"{value.__module__}:{value.__qualname__}"
            OUT["asked"] += 1
            try:
                line = L.Language("cpp")
                choice = line.choose("part", value)
                if choice.language == "python" and not (choice.why and choice.load() is value):
                    OUT["wrong"].append([key, "ran python without a why or its own object"])
                if line.report().splitlines()[0] != (
                        f"language: asked cpp; {int(choice.language == 'cpp')} of 1 parts ran C++"):
                    OUT["wrong"].append([key, line.report().splitlines()[0]])
                found = L.find(key)
                if not (found is None or isinstance(found, dict)):
                    OUT["wrong"].append([key, f"find answered {found!r}"])
            except ValueError as error:
                # A declared C++ twin is refused as a reference, naming the Python one to pass instead
                # (language.choose's WHY): the right answer for it, and only for it.
                if not ("is the C++ side of" in str(error) and "pass the Python reference" in str(error)):
                    OUT["wrong"].append([key, f"ValueError: {error}"])
            except Exception as error:
                OUT["wrong"].append([key, f"{type(error).__name__}: {error}"])
'''


def test_r2_every_real_class_and_function_gets_an_answer_from_the_line(tmp_path):
    """HELD. Asked cpp, every class and module-level function that robot_controllers, robot_bt
    and robot_skills define (about 1500 of them) gets an answer from choose() and from find():
    nothing raises, Python runs with a why, and load() hands back the very object. The one exception
    is a declared C++ twin itself (robot_controllers' since 2026-12-04): choose() refuses it with a
    ValueError naming the Python reference to pass instead, which is its right answer."""
    packages = {"robot_controllers": ROBOT_CONTROLLERS, "robot_bt": ROBOT_BT,
                "robot_skills": ROBOT_SKILLS}
    present = {name: path.resolve() / "src" for name, path in packages.items()
               if (path / "robot-sdk.toml").is_file()}
    if not present:
        pytest.skip("no robot-sdk source checkouts beside this repository")
    facts = run_probe(CALLABLES_PROBE, paths=present.values(), cwd=tmp_path, argv=list(present))
    assert facts["wrong"] == [], facts["wrong"][:10]
    assert facts["asked"] >= 100 * len(present)


SAME_ANSWERS_PROBE = '''
from robot_msgs import language as L
from robot_behaviour_tree.cpp_controller import tree_controller
from robot_controllers.controllers.joint_trajectory import JointTrajectoryController
OUT["version"] = list(sys.version_info[:2])
attempt("jtc", lambda: record(L.Language("cpp").choose("jtc", JointTrajectoryController)))
attempt("jtc_tick_only", lambda: record(
    L.Language("cpp").choose("jtc", JointTrajectoryController, needs=("tick",))))
attempt("jtc_find", lambda: L.find(sys.argv[1]))
attempt("jtc_problems", lambda: L.problems("robot_controllers"))
attempt("tree", lambda: record(L.Language("cpp").choose("tree", tree_controller)))
attempt("tree_rows", lambda: (lambda line: (line.choose("tree", tree_controller), line.rows())[1])(
    L.Language("cpp")))
attempt("tree_find", lambda: L.find(sys.argv[2]))
'''


def test_r2_the_real_stacks_interpreter_gives_the_answers_this_one_gives(tmp_path):
    """HELD. The stack runs on the interpreter in robot_skills' environment (Python 3.14 today);
    this file runs on robot_msgs' (3.12). The same staged checkouts, asked the same questions
    by both: the same answers, word for word (ast, tomllib, glob and the import system are the
    interpreter's own)."""
    stack = ROBOT_SKILLS / ".venv" / "bin" / "python"
    if not stack.is_file():
        pytest.skip(f"{ROBOT_SKILLS} has no .venv on this machine")
    port = ROBOT_CONTROLLERS_PORT if (ROBOT_CONTROLLERS_PORT / "robot-sdk.toml").is_file() \
        else ROBOT_CONTROLLERS
    controllers = stage(tmp_path / "controllers", real(port), JTC_ROW_THAT_RESOLVES)
    trees = stage(tmp_path / "bt", real(ROBOT_BT), TREE_ROW)
    answers = [
        run_probe(SAME_ANSWERS_PROBE, paths=[controllers / "src", trees / "src"], cwd=tmp_path,
                  argv=[JTC, TREE], python=str(python))
        for python in (sys.executable, stack)
    ]
    versions = [tuple(answer.pop("version")) for answer in answers]
    if versions[0] == versions[1]:
        pytest.skip(f"both interpreters are Python {versions[0]}")
    assert not [key for key, value in answers[0].items() if raised(value)], answers[0]
    assert answers[0] == answers[1]
