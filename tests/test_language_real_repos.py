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
TREE = "robot_bt.cpp_controller:tree_controller"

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
cpp_available = "robot_bt.cpp_controller:cpp_available"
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
    return {"slot": choice.slot, "asked": choice.asked, "language": choice.language,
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


def parity_oracle(checkout: Path, pattern: str, words) -> dict[str, str]:
    """The files matching `pattern` that hold a test function and every word, with their sha256:
    the contract's check 3 written a second time, with nothing shared with the module."""
    good = {}
    for path in sorted(checkout.glob(pattern)):
        text = path.read_text(encoding="utf-8")
        if not re.search(r"^\s*(async\s+)?def\s+test_", text, re.MULTILINE):
            continue
        if all(re.search(rf"\b{re.escape(word)}\b", text) for word in words):
            name = path.relative_to(checkout).as_posix()
            good[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return good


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

# 2. needs=: a tuple of names, then the real pick loop's own Protocol for its jtc slot.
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
    assert (row["slot"], row["asked"], row["as_asked"]) == ("jtc", "cpp", ran_cpp)
    assert json.dumps(facts["rows"])
    if ran_cpp:
        oracle = parity_oracle(
            Path(facts["checkout"]), "tests/test_cpp_parity*.py",
            ["JointTrajectoryController", "JointTrajectoryControllerCpp"],
        )
        assert oracle, "the real checkout holds a parity test naming both sides"
        assert row["parity"] == sorted(oracle) and row["parity_sha256"] == oracle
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
    """DEFECT (the same root, on the real table). robot_skills' CellWiring types its `jtc` slot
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
from robot_bt import cpp_controller
from robot_bt.cpp_controller import LeafSpec, Scripted, tree_controller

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
    assert choice["parity"] == sorted(oracle) and row["parity_sha256"] == oracle
    assert row["arguments"] == TREE_ARGUMENTS and row["as_asked"] is True
    assert facts["report"].splitlines()[0] == "language: asked cpp; 1 of 1 parts ran C++"
    found = facts["find"]
    assert (found["target"], found["arguments"]) == (TREE, TREE_ARGUMENTS)
    assert found["parity"] == sorted(oracle) and facts["problems"] == []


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
from robot_bt import cpp_controller
from robot_bt.cpp_controller import (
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
    python = "robot_bt.cpp_controller:PythonTreeController"
    row = f"""
[[implementations]]
python = "{python}"
cpp    = "robot_bt.cpp_controller:CppTreeController"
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
        assert found["target"] == "robot_bt.cpp_controller:CppTreeController"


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
    by_slot = {row["slot"]: row for row in rows}
    assert set(facts["parts"]) <= set(by_slot), "a row for every part the real table names"
    for part in facts["parts"]:
        assert by_slot[part]["ran"] == "python" and "bound directly" in by_slot[part]["why"]
    assert by_slot["jtc"]["target"] == facts["device"], "a device is recorded by its class"
    assert by_slot["rank"]["target"] == facts["function"], (
        f"a function part is recorded as {by_slot['rank']['target']!r}"
    )


LEAF_PROBE = '''
from robot_msgs import language as L
from robot_bt.repo import Repo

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
        "def test_empty_native_steps_as_Empty():\n    ...  # names Empty and empty_native\n",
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
