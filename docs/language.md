# The language line: Python or C++, one line

One value decides, for every part of a robot stack, whether its Python code or its C++ code
runs. A **part** is one thing a cell builds at start-up: a controller, a planner, the behaviour
tree, one like_keras node. Its Python code is the **reference**; its C++ code, when it has one,
is its **twin**. Switching the stack is changing one line:

```python
LANGUAGE = "python"                                  # THE LINE. Whole stack in C++: "cpp"
# LANGUAGE = {"*": "cpp", "planner": "python"}       # everything in C++ except the planner
# LANGUAGE = Language("cpp", planner="python")       # the same thing as an object
# LANGUAGE = Language("cpp", strict=True)            # refuse to start if a part cannot run C++
```

## 1. The line, and what it prints

You hand each part's reference to the line, and the line decides which side runs. `build`
constructs it (a class with its arguments, or a function that makes the part); `choose` only
decides and hands back what to call. `report()` prints, per part, what was asked, what ran and
why. This block runs as it stands:

```python
# runs
from robot_msgs.language import Language


def plan_path(start, goal):  # new Python work: no C++ twin yet
    return [start, goal]


LANGUAGE = "cpp"  # THE LINE. "python" runs every part's Python reference.

language = Language.of(LANGUAGE)
plan = language.choose("planner", plan_path).load()
print(plan(0.0, 1.0))
print(language.report())
```

It prints:

```text
[0.0, 1.0]
language: asked cpp; 0 of 1 parts ran C++
  planner  asked cpp     ran python  __main__:plan_path  (no C++ implementation declared: it is written in the script being run (__main__), which belongs to no package, so no robot-sdk.toml is read for it)
```

The first line is the one to read: `language: asked cpp; N of M parts ran C++`. Asking for C++
never makes a part run C++ by itself; a part without a twin keeps running Python, and its row
says why. A speed number from a run that asked for C++ but ran mostly Python cannot be misread.

In a real cell the same calls look like this (`wiring` is the cell's table of parts, a
dataclass; `out` the run's output folder):

```python
language = Language.of(LANGUAGE)
jtc = language.build("jtc", JointTrajectoryController, start_trajectory, config)
tree = language.build("tree", tree_controller, repo, "PickLoopContingent", robot=wiring)
plan = language.choose("planner", plan_function).load()
print(language.report(wiring))                     # every field of the table gets a row
(out / "languages.json").write_text(json.dumps(language.rows(wiring), indent=1))
```

Given the table, the report also lists every field that was built without the line ("bound
directly on the table") and says what that field really holds. `rows()` is the same record as
JSON: `slot`, `asked`, `ran`, `target` (what was loaded), `why`, `parity` (the one test file
that made C++ count) and its `parity_sha256`, and `as_asked`. Write it to its own file beside the run's other results.

Keys on the line: `"*"` is every part; a part's own name (the first argument of `build` or
`choose`) overrides it. A key with dots is a like_keras node path, and the nearest enclosing
path wins (`"arm"` covers `"arm.io"`). A key that names no part is refused when the record is
made, so a typo (`jct=`) cannot silently leave a part on the wrong side.

## 2. The row a package adds

A part gets a C++ side when its own package says so, in an `[[implementations]]` row of the
`robot-sdk.toml` at the top of its source checkout. Nothing central is kept. Either the row names
the twin (`cpp`), or, when the part's own factory picks the side, the keyword arguments that
make it pick C++ (`cpp_arguments`):

```toml
# robot_controllers/robot-sdk.toml
[[implementations]]
python        = "robot_controllers.controllers.joint_trajectory:JointTrajectoryController"
cpp           = "robot_controllers.controllers.joint_trajectory_cpp:JointTrajectoryControllerCpp"
cpp_available = "robot_controllers.controllers.joint_trajectory_cpp:cpp_available"
parity        = "tests/test_cpp_parity*.py"

# robot_bt/robot-sdk.toml: the factory itself switches engines
[[implementations]]
python        = "robot_bt.cpp_controller:tree_controller"
cpp_arguments = { engine = "cpp", engine_clock_timeout = true }
cpp_available = "robot_bt.cpp_controller:cpp_available"
parity        = "tests/test_cpp_*.py"
```

- `python` (required): `"module:name"` of the reference. One row per part.
- `cpp` or `cpp_arguments`, exactly one. `cpp` is something Python can load with the same
  outside as the reference (for example a class that calls the C++ library through ctypes).
- `parity` (required): a path or pattern, relative to the folder holding `robot-sdk.toml`, of the
  tests that hold the two sides equal.
- `cpp_available` (optional): `"module:function"`, called with the part's build arguments; it
  returns `""` when C++ can run here, else one sentence saying why not (library not built, no
  compiler, ...).

The whole round trip, in a throwaway checkout: first the row with no parity test, then with one.

```python
# runs
import sys
import tempfile
from pathlib import Path

from robot_msgs.language import Language, NoImplementation, problems

# A throwaway source checkout: <checkout>/robot-sdk.toml, src/gripper/, tests/.
checkout = Path(tempfile.mkdtemp()) / "gripper_repo"
(checkout / "src" / "gripper").mkdir(parents=True)
(checkout / "tests").mkdir()
(checkout / "src" / "gripper" / "__init__.py").write_text("")
(checkout / "src" / "gripper" / "control.py").write_text(
    "class Gripper:\n"
    "    def __init__(self, width):\n"
    "        self.width = width\n"
    "    def close(self):\n"
    "        return 'python'\n"
)
(checkout / "src" / "gripper" / "control_cpp.py").write_text(  # stands in for a ctypes adapter
    "class GripperCpp:\n"
    "    def __init__(self, width):\n"
    "        self.width = width\n"
    "    def close(self):\n"
    "        return 'cpp'\n"
)
(checkout / "robot-sdk.toml").write_text(
    "[[implementations]]\n"
    'python = "gripper.control:Gripper"\n'
    'cpp    = "gripper.control_cpp:GripperCpp"\n'
    'parity = "tests/test_cpp_parity*.py"\n'
)
sys.path.insert(0, str(checkout / "src"))
from gripper.control import Gripper  # noqa: E402

# No parity test yet: asked "cpp", the Python reference runs and the row says why.
language = Language.of("cpp")
print(language.build("gripper", Gripper, 0.08).close())
print(language.report())
print(problems("gripper"))
try:
    Language.of("cpp", strict=True).choose("gripper", Gripper)
except NoImplementation as refusal:
    print("strict:", str(refusal)[:60], "...")

# The parity test that holds the two sides equal: now C++ counts.
(checkout / "tests" / "test_cpp_parity.py").write_text(
    "from gripper.control import Gripper\n"
    "from gripper.control_cpp import GripperCpp\n\n\n"
    "def test_close_is_the_same_on_both_sides():\n"
    "    assert Gripper(0.08).width == GripperCpp(0.08).width\n"
)
language = Language.of("cpp")
print(language.build("gripper", Gripper, 0.08).close())
print(language.report())
```

It prints (the temporary folder shortened to `...`):

```text
python
language: asked cpp; 0 of 1 parts ran C++
  gripper  asked cpp     ran python  gripper.control:Gripper  (no file matches parity = "tests/test_cpp_parity*.py" beside .../gripper_repo/robot-sdk.toml, so nothing holds the two sides equal)
['gripper.control:Gripper: no file matches parity = "tests/test_cpp_parity*.py" beside .../gripper_repo/robot-sdk.toml, so nothing holds the two sides equal']
strict: gripper: C++ was asked but does not count here: no file matc ...
cpp
language: asked cpp; 1 of 1 parts ran C++
  gripper  asked cpp     ran cpp     gripper.control_cpp:GripperCpp  (C++ counts: gripper.control_cpp:GripperCpp is declared in .../gripper_repo/robot-sdk.toml and held equal by test_cpp_parity.py)
```

`problems("my_package")` lists every row of a package that does not count, with why: run it in
the package's own tests to keep its rows honest.

## 3. When C++ counts, and what happens when it does not

Asked for C++, a part runs its twin only when all five of these hold. The first one that fails
is the `why` in its row.

1. Its package's `robot-sdk.toml` has a row whose `python` is this part. (No row is the normal
   state of new Python work.)
2. The row names `cpp` or `cpp_arguments`.
3. A parity test exists: a file matching `parity`, named `test_*.py` or `*_test.py`, holding at
   least one `def test_`, that names both sides as whole words: the last name of `python` and of
   `cpp` (for a `cpp_arguments` row, every text value, or every key when no value is text). A
   name counts in the code or inside a string, **never in a comment**: a commented-out
   comparison is not a test. One file is enough: the matching files are tried smallest first,
   the first that counts is the one recorded in `parity`, and no further file is read. When none
   counts, the why says which side no file names. The line checks the test is there; it does
   not run it, so run your parity tests as part of the package's normal tests.
4. The twin has the same outside: every public name of the reference (methods, properties,
   class attributes, `self.x` set in `__init__`, inherited names), read from the source without
   importing either side. For a function, the same parameter names. `needs=` (a tuple of names,
   or a `typing.Protocol`) narrows this to what the part is actually used for.
5. `cpp_available`, if the row has one, returns `""`.

**Mixed is the default.** When a check fails, the Python reference runs and the row says why.
Nothing is silent: the record always says which side ran.

**Strict refuses.** `Language("cpp", strict=True)` (or `Language.of(line, strict=True)`) raises
`NoImplementation` at that part's own `build` or `choose`, before anything is constructed, and
names the part, the reason and both fixes: name the part `"python"` on the line, or make its
C++ side count. `rows()` and `report()` on a strict line refuse any row that did not run what
was asked. Use strict for a run whose numbers only mean something in C++ (a speed comparison).

Also worth knowing:

- The choice is made once, before the first tick. Nothing switches side during a run.
- A twin that was chosen and then fails, fails. The line never falls back on an error.
- A `robot-sdk.toml` that cannot be read as TOML is an error naming the file, whichever word the
  line says.
- Rows are read from source checkouts only; a part installed from a wheel runs Python, with that
  reason.

## 4. like_keras: `language=`

A like_keras `Deployment` takes the same value, keyed by node path:

```python
dep = lk.Deployment(cell, backend=dora, bind=SIM, language="cpp")
dep = lk.Deployment(cell, backend=dora, bind=SIM, language={"*": "cpp", "arm.io": "python"}, strict=True)
```

like_keras does not import robot_msgs for this. It finds the rows through the
`like_keras.implementations` entry point, which robot_msgs registers as
`robot_msgs.language:find`. A node bound with `bind=` keeps what `bind` gave it; for every other
node the row's twin replaces the declared Python node when its ports fit. Mixed and strict mean
the same as above, and `describe()` shows each node's `asked`, `why` and `bound_by:
"language=cpp"`. (In like_keras this is contract amendment A63.)
