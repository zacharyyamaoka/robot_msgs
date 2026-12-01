"""predicate — the ONE safe condition grammar of run data.

    from robot_msgs.data import predicate
    failed = predicate.compile("event == 'grasp' and labels['outcome'] == 'fail' and values['force_n'] > 10")
    failed(predicate.scope(run_json, event))        # -> True / False

`Query.where`, `Trigger.when` and `Replication.filter` are all this grammar, so one string means the same thing on a
robot, in the pool and on a laptop.

Grammar (a whitelist over Python's own expression parser; nothing else parses):
- fields: ``event`` (the event name; ``trigger_id`` is an alias), ``labels['k']`` (str), ``values['k']`` (float),
  ``tags['k']``, ``robot``, ``deployment``, ``kind``, ``keep``, ``backend``, ``name``, ``host``, ``run_id``,
  ``bytes_total`` (the run's run.json fields);
- string, number, bool and None literals, and tuples / lists / sets of them;
- comparisons ``== != < <= > >= in not in`` (chained comparisons too), ``and``, ``or``, ``not``.

WHY a whitelist, not eval() (moved from fleet_pool ``rules.py``, 2026-11-30): the text is data that ships with a site's
policy and runs on a robot. No calls, no attribute access, no arithmetic, no comprehensions, so it can't run code or
burn CPU; keys are string literals; text is at most `MAX_CHARS`. An unknown field is refused when compiled: a typo must
never read as "matches nothing". At evaluation, a missing key reads as None, and a comparison between mismatched types
(None > 3, 'fail' < 3) is False, never an exception.
"""

from __future__ import annotations

import ast
import numbers
import operator
from collections.abc import Callable, Mapping
from typing import Any

MAX_CHARS = 2000
RUN_FIELDS = ("robot", "deployment", "kind", "keep", "backend", "name", "host", "run_id", "bytes_total", "tags")
EVENT_FIELDS = ("event", "trigger_id", "labels", "values")
FIELDS = EVENT_FIELDS + RUN_FIELDS
MAPPINGS = ("labels", "values", "tags")

_COMPARE: dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare, ast.Name, ast.Load,
            ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Subscript, *_COMPARE)


class Predicate:
    """A compiled condition. Call it with a `scope()`; `names` are the fields it reads, `uses_events` whether any of
    them is an event field."""

    def __init__(self, text: str, tree: ast.AST | None) -> None:
        self.text = text
        self._tree = tree
        self.names = frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name)) if tree is not None else frozenset()
        self.uses_events = bool(self.names & set(EVENT_FIELDS))

    def __call__(self, scope: Mapping[str, Any]) -> bool:
        return True if self._tree is None else bool(_eval(self._tree, scope))

    def __repr__(self) -> str:
        return f"Predicate({self.text!r})"


def compile(text: str) -> Predicate:  # noqa: A001 - the module's verb: predicate.compile(text)
    """Parse and check `text`; ValueError names what is wrong. Empty text matches everything."""
    text = str(text)
    if not text.strip():
        return Predicate(text, None)
    if len(text) > MAX_CHARS:
        raise ValueError(f"predicate is {len(text)} chars; at most {MAX_CHARS}")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        raise ValueError(f"predicate {text!r} is not an expression: {error.msg}") from None
    _check(tree, text)
    return Predicate(text, tree.body)


def check(text: str) -> str:
    """`text` if it compiles, else ValueError (for validating a field at construction)."""
    compile(text)
    return str(text)


def scope(run: Mapping[str, Any] | None = None, event: Any = None) -> dict[str, Any]:
    """The names a predicate reads, from a run.json manifest and, optionally, one event.

    `event` is a `robot_msgs.data.Event`, or a mapping: an `Event.to_dict()`, or an events.jsonl row
    (``{"name", "fields"}``: number fields become `values`, the rest `labels`). With no event, ``event`` reads as None
    and ``labels`` / ``values`` as empty, so a run-level clause decides alone.
    """
    found: dict[str, Any] = {key: None for key in FIELDS}
    found.update({key: {} for key in MAPPINGS})
    for key, value in (run or {}).items():
        if key in RUN_FIELDS:
            found[key] = dict(value) if key == "tags" and value is not None else value
    if event is not None:
        found["event"], found["labels"], found["values"] = _event_parts(event)
    found["trigger_id"] = found["event"]
    return found


def _event_parts(event: Any) -> tuple[Any, dict[str, str], dict[str, float]]:
    if not isinstance(event, Mapping):  # an Event message (duck-typed: robot_msgs.data never imports in a cycle)
        return event.trigger_id, dict(event.labels), dict(getattr(event, "values", ()))
    name = event.get("trigger_id", event.get("name"))
    labels = dict(event.get("labels", ()))
    values = {str(k): float(v) for k, v in dict(event.get("values", ())).items()}
    for key, value in dict(event.get("fields", {})).items():
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            values[str(key)] = float(value)
        else:
            labels[str(key)] = str(value)
    return name, labels, values


def _check(tree: ast.AST, text: str) -> None:
    body = tree.body if isinstance(tree, ast.Expression) else tree
    mapping_bases = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"predicate {text!r}: {type(node).__name__} is not allowed (no calls, attributes, arithmetic)")
        if isinstance(node, ast.Name):
            if node.id not in FIELDS:
                raise ValueError(f"predicate {text!r}: unknown field {node.id!r} (fields: {', '.join(FIELDS)})")
            if node.id in MAPPINGS and id(node) not in mapping_bases:
                raise ValueError(f"predicate {text!r}: {node.id} is a mapping; compare {node.id}['key'], not {node.id}")
        if isinstance(node, ast.Subscript):
            if not (isinstance(node.value, ast.Name) and node.value.id in MAPPINGS):
                raise ValueError(f"predicate {text!r}: only {', '.join(MAPPINGS)} take [...]")
            if not (isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
                raise ValueError(f"predicate {text!r}: a key is a string literal, e.g. labels['outcome']")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (str, int, float, bool, type(None))):
            raise ValueError(f"predicate {text!r}: literal {node.value!r} is not allowed")
    if isinstance(body, (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Subscript)) and not (
            isinstance(body, ast.Constant) and isinstance(body.value, bool)):
        raise ValueError(f"predicate {text!r} is a value, not a condition")


def _eval(node: ast.AST, scope: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.BoolOp):
        values = (_eval(v, scope) for v in node.values)
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.UnaryOp):
        return not _eval(node.operand, scope)
    if isinstance(node, ast.Compare):
        left = _eval(node.left, scope)
        for op, right_node in zip(node.ops, node.comparators):
            right = _eval(right_node, scope)
            try:
                if not _COMPARE[type(op)](left, right):
                    return False
            except TypeError:  # None > 3, 'fail' < 3, x in None: mismatched types never match
                return False
            left = right
        return True
    if isinstance(node, ast.Name):
        return scope.get(node.id)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return tuple(_eval(e, scope) for e in node.elts)
    if isinstance(node, ast.Subscript):
        container = scope.get(node.value.id)  # type: ignore[union-attr]  # checked: a Name in MAPPINGS
        return container.get(node.slice.value) if isinstance(container, Mapping) else None  # type: ignore[union-attr]
    raise ValueError(f"cannot evaluate {type(node).__name__}")
