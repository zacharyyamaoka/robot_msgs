"""The WaypointTrajectory proposals report: three structures side by side, the pick, the recommendation, consumers.

    uv run --directory /home/bam/robot_msgs_wt_waypoint_trajectory --extra viz python docs/build_waypoint_proposals_report.py \
        /home/bam/bam_ws/reports/waypoint-trajectory-proposals-2026-12-05.html

Every code block is read from the proposal files and every output block is what running them printed, here, now.
"""

from __future__ import annotations

import base64
import html
import inspect
import io
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROPOSALS = ROOT / "docs" / "proposals" / "waypoint-trajectory-2026-12-05"
sys.path.insert(0, str(PROPOSALS))

import a_waypoint_pairs  # noqa: E402
import b_parallel_lists  # noqa: E402
import c_by_concern  # noqa: E402

from robot_msgs.trajectory import waypoint_trajectory  # noqa: E402

# ── helpers ──────────────────────────────────────────────────────────────────

KEYWORDS = r"\b(from|import|class|def|return|if|else|elif|for|in|not|is|None|True|False|raise|try|except|with|as|lambda|and|or|self)\b"


def highlight(code: str) -> str:
    """A small Python highlighter: comments, strings, decorators, keywords. Escapes first."""
    out = []
    token = re.compile(r'(#[^\n]*)|("""[\s\S]*?"""|"[^"\n]*"|\'[^\'\n]*\')|(@\w+)|' + KEYWORDS)
    pos = 0
    for match in token.finditer(code):
        out.append(html.escape(code[pos : match.start()]))
        text = html.escape(match.group(0))
        kind = "c" if match.group(1) else "s" if match.group(2) else "d" if match.group(3) else "k"
        out.append(f'<span class="{kind}">{text}</span>')
        pos = match.end()
    out.append(html.escape(code[pos:]))
    return "".join(out)


def code_block(code: str, *, cls: str = "") -> str:
    return f'<pre class="code {cls}"><code>{highlight(code.rstrip())}</code></pre>'


def run(script: str) -> str:
    result = subprocess.run(
        [sys.executable, str(PROPOSALS / script)], capture_output=True, text=True, check=True
    )
    return result.stdout.rstrip()


def source(module, *names: str) -> str:
    return "\n\n".join(inspect.getsource(getattr(module, name)).rstrip() for name in names)


def strip_docstrings(code: str) -> str:
    """Class source without docstrings or validation, so the SHAPE reads at a glance."""
    code = re.sub(r'\n(\s+)"""[\s\S]*?"""', "", code)
    lines, skipping, indent = [], False, 0
    for line in code.splitlines():
        stripped = line.strip()
        current = len(line) - len(line.lstrip())
        if skipping:
            if stripped and current <= indent:
                skipping = False
            else:
                continue
        if stripped.startswith(("def ", "@property", "@classmethod")) or (
            stripped.startswith("# ──") and current > 0
        ):
            skipping, indent = True, current
            continue
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def figure() -> str:
    """The five-bar pick from A's to_path(): side and top views, numbered, with the jaw width held at each."""
    pick = a_waypoint_pairs.five_bar_pick()
    points = pick.to_path().positions() * 1000
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=140, gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, (i, j, xl, yl) in zip(axes, [(0, 2, "x (mm)", "z (mm)"), (0, 1, "x (mm)", "y (mm)")]):
        ax.plot(points[:, i], points[:, j], "-", color="#94a3b8", lw=1.5, zorder=1)
        for w, p in zip(pick, points):
            synced = w.params.point.sync_velocity is not None
            ax.scatter(p[i], p[j], s=90 if synced else 40, zorder=3,
                       color="#ea580c" if synced else "#2563eb", edgecolor="white", linewidth=0.8)  # fmt: skip
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(alpha=0.25)
    # WHY one label per distinct spot: start/return and approach/release share a pose
    held, spots = None, {}
    for n, (w, p) in enumerate(zip(pick, points)):
        width = w.params.hand.width
        held = width if width is not None else held
        jaw = f" ({held * 1000:.0f} mm)" if held is not None else ""
        spots.setdefault((round(p[0]), round(p[2])), []).append(f"{n} {w.label}{jaw}")
    offsets = {"start": (8, 6), "approach": (8, 8), "descend": (8, 4), "close": (-10, -4), "lift": (-10, 4)}
    for (x, z), texts in spots.items():
        first = texts[0].split()[1]
        dx, dy = offsets.get(first, (8, 6))
        axes[0].annotate("\n".join(texts), (x, z), textcoords="offset points", xytext=(dx, dy),
                         fontsize=9, ha="right" if dx < 0 else "left", va="top" if dy < 0 else "bottom")  # fmt: skip
    axes[0].set_xlim(-580, -150)
    axes[0].set_ylim(-605, -455)
    axes[1].margins(x=0.1, y=0.3)
    axes[0].set_title("side view: to_path() positions; jaw width held in brackets", fontsize=10)
    axes[1].set_title("top view: the synced waypoint (close) in orange", fontsize=10)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


# ── content ──────────────────────────────────────────────────────────────────

CRITERIA = [
    ("At-a-glance readability", 3, "one waypoint's pose and everything about it read together; same count of params as poses"),
    ("Room to grow per waypoint", 2, "limits, impedance, tolerances each land as one typed field in an obvious place"),
    ("to_path() for viz", 2, "the raw poses for rviz / Rerun / Viser, cheaply and always consistent"),
    ("Migration cost", 2, "consumers today: robot_msg_viz, pick_loop_agent docs, bam_pick_worlds; bam_traj_gen's own types"),
    ("Can't be built wrong", 1, "the type, not a runtime check, keeps a pose and its params together"),
]

# score 1-5 per criterion, per proposal
SCORES = {
    "A": [5, 5, 4, 4, 5],
    "B": [2, 5, 5, 4, 2],
    "C": [4, 3, 4, 3, 5],
}

PROPOSALS_META = {
    "A": {
        "title": "A · pairs, nested by body",
        "tag": "built on the branch",
        "shape": "WaypointTrajectory\n    waypoints: tuple[Waypoint, ...]\n    params: WaypointTrajectoryParams  # global\nWaypoint\n    pose: PoseStamped\n    params: WaypointParams\n        label, type: WaypointType\n        point: PointParams\n            sync_velocity, sync_at_target_time\n        arm:  ArmParams\n            joint_angles, duration, sleep_sec, max_speed,\n            joint_limits, tol, joint_impedance\n        hand: HandParams\n            width, max_effort, joint_angles, joint_limits\n        path: PathParams\n            shape, n_interpolation_points,\n            blend_radius, n_blend_points",
        "pros": [
            "Zach's own sketch: one object per point, \"the same number of params as waypoints\".",
            "Each group answers \"what does this body part do here\": the arm, the claw, the path shape.",
            "Growth has an obvious home: impedance and tolerances go on <code>arm</code>, a hand stall policy on <code>hand</code>.",
            "A pose cannot drift from its params: they are one value.",
            "Same groups as bam_msgs ArmParams / HandParams / PathParams, so bam_traj_gen's vocabulary carries over.",
        ],
        "cons": [
            "<code>to_path()</code> is a (cheap) copy, not free.",
            "Every pose carries its own header; the one-frame rule is a check in <code>__post_init__</code>.",
            "Sync and blend settings split across <code>arm</code> and <code>path</code>; a planner reads two groups.",
            "Verbose to author by hand (that is the price of typed groups).",
        ],
    },
    "B": {
        "title": "B · parallel lists",
        "tag": "sketch, not built",
        "shape": "WaypointTrajectory\n    path: Path          # nav_msgs/Path: the poses\n    params: tuple[WaypointParams, ...]\n        # the same nested params as A\n    global_params: WaypointTrajectoryParams",
        "pros": [
            "<code>to_path()</code> is free: the path IS the field, ready for rviz.",
            "One header for the whole path: the one-frame rule is structural.",
            "bam_msgs' original shape, and bam_traj_gen's working copy today (waypoints + params tuples).",
            "Path-only tools (a viewer, a pose filter) touch one field and ignore params.",
        ],
        "cons": [
            "Index i in one list must mean index i in the other: a length check at runtime, and a silent mismatch when someone reorders one list.",
            "Reading waypoint 3 means looking in two places; the pose and its params are far apart in source.",
            "Inserting or removing a waypoint edits two lists.",
            "<code>__getitem__</code> has to return a (pose, params) pair: a tuple, not a type.",
        ],
    },
    "C": {
        "title": "C · pairs, nested by concern",
        "tag": "sketch, not built",
        "shape": "WaypointTrajectory\n    waypoints: tuple[Waypoint, ...]\n    params: WaypointTrajectoryParams\nWaypoint\n    pose: PoseStamped\n    params: WaypointParams\n        name, label\n        motion: MotionParams\n            motion, duration, max_speed,\n            sleep_sec, joint_angles\n        sync:   SyncParams\n            velocity, at_target_time\n        blend:  BlendParams\n            blend_radius, n_blend_points,\n            n_interpolation_points\n        hand:   HandParams\n            width, max_effort, joint_angles\n        limits: LimitParams\n            arm, hand, cartesian",
        "pros": [
            "Each group is one question a planner asks: how to get there, is it moving, how to round the corner.",
            "Sync becomes its own small type with its own speed / dir helpers.",
            "All per-waypoint limits in one place (<code>limits.arm</code>, <code>limits.hand</code>, <code>limits.cartesian</code>).",
        ],
        "cons": [
            "Mixed axes: <code>hand</code> is still a body group, while the arm is spread over motion, sync and limits.",
            "Where does arm impedance go? motion? limits? a sixth group? Growth needs a ruling each time.",
            "Five groups to scan per waypoint instead of three; more types to learn.",
            "Furthest from bam_msgs / bam_traj_gen's ArmParams + HandParams: the largest rename for the generator.",
        ],
    },
}

CONSUMERS = [
    ("robot_msg_viz", "src/robot_msg_viz/views/manipulation.py (Waypoint + WaypointAction views: text, jaws, sync arrow, table, hover; ~200 lines), tests/test_waypoint_action_view.py",
     "M", "Add WaypointTrajectory views beside the old ones; field paths change (<code>w.gripper_width</code> → <code>w.params.hand.width</code>, <code>w.dwell</code> → <code>w.params.arm.sleep_sec</code>, <code>w.joints</code> → arm + hand). Until then robot_msgs' own Rerun / Viser loggers draw it. ~2-3 h."),
    ("pick_loop_agent", "docs/build_fivebar_waypoints_report.py (builds WaypointActions from the five-bar capture), docs/fivebar_waypoints_capture.py (docstring only)",
     "S", "Docs only, no runtime code. Swap the two builders to WaypointTrajectory, or wrap the result in <code>action.to_trajectory()</code>. ~30 min."),
    ("bam_ws · bam_pick_worlds", "src/dev/bam_pick_worlds/bam_pick_worlds/multi_arm.py (bam_traj_gen action → robot_msgs WaypointAction, one function)",
     "S", "One converter function, ~25 lines; it already reads bam_traj_gen's <code>param.hand.width</code>, so A's nesting maps one to one. ~20 min."),
    ("bam_ws · bam_traj_gen tests", "src/bam_traj_gen/waypoint_action_test.py (checks <code>robot_msgs.manipulation.LABELS</code> only)",
     "none", "Labels are unchanged and still exported. Nothing to do."),
    ("bam_ws · bam_traj_gen (the generator)", "its own WaypointAction / WaypointParams / ArmParams / HandParams / PathParams (traj_generator, path_planner, factory)",
     "L (optional)", "Not a robot_msgs consumer today: it keeps bam_msgs' parallel-list shape (B) in its own types. Taking robot_msgs' WaypointTrajectory as input is the natural next leg, not required by this branch."),
]


def scored_table() -> str:
    head = "".join(f"<th>{k}</th>" for k in SCORES)
    rows = []
    totals = {k: 0 for k in SCORES}
    for n, (name, weight, why) in enumerate(CRITERIA):
        cells = ""
        best = max(SCORES[k][n] for k in SCORES)
        for k in SCORES:
            s = SCORES[k][n]
            totals[k] += s * weight
            cells += f'<td class="score{" best" if s == best else ""}">{s}</td>'
        rows.append(f"<tr><td><b>{name}</b><div class='why'>{why}</div></td><td class='w'>×{weight}</td>{cells}</tr>")
    top = max(totals.values())
    total = "".join(f'<td class="score total{" best" if totals[k] == top else ""}">{totals[k]}</td>' for k in SCORES)
    return (
        f"<table class='scores'><thead><tr><th>Criterion (from Zach's 2026-12-05 words)</th><th>weight</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}<tr><td><b>Weighted total</b> (max 50)</td><td></td>{total}</tr></tbody></table>"
    )


def proposal_column(key: str, types_code: str, example_code: str, output: str) -> str:
    meta = PROPOSALS_META[key]
    pros = "".join(f"<li>{p}</li>" for p in meta["pros"])
    cons = "".join(f"<li>{c}</li>" for c in meta["cons"])
    return f"""
<section class="col col-{key}">
  <header><h3>{meta["title"]}</h3><span class="tag tag-{key}">{meta["tag"]}</span></header>
  <h4>Shape</h4>
  <pre class="code shape"><code>{html.escape(meta["shape"])}</code></pre>
  <div class="pc"><div><h4>Pros</h4><ul class="pros">{pros}</ul></div><div><h4>Cons</h4><ul class="cons">{cons}</ul></div></div>
  <h4>The five-bar pick</h4>
  {code_block(example_code)}
  <h4>What running it printed</h4>
  <pre class="out"><code>{html.escape(output)}</code></pre>
  <details><summary>The types, in full</summary>{code_block(types_code, cls="small")}</details>
</section>"""


def consumer_table() -> str:
    rows = "".join(
        f"<tr><td><b>{repo}</b></td><td class='files'>{files}</td><td class='eff eff-{effort.split()[0].lower()}'>{effort}</td><td>{note}</td></tr>"
        for repo, files, effort, note in CONSUMERS
    )
    return f"<table class='consumers'><thead><tr><th>Consumer</th><th>Where</th><th>Effort</th><th>What moving to A takes</th></tr></thead><tbody>{rows}</tbody></table>"


def main(out: Path) -> None:
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests" / "test_waypoint_trajectory.py")],
        capture_output=True, text=True, cwd=ROOT,
    ).stdout.strip().splitlines()[-1]  # fmt: skip

    a_types = strip_docstrings(source(waypoint_trajectory, "PathParams", "PointParams", "ArmParams", "HandParams", "WaypointParams", "Waypoint", "WaypointTrajectoryParams", "WaypointTrajectory"))
    b_types = strip_docstrings(source(b_parallel_lists, "WaypointTrajectory"))
    c_types = strip_docstrings(source(c_by_concern, "MotionParams", "SyncParams", "BlendParams", "LimitParams", "WaypointParams", "Waypoint", "WaypointTrajectory"))
    columns = "".join(
        [
            proposal_column("A", a_types, inspect.getsource(a_waypoint_pairs.five_bar_pick), run("a_waypoint_pairs.py")),
            proposal_column("B", b_types, inspect.getsource(b_parallel_lists.five_bar_pick), run("b_parallel_lists.py")),
            proposal_column("C", c_types, inspect.getsource(c_by_concern.five_bar_pick), run("c_by_concern.py")),
        ]
    )
    sync_demo = """point = PointParams().set_sync(0.1, [0, 3, 0])   # stored: sync_velocity = Vector3(0, 0.1, 0)
point.sync_speed        # 0.1
point.sync_dir          # Vector3(0, 1, 0)
point.set_sync_speed(0.2)       # a copy: Vector3(0, 0.2, 0)
point.set_sync_dir([1, 0, 0])   # a copy: Vector3(0.1, 0, 0)
PointParams().set_sync_dir([1, 0, 0])   # ValueError: no sync speed to keep; use set_sync(speed, direction)"""
    page = TEMPLATE.format(
        sha=sha,
        tests=html.escape(tests),
        figure=figure(),
        scores=scored_table(),
        columns=columns,
        consumers=consumer_table(),
        sync_demo=code_block(sync_demo),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(out)


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WaypointTrajectory proposals</title>
<style>
:root {{ --bg:#ffffff; --fg:#0f172a; --muted:#64748b; --line:#e2e8f0; --card:#f8fafc; --code:#f1f5f9;
  --a:#2563eb; --b:#7c3aed; --c:#0d9488; --good:#15803d; --bad:#b91c1c; --best:#dcfce7; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#0b1120; --fg:#e2e8f0; --muted:#94a3b8;
  --line:#1e293b; --card:#111827; --code:#0f172a; --best:#14532d; }} }}
:root[data-theme="dark"] {{ --bg:#0b1120; --fg:#e2e8f0; --muted:#94a3b8; --line:#1e293b; --card:#111827; --code:#0f172a; --best:#14532d; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; }}
main {{ max-width:1760px; margin:0 auto; padding:24px 16px 64px; }}
h1 {{ font-size:26px; margin:0 0 6px; }} h2 {{ font-size:20px; margin:36px 0 10px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
h3 {{ margin:0; font-size:17px; }} h4 {{ margin:14px 0 6px; font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
.verdict {{ font-size:17px; background:var(--card); border:1px solid var(--line); border-left:4px solid var(--a); padding:12px 14px; border-radius:8px; }}
.meta {{ color:var(--muted); font-size:13px; }}
code {{ font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; }}
p code, li code, td code {{ background:var(--code); padding:1px 4px; border-radius:4px; }}
pre {{ background:var(--code); border:1px solid var(--line); border-radius:8px; padding:10px 12px; overflow-x:auto; margin:0; }}
pre.small code {{ font-size:11.5px; }} pre.out {{ border-left:3px solid var(--good); }}
.k {{ color:#c026d3; }} .s {{ color:#15803d; }} .c {{ color:var(--muted); font-style:italic; }} .d {{ color:#ea580c; }}
@media (prefers-color-scheme: dark) {{ .k {{ color:#e879f9; }} .s {{ color:#86efac; }} }}
.cols {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:16px; align-items:start; }}
@media (max-width:1100px) {{ .cols {{ grid-template-columns:minmax(0,1fr); }} }}
.col pre.code code {{ font-size:11.5px; }}
.col {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; min-width:0; }}
.col header {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
.col-A {{ border-top:4px solid var(--a); }} .col-B {{ border-top:4px solid var(--b); }} .col-C {{ border-top:4px solid var(--c); }}
.tag {{ font-size:12px; padding:2px 8px; border-radius:999px; border:1px solid var(--line); color:var(--muted); }}
.tag-A {{ color:var(--a); border-color:var(--a); font-weight:600; }}
.pc {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px; }} @media (max-width:600px) {{ .pc {{ grid-template-columns:1fr; }} }}
ul {{ margin:0; padding-left:18px; }} li {{ margin:3px 0; font-size:13.5px; }}
.pros li::marker {{ content:"+ "; color:var(--good); font-weight:700; }} .cons li::marker {{ content:"− "; color:var(--bad); font-weight:700; }}
details {{ margin-top:12px; }} summary {{ cursor:pointer; color:var(--muted); font-size:13px; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; }} th,td {{ border-bottom:1px solid var(--line); padding:8px; text-align:left; vertical-align:top; }}
th {{ font-size:12px; text-transform:uppercase; color:var(--muted); letter-spacing:.04em; }}
.scroll {{ overflow-x:auto; }}
.score {{ text-align:center; font-weight:600; width:60px; }} .best {{ background:var(--best); }} .total {{ font-size:16px; }}
.w {{ color:var(--muted); width:60px; }} .why {{ color:var(--muted); font-size:12.5px; }}
.files {{ font-size:12.5px; color:var(--muted); max-width:380px; }}
.eff {{ font-weight:700; white-space:nowrap; }} .eff-none {{ color:var(--good); }} .eff-s {{ color:var(--good); }} .eff-m {{ color:#b45309; }} .eff-l {{ color:var(--muted); }}
figure {{ margin:0; }} figure img {{ max-width:100%; height:auto; background:#fff; border:1px solid var(--line); border-radius:8px; }}
figcaption {{ color:var(--muted); font-size:13px; margin-top:4px; }}
.grid2 {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:16px; }} .grid2 > * {{ min-width:0; }} @media (max-width:900px) {{ .grid2 {{ grid-template-columns:minmax(0,1fr); }} }}
.box {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
</style></head>
<body><main>
<h1>WaypointTrajectory: three structures, one recommendation</h1>
<p class="meta">robot_msgs · 2026-12-05 · branch <code>waypoint-trajectory</code> @ <code>{sha}</code>, not merged to main (Zach picks) · built by <code>docs/build_waypoint_proposals_report.py</code> on that branch</p>
<p class="verdict"><b>Recommend A: a list of <code>Waypoint(pose, params)</code> with params nested by body (arm / hand / path).</b> It is Zach's own sketch and scores highest on the criteria below. It is built and tested on the branch (<code>{tests}</code>). The flat <code>WaypointAction</code> stays importable and works as before, so nothing breaks if this lands. Both types convert into each other.</p>

<h2>The worked example: the five-bar's real 7-waypoint pick</h2>
<div>
<figure><img alt="Side and top view of the seven waypoints" src="data:image/png;base64,{figure}">
<figcaption>Drawn from proposal A's <code>to_path()</code>: the poses only, in the base frame. The numbers come from a seed-7 sim pick (bam_ws <code>reports/media/fivebar-waypoints-2026-12-04/captures/today.json</code>, call 0), rounded to the millimetre and the degree. Pre-grasp width 55 mm, item 29 mm. The belt sync at <code>close</code> (0.1 m/s along +x) is made up, to show one synced waypoint.</figcaption></figure>
<div class="grid2" style="margin-top:16px"><div class="box"><h4>The same in all three</h4><ul>
<li>The same 7 waypoints: start, approach, descend, close, lift, release and return (labelled <code>ready</code>).</li>
<li>The four renames Zach asked for: <code>joints</code> → <code>joint_angles</code>, <code>interpolation_points</code> → <code>n_interpolation_points</code>, <code>blend_points</code> → <code>n_blend_points</code> (1 adds one point between), <code>dwell</code> → <code>sleep_sec</code>.</li>
<li><code>max_speed</code> is kept. <code>target_velocity</code> becomes <code>sync_velocity</code>: a <code>Vector3</code> is stored, and you work with it as a speed and a direction.</li>
<li>Joint angles are optional per waypoint, split into arm and hand. The crab claw's angle at <code>close</code> is known before IK has solved the arm.</li>
<li>Only existing robot_msgs types are reused (<code>PoseStamped</code>, <code>Vector3</code>, <code>JointLimits</code>, <code>CartesianLimits</code>, <code>JointState</code>). The one new building block is <code>Path</code>, which ROS calls nav_msgs/Path. robot_msgs had no untimed path before; <code>PoseTrajectory</code> needs times.</li>
</ul></div>
<div class="box"><h4>Sync: one stored vector, used as a speed and a direction</h4>{sync_demo}</div>
</div>
</div>

<h2>Criteria first, then the options</h2>
<div class="scroll">{scores}</div>
<p class="meta">Each proposal is scored 1 to 5 per criterion. The weights follow how Zach put it on 2026-12-05: readability ("at a glance") first, then growth and viz, then migration. B wins <code>to_path()</code> because its path is a field and costs nothing. It loses readability and safety for the same reason: the poses and their params live in two lists.</p>

<h2>The three proposals, side by side</h2>
<p class="meta">They differ in structure, not naming. <b>A vs B</b>: where the pose sits, beside its params in one object or in a parallel list. <b>A vs C</b>: how the params are grouped, by body part or by concern. Every code block is read from <code>docs/proposals/waypoint-trajectory-2026-12-05/</code> on the branch. Every output block is what running that file printed while this report was built.</p>
<div class="cols">{columns}</div>

<h2>Recommendation: A</h2>
<div class="box"><ul>
<li><b>Why A over B:</b> a pose and its params are one value, so they cannot drift apart. B's two lists need a runtime length check, and a reordered list is never caught. <code>to_path()</code> costs A a tuple of 7 references. B's single shared header is the one real gain, and A gets the same guarantee from a check (<code>WaypointTrajectory</code> refuses mixed frames).</li>
<li><b>Why A over C:</b> grouping by body gives every future field an obvious home (impedance and tolerances on <code>arm</code>, a stall policy on <code>hand</code>). C needs a ruling each time. It also keeps bam_msgs' and bam_traj_gen's ArmParams / HandParams / PathParams vocabulary, so the generator's migration is mostly import paths.</li>
<li><b>Worth taking from C later, inside A:</b> if the arm's sync settings grow (say a lead time or a tracking gain), move them into a small <code>arm.sync: SyncParams</code>. That is a reversible refactor inside A.</li>
</ul></div>

<h2>What is on the branch</h2>
<div class="grid2"><div class="box"><h4>Built (proposal A)</h4><ul>
<li><code>src/robot_msgs/trajectory/waypoint_trajectory.py</code>: <code>PathParams</code>, <code>PointParams</code> (the sync and its helpers; on the point since 2026-12-05), <code>ArmParams</code>, <code>HandParams</code>, <code>WaypointParams</code>, <code>Waypoint</code>, <code>WaypointTrajectoryParams</code> and <code>WaypointTrajectory</code> (<code>to_path</code>, lookup by label or index, <code>of_type</code>, <code>sync_target_index</code>, <code>joint_angles</code>, <code>to_action</code>).</li>
<li><code>src/robot_msgs/trajectory/path.py</code>: <code>Path</code> (poses in one frame, <code>positions()</code>, <code>length()</code>).</li>
<li><code>WaypointAction.to_trajectory()</code> converts the old message to the new one. <code>to_action()</code> refuses, by name, anything the flat message cannot hold: per-waypoint joint limits, a claw angle without arm angles, or mixed stamps.</li>
<li>Rerun and Viser draw <code>Path</code>, <code>Waypoint</code> and <code>WaypointTrajectory</code>. Every new type has a catalog example, so it gets the frozen / hash / pickle / JSON / npz contract tests.</li>
<li><code>tests/test_waypoint_trajectory.py</code> (34 tests): JSON round trip, <code>to_path()</code>, sync helpers, refusals, lossless conversion both ways, import order, and every proposal file runs. The full suite passes: 2721 tests, with <code>test_viz_pick_dashboard.py</code> skipped because it fails to collect on main too.</li>
</ul></div>
<div class="box"><h4>What breaks</h4><ul>
<li><b>Nothing, if it lands as is.</b> <code>robot_msgs.manipulation.Waypoint</code> / <code>WaypointAction</code> keep their fields and their wire names (<code>manipulation/Waypoint</code>).</li>
<li>The new types live in <code>robot_msgs.trajectory</code>, so two classes are called <code>Waypoint</code> while both exist. Import the new one from <code>robot_msgs.trajectory</code>. Deleting the flat pair once consumers have moved ends the overlap.</li>
<li><code>robot_msgs.trajectory.Path</code> shares its name with <code>pathlib.Path</code>. The two viz modules import it as <code>WaypointPath</code>.</li>
<li><code>Path</code> has no ROS conversion yet: nav_msgs/Path already decodes to <code>PoseTrajectory</code>.</li>
</ul></div></div>
<pre class="code"><code>uv run --directory /home/bam/robot_msgs_wt_waypoint_trajectory --extra test pytest -q tests/test_waypoint_trajectory.py</code></pre>

<h2>Consumers and their migration</h2>
<p class="meta">Found with grep at robot_msg_viz <code>d0dab5e</code>, pick_loop_agent <code>33e234c</code> and bam_ws <code>898e2402c</code>, plus a sweep of every other repo under /home/bam (none found). None was migrated: the flat types stay, so each can move on its own schedule.</p>
<div class="scroll">{consumers}</div>
</main></body></html>
"""


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/bam/bam_ws/reports/waypoint-trajectory-proposals-2026-12-05.html"))
