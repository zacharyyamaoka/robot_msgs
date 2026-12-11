# robot_msgs — agent context

<!-- decisions:begin -->
## Record decisions

This package keeps one markdown file per decision in `docs/peps/NNNN-slug.md` — numbered,
append-only, readable as an Obsidian Base (vault `Decisions/BASE - Decisions.base`).

- **When:** a call with a real alternative that lost — an API shape, a dependency, a data
  format, a default, a trade-off Zach stated. Not a bug fix, not a rename. Tiny calls stay as an
  inline `WHY:` comment; a call that must survive a rewrite gets a record.
- **How:** `python3 ~/zach_brain/Settings/Scripts/decisions.py new <this repo> "<the decision as a sentence>"`,
  then fill it in: context (quote Zach verbatim when he made the call), options, decision, consequences.
- **Link it:** `related:` and the body use wikilinks — `[[0003-slug]]` for this repo's records,
  `[[Decisions/<repo>/0001-slug|<repo> 0001]]` for another package's, `[[PROJECT - X]]` for vault notes.
  Point the code at it: `# WHY: <one line> — see docs/peps/NNNN-slug.md`.
- **Never rewrite an old record to match new code.** A reversed call is a new record with
  `supersedes: "[[NNNN-old]]"`; set the old one's `status: superseded` and `superseded_by:`.
- Name the new record in your handoff in one line.
<!-- decisions:end -->

## Docs: rendered view first, the real source one click away

When a docs page renders something that is defined in code (a dataclass's fields as a table, a model's equation, a
contract's port diagram), show it in MkDocs Material content tabs:

- **First tab: the rendered view** (`=== "Table"`, `=== "Equation"`, `=== "Diagram"`). **Then `=== "Source"`** with the
  exact lines of the file, pulled in at build time by `pymdownx.snippets` (`--8<-- "src/pkg/file.py:FIRST:LAST"`
  inside a fenced block with `title=` and `linenums=`). Never a hand-typed or reformatted copy of the code.
- Turn on `pymdownx.tabbed` (`alternate_style: true`) and the theme feature `content.tabs.link`. Then choosing Source
  once switches every block on every page, and the choice is remembered.
- Never put a heading inside a tab, because Material's table of contents cannot see it. Tabs wrap blocks that sit
  under a heading.
- Where it helps, give each table row a link to the line that defines it on GitHub
  (`…/blob/main/<path>#L<n>`), for example a `source` column holding `L42`.
- Pages written by a generator compute these line ranges from the code (`ast` / `inspect`), so the
  generated-docs-are-current test catches drift.

WHY (Zach, 2026-12-10): picked from five options ("lets do the tabs and where appropriate and helpful you can also add
source link on the rows"). Reference implementation: robot_models `tools/make_type_docs.py` (`tabs`, `snippet`,
`source_links`), live at https://zacharyyamaoka.github.io/robot_models/reference/types/bldc_motor/.
