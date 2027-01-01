"""Render the pinned Git history using only the standard library and local files."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "history"
ASSETS = ROOT / "assets" / "history"
REPO = "https://github.com/Kitsunp/ml-cross-entropy"


class Entry(NamedTuple):
    order: int
    sha: str
    effect: str


@dataclass(frozen=True)
class Reference:
    label: str
    svg: str
    guide: str

    def markdown(self) -> str:
        return f"[{self.label}](../{self.guide}) ([SVG](../../assets/{self.svg}))"


@dataclass
class Topic:
    key: str
    title: str
    caption: str
    summary: str
    references: list[str]
    archive: str = ""
    tip: str = ""
    matches: str = ""
    entries: list[Entry] = field(default_factory=list, init=False)


@dataclass
class Chapter:
    key: str
    title: str
    topics: list[Topic]

    @property
    def entries(self) -> list[Entry]:
        return sorted(entry for topic in self.topics for entry in topic.entries)

    @property
    def outside(self) -> int:
        return sum(len(topic.entries) for topic in self.topics if topic.tip)


def read_manifest() -> tuple[str, list[Chapter], dict[str, Reference]]:
    data = json.loads((DOCS / "manifest.json").read_text(encoding="utf-8"))
    references = {key: Reference(**ref) for key, ref in data["references"].items()}
    for ref in references.values():
        if not re.fullmatch(r"[\w.-]+\.svg", ref.svg) or not re.fullmatch(
            r"[\w.-]+\.md", ref.guide
        ):
            raise ValueError(f"Invalid guide or SVG name for {ref.label}")
    chapters = [
        Chapter(c["key"], c["title"], [Topic(**topic) for topic in c["topics"]])
        for c in data["chapters"]
    ]
    topics = {t.key: t for c in chapters for t in c.topics}
    keys = [item.key for c in chapters for item in [c, *c.topics]]
    if len(set(keys)) != len(keys) or any(not re.fullmatch("[a-z0-9-]+", k) for k in keys):
        raise ValueError("Chapter and topic keys must be unique slugs")
    seen = set()
    for n, (sha, key, effect) in enumerate(data["commits"], 1):
        if not re.fullmatch("[0-9a-f]{40}", sha) or sha in seen:
            raise ValueError(f"Malformed or duplicate SHA at position {n}")
        if not effect.strip() or "|" in effect or "\n" in effect:
            raise ValueError(f"Invalid effect at position {n}")
        topics[key].entries.append(Entry(n, sha, effect))
        seen.add(sha)
    if data["main"] not in seen or any(not t.entries for t in topics.values()):
        raise ValueError("Missing baseline or empty topic")
    for t in topics.values():
        if t.archive:
            if not t.tip or t.references or not re.fullmatch(r"[\w.-]+\.md", t.archive):
                raise ValueError(f"Invalid archived topic {t.key}")
        elif not t.references or any(key not in references for key in t.references):
            raise ValueError(f"Missing or unknown diagram for {t.key}")
        if t.tip and t.tip != t.entries[-1].sha:
            raise ValueError(f"Invalid side tip for {t.key}")
        if t.matches and (not t.tip or t.matches not in seen):
            raise ValueError(f"Missing matching commit for {t.key}")
    order = [e.order for c in chapters for e in c.entries]
    if any(not c.topics for c in chapters) or order != list(range(1, len(seen) + 1)):
        raise ValueError("Each chapter must cover a contiguous range of commit positions")
    return data["main"], chapters, references


def git(*args: str) -> list[str]:
    # No parent repository discovery or lazy downloads in partial clones.
    result = subprocess.run(
        ["git", "--no-replace-objects", f"--git-dir={ROOT / '.git'}", *args],
        env={**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"},
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"Local Git verification failed. {result.stderr.strip()}")
    return result.stdout.splitlines()


def verify_git(main: str, chapters: list[Chapter]) -> None:
    topics = [t for c in chapters for t in c.topics]
    branches = [t for t in topics if t.tip]
    expected = git("rev-list", "--reverse", "--topo-order", main, *(t.tip for t in branches))
    actual = [e.sha for c in chapters for e in c.entries]
    if actual != expected:
        slot = next(
            (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
            min(len(actual), len(expected)),
        )
        raise ValueError(
            f"Git order or coverage mismatch at position {slot + 1}. "
            f"Expected {expected[slot : slot + 1]}, found {actual[slot : slot + 1]}"
        )
    integrated = set(git("rev-list", main))
    if integrated != {e.sha for t in topics if not t.tip for e in t.entries}:
        raise ValueError("Manifest main membership disagrees with Git")
    for t in branches:
        if set(git("rev-list", t.tip, "--not", main)) != {e.sha for e in t.entries}:
            raise ValueError(f"Side ancestry mismatch in {t.key}")
        if t.archive:
            git("cat-file", "-e", f"{t.tip}:docs/{t.archive}")
        if t.matches:
            trees = git("rev-parse", t.tip + "^{tree}", t.matches + "^{tree}")
            if t.matches not in integrated or len(trees) != 2 or trees[0] != trees[1]:
                raise ValueError(f"Tree equivalence mismatch in {t.key}")


def marker(x: float, y: int, side: bool) -> str:
    if side:
        return f'<path d="M{x:g},{y - 6} l6,6 -6,6 -6,-6 Z" fill="#495866"/>'
    return f'<circle cx="{x:g}" cy="{y}" r="5" fill="#1468af"/>'


def svg(chapter: Chapter, index: int, *, local: bool = False) -> str:
    entries = chapter.entries
    start, end = entries[0].order, entries[-1].order
    step = max(13, 650 / max(1, end - start))
    width = 710 + max(650, 13 * (end - start))
    bottom = 152 + 90 * len(chapter.topics)
    key = chapter.key
    stats = (
        f"{len(entries)} local commits · grouped by cumulative change"
        if local
        else f"{len(entries)} commits · {len(entries) - chapter.outside} on main"
    )
    if chapter.outside:
        stats += f" · {chapter.outside} on side branches"

    def x(n: int) -> float:
        return round(660 + (n - start) * step, 2)

    def label(left: float, y: int, style: str, value: str, anchor: str = "start") -> str:
        return (
            f'<text x="{left:g}" y="{y}" class="{style}" text-anchor="{anchor}">'
            f"{escape(value)}</text>"
        )

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {bottom + 24}" '
        f'width="{width}" height="{bottom + 24}" role="img" '
        f'aria-labelledby="{key}-title {key}-desc">',
        f'<title id="{key}-title">{escape(chapter.title)}</title>',
        f'<desc id="{key}-desc">{stats}. Each row is a topic. Positions {start} to {end} '
        "follow reverse topological order. "
        + (
            "Circles mark local research commits."
            if local
            else "Circles belong to main and diamonds mark side branches."
        )
        + " The accompanying tables describe every commit.</desc>",
        """<style>
  .heading { font: 700 34px Georgia, serif; fill: #222a31; }
  .topic { font: 700 24px Georgia, serif; fill: #273542; }
  .body { font: 18px Arial, sans-serif; fill: #445463; }
  .axis { font: 700 16px Arial, sans-serif; fill: #526373; }
  .label { font: 700 16px Arial, sans-serif; fill: #1468af; letter-spacing: 1px; }
</style>""",
        f'<rect width="{width}" height="{bottom + 24}" fill="#fff"/>',
        label(32, 34, "label", f"COMMIT HISTORY    /    {index:02d}"),
        label(32, 81, "heading", chapter.title),
        label(32, 121, "body", stats),
        label(660, 34, "axis", "COMMIT POSITION"),
        marker(width - 304, 28, False),
        label(width - 289, 34, "body", "Research" if local else "Main"),
    ]
    if chapter.outside:
        out += [marker(width - 193, 28, True), label(width - 178, 34, "body", "Side branch")]
    out.append(f'<path d="M32 152 H{width - 32}" stroke="#91a4b6"/>')
    ticks = [start] + [n for n in range(start + 4, end - 3) if n % 10 == 0]
    if end - start >= 4:
        ticks.append(end)
    for n in ticks:
        out += [
            label(x(n), 125, "axis", str(n), "middle"),
            f'<path d="M{x(n):g} 137 V{bottom}" stroke="#c9d4de" stroke-dasharray="3 5"/>',
        ]
    for i, t in enumerate(chapter.topics):
        y = 197 + i * 90
        out += [
            f'<g id="{key}-{t.key}">',
            label(32, y - 6, "topic", t.title),
            label(32, y + 22, "body", t.caption),
            f'<path d="M32 {y + 45} H{width - 32}" stroke="#dbe3ea"/>',
            f'<path d="M646 {y} H{width - 36}" stroke="#cfdae4" stroke-width="2"/>',
        ]
        for e in t.entries:
            out.append(
                f'<g id="{key}-{e.sha}"><title>{e.order} · {e.sha[:7]} · '
                f"{escape(e.effect)}</title>{marker(x(e.order), y, bool(t.tip))}</g>"
            )
        out.append("</g>")
    out.append("</svg>")
    rendered = "\n".join(out) + "\n"
    ET.fromstring(rendered)
    return rendered


def link(sha: str) -> str:
    return f"[`{sha[:7]}`]({REPO}/commit/{sha})"


def topic_links(topic: Topic, references: dict[str, Reference]) -> str:
    if topic.archive:
        return (
            f"**Archived experiment** · [Branch notes at `{topic.tip[:7]}`]"
            f"({REPO}/blob/{topic.tip}/docs/{topic.archive})"
        )
    label = "Related current implementation" if topic.tip else "Current implementation"
    return " · ".join([f"**{label}**", *(references[k].markdown() for k in topic.references)])


def markdown(main: str, chapters: list[Chapter], references: dict[str, Reference]) -> str:
    count = sum(len(c.entries) for c in chapters)
    outside = sum(c.outside for c in chapters)
    groups = sum(len(c.topics) for c in chapters)
    lines = [
        "<!-- Generated by scripts/render_history.py from docs/history/manifest.json. -->",
        "# Kernel history",
        "",
        "[Local research and tests](research.md) · [Operator experiments](../research/prior-experiments.md)",
        "",
        f"**{count} commits across {groups} topics.** The snapshot includes "
        f"{count - outside} commits reachable from `main` at {link(main)} "
        f"and {outside} additional commits from the side branches listed below.",
        "",
        "Every mark represents one commit, including merges, documentation and rejected trials. "
        "The horizontal axis follows Git’s reverse topological order, with ancestors first. "
        "Rows group related changes, so a topic can resume after work on another feature. "
        "Positions measure sequence only. The tables describe behavior at each revision.",
        "",
        "The [architecture guide](../architecture.md) and the SVG links under each topic "
        "explain the implementation in this checkout. They can include changes after the "
        "snapshot. For an earlier implementation, open the commit in the table. "
        "On side branches, a related diagram shows how the integrated code handles the task. "
        "A matching tree or a shared topic does not establish that a proposal merged.",
        "",
        "| Figure | Positions | Main | Side branches |",
        "| --- | ---: | ---: | ---: |",
    ]
    for c in chapters:
        entries = c.entries
        lines.append(
            f"| [{c.title}](#{c.key}) | {entries[0].order}–{entries[-1].order} | "
            f"{len(entries) - c.outside} | {c.outside} |"
        )
    lines += [
        "",
        "[Read the source manifest](manifest.json) · [Update or verify coverage](#maintenance) "
        "· [Return to the project](../../README.md)",
        "",
        "## Side branches",
        "",
        "Branch membership tracks commit ancestry. Two commits can share a complete file tree "
        "even when their histories differ. The Git check verifies the matching trees below.",
        "",
        "| Topic | Side tip | Same tree on main |",
        "| --- | --- | --- |",
    ]
    for c in chapters:
        for t in c.topics:
            if t.tip:
                same = link(t.matches) if t.matches else "—"
                lines.append(f"| [{t.title}](#{t.key}) | {link(t.tip)} | {same} |")
    for index, c in enumerate(chapters, 1):
        lines += [
            "",
            f'<a id="{c.key}"></a>',
            f"## {c.title}",
            "",
            f"![{c.title} by commit position](../../assets/history/{c.key}.svg)",
        ]
        for t in c.topics:
            suffix = " · side branch" if t.tip else ""
            lines += [
                "",
                f'<a id="{t.key}"></a>',
                f"### {t.title}{suffix}",
                "",
                t.summary,
                "",
                topic_links(t, references),
                "",
                "| Position | Commit | Change |",
                "| ---: | --- | --- |",
            ]
            lines.extend(f"| {e.order} | {link(e.sha)} | {e.effect} |" for e in t.entries)
    lines += [
        "",
        '<a id="maintenance"></a>',
        "## Update and verify coverage",
        "",
        "Run the [renderer](../../scripts/render_history.py) from the repository root. "
        "It uses only Python’s standard library. The first check also works in a source archive. "
        "The second requires a local clone containing the pinned commits and all their ancestors.",
        "",
        "```sh",
        "python scripts/render_history.py --check",
        "python scripts/render_history.py --check --verify-git",
        "```",
        "",
        "The offline check validates the manifest and compares the generated Markdown and SVG "
        "against the checked-in files. Git verification additionally compares the complete "
        "ordered SHA list, main membership, each branch’s extra ancestors and the declared "
        "tree matches. Both commands leave files unchanged and require no network access. "
        "Local work after the pinned snapshot stays outside the count.",
        "",
        "1. Review the diffs since the previous snapshot. Update `main` and the relevant "
        "`tip` values in [manifest.json](manifest.json) using full commit IDs. Include newly "
        "reviewed side branches. When a branch merges, reclassify its commits by ancestry "
        "and remove obsolete `tip` and `matches` fields.",
        "2. Run `git rev-list --reverse --topo-order MAIN TIP1 TIP2 ...` with the updated "
        "hashes in manifest order. Record each commit exactly once as "
        "`[full SHA, topic key, effect]` in that order, including formatting and merge commits. "
        "Recheck the positions of side branches when changing tips.",
        "3. Group minor fixes under the affected topic. Update its caption and summary when "
        "the cumulative behavior changes. Give a new API, algorithm or independent experiment "
        "its own topic. Start a chapter for the next contiguous range when the figure gets "
        "crowded. Each side topic covers one tip’s commits outside main. Use `matches` only "
        "for a verified identical tree on main.",
        "4. When accumulated fixes change a shape, reduction, precision rule or gradient, "
        "revise the corresponding architecture SVG and guide together. Keep the same paths "
        "for the same data flow. For a distinct algorithm, add an SVG under `assets/` "
        "and a guide under `docs/`. Add a key to the top-level `references` map with "
        "a display `label` and the `svg` and `guide` filenames. List that key in the topic’s "
        "`references` array. A branch-only prototype can instead set `archive` to a "
        "document at its pinned `tip` and leave `references` empty.",
        "5. Run `python scripts/render_history.py --verify-git` to regenerate the timelines "
        "and this index. The renderer leaves architecture SVGs untouched. Inspect all changed "
        "figures at reading size, run both checks above and include the manifest, guides, "
        "index and figures in the same revision.",
    ]
    return "\n".join(lines) + "\n"


def research_history(
    main: str, first: int, references: dict[str, Reference], verify: bool
) -> tuple[Chapter, str]:
    data = json.loads((DOCS / "research.json").read_text(encoding="utf-8"))
    chapter = Chapter(
        "research", "Engineering and loss research", [Topic(**t) for t in data["topics"]]
    )
    topics = {t.key: t for t in chapter.topics}
    if data["base"] != main or not topics or len(topics) != len(chapter.topics):
        raise ValueError("Local history must start at the upstream snapshot with distinct topics")
    shas = []
    for i, (sha, key, effect) in enumerate(data["commits"], first):
        if not re.fullmatch("[a-f0-9]{40}", sha) or sha in shas or sha == main:
            raise ValueError(f"Invalid local hash at position {i}")
        if not effect.strip() or "|" in effect or "\n" in effect:
            raise ValueError(f"Invalid local entry {i}")
        topics[key].entries.append(Entry(i, sha, effect))
        shas.append(sha)
    if not shas or data["tip"] != shas[-1]:
        raise ValueError("Missing or inconsistent local tip")
    if verify and (
        git("merge-base", main, data["tip"]) != [main]
        or git("rev-list", "--reverse", "--topo-order", f"{main}..{data['tip']}") != shas
    ):
        raise ValueError("Local research coverage disagrees with Git")
    lines = [
        "<!-- Generated from research.json by scripts/render_history.py. -->",
        "# Engineering and loss research",
        "",
        f"**{len(shas)} local revisions** follow the [upstream snapshot](README.md) "
        f"at `{main[:7]}`. The last indexed revision is `{shas[-1][:7]}`. "
        "These hashes belong to the included local repository. Use `git show <hash>` to "
        "read a change. The commit publishing this index belongs to the next snapshot.",
        "",
        "![Local research commits by topic](../../assets/history/research.svg)",
        "",
        "Use [the experiment register](../research/formulations.md) before proposing a "
        "new run. The linked diagrams show the latest behavior in this checkout.",
    ]
    for t in chapter.topics:
        if not t.entries or not t.references or not re.fullmatch("[a-z0-9-]+", t.key):
            raise ValueError(f"Incomplete research topic {t.key}")
        lines += [
            "",
            f"## {t.title}",
            "",
            t.summary,
            "",
            topic_links(t, references),
            "",
            "| Position | Local commit | Change |",
            "|---:|---|---|",
            *(f"| {e.order} | `{e.sha[:7]}` | {e.effect} |" for e in t.entries),
        ]
    lines += [
        "",
        "## Next snapshot",
        "",
        "Append the next contiguous range to [research.json](research.json), grouped by "
        "what changed. Update the tip, run `python scripts/render_history.py --verify-git` "
        "and inspect the diagram. Preserve the upstream snapshot when indexing local work.",
    ]
    return chapter, "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report missing or stale outputs")
    parser.add_argument("--verify-git", action="store_true", help="Verify pinned local ancestry")
    args = parser.parse_args()
    try:
        baseline, chapters, references = read_manifest()
        if args.verify_git:
            verify_git(baseline, chapters)
        outputs = {DOCS / "README.md": markdown(baseline, chapters, references)}
        for index, chapter in enumerate(chapters, 1):
            outputs[ASSETS / f"{chapter.key}.svg"] = svg(chapter, index)
        research, document = research_history(
            baseline, sum(len(c.entries) for c in chapters) + 1, references, args.verify_git
        )
        outputs[DOCS / "research.md"] = document
        outputs[ASSETS / "research.svg"] = svg(research, len(chapters) + 1, local=True)
        if args.check:
            stale = [
                str(path.relative_to(ROOT))
                for path, text in outputs.items()
                if not path.is_file() or path.read_text(encoding="utf-8") != text
            ]
            if stale:
                raise ValueError("Missing or outdated files: " + ", ".join(stale))
        else:
            ASSETS.mkdir(parents=True, exist_ok=True)
            for path, text in outputs.items():
                content = text.encode("utf-8")
                if not path.is_file() or path.read_bytes() != content:
                    path.write_bytes(content)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    total = sum(len(c.entries) for c in chapters)
    side = sum(c.outside for c in chapters)
    action = "Checked" if args.check else "Rendered"
    git_note = " Local Git ancestry verified." if args.verify_git else ""
    print(
        f"{action} {len(chapters)} figures for {total} upstream commits "
        f"({total - side} on main, {side} on side branches) "
        f"and one figure for {len(research.entries)} local commits.{git_note}"
    )


if __name__ == "__main__":
    main()
