"""Run the documentation's ``python`` blocks, and check its links."""

import re
import warnings
from pathlib import Path

import jax
import pytest

ROOT = Path(__file__).parents[1]
# The README links to files by full URL, so that the links also work on PyPI.
REPO = "https://github.com/robfalck/tacitax/blob/main/"
PAGES = [ROOT / "README.md", ROOT / "release_notes.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
SHOWN = re.compile(r"^( *)(\S.*?)  # => (.+)$", re.M)


def page_id(path):
    return path.stem


def anchors(path):
    """Heading anchors as GitHub makes them."""
    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


def check(actual, expected):
    assert actual == expected


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_examples_run(page, capsys):
    namespace = {"_check": check}
    # As for a reader, 64-bit numbers are off unless the page turns them on. JAX warns when it
    # cuts a 64-bit array down, which means a call was left outside the page's context manager.
    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Explicitly requested dtype")
        run_blocks(page, namespace)
    # Whatever the examples print is shown on the page.
    assert capsys.readouterr().out.strip() in page.read_text(encoding="utf-8")


def run_blocks(page, namespace):
    for block in BLOCK.findall(page.read_text(encoding="utf-8")):
        # Turn ``expression  # => value`` into a check.
        code = SHOWN.sub(r"\1_check(\2, \3)", block)
        exec(compile(code, page.name, "exec"), namespace)


@pytest.mark.parametrize("page", PAGES, ids=page_id)
def test_links_resolve(page):
    text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.S | re.M)
    for target in re.findall(r"\]\(([^)]+)\)", text):
        base = page.parent
        if target.startswith(REPO):
            base, target = ROOT, target.removeprefix(REPO)
        elif target.startswith("http"):
            continue
        name, _, anchor = target.partition("#")
        path = (base / name) if name else page
        assert path.exists(), target
        assert not anchor or anchor in anchors(path), target
