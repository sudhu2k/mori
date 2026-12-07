# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""``mori.pull`` stays framework-free, and its planning layer never imports the executor."""

import ast
import pathlib

import pytest

PULL = pathlib.Path(__file__).resolve().parents[3] / "python" / "mori" / "pull"
FRAMEWORKS = {
    "atomrl",
    "megatron",
    "vllm",
    "sglang",
    "ray",
    "transformer_engine",
    "verl",
}
FILES = sorted(PULL.rglob("*.py"))


def _imports(path: pathlib.Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.add(node.module)
    return out


def test_finds_the_package():
    assert (PULL / "plan" / "plan.py") in FILES


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(PULL)))
def test_no_framework_imports(path):
    bad = {m for m in _imports(path) if m.split(".")[0] in FRAMEWORKS}
    assert not bad, f"{path.relative_to(PULL)} imports {sorted(bad)}"


@pytest.mark.parametrize(
    "path", sorted((PULL / "plan").rglob("*.py")), ids=lambda p: p.name
)
def test_plan_does_not_import_the_executor(path):
    bad = {m for m in _imports(path) if m.startswith(("mori.pull.exec", "mori.io"))}
    assert not bad, f"plan/{path.name} imports {sorted(bad)}"
