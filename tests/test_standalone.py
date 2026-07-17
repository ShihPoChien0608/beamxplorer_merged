"""The app is stand-alone: it never reaches back into the reference repo.

`beamxplorer_merged` owns the electrode engine; `auto_pattern` is a frozen
reference. Every module that used to be a top-level import there —
``autodraw``, ``census``, ``smartselect``, ``gdsexport``, ``hallbar``,
``coordmap``, ``testpattern``, ``flake_classifier`` — now lives under
``beamxplorer/electrodes/`` and must be reached relatively (``from . import x``).
An absolute ``import census`` still resolves on a developer's box and raises
``ModuleNotFoundError`` on a user's.

**Why this file has to exist, and why it looks like this.**

The obvious test — ``with pytest.raises(ImportError): import autodraw`` — is
worse than useless here, because it passes for the wrong reason on a dev box and
fails for the wrong reason in CI:

* The prescribed test interpreter is ``auto_pattern/.venv``, which has the
  reference repo pip-installed **editable**. Its
  ``__editable__.autodraw_electrodes-*.pth`` puts a finder on ``sys.meta_path``
  mapping ``autodraw`` → the reference source, so ``import autodraw`` **always
  succeeds** there no matter what this repo's code says. The invariant cannot
  fail under that interpreter.
* Two real violations shipped under exactly that blind spot (fixed 2026-07-16):
  ``generate.py`` did ``import census`` **inside a function body**, reached only
  when ``avoid_particles=True``, and ``_gdswrite.py`` did an unguarded
  ``import testpattern``. Neither executes during an import smoke test.

So the invariant is checked two ways, neither of which depends on the
environment being clean:

1. **Statically** — no absolute import of a ported name exists in the source, at
   any nesting depth. This is the half that catches a lazy import.
2. **At runtime** — importing the app must not pull any ported top-level module
   into ``sys.modules``. This is the half that catches a dynamic import the AST
   cannot see, and it is meaningful *even where the name is importable*, because
   it asks whether WE import it, not whether it exists.

The forbidden list is **derived from the tree**, never hand-written: the first
version of this check was a hand-typed list, it omitted ``testpattern``, and it
missed the ``_gdswrite.py`` violation for that exact reason.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "beamxplorer"
ENGINE = PKG / "electrodes"


def _forbidden() -> set[str]:
    """Top-level names the port rewired — derived, so it cannot rot.

    Anything now living in ``beamxplorer/electrodes/`` was a top-level module in
    the reference repo, so importing it absolutely is by definition a leak.
    """
    names = {"autodraw"}
    names |= {p.stem for p in ENGINE.glob("*.py") if not p.stem.startswith("_")}
    names.discard("recognize")          # recognize.py legitimately lives at the root
    return names


def _sources():
    files = [p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts]
    files.append(ROOT / "recognize.py")
    return [p for p in files if p.exists()]


def test_the_forbidden_list_is_derived_and_covers_the_known_names():
    """A guard on the guard: if the engine dir is ever restructured, this test
    must not quietly start checking nothing."""
    names = _forbidden()
    assert len(names) > 10, f"suspiciously few ported names: {sorted(names)}"
    # The names the port is known to have rewired. testpattern is listed
    # explicitly because a hand-written list once omitted it and missed a real
    # violation in _gdswrite.py.
    for known in ("autodraw", "census", "smartselect", "gdsexport", "hallbar",
                  "coordmap", "testpattern", "flake_classifier"):
        assert known in names, f"{known} dropped out of the derived list"


def test_no_absolute_import_of_a_ported_module():
    """The static half — catches lazy/in-function imports a smoke test can't."""
    bad = []
    for path in _sources():
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"),
                         filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _forbidden():
                        bad.append(f"{path.relative_to(ROOT)}:{node.lineno} "
                                   f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                # level > 0 is a relative import — the correct ported form.
                if node.level == 0 and node.module:
                    if node.module.split(".")[0] in _forbidden():
                        bad.append(f"{path.relative_to(ROOT)}:{node.lineno} "
                                   f"from {node.module} import ...")
    assert not bad, (
        "absolute import(s) of a ported module — these resolve on a developer's "
        "box and raise ModuleNotFoundError on a user's:\n  " + "\n  ".join(bad))


@pytest.mark.parametrize("target", [
    "beamxplorer",
    "beamxplorer.electrodes",
    "recognize",
])
def test_importing_the_app_pulls_in_no_ported_module(target):
    """The runtime half.

    Asks whether WE import a ported name, not whether one is importable — so it
    stays meaningful under the editable-install interpreter, where every ported
    name resolves regardless. Runs in a subprocess: the parent test session has
    already imported half the app, so sys.modules here proves nothing.
    """
    code = (
        "import sys, json\n"
        f"import {target}\n"
        "print(json.dumps(sorted(m for m in sys.modules "
        f"if m.split('.')[0] in {sorted(_forbidden())!r}))) "
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, f"importing {target} failed:\n{r.stderr[-2000:]}"
    leaked = __import__("json").loads(r.stdout.strip().splitlines()[-1])
    assert not leaked, (
        f"importing {target} pulled ported top-level module(s) into sys.modules: "
        f"{leaked} — the engine must be reached as beamxplorer.electrodes.*")


def test_the_core_client_stays_dependency_free():
    """`import beamxplorer` must not drag in numpy/cv2/torch: the API client is
    deliberately dependency-free so it can ship without the engine extras."""
    code = ("import sys, json\n"
            "import beamxplorer\n"
            "heavy = [m for m in ('numpy', 'scipy', 'skimage', 'cv2', 'torch',\n"
            "                     'matplotlib', 'PIL')\n"
            "         if m in sys.modules]\n"
            "print(json.dumps(heavy))")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    heavy = __import__("json").loads(r.stdout.strip().splitlines()[-1])
    assert not heavy, f"`import beamxplorer` pulled in {heavy}"
