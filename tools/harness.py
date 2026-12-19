"""Evaluator harness: compile, test, and dependency-boundary gates -> reports/harness-report.json."""
from __future__ import annotations

import ast
import compileall
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "harness-report.json"
PACKAGE = "src/motor_vibration_lab"
GUI_PACKAGES = frozenset({"PySide6", "PyQt5", "PyQt6", "matplotlib", "pyvista", "pyvistaqt"})
RENDERING_PACKAGES = GUI_PACKAGES | {"plotly"}
# Documented exception (ADR-0001): the ROSS import shim may import Plotly, never GUI packages.
COMPAT_MODULES = frozenset({f"{PACKAGE}/ross_compat.py"})
RENDERING_CALL_PREFIXES = ("plot", "show")


def numeric_modules(root: Path = ROOT) -> list[str]:
    """Every module except the GUI composition root is numerical/adapter code."""
    pkg = root / PACKAGE
    return sorted(p.relative_to(root).as_posix() for p in pkg.rglob("*.py") if p.name != "gui.py")


def run_captured(cmd: list[str], cwd: Path = ROOT) -> tuple[int, str]:
    """Run a child process; decode its output as UTF-8 regardless of the console code page (e.g. cp949)."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, env=env)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", errors="replace")


def skipped_tests(pytest_output: str) -> list[str]:
    """``SKIPPED [n] file:line: reason`` lines from ``pytest -rs`` output.

    Optional engines (gmsh, scikit-fem, ROSS, Qt, PyVistaQt) skip their tests when absent;
    with ``HARNESS_REQUIRE_NO_SKIPS=1`` (CI) any skip fails the gate so PASS means "verified".
    """
    return [line.strip() for line in pytest_output.splitlines() if line.startswith("SKIPPED")]


def _imported_top_levels(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module.split(".")[0]]
    if (  # importlib.import_module("x") / __import__("x") with a literal name
        isinstance(node, ast.Call)
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "__import__")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
        )
    ):
        return [node.args[0].value.split(".")[0]]
    return []


def boundary_violations(root: Path = ROOT, modules: list[str] | None = None) -> list[str]:
    """Banned imports and rendering calls (``plot*``/``show*``) in numerical modules."""
    bad = []
    for rel in modules if modules is not None else numeric_modules(root):
        banned = GUI_PACKAGES if rel in COMPAT_MODULES else RENDERING_PACKAGES
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            hits = sorted(set(_imported_top_levels(n)) & banned)
            if hits:
                bad.append(f"{rel}:{n.lineno}: imports {hits}")
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if n.func.attr.lower().startswith(RENDERING_CALL_PREFIXES):
                    bad.append(f"{rel}:{n.lineno}: rendering call .{n.func.attr}()")
    return bad


def main() -> int:
    # Never leave a previous verdict behind: if this run crashes there must be no report.
    REPORT.unlink(missing_ok=True)
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "detail": detail})

    check("compile", bool(compileall.compile_dir(ROOT / "src", quiet=1)))
    rc, out = run_captured([sys.executable, "-m", "pytest", "-q", "-rs"])
    check("pytest", rc == 0, out[-4000:])
    skipped = skipped_tests(out)
    require_full = os.environ.get("HARNESS_REQUIRE_NO_SKIPS") == "1"
    check(
        "skipped-tests",
        not (require_full and skipped),
        f"{len(skipped)} skip line(s); HARNESS_REQUIRE_NO_SKIPS={int(require_full)}" + "".join(f"\n{s}" for s in skipped),
    )
    bad = boundary_violations()
    check("dependency-boundary", not bad, "; ".join(bad))

    report = {"recommendation": "PASS" if all(c["status"] == "PASS" for c in checks) else "FAIL", "checks": checks}
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    text = json.dumps(report, indent=2, ensure_ascii=False)
    sys.stdout.buffer.write(text.encode(sys.stdout.encoding or "utf-8", errors="replace") + b"\n")
    return 0 if report["recommendation"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
