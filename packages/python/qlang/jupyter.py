"""IPython / Jupyter `%qlang` line magic and `%%qlang` cell magic extension.

Designed with zero required third-party dependencies: `IPython` is lazily imported only inside
`load_ipython_extension`, while `execute_cell_magic`, `execute_line_magic`, and
`QlangMagicResult` can be invoked and unit-tested directly in standard Python environments.

@author Ramiro Labs / q-lang contributors
"""

from __future__ import annotations

import argparse
import html
import shlex
from dataclasses import dataclass
from typing import Any, MutableMapping

from ._runtime import get_active_backend


@dataclass(frozen=True)
class QlangMagicResult:
    """Structured result returned by `%qlang` / `%%qlang` magics with rich Jupyter HTML rendering."""

    mode: str
    data: Any
    source: str
    backend: str

    def _repr_html_(self) -> str:
        """Renders a self-contained HTML summary card for Jupyter notebooks.

        Highlights qubit count, gate count, depth, fidelity / NISQ success probability,
        and any Abstraction Cliff warnings returned by the resource estimator or transpiler.

        Returns:
            HTML string for IPython/Jupyter rich display.
        """
        return _render_result_html(self.mode, self.data, self.backend)


class _MagicArgumentParser(argparse.ArgumentParser):
    """Non-exiting argument parser for notebook magic flag parsing."""

    def error(self, message: str) -> None:
        raise ValueError(f"Invalid %%qlang magic arguments: {message}")


def _build_magic_parser() -> _MagicArgumentParser:
    """Constructs the argument parser for `%%qlang` cell magic flags."""
    parser = _MagicArgumentParser(prog="%%qlang", add_help=False)
    parser.add_argument("--run", action="store_true", default=False)
    parser.add_argument("--qasm", action="store_true", default=False)
    parser.add_argument("--transpile", action="store_true", default=False)
    parser.add_argument("--resources", action="store_true", default=False)
    parser.add_argument("--stabilizer", action="store_true", default=False)
    parser.add_argument("--verify-symbolic", dest="verify_symbolic", action="store_true", default=False)
    parser.add_argument("--target", default="heavy-hex")
    parser.add_argument("--basis", default="ibm-heron")
    parser.add_argument("--dd", action="store_true", default=False)
    parser.add_argument("--bind", default=None)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--var", default=None)
    return parser


def _parse_bind_csv(raw: str | None) -> list[float] | None:
    """Parses a comma-separated list of floats for `--bind`."""
    if raw is None or not raw.strip():
        return None
    values: list[float] = []
    for token in raw.split(","):
        stripped = token.strip()
        if not stripped:
            continue
        values.append(float(stripped))
    return values


def _select_mode(ns: argparse.Namespace) -> str:
    """Determines the single active execution mode from parsed magic flags."""
    selected = [
        name
        for name, enabled in (
            ("run", ns.run),
            ("qasm", ns.qasm),
            ("transpile", ns.transpile),
            ("resources", ns.resources),
            ("stabilizer", ns.stabilizer),
            ("verify_symbolic", ns.verify_symbolic),
        )
        if enabled
    ]
    if len(selected) > 1:
        raise ValueError(
            f"Conflicting %%qlang mode flags: {', '.join(selected)}. Specify at most one mode."
        )
    return selected[0] if selected else "run"


def execute_cell_magic(
    line: str,
    cell: str,
    user_ns: MutableMapping[str, Any] | None = None,
) -> QlangMagicResult:
    """Executes a `%%qlang` cell magic invocation and optionally binds its output into `user_ns`.

    Supports:
        `%%qlang [--run] [--qasm] [--transpile --target heavy-hex --basis ibm-heron --dd]
                 [--resources] [--stabilizer] [--verify-symbolic]
                 [--bind 0.5,1.2] [--shots 1024] [--seed 42] [--var result_name]`

    Args:
        line: Flag string appearing on the `%%qlang ...` header line.
        cell: `.ql` source code body of the notebook cell.
        user_ns: Optional notebook namespace dictionary for `--var` storage.

    Returns:
        `QlangMagicResult` exposing `.mode`, `.data`, and `._repr_html_()`.

    Raises:
        ValueError: If magic flags are malformed, conflicting, or `--var` is not a valid identifier.
    """
    from . import eval_source, resources, stabilizer, to_qasm, transpile, verify_symbolic

    tokens = shlex.split(line) if line.strip() else []
    parsed = _build_magic_parser().parse_args(tokens)
    mode = _select_mode(parsed)
    bind_values = _parse_bind_csv(parsed.bind)

    if parsed.var is not None and not parsed.var.isidentifier():
        raise ValueError(f"--var target '{parsed.var}' is not a valid Python identifier")

    source = cell.strip()
    if mode == "run":
        data: Any = eval_source(source, shots=parsed.shots, seed=parsed.seed, bind=bind_values)
    elif mode == "qasm":
        data = to_qasm(source)
    elif mode == "transpile":
        data = transpile(source, target=parsed.target, basis=parsed.basis, dd=parsed.dd)
    elif mode == "resources":
        data = resources(source, target=parsed.target, basis=parsed.basis)
    elif mode == "stabilizer":
        data = stabilizer(source, shots=parsed.shots, seed=parsed.seed, bind=bind_values)
    elif mode == "verify_symbolic":
        data = verify_symbolic(source)
    else:
        raise ValueError(f"Unsupported %%qlang mode '{mode}'")

    if parsed.var is not None and user_ns is not None:
        user_ns[parsed.var] = data

    return QlangMagicResult(
        mode=mode,
        data=data,
        source=source,
        backend=get_active_backend(),
    )


def execute_line_magic(
    line: str,
    user_ns: MutableMapping[str, Any] | None = None,
) -> QlangMagicResult:
    """Executes a single-line `%qlang` magic command.

    Syntax:
        `%qlang [flags ...] -- <inline .ql code>`
        or `%qlang <inline .ql code>` (runs in default `--run` mode).

    Args:
        line: Full text following `%qlang`.
        user_ns: Optional notebook namespace dictionary for `--var` storage.

    Returns:
        `QlangMagicResult` for display in Jupyter.
    """
    if " -- " in line:
        flag_part, code_part = line.split(" -- ", 1)
        return execute_cell_magic(flag_part, code_part, user_ns=user_ns)
    return execute_cell_magic("", line, user_ns=user_ns)


def _render_metric_pill(label: str, value: str) -> str:
    """Formats a single key/value badge for the HTML summary card."""
    return (
        "<div style='padding:6px 10px;border-radius:6px;background:#f4f6f9;"
        "border:1px solid #d8dee9;min-width:96px;'>"
        f"<div style='font-size:11px;color:#4c566a;text-transform:uppercase;'>{html.escape(label)}</div>"
        f"<div style='font-size:14px;font-weight:600;color:#2e3440;'>{html.escape(value)}</div>"
        "</div>"
    )


def _render_result_html(mode: str, data: Any, backend: str) -> str:
    """Builds a clean HTML summary card for `QlangMagicResult._repr_html_`."""
    metrics: list[tuple[str, str]] = []
    warnings: list[str] = []
    extra_block = ""

    if mode == "run" and isinstance(data, dict):
        metrics.append(("Qubits", str(data.get("numQubits", "-"))))
        metrics.append(("Gates", str(data.get("gateCount", "-"))))
        metrics.append(("Depth", str(data.get("depth", "-"))))
        purity = data.get("purity")
        if isinstance(purity, (int, float)):
            metrics.append(("Purity / Fidelity", f"{purity:.6f}"))
        outcomes = data.get("outcomes") or []
        if outcomes:
            first = outcomes[0]
            bs = first.get("mostLikelyBitstring", "")
            prob = first.get("mostLikelyProbability", 0.0)
            metrics.append(("Top State", f"|{bs}> ({prob * 100:.2f}%)"))
    elif mode == "qasm" and isinstance(data, str):
        lines = [ln for ln in data.splitlines() if ln.strip()]
        metrics.append(("Lines", str(len(lines))))
        preview = "\n".join(lines[:14])
        extra_block = (
            "<pre style='margin:8px 0 0;padding:8px;background:#2e3440;color:#eceff4;"
            f"border-radius:6px;overflow-x:auto;font-size:12px;'>{html.escape(preview)}</pre>"
        )
    elif mode in ("transpile", "resources") and isinstance(data, dict):
        res = data.get("resources") or {}
        metrics.append(("Target", str(data.get("target", "-"))))
        metrics.append(("Basis", str(data.get("basis", "-"))))
        metrics.append(("Qubits", str(data.get("physicalQubits", res.get("logicalQubits", "-")))))
        metrics.append(("Gates", str(res.get("totalGates", "-"))))
        metrics.append(("Depth", str(res.get("circuitDepth", "-"))))
        succ = res.get("estimatedSuccessProbability")
        if isinstance(succ, (int, float)):
            metrics.append(("Est. Fidelity", f"{succ * 100:.2f}%"))
        if "swapsInserted" in data:
            metrics.append(("SWAPs", str(data["swapsInserted"])))
        warnings = [str(w) for w in (res.get("warnings") or [])]
    elif mode == "stabilizer" and isinstance(data, dict):
        metrics.append(("Qubits", str(data.get("numQubits", "-"))))
        metrics.append(("Gates", str(data.get("gateCount", "-"))))
        metrics.append(("Depth", str(data.get("depth", "-"))))
        metrics.append(("Shots", str(data.get("shots", "-"))))
        readouts = data.get("readouts") or []
        if readouts:
            prob = readouts[0].get("mostLikelyProbability", 0.0)
            metrics.append(("Top Outcome Prob", f"{prob * 100:.2f}%"))
    elif mode == "verify_symbolic" and isinstance(data, dict):
        metrics.append(("Qubits", str(data.get("numQubits", "-"))))
        metrics.append(("Method", str(data.get("method", "-"))))
        metrics.append(("Status", str(data.get("status", "-"))))
        metrics.append(("Verified", "YES" if data.get("verified") else "NO"))
        metrics.append(("Gates", f"{data.get('gatesBefore', '-')} -> {data.get('gatesAfter', '-')}"))
        metrics.append(("Depth", f"{data.get('depthBefore', '-')} -> {data.get('depthAfter', '-')}"))

    metrics_html = "".join(_render_metric_pill(k, v) for k, v in metrics)

    warnings_html = ""
    if warnings:
        items = []
        for warning in warnings:
            is_cliff = "abstraction cliff" in warning.lower()
            prefix = "<strong>Abstraction Cliff Warning:</strong> " if is_cliff else "<strong>Warning:</strong> "
            items.append(f"<li style='margin:3px 0;'>{prefix}{html.escape(warning)}</li>")
        warnings_html = (
            "<div style='margin-top:10px;padding:8px 12px;border-radius:6px;"
            "background:#fff4e5;border:1px solid #f59f00;color:#7c2d12;font-size:12px;'>"
            "<div style='font-weight:700;margin-bottom:4px;'>Hardware &amp; Abstraction Cliff Diagnostics</div>"
            f"<ul style='margin:0;padding-left:18px;'>{''.join(items)}</ul>"
            "</div>"
        )

    return (
        "<div class='qlang-magic-card' style='font-family:system-ui,-apple-system,sans-serif;"
        "border:1px solid #cbd5e1;border-radius:8px;padding:12px;background:#ffffff;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
        f"<span style='font-weight:700;color:#0f172a;'>q-lang &middot; {html.escape(mode)}</span>"
        f"<span style='font-size:11px;padding:2px 8px;border-radius:999px;background:#e2e8f0;color:#334155;'>"
        f"backend: {html.escape(backend)}</span>"
        "</div>"
        f"<div style='display:flex;flex-wrap:wrap;gap:8px;'>{metrics_html}</div>"
        f"{warnings_html}"
        f"{extra_block}"
        "</div>"
    )


def load_ipython_extension(ipython: Any) -> None:
    """Registers `%qlang` and `%%qlang` magics in an active IPython / Jupyter kernel.

    Lazily imports `IPython.core.magic` so core `qlang` requires zero third-party packages.

    Args:
        ipython: Active IPython `InteractiveShell` instance.

    Raises:
        ImportError: If `IPython` is not installed in the current environment.
    """
    try:
        from IPython.core.magic import Magics, cell_magic, line_magic, magics_class
    except ImportError as exc:
        raise ImportError(
            "IPython is required for `%load_ext qlang.jupyter`. "
            "Install with: pip install 'qlang[jupyter]'"
        ) from exc

    @magics_class
    class QlangMagics(Magics):
        """IPython magic class exposing `%qlang` line and `%%qlang` cell magics."""

        @line_magic("qlang")
        def qlang_line(self, line: str) -> QlangMagicResult:
            return execute_line_magic(line, user_ns=self.shell.user_ns)

        @cell_magic("qlang")
        def qlang_cell(self, line: str, cell: str) -> QlangMagicResult:
            return execute_cell_magic(line, cell, user_ns=self.shell.user_ns)

    ipython.register_magics(QlangMagics(ipython))
