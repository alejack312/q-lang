"""Zero-dependency native Python API for the `q-lang` quantum compiler and simulator suite.

Exposes ergonomic wrappers over the in-process Rust C-ABI (`q_lang.dll` / `libq_lang.so` /
`libq_lang.dylib`) with automatic CLI fallback, high-level `Graph` quantum algorithm helpers,
Jupyter `%%qlang` magics, and vendor-neutral Cloud QPU submission adapters (Qiskit, IBM Quantum
Runtime, Amazon Braket, and IonQ).

@author Ramiro Labs / q-lang contributors
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ._runtime import (
    ActiveBackendKind,
    BackendPreference,
    QlangError,
    QlangNativeRuntime,
    discover_cli_binary,
    discover_shared_library,
    encode_framed_args,
    get_active_backend,
    get_native_runtime,
    get_version,
    invoke_qlang,
    invoke_qlang_json,
    set_backend,
)

__version__ = "0.1.0"

DEFAULT_SHOTS: int = 1024
DEFAULT_SEED: int = 5860662381927318833


def _format_float_csv(values: Sequence[float]) -> str:
    """Formats a sequence of numeric parameter values as a comma-separated string."""
    return ",".join(str(float(v)) for v in values)


def _format_int_array(values: Sequence[int]) -> str:
    """Formats a sequence of integers into `.ql` array literal syntax `[a, b, c]`."""
    return "[" + ", ".join(str(int(v)) for v in values) + "]"


def check(source: str) -> str:
    """Runs static syntax, type, and affine no-cloning verification on `.ql` source code.

    Args:
        source: UTF-8 `.ql` program source string.

    Returns:
        Confirmation message when all checks pass.

    Raises:
        QlangError: If parsing, type checking, or no-cloning validation fails.
    """
    return invoke_qlang(["check", "--code", source])


def eval_source(
    source: str,
    *,
    shots: int = DEFAULT_SHOTS,
    seed: int | None = None,
    bind: Sequence[float] | None = None,
    backend: str | None = None,
    uncompute_strategy: str | None = None,
) -> dict[str, Any]:
    """Compiles and simulates `.ql` source code, returning a structured JSON report dictionary.

    Args:
        source: Valid `.ql` source text.
        shots: Number of Born-rule measurement shots (default `1024`).
        seed: Optional deterministic PRNG seed.
        bind: Optional parameter vector for parametric `param` circuits.
        backend: Optional simulator backend override (e.g. `"statevector"`, `"stabilizer"`).
        uncompute_strategy: Optional uncomputation strategy (`"space"`, `"gate"`, `"balanced:<K>"`).

    Returns:
        Parsed simulation report dictionary.

    Raises:
        QlangError: If compilation or simulation fails.
    """
    args = ["eval", "--code", source, "--shots", str(int(shots)), "--json"]
    if seed is not None:
        args.extend(["--seed", str(int(seed))])
    if bind is not None and len(bind) > 0:
        args.extend(["--bind", _format_float_csv(bind)])
    if backend is not None:
        args.extend(["--backend", backend])
    if uncompute_strategy is not None:
        args.extend(["--uncompute-strategy", uncompute_strategy])
    return invoke_qlang_json(args)


def to_qasm(
    source: str,
    *,
    uncompute_strategy: str | None = None,
) -> str:
    """Compiles `.ql` source code into optimized OpenQASM 3.0.

    Args:
        source: Valid `.ql` source text.
        uncompute_strategy: Optional uncomputation strategy (`"space"`, `"gate"`, `"balanced:<K>"`).

    Returns:
        OpenQASM 3.0 source string.

    Raises:
        QlangError: If compilation fails.
    """
    args = ["qasm", "--code", source]
    if uncompute_strategy is not None:
        args.extend(["--uncompute-strategy", uncompute_strategy])
    return invoke_qlang(args)


def verify(
    source: str,
    *,
    bind: Sequence[float] | None = None,
    uncompute_strategy: str | None = None,
) -> dict[str, Any]:
    """Differentially verifies unoptimized vs. optimized circuit equivalence.

    Uses exact statevector/density-matrix fidelity up to 22 qubits and automatically
    switches to symbolic CHP/ZX verification for wider circuits.

    Args:
        source: Valid `.ql` source text.
        bind: Optional parameter values for parametric circuits.
        uncompute_strategy: Optional uncomputation strategy.

    Returns:
        Verification summary dictionary including `verified`, `fidelity`, and gate/depth deltas.
    """
    args = ["verify", "--code", source, "--json"]
    if bind is not None and len(bind) > 0:
        args.extend(["--bind", _format_float_csv(bind)])
    if uncompute_strategy is not None:
        args.extend(["--uncompute-strategy", uncompute_strategy])
    return invoke_qlang_json(args)


def verify_symbolic(source: str) -> dict[str, Any]:
    """Symbolically verifies optimizer equivalence via CHP stabilizer RREF or ZX-calculus.

    Scales cleanly to 100+ qubits without exponential statevector allocation.

    Args:
        source: Valid `.ql` source text.

    Returns:
        Symbolic verification report dictionary (`status`, `verified`, `method`, `numQubits`, etc.).
    """
    return invoke_qlang_json(["verify-symbolic", "--code", source])


def stabilizer(
    source: str,
    *,
    shots: int = DEFAULT_SHOTS,
    seed: int | None = None,
    bind: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Executes a static or dynamic Clifford `.ql` circuit via the CHP stabilizer simulator.

    Scales polynomially to 1,000+ qubits.

    Args:
        source: Valid Clifford `.ql` source text.
        shots: Number of measurement shots (default `1024`).
        seed: Optional deterministic PRNG seed.
        bind: Optional parameter bindings for Clifford-angle parametric circuits.

    Returns:
        Stabilizer simulation report dictionary (`backend`, `numQubits`, `readouts`, etc.).
    """
    args = ["stabilizer", "--code", source, "--shots", str(int(shots))]
    if seed is not None:
        args.extend(["--seed", str(int(seed))])
    if bind is not None and len(bind) > 0:
        args.extend(["--bind", _format_float_csv(bind)])
    return invoke_qlang_json(args)


def transpile(
    source: str,
    *,
    target: str = "heavy-hex",
    basis: str = "ibm-heron",
    dd: bool = False,
    uncompute_strategy: str | None = None,
) -> dict[str, Any]:
    """Synthesizes, routes (CFG-aware SABRE), and translates `.ql` source to a physical QPU target.

    Eliminates all opaque stubs and returns zero-stub OpenQASM 3.0 alongside honest
    hardware resource metrics.

    Args:
        source: Valid `.ql` source text.
        target: Coupling topology (`"heavy-hex"`, `"linear"`, `"grid"`, `"all-to-all"`).
        basis: Target native gate basis (`"ibm-heron"`, `"ibm-eagle"`, `"ionq"`, `"elementary"`).
        dd: When `True`, inserts dynamical decoupling pulses on idle qubits.
        uncompute_strategy: Optional uncomputation strategy.

    Returns:
        Transpilation report dictionary containing `openQasm3`, `resources`, layouts, and SWAP counts.
    """
    args = ["transpile", "--code", source, "--target", target, "--basis", basis]
    if dd:
        args.append("--dd")
    if uncompute_strategy is not None:
        args.extend(["--uncompute-strategy", uncompute_strategy])
    return invoke_qlang_json(args)


def resources(
    source: str,
    *,
    target: str = "heavy-hex",
    basis: str = "ibm-heron",
    uncompute_strategy: str | None = None,
) -> dict[str, Any]:
    """Estimates honest hardware resource counts, NISQ success probability, and Abstraction Cliff warnings.

    Args:
        source: Valid `.ql` source text.
        target: Target topology (`"heavy-hex"`, `"linear"`, `"grid"`, `"all-to-all"`).
        basis: Target native gate basis (`"ibm-heron"`, `"ibm-eagle"`, `"ionq"`, `"elementary"`).
        uncompute_strategy: Optional uncomputation strategy.

    Returns:
        Resource estimation report dictionary (`circuitName`, `target`, `basis`, `resources`).
    """
    args = ["resources", "--code", source, "--target", target, "--basis", basis]
    if uncompute_strategy is not None:
        args.extend(["--uncompute-strategy", uncompute_strategy])
    return invoke_qlang_json(args)


def param_shift(
    source: str,
    param: int | str,
    values: Sequence[float],
    *,
    shift: float | None = None,
    shots: int = DEFAULT_SHOTS,
    seed: int | None = None,
) -> dict[str, Any]:
    """Computes the exact analytic parameter-shift gradient of a parametric `.ql` circuit.

    Args:
        source: Valid `.ql` source declaring one or more `param` variables.
        param: Target parameter index (e.g. `0`) or name (e.g. `"theta_0"`).
        values: Parameter vector at which to evaluate the circuit and gradient.
        shift: Optional shift angle in radians (defaults to `pi / 2`).
        shots: Measurement shot count (default `1024`).
        seed: Optional deterministic PRNG seed.

    Returns:
        Parameter-shift report dictionary including `gradientExpectationZ0` and `gradientProbabilities`.
    """
    args = [
        "param-shift",
        "--code",
        source,
        "--param",
        str(param),
        "--values",
        _format_float_csv(values),
        "--shots",
        str(int(shots)),
    ]
    if shift is not None:
        args.extend(["--shift", str(float(shift))])
    if seed is not None:
        args.extend(["--seed", str(int(seed))])
    return invoke_qlang_json(args)


def pebble(
    steps: int,
    *,
    budget: int | None = None,
    strategy: str | None = None,
) -> dict[str, Any]:
    """Solves Bennett's reversible pebble game for a `steps`-stage `qfree` chain.

    Args:
        steps: Number of reversible computation stages (`steps >= 1`).
        budget: Optional ancilla budget `K` for balanced space-time pebbling.
        strategy: Optional strategy name (`"space"`, `"gate"`, `"balanced:<K>"`).

    Returns:
        Pebble schedule dictionary with `minAncillas`, `peakAncillas`, `totalSteps`, and `actions`.
    """
    args = ["pebble", "--steps", str(int(steps))]
    if budget is not None:
        args.extend(["--budget", str(int(budget))])
    if strategy is not None:
        args.extend(["--strategy", strategy])
    return invoke_qlang_json(args)


def mps(
    source: str,
    *,
    max_bond: int = 32,
    cutoff: float = 1e-12,
    shots: int = DEFAULT_SHOTS,
    seed: int | None = None,
    bind: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Simulates a low-entanglement `.ql` circuit using the Matrix Product State (MPS) tensor-network backend.

    Forward-compatible wrapper invoking the `mps` command once enabled in the Rust core.

    Args:
        source: Valid `.ql` source text.
        max_bond: Maximum MPS bond dimension `chi` (default `32`).
        cutoff: Singular value truncation threshold (default `1e-12`).
        shots: Number of measurement shots (default `1024`).
        seed: Optional deterministic PRNG seed.
        bind: Optional parameter bindings for parametric circuits.

    Returns:
        Parsed MPS simulation report dictionary.
    """
    args = [
        "mps",
        "--code",
        source,
        "--max-bond",
        str(int(max_bond)),
        "--cutoff",
        str(float(cutoff)),
        "--shots",
        str(int(shots)),
    ]
    if seed is not None:
        args.extend(["--seed", str(int(seed))])
    if bind is not None and len(bind) > 0:
        args.extend(["--bind", _format_float_csv(bind)])
    return invoke_qlang_json(args)


@dataclass(frozen=True)
class Graph:
    """Immutable undirected graph exposing ergonomic quantum walk, MaxCut, and graph-state algorithms."""

    num_vertices: int
    edges: tuple[tuple[int, int], ...]
    _ql_constructor: str

    @classmethod
    def complete(cls, num_vertices: int) -> Graph:
        """Creates the complete graph `K_n` with `num_vertices >= 2`."""
        if not isinstance(num_vertices, int) or isinstance(num_vertices, bool) or num_vertices < 2:
            raise ValueError(f"Graph.complete requires an integer >= 2, got {num_vertices!r}")
        edges = tuple(
            (u, v) for u in range(num_vertices) for v in range(u + 1, num_vertices)
        )
        return cls(
            num_vertices=num_vertices,
            edges=edges,
            _ql_constructor=f"Graph.complete({num_vertices})",
        )

    @classmethod
    def cycle(cls, num_vertices: int) -> Graph:
        """Creates the cycle graph `C_n` with `num_vertices >= 3`."""
        if not isinstance(num_vertices, int) or isinstance(num_vertices, bool) or num_vertices < 3:
            raise ValueError(f"Graph.cycle requires an integer >= 3, got {num_vertices!r}")
        edges = tuple((u, (u + 1) % num_vertices) for u in range(num_vertices))
        return cls(
            num_vertices=num_vertices,
            edges=edges,
            _ql_constructor=f"Graph.cycle({num_vertices})",
        )

    @classmethod
    def hypercube(cls, dimension: int) -> Graph:
        """Creates the `d`-dimensional hypercube graph `Q_d` with `2**d` vertices (`1 <= d <= 10`)."""
        if (
            not isinstance(dimension, int)
            or isinstance(dimension, bool)
            or dimension < 1
            or dimension > 10
        ):
            raise ValueError(f"Graph.hypercube requires an integer in 1..10, got {dimension!r}")
        num_vertices = 1 << dimension
        edges: list[tuple[int, int]] = []
        for u in range(num_vertices):
            for bit in range(dimension):
                v = u ^ (1 << bit)
                if u < v:
                    edges.append((u, v))
        return cls(
            num_vertices=num_vertices,
            edges=tuple(edges),
            _ql_constructor=f"Graph.hypercube({dimension})",
        )

    @classmethod
    def from_edges(cls, num_vertices: int, edges: Sequence[tuple[int, int]]) -> Graph:
        """Creates a custom undirected graph from a vertex count and `(u, v)` edge pairs."""
        if not isinstance(num_vertices, int) or isinstance(num_vertices, bool) or num_vertices < 1:
            raise ValueError(f"Graph.from_edges requires num_vertices >= 1, got {num_vertices!r}")
        normalized: list[tuple[int, int]] = []
        for u, v in edges:
            if (
                not isinstance(u, int)
                or not isinstance(v, int)
                or isinstance(u, bool)
                or isinstance(v, bool)
                or u < 0
                or u >= num_vertices
                or v < 0
                or v >= num_vertices
            ):
                raise ValueError(f"Edge ({u}, {v}) is out of bounds for {num_vertices} vertices")
            normalized.append((u, v))
        edge_literal = ", ".join(f"[{u}, {v}]" for u, v in normalized)
        return cls(
            num_vertices=num_vertices,
            edges=tuple(normalized),
            _ql_constructor=f"Graph.fromEdges({num_vertices}, [{edge_literal}])",
        )

    def _edge_spec(self) -> str:
        """Formats edges into the `u-v,a-b` CLI flag representation."""
        return ",".join(f"{u}-{v}" for u, v in self.edges)

    def quantum_walk(
        self,
        *,
        marked: Sequence[int],
        steps: int,
        shots: int = DEFAULT_SHOTS,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Runs a discrete-time Grover-coined quantum walk search on this graph.

        Args:
            marked: Marked vertex indices to amplify.
            steps: Number of walk steps.
            shots: Measurement shot count (default `1024`).
            seed: Optional deterministic PRNG seed.

        Returns:
            Walk outcome dictionary with vertex probabilities, counts, and OpenQASM 3.0.
        """
        source = (
            f"let g: Graph = {self._ql_constructor};\n"
            f"let walk: WalkResult = g.quantumWalk(marked: {_format_int_array(marked)}, steps: {int(steps)});"
        )
        sim = eval_source(source, shots=shots, seed=seed)
        qasm = to_qasm(source)
        outcome = sim["outcomes"][0]
        return {
            "algorithm": "discrete",
            "mostLikelyVertex": outcome["mostLikelyState"],
            "mostLikelyProbability": outcome["mostLikelyProbability"],
            "markedSuccessProbability": outcome["markedSuccessProbability"] or 0.0,
            "vertexProbabilities": outcome["probabilities"][: self.num_vertices],
            "counts": outcome["counts"],
            "numQubits": sim["numQubits"],
            "gateCount": sim["gateCount"],
            "openQasm3": qasm,
        }

    def continuous_quantum_walk(
        self,
        *,
        marked: Sequence[int],
        time: float,
        gamma: float | None = None,
        shots: int = DEFAULT_SHOTS,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Runs a Childs-Goldstone continuous-time quantum walk search on this graph.

        Args:
            marked: Marked vertex indices to amplify.
            time: Evolution time `t`.
            gamma: Optional hopping rate `gamma`.
            shots: Measurement shot count (default `1024`).
            seed: Optional deterministic PRNG seed.

        Returns:
            Walk outcome dictionary with vertex probabilities, counts, and OpenQASM 3.0.
        """
        gamma_part = f", gamma: {float(gamma)}" if gamma is not None else ""
        source = (
            f"let g: Graph = {self._ql_constructor};\n"
            f"let walk: WalkResult = g.continuousQuantumWalk("
            f"marked: {_format_int_array(marked)}, time: {float(time)}{gamma_part});"
        )
        sim = eval_source(source, shots=shots, seed=seed)
        qasm = to_qasm(source)
        outcome = sim["outcomes"][0]
        return {
            "algorithm": "continuous",
            "mostLikelyVertex": outcome["mostLikelyState"],
            "mostLikelyProbability": outcome["mostLikelyProbability"],
            "markedSuccessProbability": outcome["markedSuccessProbability"] or 0.0,
            "vertexProbabilities": outcome["probabilities"][: self.num_vertices],
            "counts": outcome["counts"],
            "numQubits": sim["numQubits"],
            "gateCount": sim["gateCount"],
            "openQasm3": qasm,
        }

    def max_cut_adiabatic(
        self,
        *,
        time: float = 8.0,
        steps: int = 48,
    ) -> dict[str, Any]:
        """Solves MaxCut on this graph via 2nd-order Suzuki-Trotter Adiabatic Quantum Computation.

        Args:
            time: Total adiabatic evolution time (default `8.0`).
            steps: Number of Trotter discretization steps (default `48`).

        Returns:
            Adiabatic MaxCut outcome dictionary with optimal cut value and spectral gap.
        """
        return invoke_qlang_json(
            [
                "alg",
                "maxcut",
                "--kind",
                "edges",
                "--n",
                str(self.num_vertices),
                "--edges",
                self._edge_spec(),
                "--time",
                str(float(time)),
                "--steps",
                str(int(steps)),
            ]
        )

    def to_graph_state(self) -> dict[str, Any]:
        """Synthesizes and stabilizer-verifies the canonical graph state `|G>` for this graph.

        Returns:
            Graph-state outcome dictionary with verified `+1` stabilizers and OpenQASM 3.0.
        """
        return invoke_qlang_json(
            [
                "mbqc",
                "graph-state",
                "--kind",
                "edges",
                "--n",
                str(self.num_vertices),
                "--edges",
                self._edge_spec(),
            ]
        )


def manybody_inspect(model: str = "aklt", *, max_block: int = 3) -> dict[str, Any]:
    """Inspects a built-in TI-MPS (`aklt`, `ghz`, `cluster`, `product`): transfer matrix & Condition C1."""
    return invoke_qlang_json(
        ["manybody", "inspect", "--model", model, "--max-block", str(max_block)]
    )


def manybody_parent(
    model: str = "aklt", *, block: int = 2, sites: int = 4
) -> dict[str, Any]:
    """Constructs and analyzes the canonical frustration-free parent Hamiltonian for a TI-MPS."""
    return invoke_qlang_json(
        [
            "manybody",
            "parent",
            "--model",
            model,
            "--block",
            str(block),
            "--sites",
            str(sites),
        ]
    )


def manybody_spt(model: str = "aklt", *, max_r: int = 6) -> dict[str, Any]:
    """Evaluates SPT H^2(Z2 x Z2, U(1)) cocycle, string order, and Schmidt spectrum degeneracy."""
    return invoke_qlang_json(
        ["manybody", "spt", "--model", model, "--max-r", str(max_r)]
    )


def manybody_dmrg(
    model: str = "aklt",
    *,
    sites: int = 6,
    max_bond: int = 12,
    sweeps: int = 6,
    j: float | None = None,
    h: float | None = None,
    jz: float | None = None,
    cutoff: float | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Runs two-site variational DMRG on TFIM, Heisenberg XXZ, or spin-1 AKLT MPO."""
    args = [
        "manybody",
        "dmrg",
        "--model",
        model,
        "--sites",
        str(sites),
        "--max-bond",
        str(max_bond),
        "--sweeps",
        str(sweeps),
        "--seed",
        str(seed),
    ]
    if j is not None:
        args.extend(["--j", str(j)])
    if h is not None:
        args.extend(["--h", str(h)])
    if jz is not None:
        args.extend(["--jz", str(jz)])
    if cutoff is not None:
        args.extend(["--cutoff", str(cutoff)])
    return invoke_qlang_json(args)


from .jupyter import QlangMagicResult, execute_cell_magic, execute_line_magic, load_ipython_extension
from .providers import (
    QlangProviderError,
    build_braket_task_payload,
    build_ibm_runtime_payload,
    build_ionq_job_payload,
    submit_ionq_job,
    to_braket_program,
    to_qiskit_circuit,
)

__all__ = [
    "ActiveBackendKind",
    "BackendPreference",
    "DEFAULT_SEED",
    "DEFAULT_SHOTS",
    "Graph",
    "QlangError",
    "QlangMagicResult",
    "QlangNativeRuntime",
    "QlangProviderError",
    "__version__",
    "build_braket_task_payload",
    "build_ibm_runtime_payload",
    "build_ionq_job_payload",
    "check",
    "discover_cli_binary",
    "discover_shared_library",
    "encode_framed_args",
    "eval_source",
    "execute_cell_magic",
    "execute_line_magic",
    "get_active_backend",
    "get_native_runtime",
    "get_version",
    "invoke_qlang",
    "invoke_qlang_json",
    "load_ipython_extension",
    "manybody_dmrg",
    "manybody_inspect",
    "manybody_parent",
    "manybody_spt",
    "mps",
    "param_shift",
    "pebble",
    "resources",
    "set_backend",
    "stabilizer",
    "submit_ionq_job",
    "to_braket_program",
    "to_qasm",
    "to_qiskit_circuit",
    "transpile",
    "verify",
    "verify_symbolic",
]
