# q-lang — A High-Level Open-Source Quantum Programming Language

[![CI](https://github.com/alejack312/q-lang/actions/workflows/ci.yml/badge.svg)](https://github.com/alejack312/q-lang/actions/workflows/ci.yml)
[![Playground](https://github.com/alejack312/q-lang/actions/workflows/pages.yml/badge.svg)](https://alejack312.github.io/q-lang/)

> **Live WebAssembly Browser Playground:** https://alejack312.github.io/q-lang/

## Project Details

- **Project Name:** `q-lang` (working title; file extension `.ql`)
- **Description:** `q-lang` is an open-source, high-level quantum programming language designed with TypeScript and Java ergonomics. Rather than forcing software engineers to hand-wire low-level gate assembly, `q-lang` treats high-level quantum structures and algorithms as first-class dot-operator primitives—such as `graph.quantumWalk(marked: [3], steps: 2)`, `graph.continuousQuantumWalk(marked: [3], time: pi)`, `space.quantumSearch(marked: [5])`, and `reg.qpe(phase: 0.25)`—while still supporting reusable gate-level `circuit` declarations protected by a static **affine no-cloning type checker**. Its zero-dependency Rust compiler lowers `.ql` programs into a canonical Core Quantum IR, optimizes circuits with dependency-aware peephole passes, verifies equivalence differentially, simulates states in a flat contiguous $O(2^n)$ statevector buffer, and emits both **OpenQASM 3.0** and strictly typed **TypeScript** bindings paired with the `@q-lang/sdk` dot-operator API.
- **Team Members & Contributions:**
  - Project Lead / Language Architect (Ramiro Labs) — Vision, quantum algorithm requirements, language ergonomics, CSCI 1260 / CSCI 1730 / CS0320 standards alignment.
  - AI Pair Programmer (Google Antigravity) — Compiler frontend, affine type checker, algorithm synthesis, optimizer, statevector simulator, OpenQASM 3.0 / TypeScript emitters, SDK, and test suites.
- **Estimated Total Time:** ~3 hours for v0.1.0 design, implementation, verification, and documentation.
- **Repository Link:** https://github.com/alejack312/q-lang

## Collaborators & Citations

- **Generative AI Citation:**
  - Google DeepMind. (2026). *Antigravity* [Agentic AI coding assistant]. https://deepmind.google/
  - *How it was used:* Assisted with compiler architecture design, Rust implementation of the lexer, recursive-descent parser, affine no-cloning type checker, algorithm synthesis, optimizer, statevector simulator, OpenQASM 3.0 and TypeScript backends, `@q-lang/sdk`, and automated integration/physics tests.
- **Academic & Textbook References:**
  - Krishnamurthi, S. (2026). *Programming Languages: Application and Interpretation* (v3.2.5) — Brown CSCI 1730 (surface vs. core language desugaring, static typing, lexical environments).
  - Brown CSCI 1260 *Compilers* (Fall 2024 / Fall 2026) — multi-pass compilation, constant folding, IR optimization, and differential verification.
  - Brown CSCI 0320 *Introduction to Software Engineering* — documentation, naming, immutability, and README standards.
  - Nielsen, M. A., & Chuang, I. L. (2010). *Quantum Computation and Quantum Information* — QFT, QPE, Grover's search, and Barenco multi-controlled gate decompositions.
  - Childs, A. M., & Goldstone, J. (2004). *Spatial search by quantum walk*. Physical Review A, 70(2), 022314.
  - Shenvi, N., Kempe, J., & Whaley, K. B. (2003). *Quantum random-walk search algorithm*. Physical Review A, 67(5), 052307.
  - Barenco, A., et al. (1995). *Elementary gates for quantum computation*. Physical Review A, 52(5), 3457.

## Design Choices

### High-Level Architecture

`q-lang` is implemented as a **zero-dependency Rust compiler and simulator** paired with a **thin TypeScript SDK** (`packages/sdk`). This mirrors modern industry quantum compilers (Microsoft Q# v1+ and IBM Qiskit 2.x), keeping the exponential $O(2^n)$ statevector math free of garbage-collection pauses while exposing an idiomatic dot-operator API to TypeScript web/Node applications.

```text
  .ql Source ──► syntax (Lexer + Parser → AST)
                      │
                      ▼
                 semantics (Static Types + Affine No-Cloning Checker)
                      │
                      ▼
                 desugar (Constant Folding + Algorithm Synthesis → Core IR)
                      │
                      ▼
                 optimize (Zero-Angle Removal + DAG Peephole Cancellation/Merging)
                      │
          ┌───────────┼───────────┬────────────────────┐
          ▼           ▼           ▼                    ▼
     OpenQASM 3.0  TypeScript   Statevector         Differential
      (.qasm)      Bindings    Simulator + PRNG    Equivalence Verifier
                     (.ts)     (16·2^n bytes)      (|<ψ_raw|ψ_opt>|² = 1)
```

### Module Relationships

- `src/syntax/` (`span`, `token`, `ast`, `lexer`, `parser`): Single-pass scanner and recursive-descent parser with full operator precedence, dot-operator chaining, and named call arguments (`marked: [3], steps: 2`).
- `src/semantics/` (`types`, `checker`): Lexical-scope static type checker and **affine ownership analyzer** enforcing the quantum No-Cloning Theorem:
  - Moving a `Qubit`/`QRegister` (`let b = a;`) consumes `a` and statically forbids reusing `a`.
  - Multi-qubit gates (`cx(q, q)`, `reg.cx(1, 1)`) and circuit calls reject duplicate quantum operands.
  - Measurement (`measure(q)`, `reg.measureAll()`, `reg.qpe(...)`) consumes the measured resource and rejects subsequent quantum gates (`UseAfterMeasure`).
  - Circuit parameter consumption is inferred per-declaration and propagated to callers.
- `src/ir/` (`graph`, `circuit`): Immutable `Graph` representation (canonical sorted adjacency lists, Laplacian matrix builder, spectral radius estimator) and flat Core Quantum IR (`Circuit`, `Gate`, `QubitId`, `Readout`).
- `src/desugar/` (`algorithms`, `lower`): Classical partial evaluation (constant folding, bounded `for i in start..end` unrolling, `if` evaluation, `circuit` inlining) and high-level quantum synthesis:
  - **Discrete-Time Quantum Walk (`Graph.quantumWalk`)**: Shenvi–Kempe–Whaley Grover-coined flip-flop walk on $\mathcal{H}_V \otimes \mathcal{H}_C$.
  - **Continuous-Time Quantum Walk (`Graph.continuousQuantumWalk`)**: Childs–Goldstone spatial search under $H = \gamma L - \sum_{w \in M} |w\rangle\langle w|$ with exact scaling-and-squaring matrix exponentiation $U(t) = e^{-iHt}$ and spectral-radius default $\gamma = 1 / \lambda_{\max}(L)$.
  - **Grover's Search (`Array.quantumSearch`)**: Pure elementary-gate synthesis using Barenco's recursive multi-controlled phase decomposition with zero extra ancilla qubits.
  - **QFT / Inverse QFT / QPE (`QRegister.qft`, `inverseQft`, `qpe`)**: Exact little-endian Hadamard + $CP(\pm \pi / 2^d)$ + bit-reversal `SWAP` synthesis.
- `src/optimize/` (`passes`): Fixed-point algebraic optimizer performing zero-angle rotation elimination, Clifford folding ($S^2 = Z$, $T^2 = S$), adjacent rotation merging, and dependency-aware self-inverse cancellation across commuting disjoint-qubit gates.
- `src/simulator/` (`complex`, `statevector`, `density`, `sampler`): Contiguous `#[repr(C)]` 16-byte `Complex` statevector simulator using bit-stride loops, exact density-matrix simulator (`DensityState`) supporting in-circuit Kraus `Channel` ops, mixed-state `DensityPrep`, and generalized `POVM` readouts (with automatic pure-statevector dispatch when a circuit is unitary), SplitMix64 + Xoshiro256++ deterministic shot sampling, and global-phase-invariant / density-matrix differential equivalence verification.
- `src/qit/` (`matrix`, `state`, `channel`): General Quantum Information Theory core implementing dense complex matrix algebra with Hermitian Jacobi eigendecomposition, `DensityMatrix` (partial trace, canonical purification, von Neumann entropy, mutual/coherent information, trace distance, Uhlmann–Jozsa fidelity, partial transpose / Peres–Horodecki PPT criterion, negativity, Wootters concurrence, and CHSH Bell nonlocality), `QuantumChannel` (Kraus operators, Choi–Jamiołkowski isomorphism, CP/TP and Horodecki entanglement-breaking verification, minimal Stinespring dilation $V$ and complementary channel $\Lambda^c$), `Povm` (optimal USD POVM, Lüders instruments, and quantum-to-classical channel lifting).
- `src/mbqc/` (`graph_state`, `calculus`, `simulator`, `blind`): Measurement-Based Quantum Computing engine implementing graph-state synthesis (`Graph.toGraphState()`, `Graph.brickwork(rows, cols)`), Pauli stabilizer generator verification ($K_u = X_u \bigotimes_{v \in N(u)} Z_v$), Danos–Kashefi–Panangaden Measurement Calculus (`N`, `E`, `M`, `X`, `Z`), definiteness checking (`D0`–`D3`), NEMC standardization, causal flow synthesis/verification (`OpenGraph`), branch-complete strong-determinism simulation across all $2^m$ branches, UBQC Protocol 1 (correctness + information-theoretic blindness), and VUBQC trap-and-dummy verification.
- `src/algorithms/` (`adiabatic`, `bernstein_vazirani`, `shor`): High-level quantum algorithms from Sorbonne QAlg Lectures 1 & 3 — Adiabatic MaxCut (`Graph.maxCutAdiabatic`, compiled into pure elementary 2nd-order Suzuki–Trotter gates + symmetry-sector spectral gap analyzer), 2D Adiabatic Grover (linear and Roland–Cerf local schedule), single-query Bernstein–Vazirani (`QRegister.bernsteinVazirani`, phase and bit-oracle kickback modes), and Shor's quantum order-finding + continued-fractions integer factoring.
- `src/crypto/` (`protocols`, `bb84`): Quantum Cryptography primitives from Sorbonne QIT Note 04 & QCrypt Notes 02–05 — 4-branch verified Quantum Teleportation + deferred-measurement OpenQASM 3.0 export, Superdense Coding, full prepare-and-measure BB84 QKD (sifting, parameter estimation, Devetak–Winter $1 - 2h_2(Q)$ & intercept-resend rates, finite-size Hoeffding/leftover-hash bounds, and 2-universal Toeplitz privacy amplification), and classical–quantum (cq) state Holevo $\chi$ + trace-distance secrecy analysis.
- `src/qecc/` (`stabilizer`): Quantum Error Correction stabilizer engine from Sorbonne QIT `QM5 QECC.pdf` — 3-qubit bit-flip and phase-flip codes, 5-qubit perfect `[[5,1,3]]` code, 7-qubit Steane `[[7,1,3]]` CSS code, and 9-qubit Shor `[[9,1,3]]` concatenated code, featuring exact Knill–Laflamme condition verification, projective continuous-rotation error discretization, syndrome recovery, OpenQASM 3.0 encoding circuits, and i.i.d. noisy channel break-even simulation.
- `src/metrology/` (`fisher`): Quantum Metrology module from Sorbonne MU4PY223 (`FisherSummary.pdf` & `QuantumMetrologyTheory.pdf`) — discrete Classical Fisher Information (CFI), Symmetric Logarithmic Derivative (SLD) eigensolver, general mixed-state Quantum Fisher Information & multi-parameter QFIM, Quantum Cramér–Rao Bound (QCRB), Standard Quantum Limit ($n$) vs. Heisenberg Limit ($n^2$) noisy scaling, and Frequentist MLE + Bayesian posterior phase estimation.
- `src/iqp/` (`hypergraph`, `init`, `circuit`): Instantaneous Quantum Polynomial-time (IQP) circuits, SMART connectivity families (`productState`, strict square `lattice2d`, calibrated sparse `erdosRenyi`, `complete`) + legacy hypergraph families (`boundedDegree`, `dense`, `community`, `symmetric`), parameter initialization schemes (`I1` Uniform, `I2` Small-Angle Gaussian, `I3` Data-Dependent warm start), pure elementary-gate OpenQASM 3.0 synthesis, $O(B \cdot m \cdot n)$ classical den Nest Pauli-Z expectations, locked Gaussian MMD² ($\tau = \tanh(1/(4\sigma^2))$), and barren-plateau gradient variance diagnostics.
- `src/manybody/` (`mps_theory`, `dmrg`): 1D Many-Body MPS Theory & Two-Site DMRG from 4EU+ Project 6 (*Matrix Product States & Parent Hamiltonians*) — translation-invariant MPS models (AKLT spin-1, GHZ, 1D cluster, spin-1 product), transfer matrix $\mathbb{E} = \sum_s A^s \otimes \bar{A}^s$ complex Hessenberg QR spectrum & correlation length $\xi$, Condition C1 injectivity checker, canonical frustration-free parent Hamiltonian builder $h_j = \Pi_{S_L^\perp}$ (matching exact spin-2 $P^{(2)}_{j,j+1}$ for AKLT with 4-fold open-chain edge degeneracy), SPT $H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1))$ cocycle & string-order diagnostics, and general-$d$ two-site variational DMRG (TFIM, Heisenberg XXZ, AKLT).
- `src/transpile/` (`target`, `synthesize`, `route`, `resource`) & `src/verify/` (`zx`): Hardware-aware transpilation (ZYZ, 3-CNOT KAK, Möttönen `StatePrep`, Gray-code Givens `UnitaryMatrix`, noise-weighted CFG-aware SABRE routing with spanning-tree token-swapping layout reconciliation, ASAP idle-qubit $T_2$ latency & `--dd` dynamical decoupling, honest Resource Estimator) plus Aaronson–Gottesman 1,000q CHP stabilizer (`src/simulator/stabilizer.rs`), 50–100+q mixed-canonical MPS tensor-network circuit simulator (`src/simulator/mps.rs`), and PyZX-style ZX-calculus symbolic miter verifier.
- `packages/python/`: Zero-dependency Python package calling native `q_lang.dll` / `libq_lang.so` in-process via `ctypes`, IPython/Jupyter `%qlang` / `%%qlang` cell magic, and vendor-neutral OpenQASM 3.0 submission adapters for IBM Quantum Runtime, Amazon Braket, Qiskit, and IonQ.
- `src/codegen/` (`qasm`, `typescript`): Emits `OPENQASM 3.0;` with `stdgates.inc` and strictly typed `.ts` bindings.
- `src/dispatch.rs` & `src/wasm.rs`: Platform-independent command dispatcher and zero-dependency `wasm32-unknown-unknown` linear-memory C-ABI (`qlang_alloc`, `qlang_dealloc`, `qlang_dispatch`, `qlang_result_ptr`, `qlang_result_len`), compiling the entire `q-lang` compiler, simulators, and QIT/MBQC/QCrypt/QECC/Metrology engines into a self-contained ~780 KB `q_lang.wasm` module (`packages/sdk/wasm/q_lang.wasm`).
- `packages/sdk/`: Zero-dependency, browser-compatible TypeScript dot-operator library (zero static `node:*` imports; runs directly in browsers via `await initWasm()` and in Node.js via automatic in-process WebAssembly with optional native CLI fallback) exposing `Graph`, `QuantumSpace`, `QuantumRegister`, `DensityMatrix`, `QuantumChannel`, `MbqcPattern`, `StabilizerCode`, `runAdiabaticGrover`, `runShorFactor`, `runTeleportation`, `runSuperdenseCoding`, `runBb84`, `bb84KeyRates`, `analyzeCqSecrecy`, `compareSqlVsHeisenberg`, `evaluateBlochQfim`, `runPhaseInference`, `verifySource`, `initWasm`, and `packages/sdk/demo/index.html`.

### Data Structures & Performance Optimizations

1. **Contiguous Unboxed Statevector (`Vec<Complex>` with `#[repr(C)]`)**: Stores $2^n$ amplitudes in exactly $16 \cdot 2^n$ contiguous bytes with zero heap indirection per amplitude and zero GC overhead. Single-qubit gates traverse memory with cache-friendly bit-striding (`base += stride`), avoiding temporary matrix allocations.
2. **Dense Integer `QubitId` Indexing**: Qubits are dense `usize` slots so bit-masks (`1usize << q.get_index()`) resolve in single CPU instructions without hash lookups during simulation.
3. **Canonical Sorted Adjacency Lists (`Vec<Vec<usize>>`)**: Deduplicates undirected edges via `BTreeSet` on construction and enables $O(\log d)$ binary-search coin-slot lookup (`get_neighbor_slot`) for deterministic flip-flop shift permutation matrices.
4. **DAG-Aware Peephole Optimization**: Instead of only inspecting physically adjacent gates `i` and `i+1`, the optimizer skips intervening gates on disjoint qubits (which mathematically commute), catching cancellations and rotation merges hidden behind parallel register operations.

## Known Errors, Limitations & Reproduction Steps

> For a deep, candid engineering and industry critique of high-level quantum languages—including the Abstraction Cliff ($O(2^n)$/$O(4^n)$ synthesis traps), NISQ hardware reality, the simulation/verification wall, prior art (Q#, Silq, Guppy, Classiq), and `q-lang`'s strategic wedge—see [PITFALLS_AND_LIMITATIONS.md](PITFALLS_AND_LIMITATIONS.md).

1. **Exact Statevector Qubit Safety Cap (22 Qubits Non-Clifford / 10 Qubits DensityMatrix; 1,000+ Qubits Clifford & Symbolic Verification Solved in Milestone 7):**
   - *Cause:* Exact statevector simulation requires $16 \cdot 2^n$ bytes of RAM ($22$ qubits $\approx 64\text{ MiB}$) and exact density-matrix simulation requires $16 \cdot 4^n$ bytes, so arbitrary non-Clifford statevector simulation stops cleanly at 22 qubits. However, **Clifford circuits** (GHZ, graph states, MBQC, QECC, dynamic Clifford teleportation) scale to **1,000+ qubits in milliseconds** via `qlang stabilizer` / `--backend stabilizer` (Aaronson–Gottesman CHP tableau), and **equivalence verification above 22 qubits** automatically switches to **CHP / ZX-calculus symbolic verification** (`qlang verify` / `qlang verify-symbolic`).
   - *Reproduction:* Run `qlang eval --code "let r: QRegister = QRegister(23); let m = r.measureAll();"` to observe the 22-qubit exact statevector cap, or add `--backend stabilizer` to execute the same 23–1,000 qubit Clifford circuit instantly.
2. **Dynamic Mid-Circuit Feedback & Hardware Transpilation (Solved in Milestones 1 & 5):**
   - *Status:* Dynamic mid-circuit measurement feedback (`Bit`, `measureBit()`, `reset()`, runtime `if`/`else`, bounded `while`) is **fully supported** end-to-end across simulation, verification, OpenQASM 3.0 export, **and CFG-aware SABRE hardware routing** (`qlang transpile examples/dynamic_teleportation.ql --target heavy-hex --basis ibm-heron --dd`), using spanning-tree token-swapping layout reconciliation at branch joins and loop back-edges, noise-weighted coupling maps, idle-qubit $T_2$ latency estimates, and optional `--dd` dynamical decoupling.
3. **Raw Logical QASM vs. Hardware-Transpiled QASM (Solved in Milestones 3 & 4):**
   - *Status:* Logical `qlang qasm` keeps compact `gate` placeholders for dense irregular walk blocks (`StatePrep` / `UnitaryMatrix`) and emits native `input float[64]` for symbolic `param` circuits, whereas `qlang transpile --qasm` runs exact ZYZ / 3-CNOT KAK / Möttönen / Gray-code Givens synthesis + bidirectional SABRE routing + native basis translation (`IBM Heron`, `IBM Eagle`, `IonQ`, `Elementary`) to emit **100% pure, zero-stub OpenQASM 3.0**, while `qlang resources` exposes honest CNOT/T-count/depth, idle-latency, and Abstraction Cliff warnings.
4. **Non-Power-of-Two Graph Vertex Padding in Discrete Walks:**
   - *Cause:* When a graph has $N$ vertices or max degree $d_{\max}$ not equal to a power of two (e.g., $K_4$ has $d_{\max} = 3$, padded to 2 coin qubits = 4 slots), invalid coin slots receive identity $+1$ in $C_M$ and $S$ and amplitude $0$ in the initial arc state, keeping probabilities exact while slightly increasing qubit count to $\lceil \log_2 N \rceil + \lceil \log_2 d_{\max} \rceil$.

## Tests

For the full testing philosophy, behavioral/coverage/differential/fuzz/performance strategy, white-box regression log, and complete test-file inventory, see [TESTING.md](TESTING.md). To run every suite in one command:

```powershell
.\scripts\run-all-tests.ps1
```

### Unit, Adversarial, Fuzz, System CLI & Performance Suites

- `tests/unit_components_tests.rs` (7 tests): Component unit tests (`Lexer`, `Parser`, `Graph`, `Complex`, `Matrix`, `Sampler`, `optimize_circuit`) plus a two-implementation differential oracle proving `DensityState` matches `Statevector` across all 19 unitary IR gate variants.
- `tests/adversarial_and_fuzz_tests.rs` (6 tests): Loop (0/1/N/reversed) & `&&`/`||` condition coverage, 54+ negative semantic/lowering/cap cases, 800 seeded fuzz inputs, 80 property-based random circuits, mutation-sensitive phase thresholds, and permanent historical bug regressions.
- `tests/cli_system_and_performance_tests.rs` (3 tests): End-to-end `qlang` CLI verification across all 7 `examples/*.ql` programs, `emit-ts --out`, negative exit codes, multi-trial scaling benchmarks (`Statevector` $n=8..14$, `DensityState` $n=2..6$), and 200× WASM C-ABI stress testing.

### Rust Integration & Physics Test Suite (`tests/compiler_and_quantum_tests.rs`)

- `test_bell_pair_circuit_exact_entanglement`: Proves custom `circuit` declarations, `Qubit()`, `h`, `cx`, and `measure` produce exact $P(00) = P(11) = 0.5$ and pass differential verification.
- `test_no_cloning_rejects_duplicate_gate_operand`: Proves `cx(q, q)` is rejected statically with `NoCloningViolation`.
- `test_no_cloning_rejects_use_after_move`: Proves `let b = a; h(a);` is rejected statically with `NoCloningViolation`.
- `test_affine_checker_rejects_use_after_measure`: Proves gating a qubit after `measure(q)` fails with `UseAfterMeasure`.
- `test_no_cloning_rejects_duplicate_register_index`: Proves `reg.cx(1, 1)` fails statically with `NoCloningViolation`.
- `test_affine_checker_tracks_circuit_consumption`: Proves calling a measuring `circuit` consumes its qubit argument in the caller scope.
- `test_optimizer_reduces_redundant_gates_and_verifies_equivalence`: Proves `H·H`, `Rz(θ)·Rz(-θ)`, `CX·CX`, and `S·S -> Z` simplify across commuting qubits with verified fidelity $1.000000000000$.
- `test_discrete_quantum_walk_on_complete_graph_k4`: Proves `Graph.complete(4).quantumWalk(marked: [3], steps: 2)` achieves exact analytical Shenvi–Kempe–Whaley probability $P(3) = 25/36 \approx 69.44\%$.
- `test_continuous_quantum_walk_childs_goldstone_k4`: Proves `Graph.complete(4).continuousQuantumWalk(marked: [2], time: pi)` achieves exact Childs–Goldstone unit fidelity $P(2) = 1.0000000000$.
- `test_custom_edge_graph_and_hypercube_walks`: Proves `Graph.fromEdges` and `Graph.hypercube` compile, compose in one program, and preserve statevector norm $\sum |\alpha_i|^2 = 1.0$.
- `test_grover_search_exact_amplification_2_3_4_qubits`: Proves `Array.quantumSearch` matches exact theoretical Grover probabilities for $N=4$ ($1.0$), $N=8$ ($121/128 = 0.9453125$), and $N=16$ ($> 0.96$, exercising recursive 4-qubit Barenco `MCZ`).
- `test_qft_inverse_qft_roundtrip`: Proves `QRegister.qft()` followed by `inverseQft()` recovers $|5\rangle$ with probability $1.0$.
- `test_quantum_phase_estimation_exact_eigenphases`: Proves `QRegister(4).qpe(phase: ...)` recovers exact dyadic eigenphases $0.25$ and $0.375$ with probability $1.0$.
- `test_for_loop_unrolling_ghz_state`: Proves `for i in 0..2` unrolls into an exact 3-qubit GHZ state ($P(000) = P(111) = 0.5$).
- `test_openqasm3_and_typescript_codegen`: Proves emitted OpenQASM 3.0 and TypeScript bindings contain valid headers, registers, gates, and typed exports.

### General Quantum Information Theory Suite (`tests/qit_channels_and_entanglement_tests.rs`)

- `test_choi_isomorphism_and_kraus_reconstruction`: Proves Choi–Jamiołkowski round-trip reconstructs minimal canonical Kraus operators and matches exact amplitude damping on $|1\rangle\langle 1|$.
- `test_stinespring_dilation_and_complementary_entropy_equality`: Proves minimal Stinespring isometries satisfy $V^\dagger V = I$, $\operatorname{Tr}_E(V\rho V^\dagger) = \Lambda(\rho)$, and pure-input system/environment entropy equality $S(\Lambda(\rho)) = S(\Lambda^c(\rho))$.
- `test_transpose_map_choi_is_swap_and_not_completely_positive`: Proves the transpose map's Choi matrix is the SWAP operator (minimum eigenvalue $-1$) and is rejected as non-CP.
- `test_entanglement_breaking_channels`: Proves the Horodecki–Shor–Ruskai entanglement-breaking threshold on depolarizing channels ($p = 0.25$ vs $p = 0.60$) and completely dephasing channels.
- `test_purification_recovers_mixed_state`: Proves $\operatorname{Tr}_E(|\Psi_{AE}\rangle\langle\Psi_{AE}|) = \rho$ for mixed density matrices.
- `test_bell_and_werner_entanglement_and_chsh`: Proves Bell $|\Phi^+\rangle$ attains exact negativity $0.5$, concurrence $1.0$, mutual information $2.0$, coherent information $1.0$, and CHSH Tsirelson bound $(2+\sqrt{2})/4$; proves Werner $W(p)$ separability at $p = 0.25$ and exact entanglement at $p = 0.70$ ($C = 0.55$, $\mathcal{N} = 0.275$).
- `test_trace_distance_fidelity_and_fuchs_van_de_graaf`: Proves $D(|0\rangle, |+\rangle) = F(|0\rangle, |+\rangle) = 1/\sqrt{2}$ and verifies the Fuchs–van de Graaf bounds on mixed states.
- `test_usd_povm_luders_instrument_and_qc_channel`: Proves optimal Unambiguous State Discrimination yields zero false positives, $p(?) = 1/\sqrt{2}$, valid Lüders post-measurement states, and an equivalent CPTP quantum-to-classical channel.

### MBQC & Graph States Suite (`tests/mbqc_and_graph_states_tests.rs`)

- `test_graph_state_stabilizers_and_ql_syntax`: Proves $|G\rangle$ for $C_4$, $K_4$, and brickwork $B(2,5)$ satisfies $\langle K_u \rangle = +1.0$ for every stabilizer generator, and verifies `.ql` `graph.toGraphState()`.
- `test_measurement_calculus_definiteness_d0_d1_d2_d3`: Proves the Measurement Calculus validator catches all four well-formedness violations (`D0`, `D1`, `D2`, `D3`).
- `test_universal_j_gate_identities_and_nemc_standardization`: Proves $J(0) = H$, $J(0)J(\alpha) = P(\alpha)$, and NEMC-standardized $J(\alpha)J(0)J(\beta) = J(\alpha + \beta)$ up to global phase across all branches.
- `test_mbqc_cnot_pattern_exact_unitary`: Proves the standardized 4-qubit MBQC CNOT pattern reproduces the exact CNOT unitary across all 4 measurement branches.
- `test_causal_flow_synthesis_on_line_and_brickwork`: Proves polynomial-time causal flow synthesis on linear cluster chains and $B(2,5)$ brickwork graphs and compiles strongly deterministic NEMC patterns.
- `test_ubqc_protocol1_correctness_and_blindness`: Proves UBQC Protocol 1 achieves unit correctness fidelity ($1.0$) and zero trace distance from $\frac{1}{2}I$ (information-theoretic blindness).
- `test_vubqc_trap_completeness_and_soundness`: Proves honest Bob passes 40/40 brickwork trap rounds while cheating Bob is rejected.

### Adiabatic QC, Bernstein–Vazirani & Shor Suite (`tests/adiabatic_shor_bv_tests.rs`)

- `test_adiabatic_maxcut_cycle_graphs_and_ql_syntax`: Proves Adiabatic MaxCut finds exact optimal cuts on $C_4$ and $C_5$ with $>90\%$ optimal-subspace probability, positive symmetry-sector spectral gap, pure elementary OpenQASM 3.0 output, and verified optimizer `Rx` merging.
- `test_adiabatic_grover_gap_and_roland_cerf_schedule`: Proves exact analytical gap $\Delta_{\min} = 1/\sqrt{N}$ ($0.125$ for $N=64$) and shows the Roland–Cerf local schedule reaches $>95\%$ marked probability while outperforming the linear schedule.
- `test_bernstein_vazirani_phase_and_bit_oracle_equivalence`: Proves both phase-oracle and bit-oracle kickback modes recover the 5-qubit secret `21` with probability $1.0$ in 1 query and enforce affine use-after-measure safety.
- `test_shor_order_finding_and_factoring_15_and_21`: Proves continued-fraction convergents and full quantum order-finding + factoring circuits recover $r = 4 \to (3, 5)$ for $N = 15$ and non-dyadic $r = 6 \to (3, 7)$ for $N = 21$.

### Quantum Cryptography Suite (`tests/quantum_cryptography_tests.rs`)

- `test_quantum_teleportation_all_four_bell_branches`: Proves arbitrary Bloch states teleport with exact probability $0.25$ and fidelity $1.0$ across all 4 Bell outcomes, emitting valid OpenQASM 3.0.
- `test_superdense_coding_all_four_bit_pairs`: Proves all four 2-bit messages `(00, 01, 10, 11)` decode with exact probability $1.0$.
- `test_bb84_honest_key_extraction_and_eavesdropper_abort`: Proves honest BB84 extracts a matching Toeplitz-hashed secret key, noisy 2% channels still yield positive finite keys, and intercept-and-resend Eve ($r = 1.0$) drives QBER to $\approx 25\%$ and triggers protocol abort.
- `test_devetak_winter_and_intercept_resend_formulas`: Proves the exact Shor–Preskill threshold ($Q^* \approx 11.00\%$) and the QCrypt Lecture 3 intercept-resend rate $1 - h_2(r/4) - r/2$.
- `test_cq_state_holevo_and_secrecy_trace_distance`: Proves exact Holevo $\chi$ and trace-distance secrecy $D(\rho_{XE}, \omega_X \otimes \rho_E)$ on perfectly secret, fully leaked, and non-orthogonal $|0\rangle / |+\rangle$ ensembles.

### Quantum Error Correction Suite (`tests/qecc_stabilizer_codes_tests.rs`)

- `test_knill_laflamme_conditions_all_five_codes`: Proves $P E_i^\dagger E_j P = \alpha_{ij} P$ across all correctable single-qubit error pairs for `BitFlip3` (16), `PhaseFlip3` (16), `Perfect5` (256), `Steane7` (484), and `Shor9` (784).
- `test_exhaustive_single_qubit_pauli_recovery_all_five_codes`: Exhaustively injects every single-qubit Pauli error ($X, Y, Z$) on every physical qubit of all 5 codes and verifies recovered logical fidelity $1.0$.
- `test_continuous_rotation_error_discretization`: Proves continuous single-qubit rotations $R_x(0.8)R_z(1.1)$ discretize cleanly across stabilizer syndrome subspaces with unit fidelity on every branch.
- `test_noisy_channel_break_even_advantage`: Proves logical error suppression $p_L < p$ under bit-flip ($p_L \approx 0.028$ at $p = 0.10$), phase-flip, and depolarizing noise ($p = 0.03$).

### Quantum Metrology Suite (`tests/quantum_metrology_tests.rs`)

- `test_sld_equation_and_cfi_saturation`: Proves the SLD solves $\frac{1}{2}(\rho L + L\rho) = \partial_\phi \rho$, $F_Q = 1.0$ for $P(\phi)|+\rangle$, X-basis measurement saturates $I(\phi) = F_Q = 1.0$, and Z-basis yields $I(\phi) = 0$.
- `test_sql_heisenberg_scaling_and_qfi_properties`: Proves SQL ($n$) vs. Heisenberg ($n^2$) scaling, CPTP monotonicity under dephasing ($n^2(1-\lambda)^n$), and convexity of QFI.
- `test_multiparameter_qfim_bloch_sphere_and_depolarizing`: Proves Bloch-sphere QFIM equals $\operatorname{diag}(1, \sin^2\theta)$ and scales by $(1 - 4p/3)^2$ under depolarizing noise.
- `test_frequentist_mle_bayesian_inference_and_qcrb`: Proves 4-qubit GHZ parity inference saturates $I = F_Q = 16$ and both Frequentist MLE and Bayesian posterior converge to the Heisenberg QCRB.

### First-Class `.ql` Open Quantum Systems Suite (`tests/open_quantum_systems_surface_tests.rs`)

- `test_noisy_bell_circuit_depolarizing_and_amplitude_damping`: Proves in-circuit `.ql` `Channel.depolarizing` / `Channel.amplitudeDamping` and tensor-product `depol.tensor(damp)` agree bit-for-bit with exact QIT density-matrix evolution (purity, von Neumann entropy, trace, and marginal probabilities).
- `test_povm_usd_and_pauli_measurements_on_pure_and_noisy_circuits`: Proves `POVM.usdZeroVsPlus()`, `POVM.pauliX()`, and custom `POVM.fromEffects(...)` produce exact Born-rule probabilities on both pure `Statevector` circuits and noisy `DensityState` circuits.
- `test_density_matrix_algebra_stinespring_and_compile_time_qit_control_flow`: Proves first-class `.ql` `DensityMatrix`, `Channel`, and `POVM` compile-time algebra (Stinespring, complementary channel, purification, PPT/concurrence/CHSH, Lüders post-state, `toRegister()`, big-endian ordering, and QIT-driven `if` control flow).
- `test_open_system_affine_no_cloning_and_cptp_safety`: Proves static rejection of `UseAfterMeasure` after `measurePovm`, `NoCloningViolation` on duplicate multi-qubit channel targets, and lowering rejection of non-CPTP channels in circuits.
- `test_optimizer_channel_barriers_differential_verify_and_qasm`: Proves the optimizer preserves non-unitary channel barriers while simplifying commuting gates around them, passes noisy differential verification with unit fidelity, and emits OpenQASM 3.0 `pragma qlang.channel` / `pragma qlang.povm`.

### WebAssembly Dispatch & C-ABI Suite (`tests/wasm_dispatch_tests.rs`)

- `test_wasm_argument_framing_roundtrip_and_truncation`: Proves length-prefixed binary argument framing round-trips multiline UTF-8 `.ql` source and rejects truncated frames.
- `test_wasm_framed_dispatch_across_subsystems`: Proves in-memory framed dispatch executes noisy `.ql` programs, differential `verify --json`, and QIT channels without filesystem access.
- `test_wasm_c_abi_exports_success_and_error_paths`: Exercises `qlang_alloc`, `qlang_dispatch`, `qlang_result_ptr`, `qlang_result_len`, `qlang_dealloc`, and `qlang_version_*` across both success and `NoCloningViolation` error paths.

### IQP Circuits, Connectivities & Barren-Plateau Suite (`tests/iqp_circuits_and_connectivities_tests.rs`)

- `test_smart_four_and_legacy_hypergraph_invariants`: Proves structural invariants and fail-fast boundary checks across `product_state`, strict square `lattice_2d`, bounded-degree `erdos_renyi`, `complete_graph`, `bounded_degree`, `dense`, `community`, and `symmetric`.
- `test_differential_oracle_iqp_statevector_vs_den_nest_exact_and_mc`: Proves pure elementary-gate `Statevector` IQP simulation matches `iqp_expectation_exact` to $< 10^{-10}$ and agrees statistically with `iqp_expectation_mc`.
- `test_initialization_schemes_i1_i2_i3_and_ql_surface_syntax`: Proves `I1` Uniform, `I2` Small-Angle, `I3` Data-Dependent exact scaling, first-class `.ql` `Graph`/`Hypergraph`/`Init` syntax, noisy IQP composition, and pure elementary OpenQASM 3.0 export.
- `test_locked_gaussian_mmd_and_barren_plateau_gradient_variance`: Proves locked Walsh constant $\tau = \tanh(1/(4\sigma^2))$, zero MMD² at $\theta = 0$, and 25-qubit gradient variance diagnostics in $O(B \cdot m \cdot n)$ time.

### TypeScript Dot-Operator SDK Suite (`packages/sdk/tests/sdk.test.ts`)

- Verifies all 31 end-to-end TypeScript tests running in-process on `q_lang.wasm` (including native CLI parity, zero-`node:*`-import browser compatibility guard, SDK boundary rejections, mock `WebAssembly.Instance` memory-ownership verification, C/Java/TS loops + Qubit dot-gates, and 25-qubit IQP den Nest / MMD² / gradient variance diagnostics).

## How to Build, Run, and Test

### Prerequisites

- Rust (`rustc` and `cargo` 1.75+)
- Node.js 22.6+ / 24+ (for native TypeScript SDK execution with zero npm installs)

### Build the Compiler, Native Simulator & WebAssembly (`wasm32`) Module

```powershell
git clone https://github.com/alejack312/q-lang.git
cd q-lang
cargo build --release
cargo build --lib --release --target wasm32-unknown-unknown
Copy-Item target\wasm32-unknown-unknown\release\q_lang.wasm packages\sdk\wasm\q_lang.wasm -Force
```

### Run All Tests (Rust + TypeScript SDK)

```powershell
cargo test
cd packages\sdk
node --test tests\sdk.test.ts
```

### Run the CLI on Example `.ql` Programs

```powershell
# Type-check & verify affine no-cloning safety
.\target\release\qlang.exe check examples\bell_circuit.ql

# Simulate discrete & continuous quantum walks on K_4
.\target\release\qlang.exe run examples\quantum_walk.ql

# Simulate Grover's search, QFT/QPE, and open quantum systems (noisy Bell + USD POVM)
.\target\release\qlang.exe run examples\grover_search.ql
.\target\release\qlang.exe run examples\qft_qpe.ql
.\target\release\qlang.exe run examples\open_quantum_systems.ql
.\target\release\qlang.exe verify examples\open_quantum_systems.ql

# Differentially verify unoptimized vs. optimized statevectors
.\target\release\qlang.exe verify examples\grover_search.ql

# Emit OpenQASM 3.0 or typed TypeScript bindings
.\target\release\qlang.exe qasm examples\grover_search.ql
.\target\release\qlang.exe emit-ts examples\quantum_walk.ql
```

### Use in TypeScript (Browser WebAssembly & Node.js)

```ts
import { Graph, initWasm, quantumSpace, QuantumRegister } from "./packages/sdk/src/index.ts";

// In browsers, initialize q_lang.wasm once (in Node.js, q_lang.wasm auto-loads on first call):
await initWasm();

const walk = Graph.complete(4).quantumWalk({ marked: [3], steps: 2 });
console.log("Marked vertex probability:", walk.markedSuccessProbability); // 0.694444...

const ctqw = Graph.complete(4).continuousQuantumWalk({ marked: [3], time: Math.PI });
console.log("Childs-Goldstone probability:", ctqw.markedSuccessProbability); // 1.0

const search = quantumSpace(["A", "B", "C", "D", "E", "F", "G", "H"]).quantumSearch({ marked: [5] });
console.log("Found:", search.mostLikelyItem); // "F"

const phase = new QuantumRegister(4).qpe({ phase: 0.25 });
console.log("Estimated phase:", phase.estimatedPhase); // 0.25
```
