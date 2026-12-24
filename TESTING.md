# `q-lang` Testing Strategy & Verification Overview

> *"How am I demonstrating to someone else that my program is sufficiently robust for them to trust?"*

This document describes the testing strategy, coverage principles, test environment hygiene, historical regression log, and full test-file inventory for `q-lang`, grounded in **Brown CSCI 2340 (Software Engineering of Large Systems, Lectures 17–18)** and the **Ramiro Labs Pedagogical Testing Standards**.

---

## 1. Testing Philosophy & Strategy

Because testing can only reveal the presence of bugs rather than formally prove their absence across infinite inputs, `q-lang` combines **five complementary verification pillars** so that quantum engineers and web developers can trust the compiler, simulators, and WebAssembly runtime:

1. **Multi-Level Granularity (Unit → Integration → System → SDK/WASM)**
   - **Unit tests** verify individual compiler and linear-algebra components in isolation (`Lexer`, `Parser`, `Graph`, `Complex`, `Matrix`, `Sampler`, `optimize_circuit`).
   - **Integration tests** verify end-to-end interactions across syntax → affine checker → lowering → optimizer → simulator → OpenQASM 3.0 / TypeScript emitters and every quantum domain module (QIT, MBQC, Adiabatic/Shor/BV, QCrypt, QECC, Metrology, Open Quantum Systems).
   - **System tests** spawn the compiled native `qlang` CLI binary (`CARGO_BIN_EXE_qlang`) against every bundled `.ql` example (`check`, `run --json`, `verify`, `qasm`, `emit-ts --out`) and verify non-zero exit codes + stderr diagnostics on invalid invocations.
   - **Cross-runtime & Mock tests** execute `@q-lang/sdk` in-process on `q_lang.wasm`, verify exact parity against the native CLI, isolate `QlangWasmRuntime` with a mock `WebAssembly.Instance` to prove linear-memory ownership (`allocCount === deallocCount` even on error paths), and statically guard against any `node:*` imports in `packages/sdk/src/`.

2. **Four-Flavor Behavioral Coverage**
   - **Expected things happen:** Analytical physics ground truths checked to machine precision (e.g., Shenvi–Kempe–Whaley $K_4$ walk $25/36$, Childs–Goldstone $K_4$ fidelity $1.0$, Grover $121/128$, CHSH Tsirelson bound $(2+\sqrt{2})/4$, optimal USD $p_? = 1/\sqrt{2}$, Shor factoring $N=15, 21$, Knill–Laflamme across 5 QECC codes, Heisenberg QFI $n^2$).
   - **Invalid inputs are rejected:** Lexical errors, parser syntax errors, type mismatches, non-Hermitian/non-PSD/non-unit-trace density matrices, incomplete POVMs, non-CPTP channels in circuits, ragged matrix literals, division by zero, and out-of-range parameters.
   - **Unexpected things do not happen:** Affine no-cloning violations (`cx(q, q)`, use-after-move, duplicate multi-qubit channel targets, raw `Qubit` in arrays), use-after-measure (`measure`, `measurePovm`, `measureAll`, `qpe`, circuit consumption), optimizer never reordering gates across non-unitary `Channel` barriers, and graceful simulator safety-cap errors (22 pure qubits / 10 noisy qubits) instead of OOM panics.
   - **Expected errors are caught and reported:** Every negative test asserts both the failure variant (`ParseError`, `SemanticErrorKind`, `LowerError`, `SimulationError`, or non-zero CLI exit code) and a descriptive diagnostic message.

3. **Two-Implementation Differential Oracles**
   - **Optimizer Oracle (`verify_circuit_equivalence`):** Compares unoptimized vs. optimized circuits via global-phase-invariant statevector fidelity $|\langle\psi_{\text{raw}}|\psi_{\text{opt}}\rangle|^2 = 1$ (unitary) and Uhlmann–Jozsa fidelity / Frobenius distance (noisy).
   - **Simulator Oracle (`test_differential_oracle_density_state_matches_statevector_on_all_gates`):** Runs every single unitary IR `Gate` variant (`H`, `X`, `Y`, `Z`, `S`, `Sdg`, `T`, `Tdg`, `Rx`, `Ry`, `Rz`, `Phase`, `Cx`, `Cz`, `CPhase`, `Swap`, `Ccx`, `StatePrep`, `UnitaryMatrix`) on both `Statevector` and `DensityState`, asserting exact matrix equality $\rho = |\psi\rangle\langle\psi|$.
   - **Channel Oracle:** Verifies Kraus evolution $\sum_k K_k \rho K_k^\dagger$, minimal Stinespring dilation $\operatorname{Tr}_E(V \rho V^\dagger)$, and in-circuit `DensityState` channel application agree to $< 10^{-8}$.
   - **WASM vs. Native CLI Parity Oracle:** Runs identical SDK workloads on `setBackend("wasm")` and `setBackend("native")` and compares outputs.

4. **Structural Branch/Condition Coverage, Fuzzing, & Property-Based Testing**
   - Explicit tests exercise `0`, `1`, `multiple`, reversed, and nested loop iterations, both branches of `if`/`else`, and all four truth-table combinations of `&&` and `||`.
   - **Seeded Fuzzing ("Cat on the Keyboard"):** 500 random/mutated `.ql` inputs into `parse_source`/`check_source`/`compile_source` and 300 random binary buffers into `decode_framed_args`/`dispatch_framed_bytes` assert **zero panics**.
   - **Property-Based Random Circuits:** 80 generated 2–4 qubit unitary and noisy `.ql` programs verify unit norm/trace, purity bounds $[1/d, 1]$, valid probability simplex, OpenQASM 3.0 header, and optimizer fidelity $1.0$.
   - **Mutation-Sensitive Phase Boundaries:** Tightly brackets critical thresholds ($p = 0.33$ vs. $0.34$ for Werner $1/3$, $p = 0.49$ vs. $0.51$ for depolarizing EB $0.5$, $Q = 0.109$ vs. $0.111$ for Shor–Preskill $11.00\%$).

5. **Multi-Trial Performance & Scaling Verification**
   - Executes 3 repeated trials per input size and checks median runtime (filtering out transient OS scheduling spikes) for `Statevector` ($n = 8, 10, 12, 14$), `DensityState` ($n = 2, 4, 6$), and 200 sequential WASM C-ABI dispatch cycles.

---

## 2. White-Box Review & Historical Regression Log

Every non-trivial bug discovered during implementation or white-box code review has a permanent regression test preventing reintroduction:

| Bug Found | Root Cause | Permanent Regression Test |
| :--- | :--- | :--- |
| WASM wire-decoder OOM DoS (`50 GB` allocation abort on untrusted `argc`) & 32-bit `cursor + len` wrap risk (caught by CS2340 fuzz test!) | `decode_framed_args` called `Vec::with_capacity(count)` before checking `count <= (input.len() - 4) / 4` and used unchecked `cursor + len` | `test_seeded_fuzz_compiler_and_wasm_wire_never_panic` (`tests/adversarial_and_fuzz_tests.rs`) |
| UTF-8 mojibake inside `.ql` string literals (caught during CS2340 white-box review of `src/syntax/lexer.rs`) | `scan_string` pushed individual UTF-8 bytes as `other as char` instead of collecting `Vec<u8>` + `String::from_utf8` | `test_unit_lexer_tokens_utf8_and_error_branches` (`tests/unit_components_tests.rs`) |
| TypeScript SDK `QuantumChannel` & `DensityMatrix.werner` accepted `NaN`/`Infinity`/out-of-range parameters at construction time (caught by CS2340 boundary tests!) | Factories deferred `[0, 1]` finite checks until downstream WASM invocation instead of failing fast | `SDK rejects invalid boundary arguments...` (`packages/sdk/tests/sdk.test.ts`) |
| `Povm::usd_zero_vs_plus()` failed PSD check (`min eigenvalue -0.414`) | Incorrect scaling constant instead of exact Ivanovic–Dieks–Peres $\alpha = 2 - \sqrt{2}$ | `test_threshold_boundaries_and_historical_regressions` (`tests/adversarial_and_fuzz_tests.rs`) |
| Ambiguous $|0_L\rangle$ codeword projection for `PhaseFlip3` and `Shor9` | Stabilizer projector omitted logical $Z_L$ eigen-projection | `test_threshold_boundaries_and_historical_regressions` (`tests/adversarial_and_fuzz_tests.rs`) |
| Integer matrix literals (`[[0, 1], [1, 0]]`) rejected where `Array<Array<Float>>` expected | `Type::is_compatible_with` only promoted scalar `Int -> Float`, not nested arrays | `test_threshold_boundaries_and_historical_regressions` (`tests/adversarial_and_fuzz_tests.rs`) |
| Unexercised `CompileValue::String` equality lowering | String `==` / `!=` branch previously omitted | `test_branch_condition_and_loop_iteration_coverage` (`tests/adversarial_and_fuzz_tests.rs`) |
| Multi-qubit Kronecker tensor bit-order mismatch risk | Little-endian readout vs. big-endian $A \otimes B$ operator order | `test_noisy_bell_circuit_depolarizing_and_amplitude_damping` (`tests/open_quantum_systems_surface_tests.rs`) |

---

## 3. Test File Inventory

### Rust Test Suites (`tests/`)

| File | Level & Focus | Tests |
| :--- | :--- | :---: |
| `tests/unit_components_tests.rs` | Unit tests (`Lexer`, `Parser`, `Graph`, `Complex`, `Matrix`, `Sampler`, `optimize_circuit`) + `DensityState` vs. `Statevector` differential oracle across all 19 unitary IR gates | 7 |
| `tests/adversarial_and_fuzz_tests.rs` | Branch/condition/loop coverage, 54+ negative semantic/lowering/cap cases, 800 seeded fuzz inputs, 80 property-based random circuits, mutation thresholds, and regression suite | 6 |
| `tests/cli_system_and_performance_tests.rs` | End-to-end `qlang` CLI tests across all 7 `examples/*.ql` files, temp-file `emit-ts --out` cleanup, negative exit codes, multi-trial scaling (`Statevector`, `DensityState`), and 200× WASM ABI stress test | 3 |
| `tests/compiler_and_quantum_tests.rs` | `.ql` compiler pipeline, affine no-cloning & use-after-measure, optimizer equivalence, discrete/continuous quantum walks, Grover, QFT, QPE, loop unrolling, OpenQASM 3.0 & TS codegen | 15 |
| `tests/open_quantum_systems_surface_tests.rs` | First-class `.ql` `DensityMatrix`, `Channel`, `POVM`, noisy Bell & USD POVM circuits, compile-time QIT control flow, affine POVM consumption, CPTP enforcement, optimizer channel barriers, OpenQASM 3.0 pragmas | 5 |
| `tests/qit_channels_and_entanglement_tests.rs` | Choi–Jamiołkowski isomorphism, Stinespring dilation, complementary channel entropy equality, non-CP transpose map, entanglement-breaking threshold, purification, Bell/Werner/CHSH, Fuchs–van de Graaf, USD POVM & Lüders instruments | 8 |
| `tests/mbqc_and_graph_states_tests.rs` | Graph-state stabilizers, Measurement Calculus `D0`–`D3`, universal $J(\alpha)$/CNOT patterns, NEMC standardization, causal flow synthesis, UBQC Protocol 1, and VUBQC brickwork trap verification | 7 |
| `tests/adiabatic_shor_bv_tests.rs` | Adiabatic MaxCut & spectral gap, 2D Adiabatic Grover (linear & Roland–Cerf), Bernstein–Vazirani (phase & bit kickback), and Shor order-finding/factoring ($N = 15, 21$) | 4 |
| `tests/quantum_cryptography_tests.rs` | 4-branch Quantum Teleportation, Superdense Coding, full BB84 QKD (honest, noisy, eavesdropped abort), Devetak–Winter & intercept-resend rates, cq-state Holevo $\chi$ & trace-distance secrecy | 5 |
| `tests/qecc_stabilizer_codes_tests.rs` | Knill–Laflamme conditions, exhaustive Pauli recovery, continuous-rotation discretization, and noisy-channel break-even advantage for 3-, 5-, 7-, and 9-qubit codes | 4 |
| `tests/quantum_metrology_tests.rs` | SLD equation & CFI saturation, SQL vs. Heisenberg noisy scaling & QFI convexity, multi-parameter Bloch QFIM, Frequentist MLE & Bayesian inference vs. QCRB | 4 |
| `tests/iqp_circuits_and_connectivities_tests.rs` | SMART Four & legacy hypergraph invariants, `Statevector` vs. den Nest differential oracle, `I1`/`I2`/`I3` initializations, `.ql` IQP surface syntax, and 25-qubit locked Gaussian MMD² / gradient variance | 4 |
| `tests/wasm_dispatch_tests.rs` | Binary argument framing codec, truncation errors, in-memory framed dispatch across subsystems, and raw C-ABI memory allocation/dispatch exports | 3 |

### TypeScript SDK & WebAssembly Test Suite (`packages/sdk/tests/`)

| File | Level & Focus | Tests |
| :--- | :--- | :---: |
| `packages/sdk/tests/sdk.test.ts` | End-to-end `@q-lang/sdk` dot-operator suite executed in-process on `q_lang.wasm`, native CLI parity checks, zero-`node:*`-import browser compatibility guard, boundary validation rejections, isolated mock `WebAssembly.Instance` memory-ownership verification, C/Java/TS loops + Qubit dot-gates, and 25-qubit IQP / MMD² / gradient variance | 31 |

---

## 4. Test Environment & How to Run All Tests

All tests are **deterministic** (fixed PRNG seeds) and **hermetic** (zero network calls, zero external database/service dependencies; temporary CLI output files are written to the OS temp directory and deleted before test exit).

### One-Command Full Verification Script

```powershell
.\scripts\run-all-tests.ps1
```

### Individual Commands

```powershell
# 1. Run all 71 Rust unit, integration, adversarial, fuzz, system CLI, and performance tests
cargo test

# 2. Build native release CLI and WebAssembly module
cargo build --release
cargo build --lib --release --target wasm32-unknown-unknown
Copy-Item target\wasm32-unknown-unknown\release\q_lang.wasm packages\sdk\wasm\q_lang.wasm -Force

# 3. Run all 29 TypeScript SDK & WebAssembly tests
node --test packages\sdk\tests\sdk.test.ts
```
