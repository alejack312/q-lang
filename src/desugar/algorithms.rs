//! High-level quantum algorithm synthesis into Core Quantum IR.
//!
//! Lowers dot-operator algorithms (`Graph.quantumWalk`, `Graph.continuousQuantumWalk`,
//! `Array.quantumSearch`, `QRegister.qft`, `QRegister.inverseQft`, `QRegister.qpe`)
//! into explicit `Gate` sequences and unitary blocks over dense `QubitId` registers.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, ir::graph, std::collections::BTreeSet, std::f64::consts::PI

use crate::ir::circuit::{Amplitude, Circuit, Gate, QubitId, Readout, ReadoutKind};
use crate::ir::graph::Graph;
use std::collections::BTreeSet;
use std::f64::consts::PI;

/// Number of Taylor series terms used after scaling for exact Hermitian matrix exponentiation.
const MATRIX_EXP_TAYLOR_TERMS: usize = 20;

/// Maximum infinity-norm threshold for the scaled matrix $-i H t / 2^s$.
const MATRIX_EXP_SCALE_LIMIT: f64 = 0.5;

/// Computes the minimum number of qubits required to index `count` basis states (at least 1).
///
/// @param count Number of distinct classical states ($count \ge 1$).
/// @return Qubit count $\max(1, \lceil \log_2(\text{count}) \rceil)$.
pub fn qubits_for_states(count: usize) -> usize {
    if count <= 1 {
        return 1;
    }
    let mut qubits = 0usize;
    let mut capacity = 1usize;
    while capacity < count {
        capacity <<= 1;
        qubits += 1;
    }
    qubits
}

/// Synthesizes a discrete-time Grover-coined flip-flop quantum walk on `graph`.
///
/// Uses the Shenvi–Kempe–Whaley / Ambainis–Kempe–Rivosh spatial search architecture:
/// - Hilbert space $\mathcal{H}_V \otimes \mathcal{H}_C$ with vertex qubits and coin qubits.
/// - Initial state: uniform superposition over all directed edges $(u, v) \in E$.
/// - Each step applies $W = S \cdot C_M$, where $C_M$ applies the Grover diffusion coin
///   on unmarked vertices and $-I$ on marked vertices, and $S$ is the unitary flip-flop shift
///   $|u, \text{slot}(u \to v)\rangle \mapsto |v, \text{slot}(v \to u)\rangle$.
///
/// @param circuit Target IR `Circuit` receiving allocated qubits, gates, and readout.
/// @param graph Undirected `Graph` topology.
/// @param marked Zero-based marked vertex indices to search for.
/// @param steps Number of discrete quantum walk steps $W^t$ to apply.
/// @param readout_name Label attached to the resulting vertex `Readout`.
/// @return `Ok(())` on success, or `Err(String)` if the graph has no edges or invalid marked vertices.
pub fn synthesize_discrete_quantum_walk(
    circuit: &mut Circuit,
    graph: &Graph,
    marked: &[usize],
    steps: usize,
    readout_name: &str,
) -> Result<(), String> {
    let num_vertices = graph.get_num_vertices();
    let max_degree = graph.get_max_degree();
    if max_degree == 0 {
        return Err("Cannot run a discrete quantum walk on a graph with no edges".to_string());
    }
    let marked_set = validate_marked_indices(marked, num_vertices, "vertex")?;

    let vertex_qubits = qubits_for_states(num_vertices);
    let coin_qubits = qubits_for_states(max_degree);
    let total_qubits = vertex_qubits + coin_qubits;
    let coin_dim = 1usize << coin_qubits;
    let total_dim = 1usize << total_qubits;

    // Allocate [coin_0..coin_{c-1}, vertex_0..vertex_{v-1}] so basis index is (vertex << c) | coin.
    let coin_reg = circuit.allocate_register(coin_qubits);
    let vertex_reg = circuit.allocate_register(vertex_qubits);
    let mut walk_reg = Vec::with_capacity(total_qubits);
    walk_reg.extend_from_slice(&coin_reg);
    walk_reg.extend_from_slice(&vertex_reg);

    // 1. Prepare exact uniform superposition over all directed arcs (u, slot(u -> v)).
    let total_arcs: usize = (0..num_vertices).map(|v| graph.get_degree(v)).sum();
    let norm = 1.0 / (total_arcs as f64).sqrt();
    let mut initial_state = vec![Amplitude::new(0.0, 0.0); total_dim];
    for u in 0..num_vertices {
        let deg = graph.get_degree(u);
        for slot in 0..deg {
            let idx = (u << coin_qubits) | slot;
            initial_state[idx] = Amplitude::new(norm, 0.0);
        }
    }
    circuit.push_gate(Gate::StatePrep {
        label: format!("dtqw_init_v{}_c{}", num_vertices, max_degree),
        qubits: walk_reg.clone(),
        amplitudes: initial_state,
    });

    // 2. Build unitary marked Grover coin operator C_M and flip-flop shift S.
    let coin_entries = build_grover_marked_coin_matrix(graph, &marked_set, coin_dim, total_dim);
    let shift_entries = build_flip_flop_shift_matrix(graph, coin_dim, total_dim);

    for step in 0..steps {
        circuit.push_gate(Gate::UnitaryMatrix {
            label: format!("dtqw_coin_step_{}", step),
            qubits: walk_reg.clone(),
            dimension: total_dim,
            entries: coin_entries.clone(),
        });
        circuit.push_gate(Gate::UnitaryMatrix {
            label: format!("dtqw_shift_step_{}", step),
            qubits: walk_reg.clone(),
            dimension: total_dim,
            entries: shift_entries.clone(),
        });
    }

    circuit.push_readout(Readout::new(
        readout_name,
        vertex_reg,
        ReadoutKind::GraphWalk {
            num_vertices,
            marked_vertices: marked_set.into_iter().collect(),
            algorithm: "discrete_grover_coin".to_string(),
        },
    ));
    Ok(())
}

/// Synthesizes a Childs–Goldstone continuous-time quantum walk on `graph`.
///
/// Evolves the uniform vertex superposition $|s\rangle = \frac{1}{\sqrt{N}} \sum_{v=0}^{N-1} |v\rangle$
/// under the oracle-marked Laplacian Hamiltonian $H = \gamma L - \sum_{w \in M} |w\rangle\langle w|$
/// for evolution time `time` (radians). When `gamma_override` is `None`, selects
/// $\gamma = 1 / \lambda_{\max}(L)$ (yielding exact unit-fidelity search on $K_N$ at $t = \frac{\pi}{2}\sqrt{N}$).
///
/// @param circuit Target IR `Circuit`.
/// @param graph Undirected `Graph` topology.
/// @param marked Marked vertex indices.
/// @param time Evolution time $t \ge 0$.
/// @param gamma_override Optional user-supplied hopping rate $\gamma > 0$.
/// @param readout_name Label attached to the vertex `Readout`.
/// @return `Ok(())` on success, or `Err(String)` on invalid parameters.
pub fn synthesize_continuous_quantum_walk(
    circuit: &mut Circuit,
    graph: &Graph,
    marked: &[usize],
    time: f64,
    gamma_override: Option<f64>,
    readout_name: &str,
) -> Result<(), String> {
    let num_vertices = graph.get_num_vertices();
    let marked_set = validate_marked_indices(marked, num_vertices, "vertex")?;
    let gamma = match gamma_override {
        Some(g) if g > 0.0 => g,
        Some(g) => return Err(format!("Jumping rate gamma must be positive, got {}", g)),
        None => 1.0 / graph.estimate_laplacian_spectral_radius(),
    };

    let vertex_qubits = qubits_for_states(num_vertices);
    let dim = 1usize << vertex_qubits;
    let vertex_reg = circuit.allocate_register(vertex_qubits);

    // Prepare uniform superposition over valid vertices using pure H gates when N is a power of two.
    if num_vertices == dim {
        for &q in &vertex_reg {
            circuit.push_gate(Gate::H(q));
        }
    } else {
        let amp = 1.0 / (num_vertices as f64).sqrt();
        let mut init = vec![Amplitude::new(0.0, 0.0); dim];
        for entry in init.iter_mut().take(num_vertices) {
            *entry = Amplitude::new(amp, 0.0);
        }
        circuit.push_gate(Gate::StatePrep {
            label: format!("ctqw_uniform_v{}", num_vertices),
            qubits: vertex_reg.clone(),
            amplitudes: init,
        });
    }

    // Assemble H = gamma * L - sum_{w in M} |w><w| embedded into 2^n_v Hilbert space.
    let laplacian = graph.build_laplacian();
    let mut hamiltonian = vec![0.0f64; dim * dim];
    for r in 0..num_vertices {
        for c in 0..num_vertices {
            hamiltonian[r * dim + c] = gamma * laplacian[r * num_vertices + c];
        }
    }
    for &w in &marked_set {
        hamiltonian[w * dim + w] -= 1.0;
    }

    let unitary_entries = exponentiate_real_symmetric_hamiltonian(&hamiltonian, dim, time);
    circuit.push_gate(Gate::UnitaryMatrix {
        label: format!("ctqw_exp_t{:.4}", time),
        qubits: vertex_reg.clone(),
        dimension: dim,
        entries: unitary_entries,
    });

    circuit.push_readout(Readout::new(
        readout_name,
        vertex_reg,
        ReadoutKind::GraphWalk {
            num_vertices,
            marked_vertices: marked_set.into_iter().collect(),
            algorithm: "continuous_childs_goldstone".to_string(),
        },
    ));
    Ok(())
}

/// Synthesizes Grover's search algorithm purely from elementary quantum gates.
///
/// Uses Hadamard initialization, exact multi-controlled phase oracles for every
/// marked index, and the Grover inversion-about-the-mean diffuser. When `iterations_override`
/// is omitted, computes the optimal count $\max(1, \lfloor \frac{\pi}{4}\sqrt{2^n / M} \rfloor)$.
///
/// @param circuit Target IR `Circuit`.
/// @param num_items Size of the search array ($N \ge 2$).
/// @param marked Indices in `0..num_items` marked by the oracle.
/// @param iterations_override Optional explicit Grover iteration count.
/// @param readout_name Label attached to the `Readout`.
/// @return `Ok(())` on success, or `Err(String)` if input bounds are invalid.
pub fn synthesize_grover_search(
    circuit: &mut Circuit,
    num_items: usize,
    marked: &[usize],
    iterations_override: Option<usize>,
    readout_name: &str,
) -> Result<(), String> {
    if num_items < 2 {
        return Err("quantumSearch requires at least 2 items".to_string());
    }
    let marked_set = validate_marked_indices(marked, num_items, "item")?;
    if marked_set.is_empty() {
        return Err("quantumSearch requires at least 1 marked index".to_string());
    }

    let num_qubits = qubits_for_states(num_items);
    let search_dim = 1usize << num_qubits;
    let reg = circuit.allocate_register(num_qubits);

    let iterations = match iterations_override {
        Some(k) => k,
        None => {
            let ratio = (search_dim as f64) / (marked_set.len() as f64);
            ((PI / 4.0) * ratio.sqrt()).floor().max(1.0) as usize
        }
    };

    for &q in &reg {
        circuit.push_gate(Gate::H(q));
    }

    for _ in 0..iterations {
        // Phase oracle: negate amplitude of every marked computational basis state |w>.
        for &target_index in &marked_set {
            for (bit, &q) in reg.iter().enumerate() {
                if ((target_index >> bit) & 1) == 0 {
                    circuit.push_gate(Gate::X(q));
                }
            }
            emit_multi_controlled_phase(circuit, &reg, PI);
            for (bit, &q) in reg.iter().enumerate() {
                if ((target_index >> bit) & 1) == 0 {
                    circuit.push_gate(Gate::X(q));
                }
            }
        }

        // Grover diffuser: H^n X^n MCZ X^n H^n.
        for &q in &reg {
            circuit.push_gate(Gate::H(q));
            circuit.push_gate(Gate::X(q));
        }
        emit_multi_controlled_phase(circuit, &reg, PI);
        for &q in &reg {
            circuit.push_gate(Gate::X(q));
            circuit.push_gate(Gate::H(q));
        }
    }

    circuit.push_readout(Readout::new(
        readout_name,
        reg,
        ReadoutKind::QuantumSearch {
            num_items,
            marked_indices: marked_set.into_iter().collect(),
            iterations,
        },
    ));
    Ok(())
}

/// Emits the exact Quantum Fourier Transform (QFT) over `qubits` in little-endian bit order.
///
/// Transforms $|x\rangle \mapsto \frac{1}{\sqrt{2^n}} \sum_{y=0}^{2^n - 1} e^{2\pi i x y / 2^n} |y\rangle$
/// using Hadamard gates, controlled phase rotations $CP(\pi / 2^d)$, and bit-reversal SWAPs.
///
/// @param circuit Target IR `Circuit`.
/// @param qubits Qubit register where `qubits[0]` is LSB ($2^0$).
pub fn emit_qft(circuit: &mut Circuit, qubits: &[QubitId]) {
    let n = qubits.len();
    for j in (0..n).rev() {
        circuit.push_gate(Gate::H(qubits[j]));
        for k in (0..j).rev() {
            let angle = PI / (1usize << (j - k)) as f64;
            circuit.push_gate(Gate::CPhase {
                control: qubits[k],
                target: qubits[j],
                angle,
            });
        }
    }
    for i in 0..(n / 2) {
        circuit.push_gate(Gate::Swap(qubits[i], qubits[n - 1 - i]));
    }
}

/// Emits the exact Inverse Quantum Fourier Transform ($\text{QFT}^\dagger$) over `qubits`.
///
/// Exact adjoint of `emit_qft` so `QFT` followed by `InverseQFT` acts as the identity.
///
/// @param circuit Target IR `Circuit`.
/// @param qubits Qubit register where `qubits[0]` is LSB ($2^0$).
pub fn emit_inverse_qft(circuit: &mut Circuit, qubits: &[QubitId]) {
    let n = qubits.len();
    for i in 0..(n / 2) {
        circuit.push_gate(Gate::Swap(qubits[i], qubits[n - 1 - i]));
    }
    for j in 0..n {
        for k in 0..j {
            let angle = -PI / (1usize << (j - k)) as f64;
            circuit.push_gate(Gate::CPhase {
                control: qubits[k],
                target: qubits[j],
                angle,
            });
        }
        circuit.push_gate(Gate::H(qubits[j]));
    }
}

/// Synthesizes Quantum Phase Estimation (QPE) onto an existing precision register.
///
/// Estimates eigenphase $\phi \in [0, 1)$ of unitary $U|1\rangle = e^{2\pi i \phi}|1\rangle$
/// by preparing an eigenstate ancilla in $|1\rangle$, applying $H^{\otimes n}$, controlled-$U^{2^k}$
/// phase kickbacks, and $\text{QFT}^\dagger$ on `precision_qubits`.
///
/// @param circuit Target IR `Circuit`.
/// @param precision_qubits Precision qubits (`qubits[0]` is LSB) holding the binary phase estimate.
/// @param phase True eigenphase $\phi$ (wrapped modulo 1 into $[0, 1)$).
/// @param readout_name Label attached to the `PhaseEstimation` readout.
pub fn synthesize_qpe(
    circuit: &mut Circuit,
    precision_qubits: &[QubitId],
    phase: f64,
    readout_name: &str,
) {
    let eigen_qubit = circuit.allocate_qubit();
    circuit.push_gate(Gate::X(eigen_qubit));

    for &q in precision_qubits {
        circuit.push_gate(Gate::H(q));
    }
    for (k, &ctrl) in precision_qubits.iter().enumerate() {
        let power = (1usize << k) as f64;
        let angle = 2.0 * PI * phase * power;
        circuit.push_gate(Gate::CPhase {
            control: ctrl,
            target: eigen_qubit,
            angle,
        });
    }
    emit_inverse_qft(circuit, precision_qubits);

    let normalized_phase = phase.rem_euclid(1.0);
    circuit.push_readout(Readout::new(
        readout_name,
        precision_qubits.to_vec(),
        ReadoutKind::PhaseEstimation {
            precision_qubits: precision_qubits.len(),
            expected_phase: normalized_phase,
        },
    ));
}

/// Emits an exact multi-controlled phase gate $C^{k-1}P(\theta)$ on `qubits` using elementary gates.
///
/// Applies phase $e^{i\theta}$ exclusively to the all-ones state $|11\dots 1\rangle$ using
/// Barenco's recursive decomposition without requiring extra ancilla qubits.
///
/// @param circuit Target IR `Circuit`.
/// @param qubits Non-empty slice of qubits (`qubits[..k-1]` are controls, `qubits[k-1]` target).
/// @param angle Phase rotation angle $\theta$ in radians.
pub fn emit_multi_controlled_phase(circuit: &mut Circuit, qubits: &[QubitId], angle: f64) {
    match qubits.len() {
        0 => {}
        1 => {
            if (angle - PI).abs() < 1e-12 {
                circuit.push_gate(Gate::Z(qubits[0]));
            } else {
                circuit.push_gate(Gate::Phase(qubits[0], angle));
            }
        }
        2 => {
            if (angle - PI).abs() < 1e-12 {
                circuit.push_gate(Gate::Cz {
                    control: qubits[0],
                    target: qubits[1],
                });
            } else {
                circuit.push_gate(Gate::CPhase {
                    control: qubits[0],
                    target: qubits[1],
                    angle,
                });
            }
        }
        3 if (angle - PI).abs() < 1e-12 => {
            // Exact CCZ = H · CCX · H in 3 elementary gates.
            circuit.push_gate(Gate::H(qubits[2]));
            circuit.push_gate(Gate::Ccx {
                control_a: qubits[0],
                control_b: qubits[1],
                target: qubits[2],
            });
            circuit.push_gate(Gate::H(qubits[2]));
        }
        k => {
            // Barenco et al. (1995) Lemma 7.5 recursive decomposition:
            // C^{k-1}P(theta) = C-P(theta/2) on (q_{k-2}, q_{k-1})
            //                 · C^{k-2}X on (q_0..q_{k-3} -> q_{k-2})
            //                 · C-P(-theta/2) on (q_{k-2}, q_{k-1})
            //                 · C^{k-2}X on (q_0..q_{k-3} -> q_{k-2})
            //                 · C^{k-2}P(theta/2) on (q_0..q_{k-3}, q_{k-1})
            let half = angle / 2.0;
            let last_ctrl = qubits[k - 2];
            let target = qubits[k - 1];
            let upper_controls = &qubits[..k - 2];

            circuit.push_gate(Gate::CPhase {
                control: last_ctrl,
                target,
                angle: half,
            });
            emit_multi_controlled_x(circuit, upper_controls, last_ctrl);
            circuit.push_gate(Gate::CPhase {
                control: last_ctrl,
                target,
                angle: -half,
            });
            emit_multi_controlled_x(circuit, upper_controls, last_ctrl);

            let mut reduced = upper_controls.to_vec();
            reduced.push(target);
            emit_multi_controlled_phase(circuit, &reduced, half);
        }
    }
}

/// Emits a multi-controlled X gate $C^m X$ onto `target` controlled by `controls`.
///
/// @param circuit Target IR `Circuit`.
/// @param controls Control qubits.
/// @param target Target qubit flipped when all `controls` are $|1\rangle$.
fn emit_multi_controlled_x(circuit: &mut Circuit, controls: &[QubitId], target: QubitId) {
    match controls.len() {
        0 => circuit.push_gate(Gate::X(target)),
        1 => circuit.push_gate(Gate::Cx {
            control: controls[0],
            target,
        }),
        2 => circuit.push_gate(Gate::Ccx {
            control_a: controls[0],
            control_b: controls[1],
            target,
        }),
        _ => {
            circuit.push_gate(Gate::H(target));
            let mut all = controls.to_vec();
            all.push(target);
            emit_multi_controlled_phase(circuit, &all, PI);
            circuit.push_gate(Gate::H(target));
        }
    }
}

/// Validates and deduplicates marked vertex or item indices against `upper_bound`.
///
/// @param marked Raw marked index list.
/// @param upper_bound Exclusive upper bound (vertex count or array length).
/// @param label Entity name for error messages (`"vertex"` or `"item"`).
/// @return Sorted deduplicated set of marked indices, or `Err(String)` if out of bounds.
fn validate_marked_indices(
    marked: &[usize],
    upper_bound: usize,
    label: &str,
) -> Result<BTreeSet<usize>, String> {
    let mut set = BTreeSet::new();
    for &idx in marked {
        if idx >= upper_bound {
            return Err(format!(
                "Marked {} index {} is out of bounds (valid range: 0..{})",
                label, idx, upper_bound
            ));
        }
        set.insert(idx);
    }
    Ok(set)
}

/// Builds the block-diagonal unitary marked Grover coin matrix $C_M$ in row-major order.
///
/// For each unmarked vertex $u$ of degree $d > 0$, the $d \times d$ valid-slot block is the
/// Grover diffuser $G_{ij} = \frac{2}{d} - \delta_{ij}$. For each marked vertex $u \in M$,
/// the valid-slot block is $-I_d$. Padded basis states receive the identity $+1$.
///
/// @param graph Underlying graph topology.
/// @param marked Set of marked vertex indices.
/// @param coin_dim Power-of-two dimension of the coin register ($2^{n_c}$).
/// @param total_dim Total Hilbert space dimension ($2^{n_v + n_c}$).
/// @return Row-major `Amplitude` entries of length `total_dim * total_dim`.
fn build_grover_marked_coin_matrix(
    graph: &Graph,
    marked: &BTreeSet<usize>,
    coin_dim: usize,
    total_dim: usize,
) -> Vec<Amplitude> {
    let mut matrix = vec![Amplitude::new(0.0, 0.0); total_dim * total_dim];
    // Initialize to identity so padded states outside valid arcs preserve unitarity.
    for i in 0..total_dim {
        matrix[i * total_dim + i] = Amplitude::new(1.0, 0.0);
    }

    for u in 0..graph.get_num_vertices() {
        let deg = graph.get_degree(u);
        if deg == 0 {
            continue;
        }
        let base = u * coin_dim;
        if marked.contains(&u) {
            for slot in 0..deg {
                let idx = base + slot;
                matrix[idx * total_dim + idx] = Amplitude::new(-1.0, 0.0);
            }
        } else {
            let off_diag = 2.0 / (deg as f64);
            for r in 0..deg {
                for c in 0..deg {
                    let val = if r == c { off_diag - 1.0 } else { off_diag };
                    matrix[(base + r) * total_dim + (base + c)] = Amplitude::new(val, 0.0);
                }
            }
        }
    }
    matrix
}

/// Builds the unitary flip-flop shift permutation matrix $S$ in row-major order.
///
/// Maps $|u, \text{slot}(u \to v)\rangle \mapsto |v, \text{slot}(v \to u)\rangle$ for every
/// directed edge $(u, v) \in E$, and acts as identity on padded invalid coin states.
///
/// @param graph Underlying graph topology.
/// @param coin_dim Dimension of the coin register ($2^{n_c}$).
/// @param total_dim Total Hilbert space dimension ($2^{n_v + n_c}$).
/// @return Row-major permutation matrix `Amplitude` entries.
fn build_flip_flop_shift_matrix(
    graph: &Graph,
    coin_dim: usize,
    total_dim: usize,
) -> Vec<Amplitude> {
    let mut matrix = vec![Amplitude::new(0.0, 0.0); total_dim * total_dim];
    let mut mapped_cols = vec![false; total_dim];

    for u in 0..graph.get_num_vertices() {
        for (slot_u, &v) in graph.get_neighbors(u).iter().enumerate() {
            if let Some(slot_v) = graph.get_neighbor_slot(v, u) {
                let col = u * coin_dim + slot_u;
                let row = v * coin_dim + slot_v;
                matrix[row * total_dim + col] = Amplitude::new(1.0, 0.0);
                mapped_cols[col] = true;
            }
        }
    }

    for i in 0..total_dim {
        if !mapped_cols[i] {
            matrix[i * total_dim + i] = Amplitude::new(1.0, 0.0);
        }
    }
    matrix
}

/// Computes the exact unitary propagator $U(t) = e^{-i H t}$ for a real symmetric Hamiltonian $H$.
///
/// Uses scaling-and-squaring: chooses $s$ such that $\|-i H t / 2^s\|_\infty \le 0.5$,
/// evaluates the truncated Taylor series of degree `MATRIX_EXP_TAYLOR_TERMS`, and squares
/// the matrix $s$ times. Achieves $< 10^{-13}$ unitarity error without external math crates.
///
/// @param hamiltonian Row-major $D \times D$ real symmetric matrix $H$.
/// @param dim Matrix dimension $D$.
/// @param time Evolution time $t$.
/// @return Row-major $D \times D$ complex unitary matrix `Amplitude` vector.
fn exponentiate_real_symmetric_hamiltonian(
    hamiltonian: &[f64],
    dim: usize,
    time: f64,
) -> Vec<Amplitude> {
    // Compute infinity norm of A = -i * H * t.
    let mut max_row_sum = 0.0f64;
    for r in 0..dim {
        let mut row_sum = 0.0;
        for c in 0..dim {
            row_sum += (hamiltonian[r * dim + c] * time).abs();
        }
        if row_sum > max_row_sum {
            max_row_sum = row_sum;
        }
    }

    let mut squarings = 0u32;
    let mut scale = 1.0f64;
    while max_row_sum / scale > MATRIX_EXP_SCALE_LIMIT {
        scale *= 2.0;
        squarings += 1;
    }

    // Build scaled matrix A_s = (0, -H * t / 2^s).
    let scaled_a: Vec<(f64, f64)> = hamiltonian
        .iter()
        .map(|&h_val| (0.0, -h_val * time / scale))
        .collect();

    // Evaluate exp(A_s) = I + A_s + A_s^2 / 2! + ...
    let mut result = complex_identity_matrix(dim);
    let mut term = complex_identity_matrix(dim);
    for k in 1..=MATRIX_EXP_TAYLOR_TERMS {
        term = complex_matrix_multiply(&term, &scaled_a, dim);
        let inv_k = 1.0 / (k as f64);
        for idx in 0..(dim * dim) {
            term[idx].0 *= inv_k;
            term[idx].1 *= inv_k;
            result[idx].0 += term[idx].0;
            result[idx].1 += term[idx].1;
        }
    }

    for _ in 0..squarings {
        result = complex_matrix_multiply(&result, &result, dim);
    }

    result
        .into_iter()
        .map(|(re, im)| Amplitude::new(re, im))
        .collect()
}

/// Allocates a $D \times D$ complex identity matrix in row-major order.
///
/// @param dim Matrix dimension $D$.
/// @return Flat `Vec<(f64, f64)>` representing $I_D$.
fn complex_identity_matrix(dim: usize) -> Vec<(f64, f64)> {
    let mut mat = vec![(0.0, 0.0); dim * dim];
    for i in 0..dim {
        mat[i * dim + i] = (1.0, 0.0);
    }
    mat
}

/// Multiplies two row-major $D \times D$ complex matrices $A \cdot B$.
///
/// @param lhs Left $D \times D$ complex matrix.
/// @param rhs Right $D \times D$ complex matrix.
/// @param dim Matrix dimension $D$.
/// @return Product $A \cdot B$ in row-major order.
fn complex_matrix_multiply(lhs: &[(f64, f64)], rhs: &[(f64, f64)], dim: usize) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 0.0); dim * dim];
    for r in 0..dim {
        let r_off = r * dim;
        for k in 0..dim {
            let (a_re, a_im) = lhs[r_off + k];
            if a_re == 0.0 && a_im == 0.0 {
                continue;
            }
            let k_off = k * dim;
            for c in 0..dim {
                let (b_re, b_im) = rhs[k_off + c];
                out[r_off + c].0 += a_re * b_re - a_im * b_im;
                out[r_off + c].1 += a_re * b_im + a_im * b_re;
            }
        }
    }
    out
}
