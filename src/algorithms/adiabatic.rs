//! Adiabatic Quantum Computation (AQC), MaxCut Hamiltonian evolution, and Adiabatic Grover.
//!
//! Directly implements Sorbonne QAlg Lecture 3 and Exercise 3:
//! - Linear interpolation $H(s) = (1 - s) H_0 + s H_1$ with transverse mixer
//!   $H_0 = -\sum_{j=0}^{n-1} X_j$ (ground state $|+\rangle^{\otimes n}$) and MaxCut cost
//!   Hamiltonian $H_1 = -\sum_{(u,v)\in E} \frac{1}{2}(I - Z_u Z_v)$.
//! - Compiles MaxCut adiabatic evolution into 100% pure elementary OpenQASM 3.0 gates
//!   (`H`, `Rx`, `Cx`, `Rz`) via 2nd-order Suzuki–Trotter splitting.
//! - Computes exact spectral gaps $\Delta(s)$ along $s \in [0, 1]$ using the Hermitian Jacobi solver.
//! - Implements the exact 2D Adiabatic Grover search analysis ($H_0 = I - |u\rangle\langle u|$,
//!   $H_1 = I - |m\rangle\langle m|$) with both linear and Roland–Cerf local schedules.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, ir::graph, qit::matrix, simulator::complex

use crate::ir::circuit::{Circuit, Gate, Readout, ReadoutKind};
use crate::ir::graph::Graph;
use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;

/// Maximum vertex count for dense $2^n \times 2^n$ exact spectral gap diagonalization.
const MAX_DENSE_GAP_VERTICES: usize = 5;

/// Summary of evaluating a candidate MaxCut partition bitstring on a `Graph`.
#[derive(Debug, Clone)]
pub struct MaxCutReport {
    best_partition: usize,
    best_cut_value: usize,
    optimal_cut_value: usize,
    best_partition_probability: f64,
    optimal_subspace_probability: f64,
    num_qubits: usize,
    gate_count: usize,
    minimum_spectral_gap: Option<f64>,
}

impl MaxCutReport {
    /// Returns the most-likely measured partition bitstring integer.
    ///
    /// @return Bitstring encoding vertex sides (`bit v` is side of vertex `v`).
    pub fn get_best_partition(&self) -> usize {
        self.best_partition
    }

    /// Returns the cut size achieved by `best_partition`.
    ///
    /// @return Number of edges crossing the partition.
    pub fn get_best_cut_value(&self) -> usize {
        self.best_cut_value
    }

    /// Returns the exact global maximum cut size of the graph.
    ///
    /// @return Exact optimal MaxCut value.
    pub fn get_optimal_cut_value(&self) -> usize {
        self.optimal_cut_value
    }

    /// Returns Born-rule probability of measuring `best_partition`.
    ///
    /// @return Probability in `[0.0, 1.0]`.
    pub fn get_best_partition_probability(&self) -> f64 {
        self.best_partition_probability
    }

    /// Returns combined Born-rule probability of measuring any optimal MaxCut ground state.
    ///
    /// @return Optimal-subspace success probability in `[0.0, 1.0]`.
    pub fn get_optimal_subspace_probability(&self) -> f64 {
        self.optimal_subspace_probability
    }

    /// Returns qubit count used by the MaxCut circuit.
    ///
    /// @return Qubit count $|V|$.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns total elementary gate count emitted.
    ///
    /// @return Gate count.
    pub fn get_gate_count(&self) -> usize {
        self.gate_count
    }

    /// Returns exact minimum non-degenerate spectral gap $\Delta_{\min}$ when $|V| \le 5$.
    ///
    /// @return `Some(gap)` for small graphs, `None` when $|V| > 5$.
    pub fn get_minimum_spectral_gap(&self) -> Option<f64> {
        self.minimum_spectral_gap
    }
}

/// Summary of the exact 2D Adiabatic Grover search evolution (QAlg Exercise 3).
#[derive(Debug, Clone)]
pub struct AdiabaticGroverReport {
    search_space_size: usize,
    analytical_min_gap: f64,
    total_time: f64,
    used_local_schedule: bool,
    marked_probability: f64,
}

impl AdiabaticGroverReport {
    /// Returns the search space size $N$.
    ///
    /// @return $N$.
    pub fn get_search_space_size(&self) -> usize {
        self.search_space_size
    }

    /// Returns the exact analytical minimum spectral gap $\Delta_{\min} = 1 / \sqrt{N}$ at $s = 1/2$.
    ///
    /// @return Minimum spectral gap.
    pub fn get_analytical_min_gap(&self) -> f64 {
        self.analytical_min_gap
    }

    /// Returns total adiabatic evolution time $T$.
    ///
    /// @return Total evolution time.
    pub fn get_total_time(&self) -> f64 {
        self.total_time
    }

    /// Returns `true` if Roland–Cerf local schedule was used, `false` for linear schedule.
    ///
    /// @return Schedule selector flag.
    pub fn used_local_schedule(&self) -> bool {
        self.used_local_schedule
    }

    /// Returns final probability $|\langle m | \psi(T) \rangle|^2$ of measuring the marked state.
    ///
    /// @return Success probability in `[0.0, 1.0]`.
    pub fn get_marked_probability(&self) -> f64 {
        self.marked_probability
    }
}

/// Synthesizes an adiabatic MaxCut circuit onto `circuit` using 2nd-order Suzuki–Trotter gates.
///
/// Prepares $|+\rangle^{\otimes n}$ (ground state of $H_0 = -\sum_j X_j$) and applies `steps`
/// midpoint Trotter steps of $H(s) = (1 - s) H_0 + s H_1$ with $H_1 = -\sum_{(u,v)\in E} \frac{1}{2}(I - Z_u Z_v)$:
/// - Half-step mixer: $R_x(-(1-s)\Delta t)$ on every vertex qubit.
/// - Full-step cost: $\text{CX}_{u,v} \cdot R_z(s \Delta t)_v \cdot \text{CX}_{u,v}$ on every edge $(u,v) \in E$.
/// - Half-step mixer: $R_x(-(1-s)\Delta t)$ on every vertex qubit.
///
/// @param circuit Target IR `Circuit`.
/// @param graph Undirected `Graph` instance for MaxCut.
/// @param total_time Total adiabatic evolution duration $T > 0$.
/// @param steps Number of Trotter discretization steps $M \ge 1$.
/// @param readout_name Binding name for the resulting bitstring `Readout`.
/// @return `Ok(())` or `Err(String)` on invalid parameters.
pub fn synthesize_adiabatic_maxcut(
    circuit: &mut Circuit,
    graph: &Graph,
    total_time: f64,
    steps: usize,
    readout_name: &str,
) -> Result<(), String> {
    if total_time <= 0.0 {
        return Err(format!(
            "Adiabatic evolution time must be positive, got {}",
            total_time
        ));
    }
    if steps == 0 {
        return Err("Adiabatic Trotter step count must be at least 1".to_string());
    }
    let n = graph.get_num_vertices();
    let edges = graph.get_edges();
    let reg = circuit.allocate_register(n);

    // Prepare ground state |+>^n of H_0 = -sum_j X_j.
    for &q in &reg {
        circuit.push_gate(Gate::H(q));
    }

    let dt = total_time / (steps as f64);
    for step in 0..steps {
        let s = ((step as f64) + 0.5) / (steps as f64);
        // exp(-i * (1-s) * (-X) * dt/2) = exp(+i * (1-s)*dt/2 * X) = Rx(-(1-s)*dt).
        let mixer_angle = -(1.0 - s) * dt;
        // exp(-i * s * (Z_u Z_v / 2) * dt) = CX · Rz(s * dt) · CX (up to global phase).
        let cost_angle = s * dt;

        for &q in &reg {
            circuit.push_gate(Gate::Rx(q, mixer_angle));
        }
        for &(u, v) in &edges {
            circuit.push_gate(Gate::Cx {
                control: reg[u],
                target: reg[v],
            });
            circuit.push_gate(Gate::Rz(reg[v], cost_angle));
            circuit.push_gate(Gate::Cx {
                control: reg[u],
                target: reg[v],
            });
        }
        for &q in &reg {
            circuit.push_gate(Gate::Rx(q, mixer_angle));
        }
    }

    circuit.push_readout(Readout::new(readout_name, reg, ReadoutKind::Bitstring));
    Ok(())
}

/// Evaluates the classical MaxCut cut size of bitstring `partition` on `graph`.
///
/// @param graph Undirected `Graph`.
/// @param partition Bitstring where bit `v` encodes the side (`0` or `1`) of vertex `v`.
/// @return Number of edges crossing between side `0` and side `1`.
pub fn evaluate_cut_value(graph: &Graph, partition: usize) -> usize {
    graph
        .get_edges()
        .iter()
        .filter(|&&(u, v)| ((partition >> u) & 1) != ((partition >> v) & 1))
        .count()
}

/// Finds the exact global maximum cut size of `graph` by checking all $2^{|V|}$ partitions.
///
/// @param graph Undirected `Graph` (with $|V| \le 20$).
/// @return Maximum achievable cut size.
pub fn exact_optimal_maxcut(graph: &Graph) -> usize {
    let n = graph.get_num_vertices();
    let total = 1usize << n;
    (0..total)
        .map(|mask| evaluate_cut_value(graph, mask))
        .max()
        .unwrap_or(0)
}

/// Computes the minimum spectral gap along $H(s) = (1-s)H_0 + s H_1$ for a MaxCut graph with $|V| \le 5$.
///
/// Because $H(s)$ commutes with the global spin-flip symmetry $X^{\otimes n}$, exact MaxCut ground
/// states come in degenerate pairs $|z\rangle, |\bar{z}\rangle$ at $s = 1$; this measures the gap
/// between the lowest energy $E_0(s)$ and the first eigenvalue strictly above the $s=0$ even-parity
/// symmetry sector (computed by restricting to the $+1$ eigenspace of $X^{\otimes n}$, which is where
/// $|+\rangle^{\otimes n}$ evolves!).
///
/// @param graph Undirected `Graph` with $|V| \le 5$.
/// @param samples Number of grid points in $s \in [0, 1]$.
/// @return `Ok(min_gap)` in the $+1$ spin-flip symmetry sector, or `Err(String)` if $|V| > 5$.
pub fn compute_maxcut_symmetry_gap(graph: &Graph, samples: usize) -> Result<f64, String> {
    let n = graph.get_num_vertices();
    if n > MAX_DENSE_GAP_VERTICES {
        return Err(format!(
            "Exact dense spectral gap requires |V| <= {}, got {}",
            MAX_DENSE_GAP_VERTICES, n
        ));
    }
    let dim = 1usize << n;
    let mut h0 = Matrix::zeros(dim, dim);
    let mut h1 = Matrix::zeros(dim, dim);

    // H_0 = -sum_j X_j
    for basis in 0..dim {
        for bit in 0..n {
            let flipped = basis ^ (1usize << bit);
            let cur = h0.get(flipped, basis);
            h0.set(flipped, basis, cur + Complex::new(-1.0, 0.0));
        }
    }
    // H_1 = -cut(z) |z><z|
    for basis in 0..dim {
        let cut = evaluate_cut_value(graph, basis) as f64;
        h1.set(basis, basis, Complex::new(-cut, 0.0));
    }

    // Build orthonormal basis for the +1 eigenspace of X^{\otimes n}: (|z> + |~z>) / sqrt(2) for z < ~z.
    let half = dim / 2;
    let mask_all = dim - 1;
    let mut proj = Matrix::zeros(dim, half);
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut col = 0usize;
    for z in 0..dim {
        let z_bar = z ^ mask_all;
        if z < z_bar {
            proj.set(z, col, Complex::new(inv_sqrt2, 0.0));
            proj.set(z_bar, col, Complex::new(inv_sqrt2, 0.0));
            col += 1;
        }
    }
    let proj_dag = proj.dagger();
    let h0_sym = proj_dag.mul(&h0)?.mul(&proj)?;
    let h1_sym = proj_dag.mul(&h1)?.mul(&proj)?;

    let mut min_gap = f64::INFINITY;
    let steps = samples.max(2);
    for idx in 0..=steps {
        let s = (idx as f64) / (steps as f64);
        let hs = h0_sym
            .scale(Complex::new(1.0 - s, 0.0))
            .add(&h1_sym.scale(Complex::new(s, 0.0)))?;
        let spec = hs.hermitian_eigen()?;
        let evs = spec.get_eigenvalues(); // sorted descending
        let ground = evs[evs.len() - 1];
        // Find first excited level strictly above any exact final-cut degeneracy.
        let mut excited = ground;
        for &ev in evs.iter().rev().skip(1) {
            if ev - ground > 1e-6 {
                excited = ev;
                break;
            }
        }
        let gap = excited - ground;
        if gap < min_gap {
            min_gap = gap;
        }
    }
    Ok(min_gap)
}

/// Runs complete adiabatic MaxCut simulation on `graph` and evaluates solution quality and spectral gap.
///
/// @param graph Target `Graph`.
/// @param total_time Total adiabatic runtime $T$.
/// @param steps Trotter steps $M$.
/// @return `Ok(MaxCutReport)` summarizing partition probabilities and cut optimality.
pub fn run_adiabatic_maxcut(
    graph: &Graph,
    total_time: f64,
    steps: usize,
) -> Result<MaxCutReport, String> {
    let mut circuit = Circuit::new("adiabatic_maxcut");
    synthesize_adiabatic_maxcut(&mut circuit, graph, total_time, steps, "maxcut")?;
    let optimized = crate::optimize::passes::optimize_circuit(&circuit).into_circuit();
    let state = crate::simulator::statevector::Statevector::simulate(&optimized)?;
    let probs = state.get_marginal_probabilities(optimized.get_readouts()[0].get_qubits());

    let optimal_cut = exact_optimal_maxcut(graph);
    let (best_partition, best_prob) = probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, &p)| (i, p))
        .unwrap_or((0, 0.0));
    let best_cut = evaluate_cut_value(graph, best_partition);

    let optimal_subspace_probability: f64 = probs
        .iter()
        .enumerate()
        .filter(|&(mask, _)| evaluate_cut_value(graph, mask) == optimal_cut)
        .map(|(_, &p)| p)
        .sum();

    let minimum_spectral_gap = if graph.get_num_vertices() <= MAX_DENSE_GAP_VERTICES {
        compute_maxcut_symmetry_gap(graph, 40).ok()
    } else {
        None
    };

    Ok(MaxCutReport {
        best_partition,
        best_cut_value: best_cut,
        optimal_cut_value: optimal_cut,
        best_partition_probability: best_prob,
        optimal_subspace_probability,
        num_qubits: optimized.get_num_qubits(),
        gate_count: optimized.get_gates().len(),
        minimum_spectral_gap,
    })
}

/// Simulates the exact 2D Adiabatic Grover Hamiltonian (QAlg Exercise 3) over $N$ items.
///
/// Evolves $|u\rangle = \frac{1}{\sqrt{N}}|m\rangle + \sqrt{1 - \frac{1}{N}}|m^\perp\rangle$
/// under $H(s) = (1-s)(I - |u\rangle\langle u|) + s(I - |m\rangle\langle m|)$.
/// When `local_schedule == true`, integrates the Roland–Cerf optimal schedule
/// $\frac{ds}{dt} \propto \Delta(s)^2$, achieving high fidelity in $T = O(\sqrt{N})$ time.
///
/// @param search_space_size Number of items $N \ge 2$.
/// @param total_time Total evolution duration $T > 0$.
/// @param steps Discretization steps $M \ge 1$.
/// @param local_schedule Whether to use Roland–Cerf local schedule (`true`) or linear schedule (`false`).
/// @return `Ok(AdiabaticGroverReport)` with exact analytical gap and final marked probability.
pub fn run_adiabatic_grover(
    search_space_size: usize,
    total_time: f64,
    steps: usize,
    local_schedule: bool,
) -> Result<AdiabaticGroverReport, String> {
    if search_space_size < 2 {
        return Err("Adiabatic Grover requires N >= 2".to_string());
    }
    if total_time <= 0.0 || steps == 0 {
        return Err("total_time must be > 0 and steps must be >= 1".to_string());
    }

    let n = search_space_size as f64;
    let a = (1.0 / n).sqrt();
    let b = (1.0 - 1.0 / n).sqrt();
    // Initial uniform state |u> = [a, b]^T in the {|m>, |m^perp>} 2D subspace.
    let mut psi = [Complex::new(a, 0.0), Complex::new(b, 0.0)];

    // Build schedule s(t) via exact closed-form Roland-Cerf formula when local_schedule == true:
    // s(u) = 0.5 * (1 + tan((2u - 1) * atan(sqrt(N - 1))) / sqrt(N - 1)) for u in [0, 1].
    let root_n_minus_1 = (n - 1.0).sqrt();
    let theta_max = root_n_minus_1.atan();
    let dt = total_time / (steps as f64);

    for step in 0..steps {
        let u = ((step as f64) + 0.5) / (steps as f64);
        let s = if local_schedule {
            0.5 * (1.0 + ((2.0 * u - 1.0) * theta_max).tan() / root_n_minus_1)
        } else {
            u
        };

        // In {|m>, |m^perp>}, H(s) = [[ (1-s)(1 - 1/N), -(1-s)a*b ], [ -(1-s)a*b, (1-s)/N + s ]].
        // Equivalently H(s) = (1/2) I + c_z * Z + c_x * X where:
        let h00 = (1.0 - s) * (1.0 - 1.0 / n);
        let h11 = (1.0 - s) * (1.0 / n) + s;
        let h01 = -(1.0 - s) * a * b;
        let avg = 0.5 * (h00 + h11);
        let cz = 0.5 * (h00 - h11);
        let cx = h01;
        let omega = (cz * cz + cx * cx).sqrt();

        // Exact 2x2 matrix exponential: exp(-i H dt) = e^{-i avg dt} (cos(w dt) I - i sin(w dt) (cz Z + cx X)/w).
        let global = Complex::from_phase(-avg * dt);
        let (sin_w, cos_w) = (omega * dt).sin_cos();
        let (u00, u01, u10, u11) = if omega > 1e-15 {
            let nz = cz / omega;
            let nx = cx / omega;
            (
                global * Complex::new(cos_w, -sin_w * nz),
                global * Complex::new(0.0, -sin_w * nx),
                global * Complex::new(0.0, -sin_w * nx),
                global * Complex::new(cos_w, sin_w * nz),
            )
        } else {
            (global, Complex::ZERO, Complex::ZERO, global)
        };

        let next0 = u00 * psi[0] + u01 * psi[1];
        let next1 = u10 * psi[0] + u11 * psi[1];
        psi = [next0, next1];
    }

    Ok(AdiabaticGroverReport {
        search_space_size,
        analytical_min_gap: 1.0 / n.sqrt(),
        total_time,
        used_local_schedule: local_schedule,
        marked_probability: psi[0].norm_sq(),
    })
}
