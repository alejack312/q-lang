//! Hardware target specifications, coupling maps, native gate bases, and shortest-path metrics.
//!
//! Models realistic quantum processor architectures (all-to-all trapped ions, 1D linear chains,
//! 2D nearest-neighbor grids, and IBM heavy-hex patches) on top of the immutable `Graph` IR.
//! Precomputes all-pairs shortest-path distances via BFS for $O(1)$ SABRE heuristic lookups.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, ir::graph, std::collections::VecDeque, std::f64::consts::FRAC_PI_2

use crate::ir::circuit::Gate;
use crate::ir::graph::Graph;
use std::collections::VecDeque;
use std::f64::consts::FRAC_PI_2;

/// Tolerance when verifying fixed-angle native pulses such as $\sqrt{X} \equiv R_x(\pi/2)$.
const NATIVE_ANGLE_TOLERANCE: f64 = 1e-9;

/// Default single-qubit gate infidelity for superconducting NISQ presets (0.03%).
const DEFAULT_SUPERCONDUCTING_1Q_ERR: f64 = 3.0e-4;

/// Default two-qubit gate infidelity for superconducting NISQ presets (0.5%).
const DEFAULT_SUPERCONDUCTING_2Q_ERR: f64 = 5.0e-3;

/// Default measurement readout error for superconducting NISQ presets (1.5%).
const DEFAULT_SUPERCONDUCTING_RO_ERR: f64 = 1.5e-2;

/// Default single-qubit gate infidelity for trapped-ion presets (0.03%).
const DEFAULT_TRAPPED_ION_1Q_ERR: f64 = 3.0e-4;

/// Default two-qubit gate infidelity for trapped-ion presets (0.4%).
const DEFAULT_TRAPPED_ION_2Q_ERR: f64 = 4.0e-3;

/// Default measurement readout error for trapped-ion presets (0.5%).
const DEFAULT_TRAPPED_ION_RO_ERR: f64 = 5.0e-3;

/// Hardware-native instruction set targeted during unitary synthesis and basis translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeBasis {
    /// Standard elementary basis `{H, X, Y, Z, S, Sdg, T, Tdg, Rx, Ry, Rz, Cx, Cz}`.
    Elementary,
    /// IBM Heron superconducting basis `{Rz, Rx(pi/2), X, Cz}`.
    IbmHeron,
    /// IBM Eagle superconducting basis `{Rz, Rx(pi/2), X, Cx}`.
    IbmEagle,
    /// IonQ trapped-ion basis `{Rx, Ry, Rz, Cx}` (typically paired with all-to-all coupling).
    IonQ,
}

impl NativeBasis {
    /// Parses a CLI/API basis identifier into a `NativeBasis` variant.
    ///
    /// @param name Case-insensitive basis name (`"elementary"`, `"ibm-eagle"`, `"ibm-heron"`, `"ionq"`).
    /// @return `Ok(NativeBasis)` or `Err(String)` on unknown identifier.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "elementary" => Ok(Self::Elementary),
            "ibm-heron" | "ibm_heron" | "heron" => Ok(Self::IbmHeron),
            "ibm-eagle" | "ibm_eagle" | "eagle" => Ok(Self::IbmEagle),
            "ionq" | "ion-q" => Ok(Self::IonQ),
            other => Err(format!(
                "Unknown native basis '{}', expected elementary, ibm-eagle, ibm-heron, or ionq",
                other
            )),
        }
    }

    /// Returns the canonical kebab-case identifier of this native gate basis.
    ///
    /// @return Static string slice name.
    pub fn get_name(self) -> &'static str {
        match self {
            Self::Elementary => "elementary",
            Self::IbmHeron => "ibm-heron",
            Self::IbmEagle => "ibm-eagle",
            Self::IonQ => "ionq",
        }
    }

    /// Returns `true` if `gate` is directly native to this hardware instruction set.
    ///
    /// @param gate Core Quantum IR `Gate` to inspect.
    /// @return `true` when `gate` requires no further basis translation.
    pub fn is_gate_native(self, gate: &Gate) -> bool {
        match self {
            Self::Elementary => matches!(
                gate,
                Gate::H(_)
                    | Gate::X(_)
                    | Gate::Y(_)
                    | Gate::Z(_)
                    | Gate::S(_)
                    | Gate::Sdg(_)
                    | Gate::T(_)
                    | Gate::Tdg(_)
                    | Gate::Rx(_, _)
                    | Gate::Ry(_, _)
                    | Gate::Rz(_, _)
                    | Gate::RxParam(_, _)
                    | Gate::RyParam(_, _)
                    | Gate::RzParam(_, _)
                    | Gate::Cx { .. }
                    | Gate::Cz { .. }
            ),
            Self::IbmHeron => match gate {
                Gate::Rz(_, _) | Gate::RzParam(_, _) | Gate::X(_) | Gate::Cz { .. } => true,
                Gate::Rx(_, theta) => (theta - FRAC_PI_2).abs() <= NATIVE_ANGLE_TOLERANCE,
                _ => false,
            },
            Self::IbmEagle => match gate {
                Gate::Rz(_, _) | Gate::RzParam(_, _) | Gate::X(_) | Gate::Cx { .. } => true,
                Gate::Rx(_, theta) => (theta - FRAC_PI_2).abs() <= NATIVE_ANGLE_TOLERANCE,
                _ => false,
            },
            Self::IonQ => matches!(
                gate,
                Gate::Rx(_, _)
                    | Gate::Ry(_, _)
                    | Gate::Rz(_, _)
                    | Gate::RxParam(_, _)
                    | Gate::RyParam(_, _)
                    | Gate::RzParam(_, _)
                    | Gate::Cx { .. }
            ),
        }
    }
}

/// Complete physical QPU target description combining connectivity, native basis, and noise rates.
#[derive(Debug, Clone)]
pub struct HardwareTarget {
    name: String,
    coupling_map: Graph,
    basis: NativeBasis,
    single_qubit_error_rate: f64,
    two_qubit_error_rate: f64,
    readout_error_rate: f64,
    distance_matrix: Vec<Vec<usize>>,
}

impl HardwareTarget {
    /// Constructs a validated `HardwareTarget` and precomputes all-pairs BFS distances.
    ///
    /// @param name Descriptive target architecture name.
    /// @param coupling_map Undirected physical qubit coupling `Graph`.
    /// @param basis Native gate set supported by the device.
    /// @param single_qubit_error_rate Average 1-qubit gate error probability in `[0, 1]`.
    /// @param two_qubit_error_rate Average 2-qubit gate error probability in `[0, 1]`.
    /// @param readout_error_rate Average per-qubit measurement error probability in `[0, 1]`.
    /// @return `Ok(HardwareTarget)` or `Err(String)` if any error rate is out of `[0, 1]`.
    pub fn new(
        name: impl Into<String>,
        coupling_map: Graph,
        basis: NativeBasis,
        single_qubit_error_rate: f64,
        two_qubit_error_rate: f64,
        readout_error_rate: f64,
    ) -> Result<Self, String> {
        validate_error_rate("single_qubit_error_rate", single_qubit_error_rate)?;
        validate_error_rate("two_qubit_error_rate", two_qubit_error_rate)?;
        validate_error_rate("readout_error_rate", readout_error_rate)?;

        let distance_matrix = compute_all_pairs_shortest_paths(&coupling_map);
        Ok(Self {
            name: name.into(),
            coupling_map,
            basis,
            single_qubit_error_rate,
            two_qubit_error_rate,
            readout_error_rate,
            distance_matrix,
        })
    }

    /// Creates an all-to-all connected target (trapped-ion topology) with `num_qubits` qubits.
    ///
    /// @param num_qubits Number of physical qubits ($n \ge 1$).
    /// @return `Ok(HardwareTarget)` or `Err(String)` when `num_qubits == 0`.
    pub fn all_to_all(num_qubits: usize) -> Result<Self, String> {
        if num_qubits == 0 {
            return Err("all_to_all target requires at least 1 qubit".to_string());
        }
        let graph = if num_qubits == 1 {
            Graph::product_state(1)?
        } else {
            Graph::complete(num_qubits)?
        };
        Self::new(
            format!("all_to_all_{}q", num_qubits),
            graph,
            NativeBasis::IonQ,
            DEFAULT_TRAPPED_ION_1Q_ERR,
            DEFAULT_TRAPPED_ION_2Q_ERR,
            DEFAULT_TRAPPED_ION_RO_ERR,
        )
    }

    /// Creates a 1D nearest-neighbor linear chain coupling map `0 - 1 - ... - (n-1)`.
    ///
    /// @param num_qubits Number of physical qubits ($n \ge 1$).
    /// @return `Ok(HardwareTarget)` or `Err(String)` when `num_qubits == 0`.
    pub fn linear_chain(num_qubits: usize) -> Result<Self, String> {
        if num_qubits == 0 {
            return Err("linear_chain target requires at least 1 qubit".to_string());
        }
        let edges: Vec<(usize, usize)> = (0..num_qubits.saturating_sub(1))
            .map(|i| (i, i + 1))
            .collect();
        let graph = Graph::from_edges(num_qubits, &edges)?;
        Self::new(
            format!("linear_chain_{}q", num_qubits),
            graph,
            NativeBasis::Elementary,
            DEFAULT_SUPERCONDUCTING_1Q_ERR,
            DEFAULT_SUPERCONDUCTING_2Q_ERR,
            DEFAULT_SUPERCONDUCTING_RO_ERR,
        )
    }

    /// Creates an open-boundary 2D rectangular grid coupling map of shape `rows x cols`.
    ///
    /// Qubit `(r, c)` is indexed row-major as `r * cols + c`.
    ///
    /// @param rows Number of grid rows ($rows \ge 1$).
    /// @param cols Number of grid columns ($cols \ge 1$).
    /// @return `Ok(HardwareTarget)` or `Err(String)` when `rows == 0` or `cols == 0`.
    pub fn grid_2d(rows: usize, cols: usize) -> Result<Self, String> {
        if rows == 0 || cols == 0 {
            return Err(format!(
                "grid_2d target requires rows >= 1 and cols >= 1, got ({}, {})",
                rows, cols
            ));
        }
        let num_qubits = rows * cols;
        let mut edges = Vec::with_capacity(2 * num_qubits);
        for r in 0..rows {
            for c in 0..cols {
                let q = r * cols + c;
                if c + 1 < cols {
                    edges.push((q, q + 1));
                }
                if r + 1 < rows {
                    edges.push((q, q + cols));
                }
            }
        }
        let graph = Graph::from_edges(num_qubits, &edges)?;
        Self::new(
            format!("grid_2d_{}x{}", rows, cols),
            graph,
            NativeBasis::Elementary,
            DEFAULT_SUPERCONDUCTING_1Q_ERR,
            DEFAULT_SUPERCONDUCTING_2Q_ERR,
            DEFAULT_SUPERCONDUCTING_RO_ERR,
        )
    }

    /// Creates a 16-qubit IBM heavy-hex patch (IBM Guadalupe topology: 12-qubit hexagon + 4 stubs).
    ///
    /// Degree-3 hubs sit at qubits `{1, 7, 8, 12}` with degree-2 bridge qubits along every
    /// heavy-hex edge, matching real superconducting heavy-hex connectivity and IBM Heron native gates.
    ///
    /// @return Constructed 16-qubit heavy-hex `HardwareTarget`.
    pub fn heavy_hex_small() -> Self {
        let edges = [
            // Central 12-qubit heavy-hex ring: 1-2-3-5-8-11-14-13-12-10-7-4-1
            (1, 2),
            (2, 3),
            (3, 5),
            (5, 8),
            (8, 11),
            (11, 14),
            (14, 13),
            (13, 12),
            (12, 10),
            (10, 7),
            (7, 4),
            (4, 1),
            // Four degree-1 stubs off the four degree-3 hubs
            (0, 1),
            (6, 7),
            (8, 9),
            (12, 15),
        ];
        let graph = Graph::from_edges(16, &edges).expect("static heavy-hex graph is valid");
        Self::new(
            "heavy_hex_16q",
            graph,
            NativeBasis::IbmHeron,
            DEFAULT_SUPERCONDUCTING_1Q_ERR,
            DEFAULT_SUPERCONDUCTING_2Q_ERR,
            DEFAULT_SUPERCONDUCTING_RO_ERR,
        )
        .expect("static heavy-hex error rates are valid")
    }

    /// Returns a copy of this target with its native gate basis overridden.
    ///
    /// @param basis New `NativeBasis`.
    /// @return Updated `HardwareTarget`.
    pub fn with_basis(mut self, basis: NativeBasis) -> Self {
        self.basis = basis;
        self
    }

    /// Returns a copy of this target with custom physical error rates.
    ///
    /// @param single_qubit_error_rate 1-qubit error probability in `[0, 1]`.
    /// @param two_qubit_error_rate 2-qubit error probability in `[0, 1]`.
    /// @param readout_error_rate Per-qubit readout error probability in `[0, 1]`.
    /// @return `Ok(HardwareTarget)` or `Err(String)` if any rate is out of bounds.
    pub fn with_error_rates(
        mut self,
        single_qubit_error_rate: f64,
        two_qubit_error_rate: f64,
        readout_error_rate: f64,
    ) -> Result<Self, String> {
        validate_error_rate("single_qubit_error_rate", single_qubit_error_rate)?;
        validate_error_rate("two_qubit_error_rate", two_qubit_error_rate)?;
        validate_error_rate("readout_error_rate", readout_error_rate)?;
        self.single_qubit_error_rate = single_qubit_error_rate;
        self.two_qubit_error_rate = two_qubit_error_rate;
        self.readout_error_rate = readout_error_rate;
        Ok(self)
    }

    /// Returns the human-readable target name.
    ///
    /// @return Name string slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the physical qubit coupling graph.
    ///
    /// @return Reference to `Graph`.
    pub fn get_coupling_map(&self) -> &Graph {
        &self.coupling_map
    }

    /// Returns the total physical qubit capacity of this device.
    ///
    /// @return Physical qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.coupling_map.get_num_vertices()
    }

    /// Returns the native gate basis of this target.
    ///
    /// @return `NativeBasis`.
    pub fn get_basis(&self) -> NativeBasis {
        self.basis
    }

    /// Returns the single-qubit gate error rate $p_{1q}$.
    ///
    /// @return Probability in `[0, 1]`.
    pub fn get_single_qubit_error_rate(&self) -> f64 {
        self.single_qubit_error_rate
    }

    /// Returns the two-qubit entangling gate error rate $p_{2q}$.
    ///
    /// @return Probability in `[0, 1]`.
    pub fn get_two_qubit_error_rate(&self) -> f64 {
        self.two_qubit_error_rate
    }

    /// Returns the per-qubit measurement readout error rate $p_{\text{ro}}$.
    ///
    /// @return Probability in `[0, 1]`.
    pub fn get_readout_error_rate(&self) -> f64 {
        self.readout_error_rate
    }

    /// Returns the precomputed all-pairs shortest-path distance matrix (`usize::MAX` if unreachable).
    ///
    /// @return Slice of rows `distance_matrix[u][v]`.
    pub fn get_distance_matrix(&self) -> &[Vec<usize>] {
        &self.distance_matrix
    }

    /// Returns the shortest-path hop distance between physical qubits `p1` and `p2`.
    ///
    /// @param p1 First physical qubit index.
    /// @param p2 Second physical qubit index.
    /// @return Graph distance (`0` if `p1 == p2`, `usize::MAX` if disconnected or out of bounds).
    pub fn distance(&self, p1: usize, p2: usize) -> usize {
        self.distance_matrix
            .get(p1)
            .and_then(|row| row.get(p2))
            .copied()
            .unwrap_or(usize::MAX)
    }

    /// Returns `true` if physical qubits `p1` and `p2` share a direct coupling edge.
    ///
    /// @param p1 First physical qubit index.
    /// @param p2 Second physical qubit index.
    /// @return `true` when `(p1, p2)` is an edge in `coupling_map`.
    pub fn has_edge(&self, p1: usize, p2: usize) -> bool {
        self.coupling_map.get_neighbor_slot(p1, p2).is_some()
    }

    /// Returns `true` if the coupling map is a single connected component.
    ///
    /// @return `true` when every pair of physical qubits has a finite path.
    pub fn is_connected(&self) -> bool {
        if self.distance_matrix.is_empty() {
            return true;
        }
        self.distance_matrix[0].iter().all(|&d| d != usize::MAX)
    }
}

/// Validates that an error probability is finite and within `[0.0, 1.0]`.
///
/// @param label Field name for diagnostics.
/// @param rate Candidate probability value.
/// @return `Ok(())` or `Err(String)`.
fn validate_error_rate(label: &str, rate: f64) -> Result<(), String> {
    if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
        return Err(format!(
            "{} must be finite and in [0.0, 1.0], got {}",
            label, rate
        ));
    }
    Ok(())
}

/// Computes all-pairs unweighted shortest-path distances on `graph` via repeated BFS.
///
/// @param graph Undirected coupling `Graph`.
/// @return $N \times N$ distance table (`usize::MAX` for disconnected pairs).
fn compute_all_pairs_shortest_paths(graph: &Graph) -> Vec<Vec<usize>> {
    let n = graph.get_num_vertices();
    let mut dist = vec![vec![usize::MAX; n]; n];
    let mut queue = VecDeque::with_capacity(n);

    for src in 0..n {
        dist[src][src] = 0;
        queue.clear();
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            let next_d = dist[src][u] + 1;
            for &v in graph.get_neighbors(u) {
                if dist[src][v] == usize::MAX {
                    dist[src][v] = next_d;
                    queue.push_back(v);
                }
            }
        }
    }
    dist
}
