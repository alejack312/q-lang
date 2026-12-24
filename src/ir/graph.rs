//! Immutable undirected graph model backing high-level quantum walk algorithms.
//!
//! Stores canonical sorted adjacency lists so vertex-to-coin slot mappings
//! and graph Laplacians are deterministic across compilation and simulation.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends std::collections::BTreeSet

use crate::simulator::sampler::Sampler;
use std::collections::BTreeSet;

/// Number of power-iteration steps used to estimate the spectral radius of a graph Laplacian.
const POWER_ITERATION_STEPS: usize = 64;

/// Numerical floor guarding against division by zero on edgeless graphs.
const NORM_EPSILON: f64 = 1e-12;

/// Immutable simple undirected graph over vertices `0..num_vertices`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    num_vertices: usize,
    adjacency: Vec<Vec<usize>>,
}

impl Graph {
    /// Constructs a graph from a vertex count and undirected edge list.
    ///
    /// Self-loops are ignored and duplicate edges are deduplicated automatically.
    ///
    /// @param num_vertices Number of vertices (must be at least 1).
    /// @param edges Undirected `(u, v)` pairs with `0 <= u, v < num_vertices`.
    /// @return `Ok(Graph)` on valid input, or `Err(String)` if out-of-bounds or empty.
    pub fn from_edges(num_vertices: usize, edges: &[(usize, usize)]) -> Result<Self, String> {
        if num_vertices == 0 {
            return Err("Graph must contain at least 1 vertex".to_string());
        }
        let mut sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_vertices];
        for &(u, v) in edges {
            if u >= num_vertices || v >= num_vertices {
                return Err(format!(
                    "Edge ({}, {}) is out of bounds for graph with {} vertices",
                    u, v, num_vertices
                ));
            }
            if u != v {
                sets[u].insert(v);
                sets[v].insert(u);
            }
        }
        let adjacency = sets
            .into_iter()
            .map(|neighbors| neighbors.into_iter().collect())
            .collect();
        Ok(Self {
            num_vertices,
            adjacency,
        })
    }

    /// Constructs the complete graph $K_n$ where every pair of distinct vertices is connected.
    ///
    /// @param num_vertices Number of vertices $n \ge 2$.
    /// @return `Ok(Graph)` or `Err(String)` when $n < 2$.
    pub fn complete(num_vertices: usize) -> Result<Self, String> {
        if num_vertices < 2 {
            return Err("Complete graph requires at least 2 vertices".to_string());
        }
        let mut edges = Vec::with_capacity(num_vertices * (num_vertices - 1) / 2);
        for u in 0..num_vertices {
            for v in (u + 1)..num_vertices {
                edges.push((u, v));
            }
        }
        Self::from_edges(num_vertices, &edges)
    }

    /// Constructs the cycle graph $C_n$ connecting vertex `v` to `(v + 1) mod n`.
    ///
    /// @param num_vertices Number of vertices $n \ge 3$.
    /// @return `Ok(Graph)` or `Err(String)` when $n < 3$.
    pub fn cycle(num_vertices: usize) -> Result<Self, String> {
        if num_vertices < 3 {
            return Err("Cycle graph requires at least 3 vertices".to_string());
        }
        let edges: Vec<(usize, usize)> = (0..num_vertices)
            .map(|u| (u, (u + 1) % num_vertices))
            .collect();
        Self::from_edges(num_vertices, &edges)
    }

    /// Constructs the $d$-dimensional hypercube graph $Q_d$ with $2^d$ vertices.
    ///
    /// Two vertices share an edge iff their binary representations differ in one bit.
    ///
    /// @param dimension Hypercube dimension $d \ge 1$ (capped at $d \le 10$ for memory safety).
    /// @return `Ok(Graph)` or `Err(String)` if dimension is out of range.
    pub fn hypercube(dimension: usize) -> Result<Self, String> {
        if dimension == 0 || dimension > 10 {
            return Err(format!(
                "Hypercube dimension must be in 1..=10, got {}",
                dimension
            ));
        }
        let num_vertices = 1usize << dimension;
        let mut edges = Vec::new();
        for u in 0..num_vertices {
            for bit in 0..dimension {
                let v = u ^ (1usize << bit);
                if u < v {
                    edges.push((u, v));
                }
            }
        }
        Self::from_edges(num_vertices, &edges)
    }

    /// Constructs the universal BFK brickwork graph $B(n, m)$ for Universal Blind Quantum Computation.
    ///
    /// Vertices are indexed row-major as `row * cols + col` for `0 <= row < rows`, `0 <= col < cols`.
    /// Connects every horizontal adjacent pair `(r, c)-(r, c+1)`, and places staggered vertical
    /// `CZ` bridges on pairs `(r, c)-(r+1, c)` and `(r, c+1)-(r+1, c+1)` alternating parity
    /// across 4-column bricks (Broadbent–Fitzsimons–Kashefi 2009).
    ///
    /// @param rows Number of logical qubit rows ($n \ge 2$).
    /// @param cols Number of columns ($m \ge 5$).
    /// @return `Ok(Graph)` or `Err(String)` if dimensions are too small.
    pub fn brickwork(rows: usize, cols: usize) -> Result<Self, String> {
        if rows < 2 || cols < 5 {
            return Err(format!(
                "Brickwork graph requires rows >= 2 and cols >= 5, got ({}, {})",
                rows, cols
            ));
        }
        let num_vertices = rows * cols;
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..(cols - 1) {
                edges.push((r * cols + c, r * cols + c + 1));
            }
        }
        // Place staggered two-column vertical bridges per BFK brickwork lattice definition.
        for c in 0..(cols - 1) {
            let mod8 = c % 8;
            if mod8 == 2 {
                for r in (0..(rows - 1)).step_by(2) {
                    edges.push((r * cols + c, (r + 1) * cols + c));
                    edges.push((r * cols + c + 1, (r + 1) * cols + c + 1));
                }
            } else if mod8 == 6 {
                for r in (1..(rows - 1)).step_by(2) {
                    edges.push((r * cols + c, (r + 1) * cols + c));
                    edges.push((r * cols + c + 1, (r + 1) * cols + c + 1));
                }
            }
        }
        Self::from_edges(num_vertices, &edges)
    }

    /// Constructs the edgeless $n$-vertex product-state baseline graph (weight-1 generators when lifted to IQP).
    ///
    /// @param num_vertices Number of vertices $n \ge 1$.
    /// @return `Ok(Graph)` or `Err(String)` when $n = 0$.
    pub fn product_state(num_vertices: usize) -> Result<Self, String> {
        Self::from_edges(num_vertices, &[])
    }

    /// Constructs the strict open-boundary 2D $L \times L$ ZZ square lattice ($n = L^2$, $2L(L-1)$ edges).
    ///
    /// Fails fast on non-square vertex counts to preserve exact 2D nearest-neighbor geometry.
    ///
    /// @param num_vertices Total vertex count $n = L^2$ with $L \ge 2$ (e.g., 4, 9, 16, 25).
    /// @return `Ok(Graph)` or `Err(String)` if `num_vertices` is not a perfect square $\ge 4$.
    pub fn lattice_2d(num_vertices: usize) -> Result<Self, String> {
        let side = (num_vertices as f64).sqrt().round() as usize;
        if side < 2 || side * side != num_vertices {
            return Err(format!(
                "2D lattice requires a perfect square n >= 4 (e.g., 4, 9, 16), got {}",
                num_vertices
            ));
        }
        let mut edges = Vec::with_capacity(2 * side * (side - 1));
        for row in 0..side {
            for col in 0..side {
                let q = row * side + col;
                if col + 1 < side {
                    edges.push((q, q + 1));
                }
                if row + 1 < side {
                    edges.push((q, q + side));
                }
            }
        }
        Self::from_edges(num_vertices, &edges)
    }

    /// Constructs a calibrated sparse Erdős–Rényi random graph $G_{ER}(n, p)$ with bounded expected degree.
    ///
    /// Uses edge probability $p = \min(1, c / n)$ where `avg_degree` is the target degree constant $c$,
    /// ensuring the graph remains sparse as $n$ scales (matching `Erdos-Renyi Family.md`).
    ///
    /// @param num_vertices Number of vertices $n \ge 2$.
    /// @param avg_degree Target expected degree constant $c \ge 0$.
    /// @param seed Deterministic PRNG seed for reproducible edge draws.
    /// @return `Ok(Graph)` or `Err(String)` on invalid `num_vertices` or negative/non-finite `avg_degree`.
    pub fn erdos_renyi(num_vertices: usize, avg_degree: f64, seed: u64) -> Result<Self, String> {
        if num_vertices < 2 {
            return Err(format!(
                "Erdos-Renyi graph requires at least 2 vertices, got {}",
                num_vertices
            ));
        }
        if !avg_degree.is_finite() || avg_degree < 0.0 {
            return Err(format!(
                "Erdos-Renyi avg_degree must be finite and >= 0, got {}",
                avg_degree
            ));
        }
        let edge_prob = (avg_degree / (num_vertices as f64)).min(1.0);
        let mut sampler = Sampler::from_seed(seed);
        let mut edges = Vec::new();
        for u in 0..num_vertices {
            for v in (u + 1)..num_vertices {
                if sampler.next_unit_f64() < edge_prob {
                    edges.push((u, v));
                }
            }
        }
        Self::from_edges(num_vertices, &edges)
    }

    /// Returns the number of vertices $|V|$ in the graph.
    ///
    /// @return Vertex count.
    pub fn get_num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// Returns the sorted neighbor slice of vertex `vertex`.
    ///
    /// @param vertex Zero-based vertex index.
    /// @return Sorted slice of adjacent vertex indices (empty if out of bounds).
    pub fn get_neighbors(&self, vertex: usize) -> &[usize] {
        self.adjacency.get(vertex).map_or(&[], Vec::as_slice)
    }

    /// Returns the degree $\deg(v)$ of vertex `vertex`.
    ///
    /// @param vertex Zero-based vertex index.
    /// @return Number of incident edges.
    pub fn get_degree(&self, vertex: usize) -> usize {
        self.get_neighbors(vertex).len()
    }

    /// Returns the maximum vertex degree across the graph.
    ///
    /// @return $\max_{v \in V} \deg(v)$.
    pub fn get_max_degree(&self) -> usize {
        self.adjacency.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// Returns the total number of undirected edges $|E|$.
    ///
    /// @return Undirected edge count.
    pub fn get_num_edges(&self) -> usize {
        let total_arcs: usize = self.adjacency.iter().map(Vec::len).sum();
        total_arcs / 2
    }

    /// Returns the coin-slot index of neighbor `neighbor` inside `vertex`'s sorted adjacency list.
    ///
    /// @param vertex Source vertex.
    /// @param neighbor Target adjacent vertex.
    /// @return `Some(slot)` if `(vertex, neighbor)` is an edge, otherwise `None`.
    pub fn get_neighbor_slot(&self, vertex: usize, neighbor: usize) -> Option<usize> {
        self.get_neighbors(vertex).binary_search(&neighbor).ok()
    }

    /// Returns the canonical list of undirected edges `(u, v)` with `u < v`.
    ///
    /// @return Vector of undirected edge tuples.
    pub fn get_edges(&self) -> Vec<(usize, usize)> {
        let mut result = Vec::with_capacity(self.get_num_edges());
        for (u, neighbors) in self.adjacency.iter().enumerate() {
            for &v in neighbors {
                if u < v {
                    result.push((u, v));
                }
            }
        }
        result
    }

    /// Builds the dense combinatorial graph Laplacian $L = D - A$ in row-major order.
    ///
    /// @return Flattened $N \times N$ real matrix where $L_{uu} = \deg(u)$ and $L_{uv} = -1$ for $(u,v) \in E$.
    pub fn build_laplacian(&self) -> Vec<f64> {
        let n = self.num_vertices;
        let mut laplacian = vec![0.0; n * n];
        for u in 0..n {
            laplacian[u * n + u] = self.adjacency[u].len() as f64;
            for &v in &self.adjacency[u] {
                laplacian[u * n + v] = -1.0;
            }
        }
        laplacian
    }

    /// Estimates the largest eigenvalue $\lambda_{\max}(L)$ of the Laplacian via power iteration.
    ///
    /// Used to choose the Childs-Goldstone optimal jumping rate $\gamma = 1 / \lambda_{\max}(L)$
    /// for continuous-time quantum walk spatial search (which yields exact $\gamma = 1/N$ on $K_N$).
    ///
    /// @return Largest Laplacian eigenvalue (returns `1.0` for edgeless graphs).
    pub fn estimate_laplacian_spectral_radius(&self) -> f64 {
        let n = self.num_vertices;
        if n <= 1 || self.get_num_edges() == 0 {
            return 1.0;
        }
        let laplacian = self.build_laplacian();
        // Start with an alternating non-constant vector orthogonal to the zero-eigenvector (1,...,1).
        let mut vec_x: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 } + (i as f64) * 1e-3)
            .collect();
        Self::normalize_real_vector(&mut vec_x);

        let mut lambda = 1.0;
        let mut next = vec![0.0; n];
        for _ in 0..POWER_ITERATION_STEPS {
            for row in 0..n {
                let mut sum = 0.0;
                let row_offset = row * n;
                for col in 0..n {
                    sum += laplacian[row_offset + col] * vec_x[col];
                }
                next[row] = sum;
            }
            let rayleigh: f64 = vec_x.iter().zip(next.iter()).map(|(a, b)| a * b).sum();
            let norm = Self::vector_norm(&next);
            if norm < NORM_EPSILON {
                return 1.0;
            }
            lambda = rayleigh;
            for idx in 0..n {
                vec_x[idx] = next[idx] / norm;
            }
        }
        lambda.max(NORM_EPSILON)
    }

    /// Computes the Euclidean norm $\|v\|_2$ of a real vector.
    ///
    /// @param values Vector entries.
    /// @return Non-negative Euclidean norm.
    fn vector_norm(values: &[f64]) -> f64 {
        values.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// Normalizes a real vector in-place to unit Euclidean length.
    ///
    /// @param values Mutable vector to normalize in-place (side effect: mutates `values`).
    fn normalize_real_vector(values: &mut [f64]) {
        let norm = Self::vector_norm(values);
        if norm > NORM_EPSILON {
            for entry in values.iter_mut() {
                *entry /= norm;
            }
        }
    }
}
