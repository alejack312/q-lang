//! Hypergraph generator matrices $G \in \{0, 1\}^{m \times n}$ for IQP circuit connectivity families.
//!
//! Implements the SMART Four pairwise baselines (`product_state`, `lattice_2d`,
//! `erdos_renyi`, `complete_graph`) and legacy higher-order hypergraph families
//! (`bounded_degree`, `dense`, `community`, `symmetric`) from the IQP-MMD Barren
//! Plateau specification, plus arbitrary user-defined generator supports and lifting
//! from any `Graph`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::graph, simulator::sampler, std::collections::BTreeSet

use crate::ir::graph::Graph;
use crate::simulator::sampler::Sampler;
use std::collections::BTreeSet;

/// Immutable binary generator matrix $G \in \{0,1\}^{m \times n}$ stored as canonical
/// sorted qubit-index supports per generator row $g_j$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hypergraph {
    num_qubits: usize,
    generators: Vec<Vec<usize>>,
    family_name: String,
}

impl Hypergraph {
    /// Constructs a validated `Hypergraph` from explicit generator support lists.
    ///
    /// Sorts and deduplicates qubit indices within each generator row and rejects empty
    /// or out-of-bounds rows.
    ///
    /// @param num_qubits Total qubit count $n \ge 1$.
    /// @param raw_generators Slice of generator supports (each a non-empty list of qubit indices).
    /// @param family_name Descriptive connectivity family label.
    /// @return `Ok(Hypergraph)` or `Err(String)` on invalid indices or empty generator rows.
    pub fn from_generators(
        num_qubits: usize,
        raw_generators: &[Vec<usize>],
        family_name: impl Into<String>,
    ) -> Result<Self, String> {
        if num_qubits == 0 {
            return Err("Hypergraph requires at least 1 qubit".to_string());
        }
        let mut generators = Vec::with_capacity(raw_generators.len());
        for (row_idx, row) in raw_generators.iter().enumerate() {
            let mut set = BTreeSet::new();
            for &q in row {
                if q >= num_qubits {
                    return Err(format!(
                        "Generator row {} contains qubit {} out of bounds for n={}",
                        row_idx, q, num_qubits
                    ));
                }
                set.insert(q);
            }
            if set.is_empty() {
                return Err(format!("Generator row {} cannot be empty", row_idx));
            }
            generators.push(set.into_iter().collect());
        }
        Ok(Self {
            num_qubits,
            generators,
            family_name: family_name.into(),
        })
    }

    /// Lifts any undirected `Graph` into a `Hypergraph`: each edge `(u, v)` becomes a weight-2
    /// generator `{u, v}`; an edgeless graph (`Graph::product_state(n)`) lifts to weight-1 $G = I_n$.
    ///
    /// @param graph Source `Graph` connectivity.
    /// @return Equivalent `Hypergraph`.
    pub fn from_graph(graph: &Graph) -> Self {
        let n = graph.get_num_vertices();
        let edges = graph.get_edges();
        if edges.is_empty() {
            return Self::product_state(n).expect("valid graph has n >= 1");
        }
        let generators: Vec<Vec<usize>> = edges.into_iter().map(|(u, v)| vec![u, v]).collect();
        Self {
            num_qubits: n,
            generators,
            family_name: "graph".to_string(),
        }
    }

    /// SMART Family 1: Product-state baseline with $G = I_n$ ($m = n$ weight-1 single-qubit generators).
    ///
    /// @param num_qubits Number of qubits $n \ge 1$.
    /// @return `Ok(Hypergraph)` or `Err(String)` if $n = 0$.
    pub fn product_state(num_qubits: usize) -> Result<Self, String> {
        if num_qubits == 0 {
            return Err("product_state requires n >= 1".to_string());
        }
        let generators = (0..num_qubits).map(|q| vec![q]).collect();
        Ok(Self {
            num_qubits,
            generators,
            family_name: "product_state".to_string(),
        })
    }

    /// SMART Family 2: Strict open-boundary 2D $L \times L$ ZZ lattice ($n = L^2$, $m = 2L(L-1)$).
    ///
    /// @param num_qubits Perfect-square qubit count $n = L^2 \ge 4$.
    /// @return `Ok(Hypergraph)` or `Err(String)` if `num_qubits` is not a perfect square $\ge 4$.
    pub fn lattice_2d(num_qubits: usize) -> Result<Self, String> {
        let graph = Graph::lattice_2d(num_qubits)?;
        let generators = graph
            .get_edges()
            .into_iter()
            .map(|(u, v)| vec![u, v])
            .collect();
        Ok(Self {
            num_qubits,
            generators,
            family_name: "lattice_2d".to_string(),
        })
    }

    /// SMART Family 3: Sparse Erdős–Rényi pairwise hypergraph with bounded expected degree $c$.
    ///
    /// Edge probability is $p = \min(1, c / n)$ so expected qubit degree stays $\approx c$ as $n$ grows.
    ///
    /// @param num_qubits Number of qubits $n \ge 2$.
    /// @param avg_degree Target average degree constant $c \ge 0$.
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(Hypergraph)` or `Err(String)`.
    pub fn erdos_renyi(num_qubits: usize, avg_degree: f64, seed: u64) -> Result<Self, String> {
        let graph = Graph::erdos_renyi(num_qubits, avg_degree, seed)?;
        let generators = graph
            .get_edges()
            .into_iter()
            .map(|(u, v)| vec![u, v])
            .collect();
        Ok(Self {
            num_qubits,
            generators,
            family_name: "erdos_renyi".to_string(),
        })
    }

    /// SMART Family 4: All-to-all complete graph pairwise hypergraph ($m = \binom{n}{2}$).
    ///
    /// @param num_qubits Number of qubits $n \ge 2$.
    /// @return `Ok(Hypergraph)` or `Err(String)`.
    pub fn complete_graph(num_qubits: usize) -> Result<Self, String> {
        let graph = Graph::complete(num_qubits)?;
        let generators = graph
            .get_edges()
            .into_iter()
            .map(|(u, v)| vec![u, v])
            .collect();
        Ok(Self {
            num_qubits,
            generators,
            family_name: "complete_graph".to_string(),
        })
    }

    /// Legacy Family: Bounded-degree $k$-local hypergraph with per-row weight $\le \text{max\_weight}$
    /// and per-qubit participation count $\le \text{max\_degree}$.
    ///
    /// @param num_qubits Number of qubits $n \ge 1$.
    /// @param num_generators Target generator count $m \ge 1$.
    /// @param max_weight Maximum Hamming weight per row ($1 \le k \le n$).
    /// @param max_degree Maximum generators touching any single qubit ($\ge 1$).
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(Hypergraph)` or `Err(String)` on invalid parameters.
    pub fn bounded_degree(
        num_qubits: usize,
        num_generators: usize,
        max_weight: usize,
        max_degree: usize,
        seed: u64,
    ) -> Result<Self, String> {
        if num_qubits == 0 || num_generators == 0 || max_weight == 0 || max_degree == 0 {
            return Err("bounded_degree requires positive n, m, max_weight, and max_degree".to_string());
        }
        let capped_weight = max_weight.min(num_qubits);
        let mut sampler = Sampler::from_seed(seed);
        let mut degrees = vec![0usize; num_qubits];
        let mut generators = Vec::with_capacity(num_generators);

        for _ in 0..num_generators {
            let available: Vec<usize> = (0..num_qubits)
                .filter(|&q| degrees[q] < max_degree)
                .collect();
            if available.is_empty() {
                break;
            }
            let max_k = capped_weight.min(available.len());
            let k = 1 + ((sampler.next_unit_f64() * (max_k as f64)) as usize % max_k);
            let mut pool = available;
            let mut row = BTreeSet::new();
            for _ in 0..k {
                let idx = (sampler.next_unit_f64() * (pool.len() as f64)) as usize % pool.len();
                let q = pool.swap_remove(idx);
                degrees[q] += 1;
                row.insert(q);
            }
            generators.push(row.into_iter().collect());
        }
        Ok(Self {
            num_qubits,
            generators,
            family_name: "bounded_degree".to_string(),
        })
    }

    /// Legacy Family: Dense Bernoulli hypergraph where each entry is 1 with probability `expected_weight / n`.
    ///
    /// @param num_qubits Number of qubits $n \ge 1$.
    /// @param num_generators Number of generator rows $m \ge 1$.
    /// @param expected_weight Expected Hamming weight per row (clamped to `(0, n]`).
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(Hypergraph)` or `Err(String)`.
    pub fn dense(
        num_qubits: usize,
        num_generators: usize,
        expected_weight: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if num_qubits == 0 || num_generators == 0 {
            return Err("dense hypergraph requires n >= 1 and m >= 1".to_string());
        }
        if !expected_weight.is_finite() || expected_weight <= 0.0 {
            return Err("dense expected_weight must be finite and > 0".to_string());
        }
        let p = (expected_weight / (num_qubits as f64)).min(1.0);
        let mut sampler = Sampler::from_seed(seed);
        let mut generators = Vec::with_capacity(num_generators);
        for _ in 0..num_generators {
            let mut row = Vec::new();
            for q in 0..num_qubits {
                if sampler.next_unit_f64() < p {
                    row.push(q);
                }
            }
            if row.is_empty() {
                let q = (sampler.next_unit_f64() * (num_qubits as f64)) as usize % num_qubits;
                row.push(q);
            }
            generators.push(row);
        }
        Ok(Self {
            num_qubits,
            generators,
            family_name: "dense".to_string(),
        })
    }

    /// Legacy Family: Block-structured community hypergraph with higher intra-block than inter-block density.
    ///
    /// @param num_qubits Number of qubits $n \ge 2$.
    /// @param num_generators Number of generator rows $m \ge 1$.
    /// @param num_blocks Number of communities ($1 \le B \le n$).
    /// @param p_intra Bit inclusion probability inside the primary community block.
    /// @param p_inter Bit inclusion probability outside the primary community block.
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(Hypergraph)` or `Err(String)`.
    pub fn community(
        num_qubits: usize,
        num_generators: usize,
        num_blocks: usize,
        p_intra: f64,
        p_inter: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if num_qubits < 2 || num_generators == 0 || num_blocks == 0 || num_blocks > num_qubits {
            return Err("community requires n >= 2, m >= 1, and 1 <= num_blocks <= n".to_string());
        }
        if !(0.0..=1.0).contains(&p_intra) || !(0.0..=1.0).contains(&p_inter) {
            return Err("community p_intra and p_inter must lie in [0, 1]".to_string());
        }
        let mut sampler = Sampler::from_seed(seed);
        let mut generators = Vec::with_capacity(num_generators);
        for row_idx in 0..num_generators {
            let target_block = row_idx % num_blocks;
            let mut row = Vec::new();
            for q in 0..num_qubits {
                let block = (q * num_blocks) / num_qubits;
                let p = if block == target_block { p_intra } else { p_inter };
                if sampler.next_unit_f64() < p {
                    row.push(q);
                }
            }
            if row.is_empty() {
                let fallback = (target_block * num_qubits) / num_blocks;
                row.push(fallback);
            }
            generators.push(row);
        }
        Ok(Self {
            num_qubits,
            generators,
            family_name: "community".to_string(),
        })
    }

    /// Legacy Family: Global bitflip-symmetric hypergraph where every row has fixed parity (`"even"` or `"odd"`).
    ///
    /// @param num_qubits Number of qubits $n \ge 2$.
    /// @param num_generators Number of generator rows $m \ge 1$.
    /// @param parity `"even"` (even Hamming weight $\ge 2$) or `"odd"` (odd Hamming weight $\ge 1$).
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(Hypergraph)` or `Err(String)`.
    pub fn symmetric(
        num_qubits: usize,
        num_generators: usize,
        parity: &str,
        seed: u64,
    ) -> Result<Self, String> {
        if num_qubits < 2 || num_generators == 0 {
            return Err("symmetric hypergraph requires n >= 2 and m >= 1".to_string());
        }
        let want_odd = match parity {
            "even" => false,
            "odd" => true,
            other => {
                return Err(format!(
                    "symmetric parity must be 'even' or 'odd', got '{}'",
                    other
                ));
            }
        };
        let mut sampler = Sampler::from_seed(seed);
        let mut generators = Vec::with_capacity(num_generators);
        for _ in 0..num_generators {
            let mut bits = vec![false; num_qubits];
            for b in &mut bits {
                *b = sampler.next_unit_f64() < 0.5;
            }
            let count = bits.iter().filter(|&&b| b).count();
            if (count % 2 == 1) != want_odd {
                let flip = (sampler.next_unit_f64() * (num_qubits as f64)) as usize % num_qubits;
                bits[flip] = !bits[flip];
            }
            let mut row: Vec<usize> = bits
                .iter()
                .enumerate()
                .filter_map(|(q, &on)| if on { Some(q) } else { None })
                .collect();
            if row.is_empty() {
                // Only possible when want_odd == false and all bits came out false.
                row.push(0);
                row.push(1);
            }
            generators.push(row);
        }
        Ok(Self {
            num_qubits,
            generators,
            family_name: format!("symmetric_{}", parity),
        })
    }

    /// Returns total number of qubits $n$.
    ///
    /// @return Qubit count $n$.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns total number of generator rows $m$.
    ///
    /// @return Generator count $m$.
    pub fn get_num_generators(&self) -> usize {
        self.generators.len()
    }

    /// Returns an immutable slice of all generator qubit-index supports.
    ///
    /// @return Slice of generator rows.
    pub fn get_generators(&self) -> &[Vec<usize>] {
        &self.generators
    }

    /// Returns the connectivity family label.
    ///
    /// @return Family name slice.
    pub fn get_family_name(&self) -> &str {
        &self.family_name
    }

    /// Computes the average qubit degree (mean number of generators touching each qubit).
    ///
    /// @return Mean qubit degree.
    pub fn average_qubit_degree(&self) -> f64 {
        let total_incidences: usize = self.generators.iter().map(Vec::len).sum();
        (total_incidences as f64) / (self.num_qubits as f64)
    }

    /// Computes the maximum Hamming weight across all generator rows (0 if empty).
    ///
    /// @return Max generator weight.
    pub fn max_generator_weight(&self) -> usize {
        self.generators.iter().map(Vec::len).max().unwrap_or(0)
    }
}
