//! 1D Many-Body Matrix Product State (MPS) theory, transfer matrices, Condition C1 injectivity,
//! frustration-free parent Hamiltonians, Symmetry-Protected Topological (SPT) phase diagnostics
//! ($H^2(G, U(1))$), and two-site variational DMRG for arbitrary local Hilbert-space dimension.
//!
//! Implements the canonical 1D tensor-network framework (Pérez-García–Verstraete–Wolf–Cirac,
//! Affleck–Kennedy–Lieb–Tasaki, Pollmann–Turner–Berg–Oshikawa, and Schollwöck two-site DMRG)
//! using zero external crates.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends manybody::mps_theory, manybody::dmrg

pub mod dmrg;
pub mod mps_theory;
