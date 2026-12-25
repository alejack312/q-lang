//! High-level algorithm synthesis and AST-to-IR desugaring passes.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends desugar::algorithms, desugar::lower, desugar::pebble, desugar::uncompute

pub mod algorithms;
pub mod lower;
pub mod pebble;
pub mod uncompute;
