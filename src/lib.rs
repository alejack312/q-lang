//! Top-level compiler library for `q-lang`, a high-level open-source quantum programming language.
//!
//! Orchestrates the full multi-pass compiler pipeline:
//! 1. Lexing and recursive-descent parsing (`syntax`)
//! 2. Static type checking and affine no-cloning verification (`semantics`)
//! 3. Classical constant folding and high-level algorithm desugaring (`desugar`)
//! 4. Dependency-aware algebraic gate optimization (`optimize`)
//! 5. Contiguous statevector simulation and differential equivalence verification (`simulator`)
//! 6. OpenQASM 3.0 and typed TypeScript code generation (`codegen`)
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax, semantics, ir, desugar, optimize, simulator, codegen

pub mod algorithms;
pub mod codegen;
pub mod crypto;
pub mod desugar;
pub mod dispatch;
pub mod iqp;
pub mod ir;
pub mod manybody;
pub mod mbqc;
pub mod metrology;
pub mod optimize;
pub mod qecc;
pub mod qit;
pub mod semantics;
pub mod simulator;
pub mod syntax;
pub mod transpile;
pub mod verify;
pub mod wasm;

use crate::codegen::qasm::emit_openqasm3;
use crate::codegen::typescript::emit_typescript_bindings;
use crate::desugar::lower::{LowerError, Lowerer};
use crate::desugar::pebble::UncomputeStrategy;
use crate::ir::circuit::Circuit;
use crate::optimize::passes::{optimize_circuit, OptimizationReport};
use crate::semantics::checker::TypeChecker;
use crate::semantics::types::SemanticError;
use crate::simulator::sampler::{run_simulation, SimulationReport};
use crate::simulator::statevector::verify_circuit_equivalence;
use crate::syntax::parser::{parse_source, ParseError};
use std::fmt;

/// Default fidelity tolerance used for differential optimization verification.
pub const DEFAULT_VERIFY_TOLERANCE: f64 = 1e-10;

/// Unified error type returned across all compiler stages.
#[derive(Debug, Clone)]
pub enum CompileError {
    Parse(ParseError),
    Semantic(Vec<SemanticError>),
    Lower(LowerError),
    Simulation(String),
}

impl fmt::Display for CompileError {
    /// Formats compiler diagnostics cleanly across every stage.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompileError::Parse(err) => write!(f, "{}", err),
            CompileError::Semantic(errs) => {
                for (idx, err) in errs.iter().enumerate() {
                    if idx > 0 {
                        writeln!(f)?;
                    }
                    write!(f, "{}", err)?;
                }
                Ok(())
            }
            CompileError::Lower(err) => write!(f, "{}", err),
            CompileError::Simulation(msg) => write!(f, "SimulationError: {}", msg),
        }
    }
}

impl std::error::Error for CompileError {}

/// Immutable compilation bundle holding unoptimized IR, optimized IR, and generated targets.
#[derive(Debug, Clone)]
pub struct CompilationOutput {
    unoptimized_circuit: Circuit,
    optimization: OptimizationReport,
    openqasm3: String,
    typescript: String,
}

impl CompilationOutput {
    /// Returns the unoptimized IR `Circuit` produced directly by desugaring.
    ///
    /// @return Reference to unoptimized `Circuit`.
    pub fn get_unoptimized_circuit(&self) -> &Circuit {
        &self.unoptimized_circuit
    }

    /// Returns the optimized IR `Circuit`.
    ///
    /// @return Reference to optimized `Circuit`.
    pub fn get_optimized_circuit(&self) -> &Circuit {
        self.optimization.get_circuit()
    }

    /// Returns the optimization statistics report.
    ///
    /// @return Reference to `OptimizationReport`.
    pub fn get_optimization_report(&self) -> &OptimizationReport {
        &self.optimization
    }

    /// Returns the emitted OpenQASM 3.0 source string.
    ///
    /// @return OpenQASM 3.0 slice.
    pub fn get_openqasm3(&self) -> &str {
        &self.openqasm3
    }

    /// Returns the emitted TypeScript bindings source string.
    ///
    /// @return TypeScript module slice.
    pub fn get_typescript(&self) -> &str {
        &self.typescript
    }
}

/// Configuration controlling compilation passes such as automatic uncomputation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompileOptions {
    /// Strategy controlling ancilla uncomputation timing and physical qubit recycling.
    pub uncompute_strategy: UncomputeStrategy,
}

impl CompileOptions {
    /// Constructs a new `CompileOptions` with the given `uncompute_strategy`.
    ///
    /// @param uncompute_strategy Desired automatic uncomputation strategy.
    /// @return Constructed `CompileOptions`.
    pub fn new(uncompute_strategy: UncomputeStrategy) -> Self {
        Self { uncompute_strategy }
    }

    /// Returns the configured `UncomputeStrategy`.
    ///
    /// @return Copy of `UncomputeStrategy`.
    pub fn get_uncompute_strategy(&self) -> UncomputeStrategy {
        self.uncompute_strategy
    }
}

/// Parses and statically checks `.ql` source code without lowering or simulating.
///
/// @param source UTF-8 `.ql` program text.
/// @return `Ok(())` if syntactically valid, well-typed, and no-cloning compliant.
pub fn check_source(source: &str) -> Result<(), CompileError> {
    let program = parse_source(source).map_err(CompileError::Parse)?;
    TypeChecker::new()
        .check_program(&program)
        .map_err(CompileError::Semantic)
}

/// Compiles `.ql` source code into Core Quantum IR using default `CompileOptions` (`SpaceOptimal`).
///
/// @param program_name Logical circuit/module name.
/// @param source UTF-8 `.ql` program text.
/// @return `Ok(CompilationOutput)` or `Err(CompileError)` if any stage fails.
pub fn compile_source(program_name: &str, source: &str) -> Result<CompilationOutput, CompileError> {
    compile_source_with_options(program_name, source, &CompileOptions::default())
}

/// Compiles `.ql` source code into Core Quantum IR, optimizes it, and generates target outputs
/// using explicit `CompileOptions`.
///
/// @param program_name Logical circuit/module name.
/// @param source UTF-8 `.ql` program text.
/// @param options Compiler configuration (including `UncomputeStrategy`).
/// @return `Ok(CompilationOutput)` or `Err(CompileError)` if any stage fails.
pub fn compile_source_with_options(
    program_name: &str,
    source: &str,
    options: &CompileOptions,
) -> Result<CompilationOutput, CompileError> {
    let program = parse_source(source).map_err(CompileError::Parse)?;
    TypeChecker::new()
        .check_program(&program)
        .map_err(CompileError::Semantic)?;

    let unoptimized_circuit = Lowerer::with_strategy(program_name, options.uncompute_strategy)
        .lower_program(&program)
        .map_err(CompileError::Lower)?;

    let optimization = optimize_circuit(&unoptimized_circuit);
    let openqasm3 = emit_openqasm3(optimization.get_circuit());
    let typescript = emit_typescript_bindings(optimization.get_circuit(), source);

    Ok(CompilationOutput {
        unoptimized_circuit,
        optimization,
        openqasm3,
        typescript,
    })
}

/// Compiles, optimizes, and runs differential statevector equivalence verification using defaults.
///
/// @param program_name Logical circuit/module name.
/// @param source UTF-8 `.ql` program text.
/// @return `Ok((CompilationOutput, fidelity))` or `Err(CompileError)`.
pub fn compile_and_verify(
    program_name: &str,
    source: &str,
) -> Result<(CompilationOutput, f64), CompileError> {
    compile_and_verify_with_options(program_name, source, &CompileOptions::default())
}

/// Compiles, optimizes, and verifies equivalence using explicit `CompileOptions`.
///
/// @param program_name Logical circuit/module name.
/// @param source UTF-8 `.ql` program text.
/// @param options Compiler configuration (including `UncomputeStrategy`).
/// @return `Ok((CompilationOutput, fidelity))` or `Err(CompileError)`.
pub fn compile_and_verify_with_options(
    program_name: &str,
    source: &str,
    options: &CompileOptions,
) -> Result<(CompilationOutput, f64), CompileError> {
    let compiled = compile_source_with_options(program_name, source, options)?;
    let fidelity = verify_circuit_equivalence(
        compiled.get_unoptimized_circuit(),
        compiled.get_optimized_circuit(),
        DEFAULT_VERIFY_TOLERANCE,
    )
    .map_err(CompileError::Simulation)?;
    Ok((compiled, fidelity))
}

/// Compiles and simulates `.ql` source code on the local statevector simulator using defaults.
///
/// @param program_name Logical circuit/module name.
/// @param source UTF-8 `.ql` program text.
/// @param shots Number of Born-rule measurement shots per readout.
/// @param seed Deterministic PRNG seed.
/// @return `Ok((CompilationOutput, SimulationReport))` or `Err(CompileError)`.
pub fn compile_and_run(
    program_name: &str,
    source: &str,
    shots: usize,
    seed: u64,
) -> Result<(CompilationOutput, SimulationReport), CompileError> {
    compile_and_run_with_options(program_name, source, shots, seed, &CompileOptions::default())
}

/// Compiles and simulates `.ql` source code using explicit `CompileOptions`.
///
/// @param program_name Logical circuit/module name.
/// @param source UTF-8 `.ql` program text.
/// @param shots Number of Born-rule measurement shots per readout.
/// @param seed Deterministic PRNG seed.
/// @param options Compiler configuration (including `UncomputeStrategy`).
/// @return `Ok((CompilationOutput, SimulationReport))` or `Err(CompileError)`.
pub fn compile_and_run_with_options(
    program_name: &str,
    source: &str,
    shots: usize,
    seed: u64,
    options: &CompileOptions,
) -> Result<(CompilationOutput, SimulationReport), CompileError> {
    let compiled = compile_source_with_options(program_name, source, options)?;
    let report = run_simulation(compiled.get_optimized_circuit(), shots, seed)
        .map_err(CompileError::Simulation)?;
    Ok((compiled, report))
}
