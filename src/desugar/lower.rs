//! Surface-AST to Core Quantum IR lowering pass with classical constant folding.
//!
//! Evaluates classical compile-time expressions (`Int`, `Float`, `Bool`, `Graph`,
//! `Array`), unrolls bounded `for` loops, inlines `circuit` invocations, and
//! desugars high-level dot-operator quantum algorithms into a flat `Circuit`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends desugar::algorithms, desugar::pebble, desugar::uncompute, ir::circuit, ir::graph, syntax::ast, syntax::span

use crate::algorithms::adiabatic::synthesize_adiabatic_maxcut;
use crate::algorithms::bernstein_vazirani::{synthesize_bernstein_vazirani, OracleMode};
use crate::desugar::algorithms::{
    emit_inverse_qft, emit_qft, synthesize_continuous_quantum_walk,
    synthesize_discrete_quantum_walk, synthesize_grover_search, synthesize_qpe,
};
use crate::desugar::pebble::UncomputeStrategy;
use crate::desugar::uncompute::{mutated_basis_qubits, FrameExitOutcome, UncomputeStack};
use crate::iqp::circuit::{emit_iqp_into, iqp_expectation_mc};
use crate::iqp::hypergraph::Hypergraph;
use crate::iqp::init::{default_iqp_seed, InitScheme};
use crate::ir::circuit::{
    Amplitude, CBitId, Circuit, ClassicalExpr, Gate, Op, QubitId, Readout, ReadoutKind,
};
use crate::ir::graph::Graph;
use crate::ir::param::AngleExpr;
use crate::mbqc::graph_state::emit_graph_state_into;
use crate::qit::channel::{Povm, QuantumChannel};
use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use crate::syntax::ast::{
    BinaryOp, CallArgument, CircuitDecl, CircuitEffect, Expr, LoopUpdate, Program, Statement,
    UnaryOp,
};
use crate::syntax::span::Span;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::fmt;

/// Maximum number of compile-time iterations permitted for a C-style `for` loop.
const MAX_LOOP_ITERATIONS: usize = 100_000;

/// Default safety iteration bound for runtime `while` feedback loops when `max:` is omitted.
pub const DEFAULT_WHILE_MAX_ITERATIONS: usize = 64;

/// Error raised when a statically typed program cannot be lowered to IR (e.g., negative register size).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowerError {
    message: String,
    span: Span,
}

impl LowerError {
    /// Constructs a new lowering error.
    ///
    /// @param message Human-readable lowering failure description.
    /// @param span Source location triggering the error.
    /// @return Immutable `LowerError`.
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    /// Returns the error message.
    ///
    /// @return Message slice.
    pub fn get_message(&self) -> &str {
        &self.message
    }

    /// Returns the source span of the error.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        self.span
    }
}

impl fmt::Display for LowerError {
    /// Formats the lowering error with its `line:column` location.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] LowerError: {}", self.span, self.message)
    }
}

impl std::error::Error for LowerError {}

/// Compile-time value tracked during partial evaluation and circuit lowering.
#[derive(Debug, Clone)]
enum CompileValue {
    Int(i64),
    Float(f64),
    Param(AngleExpr),
    ParamArray(Vec<AngleExpr>),
    Bool(bool),
    Bit(CBitId),
    RuntimeBool(ClassicalExpr),
    String(String),
    Array(Vec<CompileValue>),
    Graph(Graph),
    GraphNamespace,
    Hypergraph(Hypergraph),
    HypergraphNamespace,
    Init(InitScheme),
    InitNamespace,
    DensityMatrix(DensityMatrix),
    DensityMatrixNamespace,
    Channel {
        label: String,
        channel: QuantumChannel,
    },
    ChannelNamespace,
    Povm {
        label: String,
        povm: Povm,
    },
    PovmNamespace,
    Qubit(QubitId),
    QRegister(Vec<QubitId>),
    ReadoutRef(String),
    Void,
}

/// Lowers a type-checked `Program` AST into a flat Core Quantum IR `Circuit`.
pub struct Lowerer {
    circuit: Circuit,
    scopes: Vec<HashMap<String, CompileValue>>,
    circuit_decls: HashMap<String, CircuitDecl>,
    readout_counter: usize,
    uncompute: UncomputeStack,
}

impl Lowerer {
    /// Constructs a new `Lowerer` targeting a `Circuit` named `program_name` with the default
    /// `SpaceOptimal` uncomputation strategy.
    ///
    /// @param program_name Logical name assigned to the generated IR `Circuit`.
    /// @return Fresh `Lowerer` seeded with built-in constants (`pi`, `Graph`).
    pub fn new(program_name: impl Into<String>) -> Self {
        Self::with_strategy(program_name, UncomputeStrategy::SpaceOptimal)
    }

    /// Constructs a new `Lowerer` targeting `program_name` with an explicit `UncomputeStrategy`.
    ///
    /// @param program_name Logical name assigned to the generated IR `Circuit`.
    /// @param strategy Uncomputation and ancilla recycling strategy.
    /// @return Fresh `Lowerer` seeded with built-in constants (`pi`, `Graph`).
    pub fn with_strategy(program_name: impl Into<String>, strategy: UncomputeStrategy) -> Self {
        let mut root = HashMap::new();
        root.insert("pi".to_string(), CompileValue::Float(PI));
        root.insert("Graph".to_string(), CompileValue::GraphNamespace);
        root.insert("Hypergraph".to_string(), CompileValue::HypergraphNamespace);
        root.insert("Init".to_string(), CompileValue::InitNamespace);
        root.insert(
            "DensityMatrix".to_string(),
            CompileValue::DensityMatrixNamespace,
        );
        root.insert("Channel".to_string(), CompileValue::ChannelNamespace);
        root.insert("POVM".to_string(), CompileValue::PovmNamespace);
        Self {
            circuit: Circuit::new(program_name),
            scopes: vec![root],
            circuit_decls: HashMap::new(),
            readout_counter: 0,
            uncompute: UncomputeStack::with_strategy(strategy),
        }
    }

    /// Lowers all top-level declarations and statements into an unoptimized `Circuit`.
    ///
    /// @param program Type-checked `Program` AST.
    /// @return `Ok(Circuit)` on success, or `Err(LowerError)` if compile-time evaluation fails.
    pub fn lower_program(mut self, program: &Program) -> Result<Circuit, LowerError> {
        for decl in program.get_circuits() {
            self.circuit_decls
                .insert(decl.get_name().to_string(), decl.clone());
        }
        for stmt in program.get_statements() {
            let _ = self.lower_statement(stmt)?;
        }
        Ok(self.circuit)
    }

    /// Lowers a single statement, returning `Some(CompileValue)` if a `return` was executed.
    ///
    /// @param stmt Statement AST node.
    /// @return `Ok(Some(value))` on `return`, `Ok(None)` otherwise, or `Err(LowerError)`.
    fn lower_statement(&mut self, stmt: &Statement) -> Result<Option<CompileValue>, LowerError> {
        match stmt {
            Statement::Let { name, value, .. } => {
                let evaluated = self.lower_expr(value, Some(name))?;
                self.define_value(name.clone(), evaluated);
                Ok(None)
            }
            Statement::ParamDecl { name, count, span } => {
                if let Some(count_expr) = count {
                    let n = self.expect_int(count_expr, "parameter array length", *span)?;
                    if n <= 0 {
                        return Err(LowerError::new(
                            format!("Symbolic parameter array length must be positive, got {}", n),
                            *span,
                        ));
                    }
                    let mut exprs = Vec::with_capacity(n as usize);
                    for i in 0..(n as usize) {
                        let id = self.circuit.allocate_param(format!("{}_{}", name, i));
                        exprs.push(AngleExpr::param(id));
                    }
                    self.define_value(name.clone(), CompileValue::ParamArray(exprs));
                } else {
                    let id = self.circuit.allocate_param(name.clone());
                    self.define_value(name.clone(), CompileValue::Param(AngleExpr::param(id)));
                }
                Ok(None)
            }
            Statement::Assign { name, value, span } => {
                self.lower_assign_statement(name, value, *span)?;
                Ok(None)
            }
            Statement::Expression { expr, .. } => {
                let _ = self.lower_expr(expr, None)?;
                Ok(None)
            }
            Statement::Return { value, .. } => {
                let returned = match value {
                    Some(expr) => self.lower_expr(expr, None)?,
                    None => CompileValue::Void,
                };
                self.mark_value_consumed(&returned);
                Ok(Some(returned))
            }
            Statement::ForRange {
                variable,
                start,
                end,
                body,
                span,
            } => {
                let start_val = self.expect_int(start, "loop start", *span)?;
                let end_val = self.expect_int(end, "loop end", *span)?;
                for i in start_val..end_val {
                    self.push_scope();
                    self.uncompute.push_block_scope();
                    self.define_value(variable.clone(), CompileValue::Int(i));
                    for inner in body {
                        if let Some(ret) = self.lower_statement(inner)? {
                            self.uncompute
                                .pop_block_scope_and_uncompute(&mut self.circuit, false)
                                .map_err(|msg| LowerError::new(msg, *span))?;
                            self.pop_scope();
                            return Ok(Some(ret));
                        }
                    }
                    self.uncompute
                        .pop_block_scope_and_uncompute(&mut self.circuit, false)
                        .map_err(|msg| LowerError::new(msg, *span))?;
                    self.pop_scope();
                }
                Ok(None)
            }
            Statement::ForCStyle {
                variable,
                init,
                condition,
                update,
                body,
                span,
                ..
            } => {
                let mut current = self.expect_int(init, "for-loop initializer", *span)?;
                self.push_scope();
                self.define_value(variable.clone(), CompileValue::Int(current));

                let mut iterations = 0usize;
                while self.expect_bool(condition, "for-loop condition", *span)? {
                    iterations += 1;
                    if iterations > MAX_LOOP_ITERATIONS {
                        self.pop_scope();
                        return Err(LowerError::new(
                            format!(
                                "For-loop exceeded maximum compile-time iteration limit ({})",
                                MAX_LOOP_ITERATIONS
                            ),
                            *span,
                        ));
                    }

                    self.push_scope();
                    self.uncompute.push_block_scope();
                    for inner in body {
                        if let Some(ret) = self.lower_statement(inner)? {
                            self.uncompute
                                .pop_block_scope_and_uncompute(&mut self.circuit, false)
                                .map_err(|msg| LowerError::new(msg, *span))?;
                            self.pop_scope();
                            self.pop_scope();
                            return Ok(Some(ret));
                        }
                    }
                    self.uncompute
                        .pop_block_scope_and_uncompute(&mut self.circuit, false)
                        .map_err(|msg| LowerError::new(msg, *span))?;
                    self.pop_scope();

                    current = match update {
                        LoopUpdate::Increment => current.wrapping_add(1),
                        LoopUpdate::Decrement => current.wrapping_sub(1),
                        LoopUpdate::AddAssign(rhs) => {
                            let step = self.expect_int(rhs, "for-loop += step", *span)?;
                            current.wrapping_add(step)
                        }
                        LoopUpdate::SubAssign(rhs) => {
                            let step = self.expect_int(rhs, "for-loop -= step", *span)?;
                            current.wrapping_sub(step)
                        }
                        LoopUpdate::Assign(rhs) => {
                            self.expect_int(rhs, "for-loop update", *span)?
                        }
                    };
                    self.assign_value(variable, CompileValue::Int(current));
                }

                self.pop_scope();
                Ok(None)
            }
            Statement::If {
                condition,
                then_branch,
                else_branch,
                span,
            } => {
                let cond_val = self.lower_expr(condition, None)?;
                if let CompileValue::Bool(cond) = cond_val {
                    let branch = if cond { then_branch } else { else_branch };
                    self.push_scope();
                    self.uncompute.push_block_scope();
                    for inner in branch {
                        if let Some(ret) = self.lower_statement(inner)? {
                            self.uncompute
                                .pop_block_scope_and_uncompute(&mut self.circuit, false)
                                .map_err(|msg| LowerError::new(msg, *span))?;
                            self.pop_scope();
                            return Ok(Some(ret));
                        }
                    }
                    self.uncompute
                        .pop_block_scope_and_uncompute(&mut self.circuit, false)
                        .map_err(|msg| LowerError::new(msg, *span))?;
                    self.pop_scope();
                    return Ok(None);
                }

                let classical_cond = Self::extract_runtime_condition(cond_val).ok_or_else(|| {
                    LowerError::new("Expected Bool or runtime Bit expression for if condition", *span)
                })?;

                let then_start = self.circuit.get_ops().len();
                self.push_scope();
                self.uncompute.push_block_scope();
                for inner in then_branch {
                    if self.lower_statement(inner)?.is_some() {
                        self.uncompute
                            .pop_block_scope_and_uncompute(&mut self.circuit, true)
                            .map_err(|msg| LowerError::new(msg, *span))?;
                        self.pop_scope();
                        return Err(LowerError::new(
                            "Cannot execute 'return' inside a runtime classical 'if' branch",
                            inner.get_span(),
                        ));
                    }
                }
                self.uncompute
                    .pop_block_scope_and_uncompute(&mut self.circuit, true)
                    .map_err(|msg| LowerError::new(msg, *span))?;
                self.pop_scope();
                let then_ops = self.circuit.drain_ops_from(then_start);

                let else_start = self.circuit.get_ops().len();
                self.push_scope();
                self.uncompute.push_block_scope();
                for inner in else_branch {
                    if self.lower_statement(inner)?.is_some() {
                        self.uncompute
                            .pop_block_scope_and_uncompute(&mut self.circuit, true)
                            .map_err(|msg| LowerError::new(msg, *span))?;
                        self.pop_scope();
                        return Err(LowerError::new(
                            "Cannot execute 'return' inside a runtime classical 'else' branch",
                            inner.get_span(),
                        ));
                    }
                }
                self.uncompute
                    .pop_block_scope_and_uncompute(&mut self.circuit, true)
                    .map_err(|msg| LowerError::new(msg, *span))?;
                self.pop_scope();
                let else_ops = self.circuit.drain_ops_from(else_start);

                self.circuit.push_op(Op::IfBit {
                    condition: classical_cond,
                    then_ops,
                    else_ops,
                });
                Ok(None)
            }
            Statement::While {
                condition,
                max_iterations,
                body,
                span,
            } => {
                let max_iters = match max_iterations {
                    Some(expr) => {
                        let n = self.expect_usize(expr, "while max iterations", *span)?;
                        if n == 0 {
                            return Err(LowerError::new(
                                "While loop max iterations must be at least 1",
                                expr.get_span(),
                            ));
                        }
                        n
                    }
                    None => DEFAULT_WHILE_MAX_ITERATIONS,
                };

                let cond_val = self.lower_expr(condition, None)?;
                match cond_val {
                    CompileValue::Bool(false) => Ok(None),
                    CompileValue::Bool(true) => Err(LowerError::new(
                        "While condition must reference a runtime Bit (use 'for' for compile-time loops)",
                        condition.get_span(),
                    )),
                    other => {
                        let classical_cond = Self::extract_runtime_condition(other).ok_or_else(|| {
                            LowerError::new(
                                "Expected runtime Bit or boolean condition for while loop",
                                condition.get_span(),
                            )
                        })?;

                        let body_start = self.circuit.get_ops().len();
                        self.push_scope();
                        for inner in body {
                            if self.lower_statement(inner)?.is_some() {
                                self.pop_scope();
                                return Err(LowerError::new(
                                    "Cannot execute 'return' inside a runtime 'while' loop",
                                    inner.get_span(),
                                ));
                            }
                        }
                        self.pop_scope();
                        let body_ops = self.circuit.drain_ops_from(body_start);

                        self.circuit.push_op(Op::WhileBit {
                            condition: classical_cond,
                            max_iterations: max_iters,
                            body: body_ops,
                        });
                        Ok(None)
                    }
                }
            }
        }
    }

    /// Evaluates or lowers an expression, optionally using `binding_hint` to name readouts.
    ///
    /// @param expr Expression AST node.
    /// @param binding_hint Enclosing `let` variable name, if any.
    /// @return Evaluated `CompileValue` or `Err(LowerError)`.
    fn lower_expr(
        &mut self,
        expr: &Expr,
        binding_hint: Option<&str>,
    ) -> Result<CompileValue, LowerError> {
        match expr {
            Expr::IntLiteral { value, .. } => Ok(CompileValue::Int(*value)),
            Expr::FloatLiteral { value, .. } => Ok(CompileValue::Float(*value)),
            Expr::BoolLiteral { value, .. } => Ok(CompileValue::Bool(*value)),
            Expr::StringLiteral { value, .. } => Ok(CompileValue::String(value.clone())),
            Expr::Identifier { name, span } => self
                .lookup_value(name)
                .cloned()
                .ok_or_else(|| LowerError::new(format!("Undefined identifier '{}'", name), *span)),
            Expr::ArrayLiteral { elements, span } => {
                let mut items = Vec::with_capacity(elements.len());
                for elem in elements {
                    items.push(self.lower_expr(elem, None)?);
                }
                if !items.is_empty() && items.iter().all(|v| matches!(v, CompileValue::Qubit(_))) {
                    let mut qubits = Vec::with_capacity(items.len());
                    let mut seen = HashSet::new();
                    for item in items {
                        if let CompileValue::Qubit(id) = item {
                            if !seen.insert(id) {
                                return Err(LowerError::new(
                                    format!("Register literal cannot contain {} more than once", id),
                                    *span,
                                ));
                            }
                            qubits.push(id);
                        }
                    }
                    return Ok(CompileValue::QRegister(qubits));
                }
                Ok(CompileValue::Array(items))
            }
            Expr::Unary { op, operand, span } => self.lower_unary(*op, operand, *span),
            Expr::Binary {
                op,
                left,
                right,
                span,
            } => self.lower_binary(*op, left, right, *span),
            Expr::Call {
                callee,
                arguments,
                span,
            } => self.lower_call(callee, arguments, binding_hint, *span),
            Expr::AdjointCall {
                callee,
                arguments,
                span,
            } => self.inline_adjoint_circuit(callee, arguments, *span),
            Expr::MethodCall {
                receiver,
                method,
                arguments,
                span,
            } => self.lower_method_call(receiver, method, arguments, binding_hint, *span),
            Expr::Index {
                target,
                index,
                span,
            } => self.lower_index(target, index, *span),
        }
    }

    /// Constant-folds unary `-` and `!` expressions.
    ///
    /// @param op Unary operator.
    /// @param operand Operand expression.
    /// @param span Source span.
    /// @return Folded `CompileValue` or `Err(LowerError)`.
    fn lower_unary(
        &mut self,
        op: UnaryOp,
        operand: &Expr,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let val = self.lower_expr(operand, None)?;
        match (op, val) {
            (UnaryOp::Negate, CompileValue::Int(n)) => Ok(CompileValue::Int(-n)),
            (UnaryOp::Negate, CompileValue::Float(x)) => Ok(CompileValue::Float(-x)),
            (UnaryOp::Negate, CompileValue::Param(expr)) => Ok(CompileValue::Param(expr.neg())),
            (UnaryOp::Not, CompileValue::Bool(b)) => Ok(CompileValue::Bool(!b)),
            (UnaryOp::Not, CompileValue::Bit(id)) => Ok(CompileValue::RuntimeBool(
                ClassicalExpr::Not(Box::new(ClassicalExpr::Bit(id))),
            )),
            (UnaryOp::Not, CompileValue::RuntimeBool(expr)) => {
                Ok(CompileValue::RuntimeBool(ClassicalExpr::Not(Box::new(expr))))
            }
            _ => Err(LowerError::new("Invalid operand for unary operator", span)),
        }
    }

    /// Constant-folds binary arithmetic/comparison expressions or builds runtime `ClassicalExpr` trees.
    ///
    /// @param op Binary operator.
    /// @param left Left operand.
    /// @param right Right operand.
    /// @param span Source span.
    /// @return Folded `CompileValue` or `Err(LowerError)`.
    fn lower_binary(
        &mut self,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let lhs = self.lower_expr(left, None)?;
        let rhs = self.lower_expr(right, None)?;
        match (lhs, rhs) {
            (CompileValue::Bit(id), CompileValue::Int(v))
            | (CompileValue::Int(v), CompileValue::Bit(id)) => {
                if v != 0 && v != 1 {
                    return Err(LowerError::new(
                        format!("Bit comparison expects 0 or 1, found {}", v),
                        span,
                    ));
                }
                let bit_val = v as u8;
                match op {
                    BinaryOp::Eq => Ok(CompileValue::RuntimeBool(ClassicalExpr::Eq(id, bit_val))),
                    BinaryOp::Neq => Ok(CompileValue::RuntimeBool(ClassicalExpr::Not(Box::new(
                        ClassicalExpr::Eq(id, bit_val),
                    )))),
                    _ => Err(LowerError::new("Unsupported binary operator on Bit", span)),
                }
            }
            (CompileValue::Bit(a), CompileValue::Bit(b)) => match op {
                BinaryOp::Eq => Ok(CompileValue::RuntimeBool(ClassicalExpr::Or(
                    Box::new(ClassicalExpr::And(
                        Box::new(ClassicalExpr::Eq(a, 1)),
                        Box::new(ClassicalExpr::Eq(b, 1)),
                    )),
                    Box::new(ClassicalExpr::And(
                        Box::new(ClassicalExpr::Eq(a, 0)),
                        Box::new(ClassicalExpr::Eq(b, 0)),
                    )),
                ))),
                BinaryOp::Neq => Ok(CompileValue::RuntimeBool(ClassicalExpr::Or(
                    Box::new(ClassicalExpr::And(
                        Box::new(ClassicalExpr::Eq(a, 1)),
                        Box::new(ClassicalExpr::Eq(b, 0)),
                    )),
                    Box::new(ClassicalExpr::And(
                        Box::new(ClassicalExpr::Eq(a, 0)),
                        Box::new(ClassicalExpr::Eq(b, 1)),
                    )),
                ))),
                BinaryOp::And => Ok(CompileValue::RuntimeBool(ClassicalExpr::And(
                    Box::new(ClassicalExpr::Bit(a)),
                    Box::new(ClassicalExpr::Bit(b)),
                ))),
                BinaryOp::Or => Ok(CompileValue::RuntimeBool(ClassicalExpr::Or(
                    Box::new(ClassicalExpr::Bit(a)),
                    Box::new(ClassicalExpr::Bit(b)),
                ))),
                _ => Err(LowerError::new("Unsupported binary operator on Bit", span)),
            },
            (CompileValue::RuntimeBool(a), CompileValue::RuntimeBool(b)) => {
                Self::combine_runtime_bools(op, a, b, span)
            }
            (CompileValue::RuntimeBool(a), CompileValue::Bit(b)) => {
                Self::combine_runtime_bools(op, a, ClassicalExpr::Bit(b), span)
            }
            (CompileValue::Bit(a), CompileValue::RuntimeBool(b)) => {
                Self::combine_runtime_bools(op, ClassicalExpr::Bit(a), b, span)
            }
            (CompileValue::RuntimeBool(expr), CompileValue::Bool(flag))
            | (CompileValue::Bool(flag), CompileValue::RuntimeBool(expr)) => {
                Self::combine_runtime_and_const_bool(op, expr, flag, span)
            }
            (CompileValue::Bit(id), CompileValue::Bool(flag))
            | (CompileValue::Bool(flag), CompileValue::Bit(id)) => {
                Self::combine_runtime_and_const_bool(op, ClassicalExpr::Bit(id), flag, span)
            }
            (CompileValue::Int(a), CompileValue::Int(b)) => match op {
                BinaryOp::Add => Ok(CompileValue::Int(a + b)),
                BinaryOp::Sub => Ok(CompileValue::Int(a - b)),
                BinaryOp::Mul => Ok(CompileValue::Int(a * b)),
                BinaryOp::Div => {
                    if b == 0 {
                        Err(LowerError::new("Division by zero in constant expression", span))
                    } else {
                        Ok(CompileValue::Int(a / b))
                    }
                }
                BinaryOp::Rem => {
                    if b == 0 {
                        Err(LowerError::new("Modulo by zero in constant expression", span))
                    } else {
                        Ok(CompileValue::Int(a % b))
                    }
                }
                BinaryOp::Eq => Ok(CompileValue::Bool(a == b)),
                BinaryOp::Neq => Ok(CompileValue::Bool(a != b)),
                BinaryOp::Lt => Ok(CompileValue::Bool(a < b)),
                BinaryOp::Lte => Ok(CompileValue::Bool(a <= b)),
                BinaryOp::Gt => Ok(CompileValue::Bool(a > b)),
                BinaryOp::Gte => Ok(CompileValue::Bool(a >= b)),
                _ => Err(LowerError::new("Unsupported binary operator on Int", span)),
            },
            (CompileValue::Float(a), CompileValue::Float(b)) => Self::fold_float_binary(op, a, b, span),
            (CompileValue::Int(a), CompileValue::Float(b)) => {
                Self::fold_float_binary(op, a as f64, b, span)
            }
            (CompileValue::Float(a), CompileValue::Int(b)) => {
                Self::fold_float_binary(op, a, b as f64, span)
            }
            (CompileValue::Param(a), CompileValue::Param(b)) => {
                Self::fold_param_binary(op, &a, &b, span)
            }
            (CompileValue::Param(a), CompileValue::Float(b)) => {
                Self::fold_param_binary(op, &a, &AngleExpr::constant(b), span)
            }
            (CompileValue::Float(a), CompileValue::Param(b)) => {
                Self::fold_param_binary(op, &AngleExpr::constant(a), &b, span)
            }
            (CompileValue::Param(a), CompileValue::Int(b)) => {
                Self::fold_param_binary(op, &a, &AngleExpr::constant(b as f64), span)
            }
            (CompileValue::Int(a), CompileValue::Param(b)) => {
                Self::fold_param_binary(op, &AngleExpr::constant(a as f64), &b, span)
            }
            (CompileValue::Bool(a), CompileValue::Bool(b)) => match op {
                BinaryOp::And => Ok(CompileValue::Bool(a && b)),
                BinaryOp::Or => Ok(CompileValue::Bool(a || b)),
                BinaryOp::Eq => Ok(CompileValue::Bool(a == b)),
                BinaryOp::Neq => Ok(CompileValue::Bool(a != b)),
                _ => Err(LowerError::new("Unsupported binary operator on Bool", span)),
            },
            (CompileValue::String(a), CompileValue::String(b)) => match op {
                BinaryOp::Eq => Ok(CompileValue::Bool(a == b)),
                BinaryOp::Neq => Ok(CompileValue::Bool(a != b)),
                _ => Err(LowerError::new("Unsupported binary operator on String", span)),
            },
            _ => Err(LowerError::new("Unsupported binary operand types", span)),
        }
    }

    /// Evaluates floating-point arithmetic and comparison operators.
    ///
    /// @param op Binary operator.
    /// @param a Left `f64` operand.
    /// @param b Right `f64` operand.
    /// @param span Source span.
    /// @return Folded `CompileValue` or `Err(LowerError)`.
    fn fold_float_binary(
        op: BinaryOp,
        a: f64,
        b: f64,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match op {
            BinaryOp::Add => Ok(CompileValue::Float(a + b)),
            BinaryOp::Sub => Ok(CompileValue::Float(a - b)),
            BinaryOp::Mul => Ok(CompileValue::Float(a * b)),
            BinaryOp::Div => {
                if b == 0.0 {
                    Err(LowerError::new("Floating-point division by zero", span))
                } else {
                    Ok(CompileValue::Float(a / b))
                }
            }
            BinaryOp::Rem => Ok(CompileValue::Float(a % b)),
            BinaryOp::Eq => Ok(CompileValue::Bool((a - b).abs() < 1e-12)),
            BinaryOp::Neq => Ok(CompileValue::Bool((a - b).abs() >= 1e-12)),
            BinaryOp::Lt => Ok(CompileValue::Bool(a < b)),
            BinaryOp::Lte => Ok(CompileValue::Bool(a <= b)),
            BinaryOp::Gt => Ok(CompileValue::Bool(a > b)),
            BinaryOp::Gte => Ok(CompileValue::Bool(a >= b)),
            _ => Err(LowerError::new("Unsupported binary operator on Float", span)),
        }
    }

    /// Evaluates affine linear arithmetic over symbolic `AngleExpr` operands.
    ///
    /// @param op Binary operator (`+`, `-`, `*`, `/`).
    /// @param lhs Left `AngleExpr` operand.
    /// @param rhs Right `AngleExpr` operand.
    /// @param span Source span.
    /// @return Folded `CompileValue::Param` or `Err(LowerError)` on non-linear ops or division by zero.
    fn fold_param_binary(
        op: BinaryOp,
        lhs: &AngleExpr,
        rhs: &AngleExpr,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let expr = match op {
            BinaryOp::Add => lhs.add(rhs),
            BinaryOp::Sub => lhs.sub(rhs),
            BinaryOp::Mul => {
                if let Some(k) = lhs.as_constant() {
                    rhs.scale(k)
                } else if let Some(k) = rhs.as_constant() {
                    lhs.scale(k)
                } else {
                    return Err(LowerError::new(
                        "Non-linear product of symbolic parameters is not supported",
                        span,
                    ));
                }
            }
            BinaryOp::Div => {
                let Some(k) = rhs.as_constant() else {
                    return Err(LowerError::new(
                        "Cannot divide by a symbolic parameter",
                        span,
                    ));
                };
                if k == 0.0 {
                    return Err(LowerError::new(
                        "Division by zero in symbolic angle expression",
                        span,
                    ));
                }
                lhs.scale(1.0 / k)
            }
            _ => {
                return Err(LowerError::new(
                    "Unsupported binary operator on symbolic Param",
                    span,
                ));
            }
        };
        Ok(CompileValue::Param(expr))
    }

    /// Lowers direct calls: qubit constructors, elementary gates, `measure`, and user `circuit`s.
    ///
    /// @param callee Function/gate/circuit name.
    /// @param arguments Call arguments.
    /// @param binding_hint Enclosing `let` name for readout labeling.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_call(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match callee {
            "Qubit" => {
                let q = self.uncompute.allocate_qubit(&mut self.circuit);
                self.uncompute.register_ancilla(q);
                Ok(CompileValue::Qubit(q))
            }
            "QRegister" => {
                let count = self.expect_int(arguments[0].get_value(), "QRegister size", span)?;
                if count <= 0 {
                    return Err(LowerError::new(
                        format!("QRegister size must be positive, got {}", count),
                        span,
                    ));
                }
                let reg = self
                    .uncompute
                    .allocate_register(count as usize, &mut self.circuit);
                self.uncompute.register_ancillas(&reg);
                Ok(CompileValue::QRegister(reg))
            }
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let q = self.expect_qubit(arguments[0].get_value(), span)?;
                let gate = match callee {
                    "h" => Gate::H(q),
                    "x" => Gate::X(q),
                    "y" => Gate::Y(q),
                    "z" => Gate::Z(q),
                    "s" => Gate::S(q),
                    "sdg" => Gate::Sdg(q),
                    "t" => Gate::T(q),
                    _ => Gate::Tdg(q),
                };
                self.emit_gate(gate);
                Ok(CompileValue::Void)
            }
            "rx" | "ry" | "rz" | "phase" => {
                let q = self.expect_qubit(arguments[0].get_value(), span)?;
                let angle = self.expect_angle(arguments[1].get_value(), "angle", span)?;
                self.emit_gate(Self::make_rotation_gate(callee, q, angle));
                Ok(CompileValue::Void)
            }
            "cx" | "cnot" | "cz" | "swap" => {
                let q0 = self.expect_qubit(arguments[0].get_value(), span)?;
                let q1 = self.expect_qubit(arguments[1].get_value(), span)?;
                if q0 == q1 {
                    return Err(LowerError::new(
                        format!("Gate '{}' cannot target {} more than once", callee, q0),
                        span,
                    ));
                }
                let gate = match callee {
                    "cx" | "cnot" => Gate::Cx {
                        control: q0,
                        target: q1,
                    },
                    "cz" => Gate::Cz {
                        control: q0,
                        target: q1,
                    },
                    _ => Gate::Swap(q0, q1),
                };
                self.emit_gate(gate);
                Ok(CompileValue::Void)
            }
            "cphase" => {
                let q0 = self.expect_qubit(arguments[0].get_value(), span)?;
                let q1 = self.expect_qubit(arguments[1].get_value(), span)?;
                if q0 == q1 {
                    return Err(LowerError::new(
                        format!("Gate 'cphase' cannot target {} more than once", q0),
                        span,
                    ));
                }
                let angle = self.expect_angle(arguments[2].get_value(), "angle", span)?;
                self.emit_gate(Self::make_cphase_gate(q0, q1, angle));
                Ok(CompileValue::Void)
            }
            "ccx" | "toffoli" => {
                let c0 = self.expect_qubit(arguments[0].get_value(), span)?;
                let c1 = self.expect_qubit(arguments[1].get_value(), span)?;
                let target = self.expect_qubit(arguments[2].get_value(), span)?;
                self.emit_gate(Gate::Ccx {
                    control_a: c0,
                    control_b: c1,
                    target,
                });
                Ok(CompileValue::Void)
            }
            "measure" => {
                let mut qubits = Vec::new();
                for arg in arguments {
                    match self.lower_expr(arg.get_value(), None)? {
                        CompileValue::Qubit(q) => qubits.push(q),
                        CompileValue::QRegister(reg) => qubits.extend(reg),
                        _ => {
                            return Err(LowerError::new(
                                "measure(...) expects Qubit or QRegister operands",
                                arg.get_span(),
                            ));
                        }
                    }
                }
                self.uncompute
                    .flush_deferred_if_mutated(&qubits, &mut self.circuit);
                self.uncompute.mark_consumed_all(&qubits);
                let name = self.allocate_readout_name(binding_hint, "measurement");
                self.circuit
                    .push_readout(Readout::new(name.clone(), qubits, ReadoutKind::Bitstring));
                Ok(CompileValue::ReadoutRef(name))
            }
            "measureBit" => {
                let q = self.expect_qubit(arguments[0].get_value(), span)?;
                self.uncompute
                    .flush_deferred_if_mutated(&[q], &mut self.circuit);
                let target = self.circuit.allocate_cbit();
                self.circuit.push_op(Op::MeasureBit { qubit: q, target });
                Ok(CompileValue::Bit(target))
            }
            "reset" => {
                let q = self.expect_qubit(arguments[0].get_value(), span)?;
                self.uncompute
                    .flush_deferred_if_mutated(&[q], &mut self.circuit);
                self.circuit.push_op(Op::Reset(q));
                Ok(CompileValue::Void)
            }
            "applyChannel" => {
                let (label, channel) = self.expect_channel(arguments[0].get_value(), span)?;
                let qubits = self.collect_target_qubits(&arguments[1..], span)?;
                self.emit_channel_on_qubits(&label, &channel, &qubits, span)?;
                Ok(CompileValue::Void)
            }
            "measurePovm" => {
                let qubits = self.collect_target_qubits(&arguments[0..1], span)?;
                let (label, povm) = self.expect_povm(arguments[1].get_value(), span)?;
                self.emit_povm_readout(&label, &povm, qubits, binding_hint, span)
            }
            _ => self.inline_user_circuit(callee, arguments, binding_hint, span, true),
        }
    }

    /// Emits a single IR `Gate` into `self.circuit`, flushing any deferred ancillas whose
    /// dependencies are mutated and recording `qfree` producers targeting live local ancillas.
    ///
    /// @param gate Quantum gate instruction to emit.
    fn emit_gate(&mut self, gate: Gate) {
        let mutated = mutated_basis_qubits(&gate);
        if !mutated.is_empty() {
            self.uncompute
                .flush_deferred_if_mutated(&mutated, &mut self.circuit);
        }
        self.uncompute.record_single_gate_producer(&gate);
        self.circuit.push_gate(gate);
    }

    /// Marks any `QubitId`s carried by `val` as consumed in the current uncomputation frame.
    ///
    /// @param val Compile-time value being returned or measured.
    fn mark_value_consumed(&mut self, val: &CompileValue) {
        match val {
            CompileValue::Qubit(q) => self.uncompute.mark_consumed(*q),
            CompileValue::QRegister(qs) => self.uncompute.mark_consumed_all(qs),
            _ => {}
        }
    }

    /// Inlines a user-defined `circuit` body into the flat Core Quantum IR, automatically
    /// uncomputing every unmeasured, unreturned local ancilla upon scope exit.
    ///
    /// @param callee Circuit name.
    /// @param arguments Evaluated call arguments.
    /// @param binding_hint Optional enclosing `let` name to rename the returned readout.
    /// @param span Call span.
    /// @param record_in_caller Whether to record emitted `qfree` gates on caller ancillas.
    /// @return Returned `CompileValue` from the circuit body.
    fn inline_user_circuit(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
        record_in_caller: bool,
    ) -> Result<CompileValue, LowerError> {
        let decl = self
            .circuit_decls
            .get(callee)
            .cloned()
            .ok_or_else(|| LowerError::new(format!("Undefined circuit '{}'", callee), span))?;

        let mut evaluated_args = Vec::with_capacity(arguments.len());
        for arg in arguments {
            evaluated_args.push(self.lower_expr(arg.get_value(), None)?);
        }

        // Identify non-`const` quantum arguments so nested `qfree` calls targeting a caller
        // ancilla can record their full emitted gate slice for outer scope uncomputation.
        let mut mutable_quantum_targets: Vec<Vec<QubitId>> = Vec::new();
        for (param, val) in decl.get_parameters().iter().zip(evaluated_args.iter()) {
            if !param.is_const() {
                match val {
                    CompileValue::Qubit(q) => mutable_quantum_targets.push(vec![*q]),
                    CompileValue::QRegister(qs) => mutable_quantum_targets.push(qs.clone()),
                    _ => {}
                }
            }
        }

        let is_unitary = matches!(decl.get_effect(), CircuitEffect::QFree | CircuitEffect::MFree);
        let is_qfree = decl.get_effect() == CircuitEffect::QFree;
        let start_gate_idx = self.circuit.get_gates().len();
        self.push_scope();
        self.uncompute.push_circuit_frame(is_unitary);
        for (param, val) in decl.get_parameters().iter().zip(evaluated_args.into_iter()) {
            self.define_value(param.get_name().to_string(), val);
        }

        let mut returned = CompileValue::Void;
        for stmt in decl.get_body() {
            if let Some(val) = self.lower_statement(stmt)? {
                returned = val;
                break;
            }
        }
        let exit_outcome = self
            .uncompute
            .pop_circuit_frame_and_uncompute(&mut self.circuit, is_qfree)
            .map_err(|msg| LowerError::new(msg, span))?;
        self.pop_scope();

        if record_in_caller && is_qfree && self.uncompute.is_active() {
            let (recorded_gates, pin_scratch) = match &exit_outcome {
                FrameExitOutcome::EagerlyUncomputed(_) => (
                    self.circuit.get_gates()[start_gate_idx..].to_vec(),
                    true,
                ),
                FrameExitOutcome::DeferredToParent { deferred_targets } => {
                    let filtered: Vec<Gate> = self.circuit.get_gates()[start_gate_idx..]
                        .iter()
                        .filter(|g| !gate_writes_only_deferred(g, deferred_targets))
                        .cloned()
                        .collect();
                    (filtered, false)
                }
            };
            if mutable_quantum_targets.len() == 1 {
                let target_qubits = &mutable_quantum_targets[0];
                if target_qubits
                    .first()
                    .is_some_and(|&q| self.uncompute.owns_live_ancilla(q))
                {
                    self.uncompute.record_qfree_call_producer(
                        target_qubits,
                        recorded_gates,
                        pin_scratch,
                    );
                }
            } else if mutable_quantum_targets.is_empty() {
                match &returned {
                    CompileValue::Qubit(q) => {
                        self.uncompute.register_ancilla(*q);
                        self.uncompute.record_qfree_call_producer(
                            &[*q],
                            recorded_gates,
                            pin_scratch,
                        );
                    }
                    CompileValue::QRegister(qs) => {
                        self.uncompute.register_ancillas(qs);
                        self.uncompute.record_qfree_call_producer(
                            qs,
                            recorded_gates,
                            pin_scratch,
                        );
                    }
                    _ => {}
                }
            }
        }

        // If the caller bound the returned readout (`let bell = bellPair();`), adopt that label.
        if let (Some(target_name), CompileValue::ReadoutRef(old_name)) = (binding_hint, &returned) {
            if self.circuit.rename_last_readout(old_name, target_name) {
                return Ok(CompileValue::ReadoutRef(target_name.to_string()));
            }
        }

        Ok(returned)
    }

    /// Lowers an `adjoint circuitName(args...)` invocation by emitting the exact reversed
    /// adjoint of all IR gates produced by `circuitName`.
    ///
    /// @param callee Unitary (`mfree` or `qfree`) circuit identifier.
    /// @param arguments Call arguments.
    /// @param span Call span.
    /// @return `CompileValue::Void` or `Err(LowerError)`.
    fn inline_adjoint_circuit(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let decl = self
            .circuit_decls
            .get(callee)
            .cloned()
            .ok_or_else(|| LowerError::new(format!("Undefined circuit '{}'", callee), span))?;

        let mut mutable_quantum_targets: Vec<Vec<QubitId>> = Vec::new();
        for (param, arg) in decl.get_parameters().iter().zip(arguments.iter()) {
            if !param.is_const() {
                if let Ok(val) = self.lower_expr(arg.get_value(), None) {
                    match val {
                        CompileValue::Qubit(q) => mutable_quantum_targets.push(vec![q]),
                        CompileValue::QRegister(qs) => mutable_quantum_targets.push(qs),
                        _ => {}
                    }
                }
            }
        }

        let start_op_idx = self.circuit.get_ops().len();
        let _ = self.inline_user_circuit(callee, arguments, None, span, false)?;
        let forward_ops = self.circuit.drain_ops_from(start_op_idx);

        let mut forward_gates = Vec::with_capacity(forward_ops.len());
        for op in forward_ops {
            match op {
                Op::Gate(g) => forward_gates.push(g),
                _ => {
                    return Err(LowerError::new(
                        format!(
                            "Cannot construct adjoint of circuit '{}': contains non-unitary dynamic instruction",
                            callee
                        ),
                        span,
                    ));
                }
            }
        }

        let mut adjoint_gates = Vec::with_capacity(forward_gates.len());
        for gate in forward_gates.iter().rev() {
            let adj = gate.adjoint().ok_or_else(|| {
                LowerError::new(
                    format!(
                        "Cannot construct adjoint of circuit '{}': contains non-unitary instruction",
                        callee
                    ),
                    span,
                )
            })?;
            adjoint_gates.push(adj);
        }

        for gate in &adjoint_gates {
            self.circuit.push_gate(gate.clone());
        }

        if decl.get_effect() == CircuitEffect::QFree
            && self.uncompute.is_active()
            && mutable_quantum_targets.len() == 1
        {
            let target_qubits = &mutable_quantum_targets[0];
            if target_qubits
                .first()
                .is_some_and(|&q| self.uncompute.owns_live_ancilla(q))
            {
                self.uncompute
                    .record_qfree_call_producer(target_qubits, adjoint_gates, true);
            }
        }

        Ok(CompileValue::Void)
    }

    /// Lowers dot-operator method calls on `Graph`, `Array`, and `QRegister`.
    ///
    /// @param receiver Receiver expression before `.`.
    /// @param method Method identifier.
    /// @param arguments Positional or named arguments.
    /// @param binding_hint Optional enclosing `let` variable name.
    /// @param span Method call span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let recv_val = self.lower_expr(receiver, None)?;
        match recv_val {
            CompileValue::GraphNamespace => self.lower_graph_constructor(method, arguments, span),
            CompileValue::Graph(graph) => {
                self.lower_graph_method(&graph, method, arguments, binding_hint, span)
            }
            CompileValue::HypergraphNamespace => {
                self.lower_hypergraph_constructor(method, arguments, span)
            }
            CompileValue::Hypergraph(hg) => {
                self.lower_hypergraph_method(&hg, method, arguments, binding_hint, span)
            }
            CompileValue::InitNamespace => self.lower_init_constructor(method, arguments, span),
            CompileValue::DensityMatrixNamespace => {
                self.lower_density_matrix_constructor(method, arguments, span)
            }
            CompileValue::DensityMatrix(rho) => {
                self.lower_density_matrix_method(&rho, method, arguments, binding_hint, span)
            }
            CompileValue::ChannelNamespace => {
                self.lower_channel_constructor(method, arguments, span)
            }
            CompileValue::Channel { label, channel } => {
                self.lower_channel_method(&label, &channel, method, arguments, span)
            }
            CompileValue::PovmNamespace => self.lower_povm_constructor(method, arguments, span),
            CompileValue::Povm { label, povm } => {
                self.lower_povm_method(&label, &povm, method, arguments, binding_hint, span)
            }
            CompileValue::Qubit(qubit) => {
                self.lower_qubit_method(qubit, method, arguments, binding_hint, span)
            }
            CompileValue::Array(items) => {
                self.lower_array_method(&items, method, arguments, binding_hint, span)
            }
            CompileValue::ParamArray(items) => match method {
                "length" | "size" => Ok(CompileValue::Int(items.len() as i64)),
                _ => Err(LowerError::new(
                    format!("Unknown parameter array method '{}'", method),
                    span,
                )),
            },
            CompileValue::QRegister(reg) => {
                self.lower_register_method(&reg, method, arguments, binding_hint, span)
            }
            _ => Err(LowerError::new(
                format!("Unsupported receiver for method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers `Graph.complete`, `Graph.cycle`, `Graph.hypercube`, and `Graph.fromEdges`.
    ///
    /// @param method Static factory method name.
    /// @param arguments Constructor arguments.
    /// @param span Source span.
    /// @return `CompileValue::Graph` or `Err(LowerError)`.
    fn lower_graph_constructor(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let graph = match method {
            "complete" => {
                let n = self.expect_usize(arguments[0].get_value(), "vertex count", span)?;
                Graph::complete(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "cycle" => {
                let n = self.expect_usize(arguments[0].get_value(), "vertex count", span)?;
                Graph::cycle(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "hypercube" => {
                let dim = self.expect_usize(arguments[0].get_value(), "dimension", span)?;
                Graph::hypercube(dim).map_err(|msg| LowerError::new(msg, span))?
            }
            "brickwork" => {
                let rows = self.expect_usize(arguments[0].get_value(), "brickwork rows", span)?;
                let cols = self.expect_usize(arguments[1].get_value(), "brickwork cols", span)?;
                Graph::brickwork(rows, cols).map_err(|msg| LowerError::new(msg, span))?
            }
            "productState" => {
                let n = self.expect_usize(arguments[0].get_value(), "vertex count", span)?;
                Graph::product_state(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "lattice2d" => {
                let n = self.expect_usize(arguments[0].get_value(), "lattice vertex count", span)?;
                Graph::lattice_2d(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "erdosRenyi" => {
                let resolved = self.resolve_args(arguments, &["n", "avgDegree", "seed"], span)?;
                let n = Self::extract_usize(resolved[0].clone().unwrap(), "n", span)?;
                let avg_deg = Self::extract_float(resolved[1].clone().unwrap(), "avgDegree", span)?;
                let seed = match &resolved[2] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                Graph::erdos_renyi(n, avg_deg, seed).map_err(|msg| LowerError::new(msg, span))?
            }
            "fromEdges" => {
                let n = self.expect_usize(arguments[0].get_value(), "vertex count", span)?;
                let raw_edges = self.lower_expr(arguments[1].get_value(), None)?;
                let edges = Self::extract_edge_pairs(raw_edges, span)?;
                Graph::from_edges(n, &edges).map_err(|msg| LowerError::new(msg, span))?
            }
            _ => {
                return Err(LowerError::new(
                    format!("Unknown Graph constructor '{}'", method),
                    span,
                ));
            }
        };
        Ok(CompileValue::Graph(graph))
    }

    /// Lowers `graph.quantumWalk(...)` and `graph.continuousQuantumWalk(...)`.
    ///
    /// @param graph Evaluated `Graph` value.
    /// @param method Walk method name.
    /// @param arguments Positional or named arguments.
    /// @param binding_hint Enclosing `let` name.
    /// @param span Source span.
    /// @return `CompileValue::ReadoutRef` or `Err(LowerError)`.
    fn lower_graph_method(
        &mut self,
        graph: &Graph,
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "quantumWalk" => {
                let resolved = self.resolve_args(arguments, &["marked", "steps"], span)?;
                let marked = Self::extract_usize_vec(resolved[0].clone().unwrap(), "marked", span)?;
                let steps = Self::extract_usize(resolved[1].clone().unwrap(), "steps", span)?;
                let name = self.allocate_readout_name(binding_hint, "quantum_walk");
                synthesize_discrete_quantum_walk(&mut self.circuit, graph, &marked, steps, &name)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::ReadoutRef(name))
            }
            "continuousQuantumWalk" => {
                let resolved = self.resolve_args(arguments, &["marked", "time", "gamma"], span)?;
                let marked = Self::extract_usize_vec(resolved[0].clone().unwrap(), "marked", span)?;
                let time = Self::extract_float(resolved[1].clone().unwrap(), "time", span)?;
                let gamma = match &resolved[2] {
                    Some(val) => Some(Self::extract_float(val.clone(), "gamma", span)?),
                    None => None,
                };
                let name = self.allocate_readout_name(binding_hint, "continuous_quantum_walk");
                synthesize_continuous_quantum_walk(
                    &mut self.circuit,
                    graph,
                    &marked,
                    time,
                    gamma,
                    &name,
                )
                .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::ReadoutRef(name))
            }
            "toGraphState" => {
                let reg = emit_graph_state_into(&mut self.circuit, graph);
                Ok(CompileValue::QRegister(reg))
            }
            "maxCutAdiabatic" => {
                let resolved = self.resolve_args(arguments, &["time", "steps"], span)?;
                let time = Self::extract_float(resolved[0].clone().unwrap(), "time", span)?;
                let steps = Self::extract_usize(resolved[1].clone().unwrap(), "steps", span)?;
                let name = self.allocate_readout_name(binding_hint, "maxcut_adiabatic");
                synthesize_adiabatic_maxcut(&mut self.circuit, graph, time, steps, &name)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::ReadoutRef(name))
            }
            "numVertices" => Ok(CompileValue::Int(graph.get_num_vertices() as i64)),
            "numEdges" => Ok(CompileValue::Int(graph.get_num_edges() as i64)),
            "toHypergraph" => Ok(CompileValue::Hypergraph(Hypergraph::from_graph(graph))),
            "iqp" => {
                let hg = Hypergraph::from_graph(graph);
                self.lower_hypergraph_method(&hg, "iqp", arguments, binding_hint, span)
            }
            "toIqpState" => {
                let hg = Hypergraph::from_graph(graph);
                self.lower_hypergraph_method(&hg, "toIqpState", arguments, binding_hint, span)
            }
            _ => Err(LowerError::new(
                format!("Unknown Graph method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers static `Hypergraph.*` connectivity family constructors.
    ///
    /// @param method Static factory name.
    /// @param arguments Constructor arguments.
    /// @param span Source span.
    /// @return `CompileValue::Hypergraph` or `Err(LowerError)`.
    fn lower_hypergraph_constructor(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let hg = match method {
            "productState" => {
                let n = self.expect_usize(arguments[0].get_value(), "qubit count", span)?;
                Hypergraph::product_state(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "lattice2d" => {
                let n = self.expect_usize(arguments[0].get_value(), "lattice qubit count", span)?;
                Hypergraph::lattice_2d(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "complete" => {
                let n = self.expect_usize(arguments[0].get_value(), "qubit count", span)?;
                Hypergraph::complete_graph(n).map_err(|msg| LowerError::new(msg, span))?
            }
            "erdosRenyi" => {
                let resolved = self.resolve_args(arguments, &["n", "avgDegree", "seed"], span)?;
                let n = Self::extract_usize(resolved[0].clone().unwrap(), "n", span)?;
                let avg_deg = Self::extract_float(resolved[1].clone().unwrap(), "avgDegree", span)?;
                let seed = match &resolved[2] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                Hypergraph::erdos_renyi(n, avg_deg, seed)
                    .map_err(|msg| LowerError::new(msg, span))?
            }
            "fromGraph" => {
                let val = self.lower_expr(arguments[0].get_value(), None)?;
                let CompileValue::Graph(graph) = val else {
                    return Err(LowerError::new("Expected Graph for Hypergraph.fromGraph", span));
                };
                Hypergraph::from_graph(&graph)
            }
            "fromGenerators" => {
                let n = self.expect_usize(arguments[0].get_value(), "qubit count", span)?;
                let raw_rows = self.lower_expr(arguments[1].get_value(), None)?;
                let rows = Self::extract_usize_rows(raw_rows, "generators", span)?;
                Hypergraph::from_generators(n, &rows, "custom")
                    .map_err(|msg| LowerError::new(msg, span))?
            }
            "boundedDegree" => {
                let resolved = self.resolve_args(
                    arguments,
                    &["n", "m", "maxWeight", "maxDegree", "seed"],
                    span,
                )?;
                let n = Self::extract_usize(resolved[0].clone().unwrap(), "n", span)?;
                let m = Self::extract_usize(resolved[1].clone().unwrap(), "m", span)?;
                let max_w = Self::extract_usize(resolved[2].clone().unwrap(), "maxWeight", span)?;
                let max_d = Self::extract_usize(resolved[3].clone().unwrap(), "maxDegree", span)?;
                let seed = match &resolved[4] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                Hypergraph::bounded_degree(n, m, max_w, max_d, seed)
                    .map_err(|msg| LowerError::new(msg, span))?
            }
            "dense" => {
                let resolved =
                    self.resolve_args(arguments, &["n", "m", "expectedWeight", "seed"], span)?;
                let n = Self::extract_usize(resolved[0].clone().unwrap(), "n", span)?;
                let m = Self::extract_usize(resolved[1].clone().unwrap(), "m", span)?;
                let exp_w =
                    Self::extract_float(resolved[2].clone().unwrap(), "expectedWeight", span)?;
                let seed = match &resolved[3] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                Hypergraph::dense(n, m, exp_w, seed).map_err(|msg| LowerError::new(msg, span))?
            }
            "community" => {
                let resolved = self.resolve_args(
                    arguments,
                    &["n", "m", "numBlocks", "pIntra", "pInter", "seed"],
                    span,
                )?;
                let n = Self::extract_usize(resolved[0].clone().unwrap(), "n", span)?;
                let m = Self::extract_usize(resolved[1].clone().unwrap(), "m", span)?;
                let blocks = Self::extract_usize(resolved[2].clone().unwrap(), "numBlocks", span)?;
                let p_in = Self::extract_float(resolved[3].clone().unwrap(), "pIntra", span)?;
                let p_out = Self::extract_float(resolved[4].clone().unwrap(), "pInter", span)?;
                let seed = match &resolved[5] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                Hypergraph::community(n, m, blocks, p_in, p_out, seed)
                    .map_err(|msg| LowerError::new(msg, span))?
            }
            "symmetric" => {
                let resolved =
                    self.resolve_args(arguments, &["n", "m", "parity", "seed"], span)?;
                let n = Self::extract_usize(resolved[0].clone().unwrap(), "n", span)?;
                let m = Self::extract_usize(resolved[1].clone().unwrap(), "m", span)?;
                let parity = match resolved[2].clone().unwrap() {
                    CompileValue::String(s) => s,
                    _ => return Err(LowerError::new("Expected String for parity", span)),
                };
                let seed = match &resolved[3] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                Hypergraph::symmetric(n, m, &parity, seed)
                    .map_err(|msg| LowerError::new(msg, span))?
            }
            _ => {
                return Err(LowerError::new(
                    format!("Unknown Hypergraph constructor '{}'", method),
                    span,
                ));
            }
        };
        Ok(CompileValue::Hypergraph(hg))
    }

    /// Lowers instance methods on `Hypergraph` (`numQubits`, `numGenerators`, `iqp`, `toIqpState`, `expectation`).
    ///
    /// @param hg Receiver `Hypergraph`.
    /// @param method Method name.
    /// @param arguments Method arguments.
    /// @param binding_hint Optional enclosing `let` name.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_hypergraph_method(
        &mut self,
        hg: &Hypergraph,
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "numQubits" => Ok(CompileValue::Int(hg.get_num_qubits() as i64)),
            "numGenerators" => Ok(CompileValue::Int(hg.get_num_generators() as i64)),
            "toIqpState" => {
                let resolved = self.resolve_args(arguments, &["init"], span)?;
                let init = Self::extract_init(resolved[0].clone().unwrap(), span)?;
                let theta = init
                    .sample_theta(hg)
                    .map_err(|msg| LowerError::new(msg, span))?;
                let qubits = self.circuit.allocate_register(hg.get_num_qubits());
                emit_iqp_into(&mut self.circuit, &qubits, hg, &theta)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::QRegister(qubits))
            }
            "iqp" => {
                let resolved = self.resolve_args(arguments, &["init"], span)?;
                let init = Self::extract_init(resolved[0].clone().unwrap(), span)?;
                let theta = init
                    .sample_theta(hg)
                    .map_err(|msg| LowerError::new(msg, span))?;
                let qubits = self.circuit.allocate_register(hg.get_num_qubits());
                emit_iqp_into(&mut self.circuit, &qubits, hg, &theta)
                    .map_err(|msg| LowerError::new(msg, span))?;
                let name = self.allocate_readout_name(binding_hint, "iqp");
                self.circuit
                    .push_readout(Readout::new(name.clone(), qubits, ReadoutKind::Bitstring));
                Ok(CompileValue::ReadoutRef(name))
            }
            "expectation" => {
                let resolved =
                    self.resolve_args(arguments, &["init", "zWord", "samples", "seed"], span)?;
                let init = Self::extract_init(resolved[0].clone().unwrap(), span)?;
                let z_word = Self::extract_usize_vec(resolved[1].clone().unwrap(), "zWord", span)?;
                let num_samples = match &resolved[2] {
                    Some(v) => Self::extract_usize(v.clone(), "samples", span)?,
                    None => 2048,
                };
                let seed = match &resolved[3] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                let theta = init
                    .sample_theta(hg)
                    .map_err(|msg| LowerError::new(msg, span))?;
                let est = iqp_expectation_mc(hg, &theta, &z_word, num_samples, seed)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(est.get_value()))
            }
            _ => Err(LowerError::new(
                format!("Unknown Hypergraph method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers static `Init.*` parameter initialization factories.
    ///
    /// @param method Factory method name.
    /// @param arguments Factory arguments.
    /// @param span Source span.
    /// @return `CompileValue::Init` or `Err(LowerError)`.
    fn lower_init_constructor(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let init = match method {
            "uniform" => {
                let resolved = self.resolve_args(arguments, &["low", "high", "seed"], span)?;
                let low = match &resolved[0] {
                    Some(v) => Self::extract_float(v.clone(), "low", span)?,
                    None => -PI,
                };
                let high = match &resolved[1] {
                    Some(v) => Self::extract_float(v.clone(), "high", span)?,
                    None => PI,
                };
                let seed = match &resolved[2] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                InitScheme::uniform(low, high, seed).map_err(|msg| LowerError::new(msg, span))?
            }
            "smallAngle" => {
                let resolved = self.resolve_args(arguments, &["std", "seed"], span)?;
                let std = Self::extract_float(resolved[0].clone().unwrap(), "std", span)?;
                let seed = match &resolved[1] {
                    Some(v) => Self::extract_u64(v.clone(), "seed", span)?,
                    None => default_iqp_seed(),
                };
                InitScheme::small_angle(std, seed).map_err(|msg| LowerError::new(msg, span))?
            }
            "dataDependent" => {
                let resolved = self.resolve_args(arguments, &["samples", "scale"], span)?;
                let raw_rows =
                    Self::extract_usize_rows(resolved[0].clone().unwrap(), "samples", span)?;
                let mut byte_rows = Vec::with_capacity(raw_rows.len());
                for row in raw_rows {
                    let mut bits = Vec::with_capacity(row.len());
                    for val in row {
                        if val > 1 {
                            return Err(LowerError::new(
                                format!("Init.dataDependent expects binary 0/1 samples, got {}", val),
                                span,
                            ));
                        }
                        bits.push(val as u8);
                    }
                    byte_rows.push(bits);
                }
                let scale = match &resolved[1] {
                    Some(v) => Self::extract_float(v.clone(), "scale", span)?,
                    None => 0.1,
                };
                InitScheme::data_dependent(byte_rows, scale)
                    .map_err(|msg| LowerError::new(msg, span))?
            }
            "zeros" => InitScheme::Zeros,
            "constant" => {
                let val = self.expect_float(arguments[0].get_value(), "constant value", span)?;
                InitScheme::Constant(val)
            }
            "fromValues" => {
                let raw = self.lower_expr(arguments[0].get_value(), None)?;
                let vals = Self::extract_float_vec(raw, "parameter values", span)?;
                InitScheme::explicit(vals).map_err(|msg| LowerError::new(msg, span))?
            }
            _ => {
                return Err(LowerError::new(
                    format!("Unknown Init constructor '{}'", method),
                    span,
                ));
            }
        };
        Ok(CompileValue::Init(init))
    }

    /// Lowers `array.quantumSearch(...)` and `array.length()`.
    ///
    /// @param items Evaluated array items.
    /// @param method Array method name.
    /// @param arguments Positional or named arguments.
    /// @param binding_hint Enclosing `let` name.
    /// @param span Source span.
    /// @return `CompileValue::ReadoutRef` or `CompileValue::Int`.
    fn lower_array_method(
        &mut self,
        items: &[CompileValue],
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "quantumSearch" => {
                let resolved = self.resolve_args(arguments, &["marked", "iterations"], span)?;
                let marked = Self::extract_usize_vec(resolved[0].clone().unwrap(), "marked", span)?;
                let iterations = match &resolved[1] {
                    Some(val) => Some(Self::extract_usize(val.clone(), "iterations", span)?),
                    None => None,
                };
                let name = self.allocate_readout_name(binding_hint, "quantum_search");
                synthesize_grover_search(
                    &mut self.circuit,
                    items.len(),
                    &marked,
                    iterations,
                    &name,
                )
                .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::ReadoutRef(name))
            }
            "length" | "size" => Ok(CompileValue::Int(items.len() as i64)),
            _ => Err(LowerError::new(
                format!("Unknown Array method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers `QRegister` dot-operator gates, QFT, inverse QFT, QPE, and `measureAll`.
    ///
    /// @param reg Register's allocated `QubitId`s.
    /// @param method Method name.
    /// @param arguments Method arguments.
    /// @param binding_hint Enclosing `let` name.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_register_method(
        &mut self,
        reg: &[QubitId],
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "size" | "length" => Ok(CompileValue::Int(reg.len() as i64)),
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let idx = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let q = reg[idx];
                let gate = match method {
                    "h" => Gate::H(q),
                    "x" => Gate::X(q),
                    "y" => Gate::Y(q),
                    "z" => Gate::Z(q),
                    "s" => Gate::S(q),
                    "sdg" => Gate::Sdg(q),
                    "t" => Gate::T(q),
                    _ => Gate::Tdg(q),
                };
                self.emit_gate(gate);
                Ok(CompileValue::Void)
            }
            "rx" | "ry" | "rz" | "phase" => {
                let idx = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let angle = self.expect_angle(arguments[1].get_value(), "angle", span)?;
                let q = reg[idx];
                self.emit_gate(Self::make_rotation_gate(method, q, angle));
                Ok(CompileValue::Void)
            }
            "cphase" => {
                let i0 = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let i1 = self.expect_register_index(arguments[1].get_value(), reg.len(), span)?;
                if i0 == i1 {
                    return Err(LowerError::new(
                        format!("Register gate 'cphase' cannot use index {} twice", i0),
                        span,
                    ));
                }
                let angle = self.expect_angle(arguments[2].get_value(), "angle", span)?;
                self.emit_gate(Self::make_cphase_gate(reg[i0], reg[i1], angle));
                Ok(CompileValue::Void)
            }
            "cx" | "cnot" | "cz" | "swap" => {
                let i0 = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let i1 = self.expect_register_index(arguments[1].get_value(), reg.len(), span)?;
                if i0 == i1 {
                    return Err(LowerError::new(
                        format!("Register gate '{}' cannot use index {} twice", method, i0),
                        span,
                    ));
                }
                let gate = match method {
                    "cx" | "cnot" => Gate::Cx {
                        control: reg[i0],
                        target: reg[i1],
                    },
                    "cz" => Gate::Cz {
                        control: reg[i0],
                        target: reg[i1],
                    },
                    _ => Gate::Swap(reg[i0], reg[i1]),
                };
                self.emit_gate(gate);
                Ok(CompileValue::Void)
            }
            "qft" => {
                emit_qft(&mut self.circuit, reg);
                Ok(CompileValue::Void)
            }
            "inverseQft" => {
                emit_inverse_qft(&mut self.circuit, reg);
                Ok(CompileValue::Void)
            }
            "qpe" => {
                let resolved = self.resolve_args(arguments, &["phase"], span)?;
                let phase = Self::extract_float(resolved[0].clone().unwrap(), "phase", span)?;
                self.uncompute.mark_consumed_all(reg);
                let name = self.allocate_readout_name(binding_hint, "phase_estimation");
                synthesize_qpe(&mut self.circuit, reg, phase, &name);
                Ok(CompileValue::ReadoutRef(name))
            }
            "bernsteinVazirani" => {
                let resolved = self.resolve_args(arguments, &["secret", "mode"], span)?;
                let secret = Self::extract_usize(resolved[0].clone().unwrap(), "secret", span)?;
                let mode = match &resolved[1] {
                    Some(CompileValue::String(label)) if label == "bit" => {
                        OracleMode::BitOracleKickback
                    }
                    Some(CompileValue::String(label)) if label == "phase" => {
                        OracleMode::PhaseOracle
                    }
                    Some(CompileValue::String(other)) => {
                        return Err(LowerError::new(
                            format!("Unknown Bernstein-Vazirani mode '{}', expected 'phase' or 'bit'", other),
                            span,
                        ));
                    }
                    _ => OracleMode::PhaseOracle,
                };
                self.uncompute.mark_consumed_all(reg);
                let name = self.allocate_readout_name(binding_hint, "bernstein_vazirani");
                synthesize_bernstein_vazirani(&mut self.circuit, reg, secret, mode, &name)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::ReadoutRef(name))
            }
            "measureAll" => {
                self.uncompute
                    .flush_deferred_if_mutated(reg, &mut self.circuit);
                self.uncompute.mark_consumed_all(reg);
                let name = self.allocate_readout_name(binding_hint, "register_measurement");
                self.circuit.push_readout(Readout::new(
                    name.clone(),
                    reg.to_vec(),
                    ReadoutKind::Bitstring,
                ));
                Ok(CompileValue::ReadoutRef(name))
            }
            "apply" => {
                let (label, channel) = self.expect_channel(arguments[0].get_value(), span)?;
                self.emit_channel_on_qubits(&label, &channel, reg, span)?;
                Ok(CompileValue::Void)
            }
            "applyChannel" => {
                let (label, channel) = self.expect_channel(arguments[0].get_value(), span)?;
                let idx = self.expect_register_index(arguments[1].get_value(), reg.len(), span)?;
                self.emit_channel_on_qubits(&label, &channel, &[reg[idx]], span)?;
                Ok(CompileValue::Void)
            }
            "applyChannelAll" => {
                let (label, channel) = self.expect_channel(arguments[0].get_value(), span)?;
                for &q in reg {
                    self.emit_channel_on_qubits(&label, &channel, &[q], span)?;
                }
                Ok(CompileValue::Void)
            }
            "measurePovm" => {
                let (label, povm) = self.expect_povm(arguments[0].get_value(), span)?;
                self.emit_povm_readout(&label, &povm, reg.to_vec(), binding_hint, span)
            }
            "measureBit" => {
                let idx = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let target = self.circuit.allocate_cbit();
                self.circuit.push_op(Op::MeasureBit {
                    qubit: reg[idx],
                    target,
                });
                Ok(CompileValue::Bit(target))
            }
            "reset" => {
                let idx = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                self.circuit.push_op(Op::Reset(reg[idx]));
                Ok(CompileValue::Void)
            }
            _ => Err(LowerError::new(
                format!("Unknown QRegister method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers dot-operator methods on a single physical `Qubit` (`apply`, `measure`, `measurePovm`).
    ///
    /// @param qubit Target `QubitId`.
    /// @param method Method identifier.
    /// @param arguments Method arguments.
    /// @param binding_hint Optional enclosing `let` name.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_qubit_method(
        &mut self,
        qubit: QubitId,
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let gate = match method {
                    "h" => Gate::H(qubit),
                    "x" => Gate::X(qubit),
                    "y" => Gate::Y(qubit),
                    "z" => Gate::Z(qubit),
                    "s" => Gate::S(qubit),
                    "sdg" => Gate::Sdg(qubit),
                    "t" => Gate::T(qubit),
                    _ => Gate::Tdg(qubit),
                };
                self.emit_gate(gate);
                Ok(CompileValue::Void)
            }
            "rx" | "ry" | "rz" | "phase" => {
                let angle = self.expect_angle(arguments[0].get_value(), "angle", span)?;
                self.emit_gate(Self::make_rotation_gate(method, qubit, angle));
                Ok(CompileValue::Void)
            }
            "cx" | "cnot" | "cz" | "swap" => {
                let other = self.expect_qubit(arguments[0].get_value(), span)?;
                if qubit == other {
                    return Err(LowerError::new(
                        format!("Qubit.{} cannot target {} more than once", method, qubit),
                        span,
                    ));
                }
                let gate = match method {
                    "cx" | "cnot" => Gate::Cx {
                        control: qubit,
                        target: other,
                    },
                    "cz" => Gate::Cz {
                        control: qubit,
                        target: other,
                    },
                    _ => Gate::Swap(qubit, other),
                };
                self.emit_gate(gate);
                Ok(CompileValue::Void)
            }
            "cphase" => {
                let other = self.expect_qubit(arguments[0].get_value(), span)?;
                if qubit == other {
                    return Err(LowerError::new(
                        format!("Qubit.cphase cannot target {} more than once", qubit),
                        span,
                    ));
                }
                let angle = self.expect_angle(arguments[1].get_value(), "angle", span)?;
                self.emit_gate(Self::make_cphase_gate(qubit, other, angle));
                Ok(CompileValue::Void)
            }
            "ccx" | "toffoli" => {
                let c1 = self.expect_qubit(arguments[0].get_value(), span)?;
                let target = self.expect_qubit(arguments[1].get_value(), span)?;
                if qubit == c1 || qubit == target || c1 == target {
                    return Err(LowerError::new(
                        format!("Qubit.{} requires three distinct qubits", method),
                        span,
                    ));
                }
                self.emit_gate(Gate::Ccx {
                    control_a: qubit,
                    control_b: c1,
                    target,
                });
                Ok(CompileValue::Void)
            }
            "apply" => {
                let (label, channel) = self.expect_channel(arguments[0].get_value(), span)?;
                self.emit_channel_on_qubits(&label, &channel, &[qubit], span)?;
                Ok(CompileValue::Void)
            }
            "measure" => {
                self.uncompute
                    .flush_deferred_if_mutated(&[qubit], &mut self.circuit);
                self.uncompute.mark_consumed(qubit);
                let name = self.allocate_readout_name(binding_hint, "qubit_measurement");
                self.circuit.push_readout(Readout::new(
                    name.clone(),
                    vec![qubit],
                    ReadoutKind::Bitstring,
                ));
                Ok(CompileValue::ReadoutRef(name))
            }
            "measureBit" => {
                self.uncompute
                    .flush_deferred_if_mutated(&[qubit], &mut self.circuit);
                let target = self.circuit.allocate_cbit();
                self.circuit.push_op(Op::MeasureBit { qubit, target });
                Ok(CompileValue::Bit(target))
            }
            "reset" => {
                self.uncompute
                    .flush_deferred_if_mutated(&[qubit], &mut self.circuit);
                self.circuit.push_op(Op::Reset(qubit));
                Ok(CompileValue::Void)
            }
            "measurePovm" => {
                let (label, povm) = self.expect_povm(arguments[0].get_value(), span)?;
                self.emit_povm_readout(&label, &povm, vec![qubit], binding_hint, span)
            }
            _ => Err(LowerError::new(
                format!("Unknown Qubit method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers static `DensityMatrix.*` factory constructors.
    ///
    /// @param method Factory method name.
    /// @param arguments Constructor arguments.
    /// @param span Source span.
    /// @return `CompileValue::DensityMatrix` or `Err(LowerError)`.
    fn lower_density_matrix_constructor(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let state = match method {
            "basis" => {
                let dim = self.expect_usize(arguments[0].get_value(), "dimension", span)?;
                let idx = self.expect_usize(arguments[1].get_value(), "basis index", span)?;
                DensityMatrix::basis(dim, idx).map_err(|msg| LowerError::new(msg, span))?
            }
            "plus" => DensityMatrix::plus(),
            "minus" => DensityMatrix::minus(),
            "maximallyMixed" => {
                let dim = self.expect_usize(arguments[0].get_value(), "dimension", span)?;
                DensityMatrix::maximally_mixed(dim).map_err(|msg| LowerError::new(msg, span))?
            }
            "bellPhiPlus" => DensityMatrix::bell_phi_plus(),
            "bellPsiMinus" => DensityMatrix::bell_psi_minus(),
            "werner" => {
                let vis = self.expect_float(arguments[0].get_value(), "visibility", span)?;
                DensityMatrix::werner(vis).map_err(|msg| LowerError::new(msg, span))?
            }
            "mix" => {
                let raw_weights = self.lower_expr(arguments[0].get_value(), None)?;
                let weights = Self::extract_float_vec(raw_weights, "mixture weights", span)?;
                let raw_states = self.lower_expr(arguments[1].get_value(), None)?;
                let states = Self::extract_density_matrix_vec(raw_states, span)?;
                if weights.len() != states.len() {
                    return Err(LowerError::new(
                        format!(
                            "DensityMatrix.mix weight count ({}) must match state count ({})",
                            weights.len(),
                            states.len()
                        ),
                        span,
                    ));
                }
                let ensemble: Vec<(f64, DensityMatrix)> =
                    weights.into_iter().zip(states.into_iter()).collect();
                DensityMatrix::mixture(&ensemble).map_err(|msg| LowerError::new(msg, span))?
            }
            "fromKet" => {
                let raw = self.lower_expr(arguments[0].get_value(), None)?;
                let amps = Self::extract_float_vec(raw, "ket amplitudes", span)?;
                let ket: Vec<Complex> = amps.into_iter().map(|x| Complex::new(x, 0.0)).collect();
                DensityMatrix::from_ket(&ket).map_err(|msg| LowerError::new(msg, span))?
            }
            "fromMatrix" => {
                let raw = self.lower_expr(arguments[0].get_value(), None)?;
                let mat = Self::extract_real_matrix(raw, "DensityMatrix", span)?;
                DensityMatrix::new(mat).map_err(|msg| LowerError::new(msg, span))?
            }
            "fromComplexMatrix" => {
                let raw_re = self.lower_expr(arguments[0].get_value(), None)?;
                let raw_im = self.lower_expr(arguments[1].get_value(), None)?;
                let mat = Self::extract_complex_matrix(raw_re, raw_im, "DensityMatrix", span)?;
                DensityMatrix::new(mat).map_err(|msg| LowerError::new(msg, span))?
            }
            _ => {
                return Err(LowerError::new(
                    format!("Unknown DensityMatrix constructor '{}'", method),
                    span,
                ));
            }
        };
        Ok(CompileValue::DensityMatrix(state))
    }

    /// Lowers instance methods on `DensityMatrix`.
    ///
    /// @param rho Receiver `DensityMatrix`.
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param binding_hint Optional enclosing `let` name.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_density_matrix_method(
        &mut self,
        rho: &DensityMatrix,
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "apply" => {
                let (_, channel) = self.expect_channel(arguments[0].get_value(), span)?;
                let out = channel
                    .apply(rho)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(out))
            }
            "tensor" => {
                let other = self.expect_density_matrix(arguments[0].get_value(), span)?;
                Ok(CompileValue::DensityMatrix(rho.tensor(&other)))
            }
            "partialTraceA" => {
                let da = self.expect_usize(arguments[0].get_value(), "dimA", span)?;
                let db = self.expect_usize(arguments[1].get_value(), "dimB", span)?;
                let out = rho
                    .partial_trace_a(da, db)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(out))
            }
            "partialTraceB" => {
                let da = self.expect_usize(arguments[0].get_value(), "dimA", span)?;
                let db = self.expect_usize(arguments[1].get_value(), "dimB", span)?;
                let out = rho
                    .partial_trace_b(da, db)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(out))
            }
            "purify" => {
                let (ket, _) = rho.purify().map_err(|msg| LowerError::new(msg, span))?;
                let pure = DensityMatrix::from_ket(&ket)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(pure))
            }
            "purity" => Ok(CompileValue::Float(rho.purity())),
            "entropy" => {
                let s = rho
                    .von_neumann_entropy()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(s))
            }
            "traceDistance" => {
                let other = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let td = rho
                    .trace_distance(&other)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(td))
            }
            "fidelity" => {
                let other = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let fid = rho
                    .fidelity(&other)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(fid))
            }
            "isPpt" => {
                let da = self.expect_usize(arguments[0].get_value(), "dimA", span)?;
                let db = self.expect_usize(arguments[1].get_value(), "dimB", span)?;
                let ppt = rho
                    .is_ppt(da, db)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Bool(ppt))
            }
            "negativity" => {
                let da = self.expect_usize(arguments[0].get_value(), "dimA", span)?;
                let db = self.expect_usize(arguments[1].get_value(), "dimB", span)?;
                let neg = rho
                    .negativity(da, db)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(neg))
            }
            "concurrence" => {
                let c = rho
                    .concurrence()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(c))
            }
            "mutualInformation" => {
                let da = self.expect_usize(arguments[0].get_value(), "dimA", span)?;
                let db = self.expect_usize(arguments[1].get_value(), "dimB", span)?;
                let mi = rho
                    .mutual_information(da, db)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(mi))
            }
            "coherentInformation" => {
                let da = self.expect_usize(arguments[0].get_value(), "dimA", span)?;
                let db = self.expect_usize(arguments[1].get_value(), "dimB", span)?;
                let ci = rho
                    .coherent_information(da, db)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(ci))
            }
            "chshWinProbability" => {
                let chsh = rho
                    .chsh_win_probability()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Float(chsh))
            }
            "dim" => Ok(CompileValue::Int(rho.get_dim() as i64)),
            "toQubit" => {
                if rho.get_dim() != 2 {
                    return Err(LowerError::new(
                        format!(
                            "DensityMatrix.toQubit() requires a 2x2 density matrix, got {}x{}",
                            rho.get_dim(),
                            rho.get_dim()
                        ),
                        span,
                    ));
                }
                let label = binding_hint.unwrap_or("density_qubit");
                let qubits = self.emit_density_prep_qubits(label, rho, span)?;
                Ok(CompileValue::Qubit(qubits[0]))
            }
            "toRegister" => {
                let label = binding_hint.unwrap_or("density_register");
                let qubits = self.emit_density_prep_qubits(label, rho, span)?;
                Ok(CompileValue::QRegister(qubits))
            }
            "measure" => {
                let name = self.allocate_readout_name(binding_hint, "density_measurement");
                let mut qubits = self.emit_density_prep_qubits(&name, rho, span)?;
                // Reverse so DensityPrep big-endian MSB (qubits[0]) maps to MSB of ReadoutOutcome.
                qubits.reverse();
                self.circuit.push_readout(Readout::new(
                    name.clone(),
                    qubits,
                    ReadoutKind::Bitstring,
                ));
                Ok(CompileValue::ReadoutRef(name))
            }
            "measurePovm" => {
                let (povm_label, povm) = self.expect_povm(arguments[0].get_value(), span)?;
                let prep_label = binding_hint.unwrap_or("density_povm_state");
                let qubits = self.emit_density_prep_qubits(prep_label, rho, span)?;
                self.emit_povm_readout(&povm_label, &povm, qubits, binding_hint, span)
            }
            _ => Err(LowerError::new(
                format!("Unknown DensityMatrix method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers static `Channel.*` factory constructors.
    ///
    /// @param method Static factory method name.
    /// @param arguments Constructor arguments.
    /// @param span Source span.
    /// @return `CompileValue::Channel` or `Err(LowerError)`.
    fn lower_channel_constructor(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let (label, channel) = match method {
            "depolarizing" => {
                let p = self.expect_float(arguments[0].get_value(), "probability", span)?;
                let ch = QuantumChannel::depolarizing(p)
                    .map_err(|msg| LowerError::new(msg, span))?;
                (format!("depolarizing_{:.4}", p), ch)
            }
            "amplitudeDamping" => {
                let gamma = self.expect_float(arguments[0].get_value(), "gamma", span)?;
                let ch = QuantumChannel::amplitude_damping(gamma)
                    .map_err(|msg| LowerError::new(msg, span))?;
                (format!("amplitude_damping_{:.4}", gamma), ch)
            }
            "phaseDamping" => {
                let lam = self.expect_float(arguments[0].get_value(), "lambda", span)?;
                let ch = QuantumChannel::phase_damping(lam)
                    .map_err(|msg| LowerError::new(msg, span))?;
                (format!("phase_damping_{:.4}", lam), ch)
            }
            "bitFlip" => {
                let p = self.expect_float(arguments[0].get_value(), "probability", span)?;
                let ch =
                    QuantumChannel::bit_flip(p).map_err(|msg| LowerError::new(msg, span))?;
                (format!("bit_flip_{:.4}", p), ch)
            }
            "phaseFlip" => {
                let p = self.expect_float(arguments[0].get_value(), "probability", span)?;
                let ch =
                    QuantumChannel::phase_flip(p).map_err(|msg| LowerError::new(msg, span))?;
                (format!("phase_flip_{:.4}", p), ch)
            }
            "completelyDephasing" => {
                let dim = self.expect_usize(arguments[0].get_value(), "dimension", span)?;
                let ch = QuantumChannel::completely_dephasing(dim)
                    .map_err(|msg| LowerError::new(msg, span))?;
                (format!("completely_dephasing_{}", dim), ch)
            }
            "unitary" => {
                let raw = self.lower_expr(arguments[0].get_value(), None)?;
                let mat = Self::extract_real_matrix(raw, "unitary matrix", span)?;
                let ch = QuantumChannel::unitary(mat)
                    .map_err(|msg| LowerError::new(msg, span))?;
                ("unitary_channel".to_string(), ch)
            }
            "fromKraus" => {
                let raw = self.lower_expr(arguments[0].get_value(), None)?;
                let kraus = Self::extract_real_matrix_list(raw, "Kraus operators", span)?;
                let ch = QuantumChannel::from_kraus(kraus)
                    .map_err(|msg| LowerError::new(msg, span))?;
                ("kraus_channel".to_string(), ch)
            }
            "fromComplexKraus" => {
                let raw_re = self.lower_expr(arguments[0].get_value(), None)?;
                let raw_im = self.lower_expr(arguments[1].get_value(), None)?;
                let kraus =
                    Self::extract_complex_matrix_list(raw_re, raw_im, "Kraus operators", span)?;
                let ch = QuantumChannel::from_kraus(kraus)
                    .map_err(|msg| LowerError::new(msg, span))?;
                ("complex_kraus_channel".to_string(), ch)
            }
            "fromChoi" => {
                let raw_choi = self.lower_expr(arguments[0].get_value(), None)?;
                let choi = Self::extract_real_matrix(raw_choi, "Choi matrix", span)?;
                let in_dim = self.expect_usize(arguments[1].get_value(), "inputDim", span)?;
                let out_dim = self.expect_usize(arguments[2].get_value(), "outputDim", span)?;
                let ch = QuantumChannel::from_choi(&choi, in_dim, out_dim)
                    .map_err(|msg| LowerError::new(msg, span))?;
                ("choi_channel".to_string(), ch)
            }
            _ => {
                return Err(LowerError::new(
                    format!("Unknown Channel constructor '{}'", method),
                    span,
                ));
            }
        };
        Ok(CompileValue::Channel { label, channel })
    }

    /// Lowers instance methods on `Channel`.
    ///
    /// @param label Descriptive channel label.
    /// @param channel Receiver `QuantumChannel`.
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_channel_method(
        &mut self,
        label: &str,
        channel: &QuantumChannel,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "apply" => {
                let qubits = self.collect_target_qubits(arguments, span)?;
                self.emit_channel_on_qubits(label, channel, &qubits, span)?;
                Ok(CompileValue::Void)
            }
            "evolve" => {
                let rho = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let out = channel
                    .apply(&rho)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(out))
            }
            "stinespringEvolve" => {
                let rho = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let dilation = channel
                    .stinespring()
                    .map_err(|msg| LowerError::new(msg, span))?;
                let out = dilation
                    .apply(&rho)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(out))
            }
            "complementary" => {
                let rho = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let dilation = channel
                    .stinespring()
                    .map_err(|msg| LowerError::new(msg, span))?;
                let env = dilation
                    .apply_complementary(&rho)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::DensityMatrix(env))
            }
            "compose" => {
                let (other_label, other) = self.expect_channel(arguments[0].get_value(), span)?;
                let composed = channel
                    .compose(&other)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Channel {
                    label: format!("{}_then_{}", label, other_label),
                    channel: composed,
                })
            }
            "tensor" => {
                let (other_label, other) = self.expect_channel(arguments[0].get_value(), span)?;
                let tensored = channel
                    .tensor(&other)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Channel {
                    label: format!("{}_tensor_{}", label, other_label),
                    channel: tensored,
                })
            }
            "isCptp" => {
                let flag = channel
                    .is_cptp()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Bool(flag))
            }
            "isCompletelyPositive" => {
                let flag = channel
                    .is_completely_positive()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Bool(flag))
            }
            "isTracePreserving" => {
                let flag = channel
                    .is_trace_preserving()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Bool(flag))
            }
            "isEntanglementBreaking" => {
                let flag = channel
                    .is_entanglement_breaking()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Bool(flag))
            }
            "krausRank" => {
                let rank = channel
                    .kraus_rank()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Int(rank as i64))
            }
            "envDim" => {
                let dilation = channel
                    .stinespring()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Int(dilation.get_env_dim() as i64))
            }
            "inputDim" => Ok(CompileValue::Int(channel.get_input_dim() as i64)),
            "outputDim" => Ok(CompileValue::Int(channel.get_output_dim() as i64)),
            _ => Err(LowerError::new(
                format!("Unknown Channel method '{}'", method),
                span,
            )),
        }
    }

    /// Lowers static `POVM.*` factory constructors.
    ///
    /// @param method Static factory method name.
    /// @param arguments Constructor arguments.
    /// @param span Source span.
    /// @return `CompileValue::Povm` or `Err(LowerError)`.
    fn lower_povm_constructor(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let (label, povm) = match method {
            "usdZeroVsPlus" => (
                "usd_zero_vs_plus".to_string(),
                Povm::usd_zero_vs_plus().map_err(|msg| LowerError::new(msg, span))?,
            ),
            "computational" => {
                let dim = self.expect_usize(arguments[0].get_value(), "dimension", span)?;
                let p = Povm::computational(dim).map_err(|msg| LowerError::new(msg, span))?;
                (format!("computational_{}", dim), p)
            }
            "pauliX" => (
                "pauli_x".to_string(),
                Povm::pauli_x().map_err(|msg| LowerError::new(msg, span))?,
            ),
            "pauliY" => (
                "pauli_y".to_string(),
                Povm::pauli_y().map_err(|msg| LowerError::new(msg, span))?,
            ),
            "pauliZ" => (
                "pauli_z".to_string(),
                Povm::pauli_z().map_err(|msg| LowerError::new(msg, span))?,
            ),
            "fromEffects" => {
                let raw = self.lower_expr(arguments[0].get_value(), None)?;
                let effects = Self::extract_real_matrix_list(raw, "POVM effects", span)?;
                let p = Povm::new(effects).map_err(|msg| LowerError::new(msg, span))?;
                ("custom_povm".to_string(), p)
            }
            "fromComplexEffects" => {
                let raw_re = self.lower_expr(arguments[0].get_value(), None)?;
                let raw_im = self.lower_expr(arguments[1].get_value(), None)?;
                let effects =
                    Self::extract_complex_matrix_list(raw_re, raw_im, "POVM effects", span)?;
                let p = Povm::new(effects).map_err(|msg| LowerError::new(msg, span))?;
                ("custom_complex_povm".to_string(), p)
            }
            _ => {
                return Err(LowerError::new(
                    format!("Unknown POVM constructor '{}'", method),
                    span,
                ));
            }
        };
        Ok(CompileValue::Povm { label, povm })
    }

    /// Lowers instance methods on `POVM`.
    ///
    /// @param label Descriptive POVM label.
    /// @param povm Receiver `Povm`.
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param binding_hint Optional enclosing `let` name.
    /// @param span Source span.
    /// @return Resulting `CompileValue` or `Err(LowerError)`.
    fn lower_povm_method(
        &mut self,
        label: &str,
        povm: &Povm,
        method: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match method {
            "probabilities" => {
                let rho = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let probs = povm
                    .probabilities(&rho)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Array(
                    probs.into_iter().map(CompileValue::Float).collect(),
                ))
            }
            "postState" => {
                let rho = self.expect_density_matrix(arguments[0].get_value(), span)?;
                let outcome_idx = self.expect_usize(arguments[1].get_value(), "outcome", span)?;
                let outcomes = povm
                    .luders_instrument(&rho)
                    .map_err(|msg| LowerError::new(msg, span))?;
                let slot = outcomes.get(outcome_idx).ok_or_else(|| {
                    LowerError::new(
                        format!(
                            "POVM outcome index {} out of bounds (numEffects = {})",
                            outcome_idx,
                            outcomes.len()
                        ),
                        span,
                    )
                })?;
                let post = slot.get_post_state().cloned().ok_or_else(|| {
                    LowerError::new(
                        format!(
                            "POVM outcome {} has zero probability; post-measurement state is undefined",
                            outcome_idx
                        ),
                        span,
                    )
                })?;
                Ok(CompileValue::DensityMatrix(post))
            }
            "asChannel" => {
                let ch = povm
                    .as_quantum_channel()
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::Channel {
                    label: format!("{}_qc_channel", label),
                    channel: ch,
                })
            }
            "measure" => {
                let qubits = self.collect_target_qubits(&arguments[0..1], span)?;
                self.emit_povm_readout(label, povm, qubits, binding_hint, span)
            }
            "numEffects" => Ok(CompileValue::Int(povm.get_effects().len() as i64)),
            "dim" => Ok(CompileValue::Int(povm.get_dim() as i64)),
            _ => Err(LowerError::new(
                format!("Unknown POVM method '{}'", method),
                span,
            )),
        }
    }

    /// Validates and emits a `Gate::Channel` instruction onto `qubits`.
    ///
    /// @param label Channel label for IR/OpenQASM metadata.
    /// @param channel Validated CPTP `QuantumChannel`.
    /// @param qubits Target qubits in Kronecker tensor order (`qubits[0]` = MSB).
    /// @param span Source span.
    /// @return `Ok(())` or `Err(LowerError)` on non-CPTP map, dimension mismatch, or duplicate qubit.
    fn emit_channel_on_qubits(
        &mut self,
        label: &str,
        channel: &QuantumChannel,
        qubits: &[QubitId],
        span: Span,
    ) -> Result<(), LowerError> {
        if qubits.is_empty() {
            return Err(LowerError::new("Channel target requires at least one qubit", span));
        }
        let mut seen = HashSet::new();
        for &q in qubits {
            if !seen.insert(q) {
                return Err(LowerError::new(
                    format!("Channel '{}' cannot target {} more than once", label, q),
                    span,
                ));
            }
        }
        if channel.get_input_dim() != channel.get_output_dim() {
            return Err(LowerError::new(
                format!(
                    "In-circuit channel '{}' must preserve Hilbert-space dimension (input={}, output={})",
                    label,
                    channel.get_input_dim(),
                    channel.get_output_dim()
                ),
                span,
            ));
        }
        let is_cptp = channel
            .is_cptp()
            .map_err(|msg| LowerError::new(msg, span))?;
        if !is_cptp {
            return Err(LowerError::new(
                format!(
                    "Channel '{}' is not completely positive and trace-preserving (CPTP) and cannot be applied in a circuit",
                    label
                ),
                span,
            ));
        }
        let expected_dim = 1usize << qubits.len();
        if channel.get_input_dim() != expected_dim {
            return Err(LowerError::new(
                format!(
                    "Channel '{}' acts on dimension {}, but target has {} qubit(s) (dimension {})",
                    label,
                    channel.get_input_dim(),
                    qubits.len(),
                    expected_dim
                ),
                span,
            ));
        }
        let kraus_operators: Vec<Vec<Amplitude>> = channel
            .get_kraus_operators()
            .iter()
            .map(Self::matrix_to_amplitudes)
            .collect();
        self.circuit.push_gate(Gate::Channel {
            label: label.to_string(),
            qubits: qubits.to_vec(),
            dimension: expected_dim,
            kraus_operators,
        });
        Ok(())
    }

    /// Allocates $k$ qubits ($2^k = \operatorname{dim}(\rho)$) and emits `Gate::DensityPrep`.
    ///
    /// @param label Descriptive preparation label.
    /// @param state Validated `DensityMatrix`.
    /// @param span Source span.
    /// @return Allocated `Vec<QubitId>` in big-endian tensor order.
    fn emit_density_prep_qubits(
        &mut self,
        label: &str,
        state: &DensityMatrix,
        span: Span,
    ) -> Result<Vec<QubitId>, LowerError> {
        let dim = state.get_dim();
        if dim < 2 || !dim.is_power_of_two() {
            return Err(LowerError::new(
                format!(
                    "DensityMatrix preparation requires a power-of-two dimension >= 2, got {}",
                    dim
                ),
                span,
            ));
        }
        let num_qubits = dim.trailing_zeros() as usize;
        let qubits = self.circuit.allocate_register(num_qubits);
        let entries = Self::matrix_to_amplitudes(state.get_matrix());
        self.circuit.push_gate(Gate::DensityPrep {
            label: label.to_string(),
            qubits: qubits.clone(),
            dimension: dim,
            entries,
        });
        Ok(qubits)
    }

    /// Validates dimensions and registers a `ReadoutKind::Povm` readout on `qubits`.
    ///
    /// @param label POVM label.
    /// @param povm Validated `Povm`.
    /// @param qubits Target subsystem qubits in big-endian tensor order.
    /// @param binding_hint Optional enclosing `let` name.
    /// @param span Source span.
    /// @return `CompileValue::ReadoutRef` or `Err(LowerError)`.
    fn emit_povm_readout(
        &mut self,
        label: &str,
        povm: &Povm,
        qubits: Vec<QubitId>,
        binding_hint: Option<&str>,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let expected_dim = 1usize << qubits.len();
        if povm.get_dim() != expected_dim {
            return Err(LowerError::new(
                format!(
                    "POVM '{}' acts on dimension {}, but target has {} qubit(s) (dimension {})",
                    label,
                    povm.get_dim(),
                    qubits.len(),
                    expected_dim
                ),
                span,
            ));
        }
        let effects: Vec<Vec<Amplitude>> = povm
            .get_effects()
            .iter()
            .map(Self::matrix_to_amplitudes)
            .collect();
        self.uncompute.mark_consumed_all(&qubits);
        let name = self.allocate_readout_name(binding_hint, "povm_measurement");
        self.circuit.push_readout(Readout::new(
            name.clone(),
            qubits,
            ReadoutKind::Povm {
                label: label.to_string(),
                dimension: expected_dim,
                effects,
            },
        ));
        Ok(CompileValue::ReadoutRef(name))
    }

    /// Flattens one or more `Qubit`/`QRegister` arguments into an ordered `Vec<QubitId>`.
    ///
    /// @param arguments Target argument slice.
    /// @param span Source span.
    /// @return Ordered qubit slice or `Err(LowerError)`.
    fn collect_target_qubits(
        &mut self,
        arguments: &[CallArgument],
        span: Span,
    ) -> Result<Vec<QubitId>, LowerError> {
        let mut qubits = Vec::new();
        for arg in arguments {
            match self.lower_expr(arg.get_value(), None)? {
                CompileValue::Qubit(q) => qubits.push(q),
                CompileValue::QRegister(reg) => qubits.extend(reg),
                _ => {
                    return Err(LowerError::new(
                        "Expected Qubit or QRegister target operand",
                        arg.get_span(),
                    ));
                }
            }
        }
        if qubits.is_empty() {
            return Err(LowerError::new("Expected at least one target qubit", span));
        }
        Ok(qubits)
    }

    /// Evaluates `expr` and expects a `CompileValue::DensityMatrix`.
    ///
    /// @param expr Expression to evaluate.
    /// @param span Source span.
    /// @return `DensityMatrix` or `Err(LowerError)`.
    fn expect_density_matrix(
        &mut self,
        expr: &Expr,
        span: Span,
    ) -> Result<DensityMatrix, LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::DensityMatrix(rho) => Ok(rho),
            _ => Err(LowerError::new("Expected DensityMatrix operand", span)),
        }
    }

    /// Evaluates `expr` and expects a `CompileValue::Channel`.
    ///
    /// @param expr Expression to evaluate.
    /// @param span Source span.
    /// @return `(label, QuantumChannel)` tuple or `Err(LowerError)`.
    fn expect_channel(
        &mut self,
        expr: &Expr,
        span: Span,
    ) -> Result<(String, QuantumChannel), LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::Channel { label, channel } => Ok((label, channel)),
            _ => Err(LowerError::new("Expected Channel operand", span)),
        }
    }

    /// Evaluates `expr` and expects a `CompileValue::Povm`.
    ///
    /// @param expr Expression to evaluate.
    /// @param span Source span.
    /// @return `(label, Povm)` tuple or `Err(LowerError)`.
    fn expect_povm(&mut self, expr: &Expr, span: Span) -> Result<(String, Povm), LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::Povm { label, povm } => Ok((label, povm)),
            _ => Err(LowerError::new("Expected POVM operand", span)),
        }
    }

    /// Converts a dense QIT `Matrix` into row-major IR `Amplitude` entries.
    ///
    /// @param mat Complex matrix.
    /// @return Flat row-major `Vec<Amplitude>`.
    fn matrix_to_amplitudes(mat: &Matrix) -> Vec<Amplitude> {
        mat.get_entries()
            .iter()
            .map(|z| Amplitude::new(z.get_re(), z.get_im()))
            .collect()
    }

    /// Extracts a `Vec<f64>` from a `CompileValue::Array` of numeric values.
    ///
    /// @param value Evaluated array value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Vector of `f64` or `Err(LowerError)`.
    fn extract_float_vec(
        value: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Vec<f64>, LowerError> {
        match value {
            CompileValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(Self::extract_float(item, role, span)?);
                }
                Ok(out)
            }
            _ => Err(LowerError::new(
                format!("Expected Array<Float> for {}", role),
                span,
            )),
        }
    }

    /// Extracts a `Vec<DensityMatrix>` from a `CompileValue::Array`.
    ///
    /// @param value Evaluated array value.
    /// @param span Source span.
    /// @return Vector of `DensityMatrix` or `Err(LowerError)`.
    fn extract_density_matrix_vec(
        value: CompileValue,
        span: Span,
    ) -> Result<Vec<DensityMatrix>, LowerError> {
        let CompileValue::Array(items) = value else {
            return Err(LowerError::new(
                "Expected Array<DensityMatrix> for mixture states",
                span,
            ));
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                CompileValue::DensityMatrix(rho) => out.push(rho),
                _ => {
                    return Err(LowerError::new(
                        "Expected DensityMatrix element in mixture states array",
                        span,
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Extracts a real-valued `Matrix` from a 2D `Array<Array<Float>>` literal.
    ///
    /// @param value Evaluated 2D array value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Constructed `Matrix` or `Err(LowerError)`.
    fn extract_real_matrix(
        value: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Matrix, LowerError> {
        let CompileValue::Array(rows) = value else {
            return Err(LowerError::new(
                format!("Expected 2D Array<Array<Float>> for {}", role),
                span,
            ));
        };
        if rows.is_empty() {
            return Err(LowerError::new(format!("{} cannot be empty", role), span));
        }
        let num_rows = rows.len();
        let mut num_cols = None;
        let mut entries = Vec::new();
        for row_val in rows {
            let row = Self::extract_float_vec(row_val, role, span)?;
            let cols = *num_cols.get_or_insert(row.len());
            if row.len() != cols || cols == 0 {
                return Err(LowerError::new(
                    format!("Ragged or empty row in {}", role),
                    span,
                ));
            }
            for x in row {
                entries.push(Complex::new(x, 0.0));
            }
        }
        Matrix::from_entries(num_rows, num_cols.unwrap_or(0), entries)
            .map_err(|msg| LowerError::new(msg, span))
    }

    /// Extracts a complex-valued `Matrix` from matching real and imaginary 2D arrays.
    ///
    /// @param real_val Evaluated real-part 2D array.
    /// @param imag_val Evaluated imaginary-part 2D array.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Constructed complex `Matrix` or `Err(LowerError)`.
    fn extract_complex_matrix(
        real_val: CompileValue,
        imag_val: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Matrix, LowerError> {
        let re_mat = Self::extract_real_matrix(real_val, role, span)?;
        let im_mat = Self::extract_real_matrix(imag_val, role, span)?;
        if re_mat.get_rows() != im_mat.get_rows() || re_mat.get_cols() != im_mat.get_cols() {
            return Err(LowerError::new(
                format!(
                    "Real ({}x{}) and imaginary ({}x{}) matrices for {} must have identical shapes",
                    re_mat.get_rows(),
                    re_mat.get_cols(),
                    im_mat.get_rows(),
                    im_mat.get_cols(),
                    role
                ),
                span,
            ));
        }
        let entries: Vec<Complex> = re_mat
            .get_entries()
            .iter()
            .zip(im_mat.get_entries().iter())
            .map(|(r, i)| Complex::new(r.get_re(), i.get_re()))
            .collect();
        Matrix::from_entries(re_mat.get_rows(), re_mat.get_cols(), entries)
            .map_err(|msg| LowerError::new(msg, span))
    }

    /// Extracts a list of real-valued `Matrix` operators from `Array<Array<Array<Float>>>`.
    ///
    /// @param value Evaluated 3D array value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Vector of `Matrix` or `Err(LowerError)`.
    fn extract_real_matrix_list(
        value: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Vec<Matrix>, LowerError> {
        let CompileValue::Array(mats) = value else {
            return Err(LowerError::new(
                format!("Expected 3D Array<Array<Array<Float>>> for {}", role),
                span,
            ));
        };
        let mut out = Vec::with_capacity(mats.len());
        for m in mats {
            out.push(Self::extract_real_matrix(m, role, span)?);
        }
        Ok(out)
    }

    /// Extracts a list of complex-valued `Matrix` operators from matching real and imaginary 3D arrays.
    ///
    /// @param real_val Evaluated real-part 3D array.
    /// @param imag_val Evaluated imaginary-part 3D array.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Vector of complex `Matrix` or `Err(LowerError)`.
    fn extract_complex_matrix_list(
        real_val: CompileValue,
        imag_val: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Vec<Matrix>, LowerError> {
        let CompileValue::Array(re_list) = real_val else {
            return Err(LowerError::new(
                format!("Expected 3D real array for {}", role),
                span,
            ));
        };
        let CompileValue::Array(im_list) = imag_val else {
            return Err(LowerError::new(
                format!("Expected 3D imaginary array for {}", role),
                span,
            ));
        };
        if re_list.len() != im_list.len() {
            return Err(LowerError::new(
                format!(
                    "Real operator count ({}) must match imaginary operator count ({}) for {}",
                    re_list.len(),
                    im_list.len(),
                    role
                ),
                span,
            ));
        }
        let mut out = Vec::with_capacity(re_list.len());
        for (r, i) in re_list.into_iter().zip(im_list.into_iter()) {
            out.push(Self::extract_complex_matrix(r, i, role, span)?);
        }
        Ok(out)
    }

    /// Lowers indexed access `reg[i]` or `arr[i]`.
    ///
    /// @param target Indexed target expression.
    /// @param index Index expression.
    /// @param span Source span.
    /// @return Element `CompileValue` or `Err(LowerError)` on out-of-bounds index.
    fn lower_index(
        &mut self,
        target: &Expr,
        index: &Expr,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let base = self.lower_expr(target, None)?;
        let idx = self.expect_usize(index, "index", span)?;
        match base {
            CompileValue::QRegister(reg) => reg
                .get(idx)
                .copied()
                .map(CompileValue::Qubit)
                .ok_or_else(|| {
                    LowerError::new(
                        format!("QRegister index {} out of bounds (length {})", idx, reg.len()),
                        span,
                    )
                }),
            CompileValue::Array(items) => items.get(idx).cloned().ok_or_else(|| {
                LowerError::new(
                    format!("Array index {} out of bounds (length {})", idx, items.len()),
                    span,
                )
            }),
            CompileValue::ParamArray(items) => items
                .get(idx)
                .cloned()
                .map(CompileValue::Param)
                .ok_or_else(|| {
                    LowerError::new(
                        format!(
                            "Parameter array index {} out of bounds (length {})",
                            idx,
                            items.len()
                        ),
                        span,
                    )
                }),
            _ => Err(LowerError::new("Target is not indexable", span)),
        }
    }

    /// Maps positional and named arguments onto ordered parameter slots.
    ///
    /// @param arguments Supplied call arguments.
    /// @param names Ordered canonical parameter names.
    /// @param span Call span.
    /// @return Vector of `Option<CompileValue>` matching `names` order.
    fn resolve_args(
        &mut self,
        arguments: &[CallArgument],
        names: &[&str],
        span: Span,
    ) -> Result<Vec<Option<CompileValue>>, LowerError> {
        let mut slots = vec![None; names.len()];
        let mut positional = 0usize;
        for arg in arguments {
            let val = self.lower_expr(arg.get_value(), None)?;
            if let Some(label) = arg.get_name() {
                let idx = names.iter().position(|n| *n == label).ok_or_else(|| {
                    LowerError::new(format!("Unknown argument '{}'", label), arg.get_span())
                })?;
                slots[idx] = Some(val);
            } else {
                while positional < slots.len() && slots[positional].is_some() {
                    positional += 1;
                }
                if positional >= slots.len() {
                    return Err(LowerError::new("Too many positional arguments", span));
                }
                slots[positional] = Some(val);
                positional += 1;
            }
        }
        Ok(slots)
    }

    /// Allocates a unique readout name preferring `binding_hint` when present.
    ///
    /// @param binding_hint Optional `let` variable name.
    /// @param fallback Prefix for anonymous readouts.
    /// @return Unique readout name string.
    fn allocate_readout_name(&mut self, binding_hint: Option<&str>, fallback: &str) -> String {
        if let Some(hint) = binding_hint {
            hint.to_string()
        } else {
            let id = self.readout_counter;
            self.readout_counter += 1;
            format!("{}_{}", fallback, id)
        }
    }

    /// Evaluates `expr` and expects a `CompileValue::Int`.
    ///
    /// @param expr Expression to evaluate.
    /// @param role Contextual label for error reporting.
    /// @param span Source span.
    /// @return Integer value or `Err(LowerError)`.
    fn expect_int(&mut self, expr: &Expr, role: &str, span: Span) -> Result<i64, LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::Int(n) => Ok(n),
            _ => Err(LowerError::new(format!("Expected Int for {}", role), span)),
        }
    }

    /// Evaluates `expr` and expects a non-negative integer converted to `usize`.
    ///
    /// @param expr Expression to evaluate.
    /// @param role Contextual label for error reporting.
    /// @param span Source span.
    /// @return Non-negative `usize` or `Err(LowerError)`.
    fn expect_usize(&mut self, expr: &Expr, role: &str, span: Span) -> Result<usize, LowerError> {
        let val = self.lower_expr(expr, None)?;
        Self::extract_usize(val, role, span)
    }

    /// Evaluates `expr` and checks bounds against a `QRegister` length.
    ///
    /// @param expr Index expression.
    /// @param len Register length.
    /// @param span Source span.
    /// @return Valid register index in `0..len` or `Err(LowerError)`.
    fn expect_register_index(
        &mut self,
        expr: &Expr,
        len: usize,
        span: Span,
    ) -> Result<usize, LowerError> {
        let idx = self.expect_usize(expr, "register index", span)?;
        if idx >= len {
            return Err(LowerError::new(
                format!("QRegister index {} out of bounds (length {})", idx, len),
                span,
            ));
        }
        Ok(idx)
    }

    /// Evaluates `expr` and expects a numeric value converted to `f64`.
    ///
    /// @param expr Expression to evaluate.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Floating-point value or `Err(LowerError)`.
    fn expect_float(&mut self, expr: &Expr, role: &str, span: Span) -> Result<f64, LowerError> {
        let val = self.lower_expr(expr, None)?;
        Self::extract_float(val, role, span)
    }

    /// Evaluates `expr` and expects either a numeric constant (`Int`/`Float`) or symbolic `AngleExpr`.
    ///
    /// @param expr Angle expression to evaluate.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Canonicalized `AngleExpr` or `Err(LowerError)`.
    fn expect_angle(&mut self, expr: &Expr, role: &str, span: Span) -> Result<AngleExpr, LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::Float(x) => Ok(AngleExpr::constant(x)),
            CompileValue::Int(n) => Ok(AngleExpr::constant(n as f64)),
            CompileValue::Param(a) => Ok(a),
            _ => Err(LowerError::new(
                format!("Expected Float, Int, or Param for {}", role),
                span,
            )),
        }
    }

    /// Constructs a single-qubit rotation `Gate`, automatically folding constant `AngleExpr`s into unboxed numeric gates.
    ///
    /// @param kind Gate name (`"rx"`, `"ry"`, `"rz"`, or `"phase"`).
    /// @param qubit Target `QubitId`.
    /// @param angle Evaluated `AngleExpr`.
    /// @return Numeric or parametric IR `Gate`.
    fn make_rotation_gate(kind: &str, qubit: QubitId, angle: AngleExpr) -> Gate {
        if let Some(val) = angle.as_constant() {
            match kind {
                "rx" => Gate::Rx(qubit, val),
                "ry" => Gate::Ry(qubit, val),
                "rz" => Gate::Rz(qubit, val),
                _ => Gate::Phase(qubit, val),
            }
        } else {
            match kind {
                "rx" => Gate::RxParam(qubit, angle),
                "ry" => Gate::RyParam(qubit, angle),
                "rz" => Gate::RzParam(qubit, angle),
                _ => Gate::PhaseParam(qubit, angle),
            }
        }
    }

    /// Constructs a `CPhase` or `CPhaseParam` gate, folding constant `AngleExpr`s into numeric `CPhase`.
    ///
    /// @param control Control `QubitId`.
    /// @param target Target `QubitId`.
    /// @param angle Evaluated `AngleExpr`.
    /// @return Numeric `Gate::CPhase` or symbolic `Gate::CPhaseParam`.
    fn make_cphase_gate(control: QubitId, target: QubitId, angle: AngleExpr) -> Gate {
        if let Some(val) = angle.as_constant() {
            Gate::CPhase {
                control,
                target,
                angle: val,
            }
        } else {
            Gate::CPhaseParam {
                control,
                target,
                angle,
            }
        }
    }

    /// Evaluates `expr` and expects a `CompileValue::Bool`.
    ///
    /// @param expr Expression to evaluate.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Boolean value or `Err(LowerError)`.
    fn expect_bool(&mut self, expr: &Expr, role: &str, span: Span) -> Result<bool, LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::Bool(b) => Ok(b),
            _ => Err(LowerError::new(format!("Expected Bool for {}", role), span)),
        }
    }

    /// Evaluates `expr` and expects a `CompileValue::Qubit`.
    ///
    /// @param expr Expression to evaluate.
    /// @param span Source span.
    /// @return `QubitId` or `Err(LowerError)`.
    fn expect_qubit(&mut self, expr: &Expr, span: Span) -> Result<QubitId, LowerError> {
        match self.lower_expr(expr, None)? {
            CompileValue::Qubit(id) => Ok(id),
            _ => Err(LowerError::new("Expected Qubit operand", span)),
        }
    }

    /// Extracts a non-negative `usize` from a `CompileValue::Int`.
    ///
    /// @param value Evaluated compile-time value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Non-negative `usize` or `Err(LowerError)`.
    fn extract_usize(value: CompileValue, role: &str, span: Span) -> Result<usize, LowerError> {
        match value {
            CompileValue::Int(n) if n >= 0 => Ok(n as usize),
            CompileValue::Int(n) => Err(LowerError::new(
                format!("Expected non-negative Int for {}, got {}", role, n),
                span,
            )),
            _ => Err(LowerError::new(format!("Expected Int for {}", role), span)),
        }
    }

    /// Extracts an `f64` from either `CompileValue::Float` or `CompileValue::Int`.
    ///
    /// @param value Evaluated compile-time value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Floating-point number or `Err(LowerError)`.
    fn extract_float(value: CompileValue, role: &str, span: Span) -> Result<f64, LowerError> {
        match value {
            CompileValue::Float(x) => Ok(x),
            CompileValue::Int(n) => Ok(n as f64),
            _ => Err(LowerError::new(
                format!("Expected Float or Int for {}", role),
                span,
            )),
        }
    }

    /// Extracts a `Vec<usize>` from a `CompileValue::Array` of non-negative integers.
    ///
    /// @param value Evaluated compile-time array value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Vector of `usize` indices or `Err(LowerError)`.
    fn extract_usize_vec(
        value: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Vec<usize>, LowerError> {
        match value {
            CompileValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(Self::extract_usize(item, role, span)?);
                }
                Ok(out)
            }
            _ => Err(LowerError::new(
                format!("Expected Array<Int> for {}", role),
                span,
            )),
        }
    }

    /// Extracts a non-negative `u64` seed from a `CompileValue::Int`.
    ///
    /// @param value Evaluated compile-time value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return `u64` value or `Err(LowerError)`.
    fn extract_u64(value: CompileValue, role: &str, span: Span) -> Result<u64, LowerError> {
        match value {
            CompileValue::Int(n) if n >= 0 => Ok(n as u64),
            CompileValue::Int(n) => Err(LowerError::new(
                format!("Expected non-negative Int for {}, got {}", role, n),
                span,
            )),
            _ => Err(LowerError::new(format!("Expected Int for {}", role), span)),
        }
    }

    /// Extracts an `InitScheme` from a `CompileValue::Init`.
    ///
    /// @param value Evaluated compile-time value.
    /// @param span Source span.
    /// @return `InitScheme` or `Err(LowerError)`.
    fn extract_init(value: CompileValue, span: Span) -> Result<InitScheme, LowerError> {
        match value {
            CompileValue::Init(scheme) => Ok(scheme),
            _ => Err(LowerError::new("Expected Init value", span)),
        }
    }

    /// Extracts a 2D `Vec<Vec<usize>>` from an `Array<Array<Int>>` literal.
    ///
    /// @param value Evaluated 2D array value.
    /// @param role Contextual label.
    /// @param span Source span.
    /// @return Vector of `Vec<usize>` rows or `Err(LowerError)`.
    fn extract_usize_rows(
        value: CompileValue,
        role: &str,
        span: Span,
    ) -> Result<Vec<Vec<usize>>, LowerError> {
        let CompileValue::Array(rows) = value else {
            return Err(LowerError::new(
                format!("Expected Array<Array<Int>> for {}", role),
                span,
            ));
        };
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(Self::extract_usize_vec(row, role, span)?);
        }
        Ok(out)
    }

    /// Extracts undirected edge pairs `(u, v)` from an `Array<Array<Int>>` value.
    ///
    /// @param value Evaluated compile-time 2D array value.
    /// @param span Source span.
    /// @return Vector of `(u, v)` edge tuples or `Err(LowerError)`.
    fn extract_edge_pairs(
        value: CompileValue,
        span: Span,
    ) -> Result<Vec<(usize, usize)>, LowerError> {
        let CompileValue::Array(rows) = value else {
            return Err(LowerError::new("Expected Array<Array<Int>> for edges", span));
        };
        let mut edges = Vec::with_capacity(rows.len());
        for row in rows {
            let pair = Self::extract_usize_vec(row, "edge endpoint", span)?;
            if pair.len() != 2 {
                return Err(LowerError::new(
                    format!("Each edge must have exactly 2 vertices, found {}", pair.len()),
                    span,
                ));
            }
            edges.push((pair[0], pair[1]));
        }
        Ok(edges)
    }

    /// Lowers a classical `Bit` variable reassignment `name = expr;`, writing directly into the
    /// variable's existing `CBitId` slot when the RHS is a `measureBit` call.
    ///
    /// @param name Existing `Bit` variable identifier.
    /// @param value Right-hand side expression producing a `Bit`.
    /// @param span Statement span.
    /// @return `Ok(())` or `Err(LowerError)`.
    fn lower_assign_statement(
        &mut self,
        name: &str,
        value: &Expr,
        span: Span,
    ) -> Result<(), LowerError> {
        let target_cbit = match self.lookup_value(name) {
            Some(CompileValue::Bit(id)) => *id,
            Some(_) => {
                return Err(LowerError::new(
                    format!("Cannot reassign non-Bit variable '{}'", name),
                    span,
                ));
            }
            None => {
                return Err(LowerError::new(
                    format!("Undefined identifier '{}' in assignment", name),
                    span,
                ));
            }
        };

        // Direct in-place measurement into `target_cbit` so `while` loops overwrite the same slot.
        match value {
            Expr::Call {
                callee,
                arguments,
                span: call_span,
            } if callee == "measureBit" && arguments.len() == 1 => {
                let qubit = self.expect_qubit(arguments[0].get_value(), *call_span)?;
                self.circuit.push_op(Op::MeasureBit {
                    qubit,
                    target: target_cbit,
                });
                return Ok(());
            }
            Expr::MethodCall {
                receiver,
                method,
                arguments,
                span: call_span,
            } if method == "measureBit" => {
                let recv_val = self.lower_expr(receiver, None)?;
                match recv_val {
                    CompileValue::Qubit(qubit) => {
                        self.circuit.push_op(Op::MeasureBit {
                            qubit,
                            target: target_cbit,
                        });
                        return Ok(());
                    }
                    CompileValue::QRegister(reg) if arguments.len() == 1 => {
                        let idx = self.expect_register_index(
                            arguments[0].get_value(),
                            reg.len(),
                            *call_span,
                        )?;
                        self.circuit.push_op(Op::MeasureBit {
                            qubit: reg[idx],
                            target: target_cbit,
                        });
                        return Ok(());
                    }
                    _ => {}
                }
            }
            _ => {}
        }

        let evaluated = self.lower_expr(value, None)?;
        match evaluated {
            CompileValue::Bit(new_id) => {
                self.assign_value(name, CompileValue::Bit(new_id));
                Ok(())
            }
            _ => Err(LowerError::new(
                format!("Expected Bit value when assigning to '{}'", name),
                span,
            )),
        }
    }

    /// Converts a `CompileValue::Bit` or `CompileValue::RuntimeBool` into a `ClassicalExpr`.
    ///
    /// @param value Evaluated condition value.
    /// @return `Some(ClassicalExpr)` if runtime classical, or `None`.
    fn extract_runtime_condition(value: CompileValue) -> Option<ClassicalExpr> {
        match value {
            CompileValue::Bit(id) => Some(ClassicalExpr::Bit(id)),
            CompileValue::RuntimeBool(expr) => Some(expr),
            _ => None,
        }
    }

    /// Combines two runtime `ClassicalExpr` values using a boolean operator (`&&`, `||`, `==`, `!=`).
    ///
    /// @param op Binary boolean operator.
    /// @param lhs Left runtime expression.
    /// @param rhs Right runtime expression.
    /// @param span Source span.
    /// @return Combined `CompileValue::RuntimeBool` or `Err(LowerError)`.
    fn combine_runtime_bools(
        op: BinaryOp,
        lhs: ClassicalExpr,
        rhs: ClassicalExpr,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        let expr = match op {
            BinaryOp::And => ClassicalExpr::And(Box::new(lhs), Box::new(rhs)),
            BinaryOp::Or => ClassicalExpr::Or(Box::new(lhs), Box::new(rhs)),
            BinaryOp::Eq => ClassicalExpr::Or(
                Box::new(ClassicalExpr::And(
                    Box::new(lhs.clone()),
                    Box::new(rhs.clone()),
                )),
                Box::new(ClassicalExpr::And(
                    Box::new(ClassicalExpr::Not(Box::new(lhs))),
                    Box::new(ClassicalExpr::Not(Box::new(rhs))),
                )),
            ),
            BinaryOp::Neq => ClassicalExpr::Or(
                Box::new(ClassicalExpr::And(
                    Box::new(lhs.clone()),
                    Box::new(ClassicalExpr::Not(Box::new(rhs.clone()))),
                )),
                Box::new(ClassicalExpr::And(
                    Box::new(ClassicalExpr::Not(Box::new(lhs))),
                    Box::new(rhs),
                )),
            ),
            _ => {
                return Err(LowerError::new(
                    "Unsupported binary operator on runtime boolean expression",
                    span,
                ));
            }
        };
        Ok(CompileValue::RuntimeBool(expr))
    }

    /// Combines a runtime `ClassicalExpr` with a compile-time `bool` constant.
    ///
    /// @param op Binary boolean operator.
    /// @param expr Runtime boolean expression.
    /// @param flag Compile-time boolean constant.
    /// @param span Source span.
    /// @return Simplified `CompileValue` or `Err(LowerError)`.
    fn combine_runtime_and_const_bool(
        op: BinaryOp,
        expr: ClassicalExpr,
        flag: bool,
        span: Span,
    ) -> Result<CompileValue, LowerError> {
        match op {
            BinaryOp::And => {
                if flag {
                    Ok(CompileValue::RuntimeBool(expr))
                } else {
                    Ok(CompileValue::Bool(false))
                }
            }
            BinaryOp::Or => {
                if flag {
                    Ok(CompileValue::Bool(true))
                } else {
                    Ok(CompileValue::RuntimeBool(expr))
                }
            }
            BinaryOp::Eq => {
                if flag {
                    Ok(CompileValue::RuntimeBool(expr))
                } else {
                    Ok(CompileValue::RuntimeBool(ClassicalExpr::Not(Box::new(
                        expr,
                    ))))
                }
            }
            BinaryOp::Neq => {
                if flag {
                    Ok(CompileValue::RuntimeBool(ClassicalExpr::Not(Box::new(
                        expr,
                    ))))
                } else {
                    Ok(CompileValue::RuntimeBool(expr))
                }
            }
            _ => Err(LowerError::new(
                "Unsupported binary operator on runtime boolean expression",
                span,
            )),
        }
    }

    /// Pushes a nested lexical environment frame.
    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    /// Pops the innermost lexical environment frame.
    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Defines a binding in the innermost lexical frame.
    ///
    /// @param name Binding identifier.
    /// @param value Compile-time value.
    fn define_value(&mut self, name: String, value: CompileValue) {
        if let Some(frame) = self.scopes.last_mut() {
            frame.insert(name, value);
        }
    }

    /// Updates an existing binding in the innermost visible lexical frame (used by C-style loops).
    ///
    /// @param name Binding identifier.
    /// @param value New compile-time value.
    fn assign_value(&mut self, name: &str, value: CompileValue) {
        for frame in self.scopes.iter_mut().rev() {
            if let Some(slot) = frame.get_mut(name) {
                *slot = value;
                return;
            }
        }
    }

    /// Looks up a compile-time binding from innermost to outermost scope.
    ///
    /// @param name Binding identifier.
    /// @return Reference to `CompileValue` if found.
    fn lookup_value(&self, name: &str) -> Option<&CompileValue> {
        for frame in self.scopes.iter().rev() {
            if let Some(val) = frame.get(name) {
                return Some(val);
            }
        }
        None
    }
}

/// Returns `true` if `gate` is a `qfree` gate whose written target(s) belong exclusively
/// to `deferred_targets` (meaning its uncomputation record was already merged into the parent).
///
/// @param gate Forward IR gate emitted by a deferred child `qfree` call.
/// @param deferred_targets Set of child ancilla `QubitId`s merged into the enclosing scope.
/// @return `true` when `gate` only mutates already-deferred child ancillas.
fn gate_writes_only_deferred(gate: &Gate, deferred_targets: &HashSet<QubitId>) -> bool {
    match gate {
        Gate::X(target) | Gate::Cx { target, .. } | Gate::Ccx { target, .. } => {
            deferred_targets.contains(target)
        }
        Gate::Swap(a, b) => deferred_targets.contains(a) && deferred_targets.contains(b),
        _ => false,
    }
}
