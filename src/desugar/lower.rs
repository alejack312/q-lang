//! Surface-AST to Core Quantum IR lowering pass with classical constant folding.
//!
//! Evaluates classical compile-time expressions (`Int`, `Float`, `Bool`, `Graph`,
//! `Array`), unrolls bounded `for` loops, inlines `circuit` invocations, and
//! desugars high-level dot-operator quantum algorithms into a flat `Circuit`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends desugar::algorithms, ir::circuit, ir::graph, syntax::ast, syntax::span

use crate::algorithms::adiabatic::synthesize_adiabatic_maxcut;
use crate::algorithms::bernstein_vazirani::{synthesize_bernstein_vazirani, OracleMode};
use crate::desugar::algorithms::{
    emit_inverse_qft, emit_qft, synthesize_continuous_quantum_walk,
    synthesize_discrete_quantum_walk, synthesize_grover_search, synthesize_qpe,
};
use crate::ir::circuit::{Circuit, Gate, QubitId, Readout, ReadoutKind};
use crate::ir::graph::Graph;
use crate::mbqc::graph_state::emit_graph_state_into;
use crate::syntax::ast::{
    BinaryOp, CallArgument, CircuitDecl, Expr, Program, Statement, UnaryOp,
};
use crate::syntax::span::Span;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fmt;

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
    Bool(bool),
    String(String),
    Array(Vec<CompileValue>),
    Graph(Graph),
    GraphNamespace,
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
}

impl Lowerer {
    /// Constructs a new `Lowerer` targeting a `Circuit` named `program_name`.
    ///
    /// @param program_name Logical name assigned to the generated IR `Circuit`.
    /// @return Fresh `Lowerer` seeded with built-in constants (`pi`, `Graph`).
    pub fn new(program_name: impl Into<String>) -> Self {
        let mut root = HashMap::new();
        root.insert("pi".to_string(), CompileValue::Float(PI));
        root.insert("Graph".to_string(), CompileValue::GraphNamespace);
        Self {
            circuit: Circuit::new(program_name),
            scopes: vec![root],
            circuit_decls: HashMap::new(),
            readout_counter: 0,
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
            Statement::Expression { expr, .. } => {
                let _ = self.lower_expr(expr, None)?;
                Ok(None)
            }
            Statement::Return { value, .. } => {
                let returned = match value {
                    Some(expr) => self.lower_expr(expr, None)?,
                    None => CompileValue::Void,
                };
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
                    self.define_value(variable.clone(), CompileValue::Int(i));
                    for inner in body {
                        if let Some(ret) = self.lower_statement(inner)? {
                            self.pop_scope();
                            return Ok(Some(ret));
                        }
                    }
                    self.pop_scope();
                }
                Ok(None)
            }
            Statement::If {
                condition,
                then_branch,
                else_branch,
                span,
            } => {
                let cond = self.expect_bool(condition, "if condition", *span)?;
                let branch = if cond { then_branch } else { else_branch };
                self.push_scope();
                for inner in branch {
                    if let Some(ret) = self.lower_statement(inner)? {
                        self.pop_scope();
                        return Ok(Some(ret));
                    }
                }
                self.pop_scope();
                Ok(None)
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
            Expr::ArrayLiteral { elements, .. } => {
                let mut items = Vec::with_capacity(elements.len());
                for elem in elements {
                    items.push(self.lower_expr(elem, None)?);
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
            (UnaryOp::Not, CompileValue::Bool(b)) => Ok(CompileValue::Bool(!b)),
            _ => Err(LowerError::new("Invalid operand for unary operator", span)),
        }
    }

    /// Constant-folds binary arithmetic, comparison, and boolean expressions.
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
            "Qubit" => Ok(CompileValue::Qubit(self.circuit.allocate_qubit())),
            "QRegister" => {
                let count = self.expect_int(arguments[0].get_value(), "QRegister size", span)?;
                if count <= 0 {
                    return Err(LowerError::new(
                        format!("QRegister size must be positive, got {}", count),
                        span,
                    ));
                }
                Ok(CompileValue::QRegister(
                    self.circuit.allocate_register(count as usize),
                ))
            }
            "h" | "x" | "y" | "z" | "s" | "t" => {
                let q = self.expect_qubit(arguments[0].get_value(), span)?;
                let gate = match callee {
                    "h" => Gate::H(q),
                    "x" => Gate::X(q),
                    "y" => Gate::Y(q),
                    "z" => Gate::Z(q),
                    "s" => Gate::S(q),
                    _ => Gate::T(q),
                };
                self.circuit.push_gate(gate);
                Ok(CompileValue::Void)
            }
            "rx" | "ry" | "rz" | "phase" => {
                let q = self.expect_qubit(arguments[0].get_value(), span)?;
                let angle = self.expect_float(arguments[1].get_value(), "angle", span)?;
                let gate = match callee {
                    "rx" => Gate::Rx(q, angle),
                    "ry" => Gate::Ry(q, angle),
                    "rz" => Gate::Rz(q, angle),
                    _ => Gate::Phase(q, angle),
                };
                self.circuit.push_gate(gate);
                Ok(CompileValue::Void)
            }
            "cx" | "cnot" | "cz" | "swap" => {
                let q0 = self.expect_qubit(arguments[0].get_value(), span)?;
                let q1 = self.expect_qubit(arguments[1].get_value(), span)?;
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
                self.circuit.push_gate(gate);
                Ok(CompileValue::Void)
            }
            "ccx" | "toffoli" => {
                let c0 = self.expect_qubit(arguments[0].get_value(), span)?;
                let c1 = self.expect_qubit(arguments[1].get_value(), span)?;
                let target = self.expect_qubit(arguments[2].get_value(), span)?;
                self.circuit.push_gate(Gate::Ccx {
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
                let name = self.allocate_readout_name(binding_hint, "measurement");
                self.circuit
                    .push_readout(Readout::new(name.clone(), qubits, ReadoutKind::Bitstring));
                Ok(CompileValue::ReadoutRef(name))
            }
            _ => self.inline_user_circuit(callee, arguments, binding_hint, span),
        }
    }

    /// Inlines a user-defined `circuit` body into the flat Core Quantum IR.
    ///
    /// @param callee Circuit name.
    /// @param arguments Evaluated call arguments.
    /// @param binding_hint Optional enclosing `let` name to rename the returned readout.
    /// @param span Call span.
    /// @return Returned `CompileValue` from the circuit body.
    fn inline_user_circuit(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        binding_hint: Option<&str>,
        span: Span,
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

        self.push_scope();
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
        self.pop_scope();

        // If the caller bound the returned readout (`let bell = bellPair();`), adopt that label.
        if let (Some(target_name), CompileValue::ReadoutRef(old_name)) = (binding_hint, &returned) {
            let mut updated: Vec<Readout> = self.circuit.get_readouts().to_vec();
            if let Some(slot) = updated.iter_mut().rev().find(|r| r.get_name() == old_name) {
                *slot = Readout::new(
                    target_name.to_string(),
                    slot.get_qubits().to_vec(),
                    slot.get_kind().clone(),
                );
                self.circuit = Circuit::from_parts(
                    self.circuit.get_name().to_string(),
                    self.circuit.get_num_qubits(),
                    self.circuit.get_gates().to_vec(),
                    updated,
                );
                return Ok(CompileValue::ReadoutRef(target_name.to_string()));
            }
        }

        Ok(returned)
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
            CompileValue::Array(items) => {
                self.lower_array_method(&items, method, arguments, binding_hint, span)
            }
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
            _ => Err(LowerError::new(
                format!("Unknown Graph method '{}'", method),
                span,
            )),
        }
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
            "length" => Ok(CompileValue::Int(items.len() as i64)),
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
            "h" | "x" | "y" | "z" | "s" | "t" => {
                let idx = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let q = reg[idx];
                let gate = match method {
                    "h" => Gate::H(q),
                    "x" => Gate::X(q),
                    "y" => Gate::Y(q),
                    "z" => Gate::Z(q),
                    "s" => Gate::S(q),
                    _ => Gate::T(q),
                };
                self.circuit.push_gate(gate);
                Ok(CompileValue::Void)
            }
            "rx" | "ry" | "rz" | "phase" => {
                let idx = self.expect_register_index(arguments[0].get_value(), reg.len(), span)?;
                let angle = self.expect_float(arguments[1].get_value(), "angle", span)?;
                let q = reg[idx];
                let gate = match method {
                    "rx" => Gate::Rx(q, angle),
                    "ry" => Gate::Ry(q, angle),
                    "rz" => Gate::Rz(q, angle),
                    _ => Gate::Phase(q, angle),
                };
                self.circuit.push_gate(gate);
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
                self.circuit.push_gate(gate);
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
                let name = self.allocate_readout_name(binding_hint, "bernstein_vazirani");
                synthesize_bernstein_vazirani(&mut self.circuit, reg, secret, mode, &name)
                    .map_err(|msg| LowerError::new(msg, span))?;
                Ok(CompileValue::ReadoutRef(name))
            }
            "measureAll" => {
                let name = self.allocate_readout_name(binding_hint, "register_measurement");
                self.circuit.push_readout(Readout::new(
                    name.clone(),
                    reg.to_vec(),
                    ReadoutKind::Bitstring,
                ));
                Ok(CompileValue::ReadoutRef(name))
            }
            _ => Err(LowerError::new(
                format!("Unknown QRegister method '{}'", method),
                span,
            )),
        }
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
