//! Static type checker and affine no-cloning verifier for `.ql` programs.
//!
//! Performs lexical-scope type inference and checks affine ownership of all
//! `Qubit` and `QRegister` bindings:
//! - Aliasing a qubit moves ownership so the original name cannot be reused.
//! - Multi-qubit gates and circuit calls reject duplicate qubit arguments.
//! - Measurement consumes quantum bindings so post-measurement gates fail at compile time.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends semantics::types, syntax::ast, syntax::span

use crate::semantics::types::{
    CircuitEffect, ConsumptionReason, OwnershipState, SemanticError, SemanticErrorKind, Type,
    ValueStage,
};
use crate::syntax::ast::{
    BinaryOp, CallArgument, CircuitDecl, Expr, LoopUpdate, Program, Statement, UnaryOp,
};
use crate::syntax::span::Span;
use std::collections::{HashMap, HashSet};

/// Canonical identity of a quantum operand (variable or indexed register element)
/// used to track ancilla computation dependencies across lexical scopes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DependencyKey {
    binding_id: usize,
    index: Option<i64>,
    label: String,
}

impl DependencyKey {
    /// Returns `true` if `self` and `other` may refer to the same physical qubit.
    ///
    /// @param other Another quantum dependency key.
    /// @return Whether the two keys alias or overlap.
    fn conflicts_with(&self, other: &DependencyKey) -> bool {
        if self.binding_id != other.binding_id {
            return false;
        }
        match (self.index, other.index) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        }
    }
}

/// Static uncomputation provenance tracked for a local quantum ancilla inside a circuit.
#[derive(Debug, Clone)]
struct AncillaProvenance {
    decl_span: Span,
    /// Records the first non-`qfree`, non-diagonal mutation (e.g. `H`, `Rx`, `Ry`, `Y`, `Channel`).
    non_qfree_mutated: Option<(String, Span)>,
    /// Computational-basis dependencies that must remain unmodified until scope exit.
    dependencies: Vec<DependencyKey>,
    /// Records the first basis-changing mutation to a dependency before scope exit.
    invalidated_dependency: Option<(String, Span)>,
}

impl AncillaProvenance {
    /// Creates a clean `qfree` ancilla provenance anchored at `decl_span`.
    ///
    /// @param decl_span Source span of the local allocation.
    /// @return Clean `AncillaProvenance`.
    fn clean(decl_span: Span) -> Self {
        Self {
            decl_span,
            non_qfree_mutated: None,
            dependencies: Vec::new(),
            invalidated_dependency: None,
        }
    }

    /// Creates an ancilla provenance already marked non-`qfree` (e.g. from `toGraphState`).
    ///
    /// @param decl_span Source span of the local allocation.
    /// @param reason Description of the non-`qfree` initializer.
    /// @return Non-`qfree` `AncillaProvenance`.
    fn non_qfree(decl_span: Span, reason: impl Into<String>) -> Self {
        Self {
            decl_span,
            non_qfree_mutated: Some((reason.into(), decl_span)),
            dependencies: Vec::new(),
            invalidated_dependency: None,
        }
    }

    /// Adds a computational-basis dependency if not already recorded.
    ///
    /// @param dep Dependency key to track.
    fn add_dependency(&mut self, dep: DependencyKey) {
        if !self
            .dependencies
            .iter()
            .any(|existing| existing.binding_id == dep.binding_id && existing.index == dep.index)
        {
            self.dependencies.push(dep);
        }
    }
}

/// Variable entry stored inside a lexical scope frame.
#[derive(Debug, Clone)]
struct Binding {
    id: usize,
    value_type: Type,
    ownership: OwnershipState,
    stage: ValueStage,
    is_const: bool,
    ancilla: Option<AncillaProvenance>,
}

/// Summary signature for a user-defined `circuit` declaration.
#[derive(Debug, Clone)]
struct CircuitSignature {
    effect: CircuitEffect,
    param_types: Vec<Type>,
    /// True at index `i` if parameter `i` is declared `const` (read-only borrow).
    param_const: Vec<bool>,
    /// True at index `i` if the circuit consumes (measures or moves) quantum parameter `i`.
    param_consumed: Vec<bool>,
    return_type: Type,
}

/// Canonical reference to a quantum operand used for duplicate-qubit detection.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum QuantumTarget {
    Variable(String),
    Indexed { register: String, index: i64 },
}

/// Static type checker and affine no-cloning verifier.
pub struct TypeChecker {
    scopes: Vec<HashMap<String, Binding>>,
    circuits: HashMap<String, CircuitSignature>,
    errors: Vec<SemanticError>,
    next_binding_id: usize,
    current_circuit_effect: Option<CircuitEffect>,
    current_circuit_name: Option<String>,
}

impl TypeChecker {
    /// Constructs a fresh `TypeChecker` seeded with built-in constants and namespaces.
    ///
    /// @return Initialized `TypeChecker`.
    pub fn new() -> Self {
        let mut checker = Self {
            scopes: vec![HashMap::new()],
            circuits: HashMap::new(),
            errors: Vec::new(),
            next_binding_id: 1,
            current_circuit_effect: None,
            current_circuit_name: None,
        };
        checker.define_binding("pi".to_string(), Type::Float);
        checker.define_binding("Graph".to_string(), Type::GraphNamespace);
        checker.define_binding("Hypergraph".to_string(), Type::HypergraphNamespace);
        checker.define_binding("Init".to_string(), Type::InitNamespace);
        checker.define_binding("DensityMatrix".to_string(), Type::DensityMatrixNamespace);
        checker.define_binding("Channel".to_string(), Type::ChannelNamespace);
        checker.define_binding("POVM".to_string(), Type::PovmNamespace);
        checker
    }

    /// Type-checks and no-cloning-verifies an entire `Program` AST.
    ///
    /// @param program Parsed `.ql` program AST.
    /// @return `Ok(())` if the program is well-typed and respects quantum linearity,
    ///         or `Err(Vec<SemanticError>)` listing all diagnostics found.
    pub fn check_program(mut self, program: &Program) -> Result<(), Vec<SemanticError>> {
        self.register_circuit_headers(program.get_circuits());

        for decl in program.get_circuits() {
            self.check_circuit_body(decl);
        }

        for stmt in program.get_statements() {
            self.check_statement(stmt, None);
        }

        if self.errors.is_empty() {
            Ok(())
        } else {
            Err(self.errors)
        }
    }

    /// Registers all circuit signatures before checking bodies so circuits can call each other.
    ///
    /// @param circuits Slice of all top-level `CircuitDecl` nodes.
    fn register_circuit_headers(&mut self, circuits: &[CircuitDecl]) {
        for decl in circuits {
            if self.circuits.contains_key(decl.get_name()) {
                self.push_error(
                    SemanticErrorKind::DuplicateDefinition,
                    format!("Circuit '{}' is already defined", decl.get_name()),
                    decl.get_span(),
                );
                continue;
            }
            let param_types: Vec<Type> = decl
                .get_parameters()
                .iter()
                .map(|p| Type::from_annotation(p.get_type_annotation()))
                .collect();
            let param_const: Vec<bool> = decl
                .get_parameters()
                .iter()
                .map(|p| p.is_const())
                .collect();
            let param_consumed = vec![false; param_types.len()];
            let return_type = Type::from_annotation(decl.get_return_type());
            self.circuits.insert(
                decl.get_name().to_string(),
                CircuitSignature {
                    effect: decl.get_effect(),
                    param_types,
                    param_const,
                    param_consumed,
                    return_type,
                },
            );
        }
    }

    /// Checks a single `circuit` body in a fresh lexical scope and records consumed parameters.
    ///
    /// @param decl Circuit declaration to check.
    fn check_circuit_body(&mut self, decl: &CircuitDecl) {
        let expected_return = Type::from_annotation(decl.get_return_type());
        let prev_effect = self.current_circuit_effect.replace(decl.get_effect());
        let prev_name = self
            .current_circuit_name
            .replace(decl.get_name().to_string());
        self.push_scope();

        let mut seen_params = HashSet::new();
        for param in decl.get_parameters() {
            if !seen_params.insert(param.get_name().to_string()) {
                self.push_error(
                    SemanticErrorKind::DuplicateDefinition,
                    format!(
                        "Duplicate parameter '{}' in circuit '{}'",
                        param.get_name(),
                        decl.get_name()
                    ),
                    param.get_span(),
                );
                continue;
            }
            self.define_binding_full(
                param.get_name().to_string(),
                Type::from_annotation(param.get_type_annotation()),
                param.is_const(),
                None,
                None,
            );
        }

        for stmt in decl.get_body() {
            self.check_statement(stmt, Some(&expected_return));
        }

        // Record which quantum parameters were consumed inside the circuit body.
        // `const` parameters are borrowed and never consumed.
        let consumed_flags: Vec<bool> = decl
            .get_parameters()
            .iter()
            .map(|p| {
                if p.is_const() {
                    false
                } else {
                    self.lookup_binding(p.get_name())
                        .is_some_and(|b| !matches!(b.ownership, OwnershipState::Available))
                }
            })
            .collect();

        if let Some(sig) = self.circuits.get_mut(decl.get_name()) {
            sig.param_consumed = consumed_flags;
        }

        self.validate_and_pop_circuit_scope();
        self.current_circuit_effect = prev_effect;
        self.current_circuit_name = prev_name;
    }

    /// Checks a single statement within the current lexical scope.
    ///
    /// @param stmt Statement AST node.
    /// @param expected_return Expected return type if inside a `circuit`, or `None` at top level.
    fn check_statement(&mut self, stmt: &Statement, expected_return: Option<&Type>) {
        match stmt {
            Statement::Let {
                name,
                type_annotation,
                value,
                span,
            } => {
                let (inferred, stage) = self.check_expr_staged(value);

                // Moving a quantum binding via `let b = a;` consumes `a` to uphold no-cloning.
                let mut moved_ancilla: Option<AncillaProvenance> = None;
                let mut moved_id: Option<usize> = None;
                if let Expr::Identifier {
                    name: source_name,
                    span: src_span,
                } = value
                {
                    if inferred.is_quantum_resource() {
                        self.reject_const_mutation(value, "let binding move", *src_span);
                        if let Some(src_binding) = self.lookup_binding(source_name).cloned() {
                            moved_ancilla = src_binding.ancilla;
                            moved_id = Some(src_binding.id);
                        }
                        self.mark_consumed(
                            source_name,
                            ConsumptionReason::Moved {
                                target: name.clone(),
                            },
                            *src_span,
                        );
                    }
                }

                let final_type = if let Some(ann) = type_annotation {
                    let declared = Type::from_annotation(ann);
                    if stage == ValueStage::Runtime
                        && declared != Type::Bit
                        && declared != Type::Bool
                    {
                        self.push_error(
                            SemanticErrorKind::StageMismatch,
                            format!(
                                "Cannot bind runtime classical value of type {} to compile-time '{}' of declared type {}",
                                inferred, name, declared
                            ),
                            *span,
                        );
                    } else if !inferred.is_compatible_with(&declared) {
                        self.push_error(
                            SemanticErrorKind::TypeMismatch,
                            format!(
                                "Cannot bind value of type {} to '{}' of declared type {}",
                                inferred, name, declared
                            ),
                            *span,
                        );
                    }
                    declared
                } else {
                    inferred
                };

                let final_stage = if final_type == Type::Bit {
                    ValueStage::Runtime
                } else {
                    stage
                };

                let ancilla = if !final_type.is_quantum_resource() {
                    None
                } else if moved_id.is_some() {
                    moved_ancilla
                } else if self.current_circuit_effect.is_some() {
                    Some(self.infer_ancilla_provenance(value, *span))
                } else {
                    None
                };

                self.define_binding_full_staged(
                    name.clone(),
                    final_type,
                    final_stage,
                    false,
                    ancilla,
                    moved_id,
                );
            }
            Statement::ParamDecl { name, count, span } => {
                if self
                    .scopes
                    .last()
                    .is_some_and(|frame| frame.contains_key(name))
                {
                    self.push_error(
                        SemanticErrorKind::DuplicateDefinition,
                        format!("Symbolic parameter '{}' is already declared in this scope", name),
                        *span,
                    );
                }
                let param_type = if let Some(count_expr) = count {
                    let (count_ty, count_stage) = self.check_expr_staged(count_expr);
                    if count_stage == ValueStage::Runtime {
                        self.push_error(
                            SemanticErrorKind::StageMismatch,
                            "Symbolic parameter array length must be a compile-time Int",
                            count_expr.get_span(),
                        );
                    } else if count_ty != Type::Int {
                        self.push_error(
                            SemanticErrorKind::TypeMismatch,
                            format!(
                                "Symbolic parameter array length must be Int, found {}",
                                count_ty
                            ),
                            count_expr.get_span(),
                        );
                    }
                    Type::Array(Box::new(Type::Param))
                } else {
                    Type::Param
                };
                self.define_binding(name.clone(), param_type);
            }
            Statement::Assign { name, value, span } => {
                let Some(existing) = self.lookup_binding(name).cloned() else {
                    self.push_error(
                        SemanticErrorKind::UndefinedSymbol,
                        format!("Undefined identifier '{}' in assignment", name),
                        *span,
                    );
                    let _ = self.check_expr_staged(value);
                    return;
                };
                if existing.value_type != Type::Bit {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!(
                            "Only runtime classical 'Bit' variables can be reassigned; '{}' has type {}",
                            name, existing.value_type
                        ),
                        *span,
                    );
                }
                let (val_ty, _) = self.check_expr_staged(value);
                if val_ty != Type::Bit {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!(
                            "Cannot assign value of type {} to Bit variable '{}'",
                            val_ty, name
                        ),
                        *span,
                    );
                }
            }
            Statement::Expression { expr, .. } => {
                let _ = self.check_expr_staged(expr);
            }
            Statement::Return { value, span } => {
                let actual = match value {
                    Some(expr) => {
                        let ty = self.check_expr(expr);
                        if ty.is_quantum_resource() {
                            self.reject_const_mutation(expr, "return", *span);
                            if let Expr::Identifier { name, .. } = expr {
                                self.mark_consumed(name, ConsumptionReason::Returned, *span);
                            }
                        }
                        ty
                    }
                    None => Type::Void,
                };
                match expected_return {
                    Some(expected) => {
                        if !actual.is_compatible_with(expected) {
                            self.push_error(
                                SemanticErrorKind::TypeMismatch,
                                format!(
                                    "Return type mismatch: expected {}, found {}",
                                    expected, actual
                                ),
                                *span,
                            );
                        }
                    }
                    None => {
                        self.push_error(
                            SemanticErrorKind::InvalidArguments,
                            "Cannot use 'return' outside a circuit declaration",
                            *span,
                        );
                    }
                }
            }
            Statement::ForRange {
                variable,
                start,
                end,
                body,
                span,
            } => {
                let (start_ty, start_stage) = self.check_expr_staged(start);
                let (end_ty, end_stage) = self.check_expr_staged(end);
                if start_stage == ValueStage::Runtime || end_stage == ValueStage::Runtime {
                    self.push_error(
                        SemanticErrorKind::StageMismatch,
                        "Loop range bounds must be compile-time Int values, not runtime measurement results",
                        *span,
                    );
                } else if start_ty != Type::Int || end_ty != Type::Int {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!(
                            "Loop range bounds must be Int..Int, found {}..{}",
                            start_ty, end_ty
                        ),
                        *span,
                    );
                }
                self.push_scope();
                self.define_binding(variable.clone(), Type::Int);
                for inner in body {
                    self.check_statement(inner, expected_return);
                }
                self.pop_block_scope();
            }
            Statement::ForCStyle {
                variable,
                init,
                condition,
                update_var,
                update,
                body,
                span,
            } => {
                let (init_ty, init_stage) = self.check_expr_staged(init);
                if init_stage == ValueStage::Runtime {
                    self.push_error(
                        SemanticErrorKind::StageMismatch,
                        "For-loop initializer must be a compile-time Int",
                        init.get_span(),
                    );
                } else if init_ty != Type::Int {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("For-loop initializer must be Int, found {}", init_ty),
                        init.get_span(),
                    );
                }
                self.push_scope();
                self.define_binding(variable.clone(), Type::Int);

                let (cond_ty, cond_stage) = self.check_expr_staged(condition);
                if cond_stage == ValueStage::Runtime {
                    self.push_error(
                        SemanticErrorKind::StageMismatch,
                        "For-loop condition must be a compile-time Bool (use 'while' for runtime Bit loops)",
                        condition.get_span(),
                    );
                } else if cond_ty != Type::Bool {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("For-loop condition must be Bool, found {}", cond_ty),
                        condition.get_span(),
                    );
                }

                if update_var != variable {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!(
                            "For-loop update targets '{}', expected loop variable '{}'",
                            update_var, variable
                        ),
                        *span,
                    );
                }

                match update {
                    LoopUpdate::Increment | LoopUpdate::Decrement => {}
                    LoopUpdate::AddAssign(rhs)
                    | LoopUpdate::SubAssign(rhs)
                    | LoopUpdate::Assign(rhs) => {
                        let (rhs_ty, rhs_stage) = self.check_expr_staged(rhs);
                        if rhs_stage == ValueStage::Runtime {
                            self.push_error(
                                SemanticErrorKind::StageMismatch,
                                "For-loop update expression must be a compile-time Int",
                                rhs.get_span(),
                            );
                        } else if rhs_ty != Type::Int {
                            self.push_error(
                                SemanticErrorKind::TypeMismatch,
                                format!("For-loop update expression must be Int, found {}", rhs_ty),
                                rhs.get_span(),
                            );
                        }
                    }
                }

                for inner in body {
                    self.check_statement(inner, expected_return);
                }
                self.pop_block_scope();
            }
            Statement::If {
                condition,
                then_branch,
                else_branch,
                span,
            } => {
                let (cond_ty, cond_stage) = self.check_expr_staged(condition);
                if cond_ty != Type::Bool && cond_ty != Type::Bit {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("If condition must be Bool or Bit, found {}", cond_ty),
                        *span,
                    );
                }
                let is_runtime = cond_stage == ValueStage::Runtime || cond_ty == Type::Bit;
                if is_runtime {
                    self.check_operation_effect(CircuitEffect::General, "runtime if", *span);
                    let pre_snap = self.snapshot_quantum_ownership();

                    self.push_scope();
                    for inner in then_branch {
                        self.check_statement(inner, expected_return);
                    }
                    self.pop_block_scope();
                    let then_snap = self.snapshot_quantum_ownership();

                    self.restore_quantum_ownership(&pre_snap);
                    self.push_scope();
                    for inner in else_branch {
                        self.check_statement(inner, expected_return);
                    }
                    self.pop_block_scope();
                    let else_snap = self.snapshot_quantum_ownership();

                    self.verify_balanced_branches(&then_snap, &else_snap, *span);
                    self.restore_quantum_ownership(&then_snap);
                } else {
                    self.push_scope();
                    for inner in then_branch {
                        self.check_statement(inner, expected_return);
                    }
                    self.pop_block_scope();

                    if !else_branch.is_empty() {
                        self.push_scope();
                        for inner in else_branch {
                            self.check_statement(inner, expected_return);
                        }
                        self.pop_block_scope();
                    }
                }
            }
            Statement::While {
                condition,
                max_iterations,
                body,
                span,
            } => {
                self.check_operation_effect(CircuitEffect::General, "while", *span);
                let (cond_ty, _cond_stage) = self.check_expr_staged(condition);
                if cond_ty != Type::Bool && cond_ty != Type::Bit {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("While condition must be Bool or Bit, found {}", cond_ty),
                        condition.get_span(),
                    );
                }
                if let Some(max_expr) = max_iterations {
                    let (max_ty, max_stage) = self.check_expr_staged(max_expr);
                    if max_stage == ValueStage::Runtime {
                        self.push_error(
                            SemanticErrorKind::StageMismatch,
                            "While loop max iteration bound must be a compile-time Int",
                            max_expr.get_span(),
                        );
                    } else if max_ty != Type::Int {
                        self.push_error(
                            SemanticErrorKind::TypeMismatch,
                            format!("While loop max iteration bound must be Int, found {}", max_ty),
                            max_expr.get_span(),
                        );
                    }
                }

                let pre_snap = self.snapshot_quantum_ownership();
                self.push_scope();
                for inner in body {
                    self.check_statement(inner, expected_return);
                }
                self.pop_block_scope();
                let post_snap = self.snapshot_quantum_ownership();

                self.verify_while_loop_invariant(&pre_snap, &post_snap, *span);
                self.restore_quantum_ownership(&pre_snap);
            }
        }
    }

    /// Type-checks an expression and returns both its semantic `Type` and `ValueStage`.
    ///
    /// @param expr Expression AST node.
    /// @return `(Type, ValueStage)` pair.
    fn check_expr_staged(&mut self, expr: &Expr) -> (Type, ValueStage) {
        match expr {
            Expr::IntLiteral { .. } => (Type::Int, ValueStage::Comptime),
            Expr::FloatLiteral { .. } => (Type::Float, ValueStage::Comptime),
            Expr::BoolLiteral { .. } => (Type::Bool, ValueStage::Comptime),
            Expr::StringLiteral { .. } => (Type::String, ValueStage::Comptime),
            Expr::Identifier { name, span } => self.check_identifier_read_staged(name, *span),
            Expr::ArrayLiteral { elements, span } => {
                (self.check_array_literal(elements, *span), ValueStage::Comptime)
            }
            Expr::Unary { op, operand, span } => self.check_unary_staged(*op, operand, *span),
            Expr::Binary {
                op,
                left,
                right,
                span,
            } => self.check_binary_staged(*op, left, right, *span),
            Expr::Call {
                callee,
                arguments,
                span,
            } => self.check_call_staged(callee, arguments, *span),
            Expr::AdjointCall {
                callee,
                arguments,
                span,
            } => (
                self.check_adjoint_call(callee, arguments, *span),
                ValueStage::Comptime,
            ),
            Expr::MethodCall {
                receiver,
                method,
                arguments,
                span,
            } => self.check_method_call_staged(receiver, method, arguments, *span),
            Expr::Index {
                target,
                index,
                span,
            } => (self.check_index(target, index, *span), ValueStage::Comptime),
        }
    }

    /// Type-checks an expression and returns its semantic `Type`.
    ///
    /// @param expr Expression AST node.
    /// @return Inferred semantic `Type` (falls back to `Type::Void` after recording an error).
    fn check_expr(&mut self, expr: &Expr) -> Type {
        self.check_expr_staged(expr).0
    }

    /// Validates that an identifier exists and, if quantum, has not been moved or measured.
    ///
    /// @param name Variable identifier.
    /// @param span Source span of the identifier reference.
    /// @return Binding's `(Type, ValueStage)`.
    fn check_identifier_read_staged(&mut self, name: &str, span: Span) -> (Type, ValueStage) {
        let Some(binding) = self.lookup_binding(name).cloned() else {
            self.push_error(
                SemanticErrorKind::UndefinedSymbol,
                format!("Undefined identifier '{}'", name),
                span,
            );
            return (Type::Void, ValueStage::Comptime);
        };

        if binding.value_type.is_quantum_resource() {
            if let OwnershipState::Consumed { reason, at } = &binding.ownership {
                match reason {
                    ConsumptionReason::Moved { target } => {
                        self.push_error(
                            SemanticErrorKind::NoCloningViolation,
                            format!(
                                "No-cloning violation: quantum value '{}' was moved into '{}' at {}",
                                name, target, at
                            ),
                            span,
                        );
                    }
                    ConsumptionReason::Measured => {
                        self.push_error(
                            SemanticErrorKind::UseAfterMeasure,
                            format!(
                                "Quantum value '{}' was already measured at {} and cannot be used in further quantum operations",
                                name, at
                            ),
                            span,
                        );
                    }
                    ConsumptionReason::Returned => {
                        self.push_error(
                            SemanticErrorKind::NoCloningViolation,
                            format!(
                                "No-cloning violation: quantum value '{}' was already returned at {}",
                                name, at
                            ),
                            span,
                        );
                    }
                    ConsumptionReason::ConsumedByCircuit { circuit_name } => {
                        self.push_error(
                            SemanticErrorKind::UseAfterMeasure,
                            format!(
                                "Quantum value '{}' was consumed by circuit '{}' at {}",
                                name, circuit_name, at
                            ),
                            span,
                        );
                    }
                }
            }
        }

        (binding.value_type, binding.stage)
    }

    /// Type-checks a homogeneous array literal `[e1, e2, ...]`.
    ///
    /// @param elements Slice of element expressions.
    /// @param span Source span of the array literal.
    /// @return `Type::Array(elem_type)`.
    fn check_array_literal(&mut self, elements: &[Expr], span: Span) -> Type {
        if elements.is_empty() {
            return Type::Array(Box::new(Type::Int));
        }
        let (mut elem_type, first_stage) = self.check_expr_staged(&elements[0]);
        if first_stage == ValueStage::Runtime {
            self.push_error(
                SemanticErrorKind::StageMismatch,
                "Runtime classical values cannot be stored in compile-time arrays",
                elements[0].get_span(),
            );
        }
        if elem_type == Type::Qubit {
            // Packing distinct Qubits `[q0, q1, ...]` produces an affine `QRegister`,
            // moving ownership of each identifier and rejecting duplicate targets.
            let mut seen = HashSet::new();
            for (idx, elem) in elements.iter().enumerate() {
                let ty = if idx == 0 {
                    Type::Qubit
                } else {
                    self.check_expr(elem)
                };
                if ty != Type::Qubit {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!(
                            "Qubit register literal expects Qubit elements, found {}",
                            ty
                        ),
                        elem.get_span(),
                    );
                    continue;
                }
                if let Some(target) = self.extract_quantum_target(elem) {
                    if !seen.insert(target.clone()) {
                        self.push_error(
                            SemanticErrorKind::NoCloningViolation,
                            "No-cloning violation: register literal cannot contain the same Qubit more than once",
                            elem.get_span(),
                        );
                    }
                }
                if let Expr::Identifier { name, .. } = elem {
                    self.reject_const_mutation(elem, "QRegister literal packing", elem.get_span());
                    self.mark_consumed(
                        name,
                        ConsumptionReason::Moved {
                            target: "QRegister".to_string(),
                        },
                        elem.get_span(),
                    );
                }
            }
            return Type::QRegister;
        }
        if elem_type.is_quantum_resource() {
            self.push_error(
                SemanticErrorKind::NoCloningViolation,
                "Arrays cannot store QRegister values directly",
                span,
            );
        }
        for elem in &elements[1..] {
            let (next_ty, next_stage) = self.check_expr_staged(elem);
            if next_stage == ValueStage::Runtime {
                self.push_error(
                    SemanticErrorKind::StageMismatch,
                    "Runtime classical values cannot be stored in compile-time arrays",
                    elem.get_span(),
                );
            }
            if let Some(widened) = elem_type.widen_with(&next_ty) {
                elem_type = widened;
            } else {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!(
                        "Inconsistent array element type: expected {}, found {}",
                        elem_type, next_ty
                    ),
                    elem.get_span(),
                );
            }
        }
        Type::Array(Box::new(elem_type))
    }

    /// Type-checks unary `-` and `!` expressions with stage propagation.
    ///
    /// @param op Unary operator.
    /// @param operand Operand expression.
    /// @param span Source span.
    /// @return `(Type, ValueStage)` result pair.
    fn check_unary_staged(&mut self, op: UnaryOp, operand: &Expr, span: Span) -> (Type, ValueStage) {
        let (ty, stage) = self.check_expr_staged(operand);
        match op {
            UnaryOp::Negate => {
                if stage == ValueStage::Runtime {
                    self.push_error(
                        SemanticErrorKind::StageMismatch,
                        "Unary '-' cannot be applied to a runtime classical value",
                        span,
                    );
                } else if !ty.is_numeric() && ty != Type::Param {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("Unary '-' requires Int, Float, or Param, found {}", ty),
                        span,
                    );
                }
                (ty, ValueStage::Comptime)
            }
            UnaryOp::Not => {
                if ty == Type::Bit {
                    return (Type::Bool, ValueStage::Runtime);
                }
                if ty != Type::Bool {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("Unary '!' requires Bool or Bit, found {}", ty),
                        span,
                    );
                }
                (Type::Bool, stage)
            }
        }
    }

    /// Type-checks binary arithmetic, comparison, and boolean expressions with stage propagation.
    ///
    /// @param op Binary operator.
    /// @param left Left operand expression.
    /// @param right Right operand expression.
    /// @param span Source span.
    /// @return `(Type, ValueStage)` result pair.
    fn check_binary_staged(
        &mut self,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> (Type, ValueStage) {
        let (lhs, lhs_stage) = self.check_expr_staged(left);
        let (rhs, rhs_stage) = self.check_expr_staged(right);
        let combined_stage = lhs_stage.combine(rhs_stage);
        match op {
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div | BinaryOp::Rem => {
                if combined_stage == ValueStage::Runtime {
                    self.push_error(
                        SemanticErrorKind::StageMismatch,
                        "Arithmetic operators require compile-time numeric operands, not runtime Bit values",
                        span,
                    );
                    return (Type::Int, ValueStage::Runtime);
                }
                if lhs == Type::Param || rhs == Type::Param {
                    match op {
                        BinaryOp::Add | BinaryOp::Sub => {
                            let lhs_ok = lhs == Type::Param || lhs.is_numeric();
                            let rhs_ok = rhs == Type::Param || rhs.is_numeric();
                            if !lhs_ok || !rhs_ok {
                                self.push_error(
                                    SemanticErrorKind::TypeMismatch,
                                    format!(
                                        "Symbolic parameter arithmetic requires numeric or Param operands, found {} and {}",
                                        lhs, rhs
                                    ),
                                    span,
                                );
                            }
                            return (Type::Param, ValueStage::Comptime);
                        }
                        BinaryOp::Mul => {
                            if lhs == Type::Param && rhs == Type::Param {
                                self.push_error(
                                    SemanticErrorKind::TypeMismatch,
                                    "Non-linear parameter product is not supported: symbolic Param expressions must be affine linear",
                                    span,
                                );
                            } else if !lhs.is_numeric() && !rhs.is_numeric() {
                                self.push_error(
                                    SemanticErrorKind::TypeMismatch,
                                    format!(
                                        "Symbolic Param can only be scaled by Int or Float, found {} and {}",
                                        lhs, rhs
                                    ),
                                    span,
                                );
                            }
                            return (Type::Param, ValueStage::Comptime);
                        }
                        BinaryOp::Div => {
                            if rhs == Type::Param {
                                self.push_error(
                                    SemanticErrorKind::TypeMismatch,
                                    "Cannot divide by symbolic Param: parameter expressions must be affine linear",
                                    span,
                                );
                            } else if !rhs.is_numeric() {
                                self.push_error(
                                    SemanticErrorKind::TypeMismatch,
                                    format!(
                                        "Symbolic Param can only be divided by Int or Float, found {}",
                                        rhs
                                    ),
                                    span,
                                );
                            }
                            return (Type::Param, ValueStage::Comptime);
                        }
                        BinaryOp::Rem => {
                            self.push_error(
                                SemanticErrorKind::TypeMismatch,
                                "Modulo '%' is not supported on symbolic Param expressions",
                                span,
                            );
                            return (Type::Param, ValueStage::Comptime);
                        }
                        _ => {}
                    }
                }
                if !lhs.is_numeric() || !rhs.is_numeric() {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("Arithmetic operator requires numeric operands, found {} and {}", lhs, rhs),
                        span,
                    );
                    return (Type::Float, ValueStage::Comptime);
                }
                if lhs == Type::Float || rhs == Type::Float {
                    (Type::Float, ValueStage::Comptime)
                } else {
                    (Type::Int, ValueStage::Comptime)
                }
            }
            BinaryOp::Lt | BinaryOp::Lte | BinaryOp::Gt | BinaryOp::Gte => {
                if combined_stage == ValueStage::Runtime {
                    self.push_error(
                        SemanticErrorKind::StageMismatch,
                        "Ordering comparisons require compile-time numeric operands, not runtime Bit values",
                        span,
                    );
                    return (Type::Bool, ValueStage::Runtime);
                }
                if !lhs.is_numeric() || !rhs.is_numeric() {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("Comparison requires numeric operands, found {} and {}", lhs, rhs),
                        span,
                    );
                }
                (Type::Bool, ValueStage::Comptime)
            }
            BinaryOp::Eq | BinaryOp::Neq => {
                if lhs == Type::Param || rhs == Type::Param {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        "Cannot compare symbolic Param values at compile time",
                        span,
                    );
                    return (Type::Bool, ValueStage::Comptime);
                }
                if (lhs == Type::Bit && rhs == Type::Int) || (lhs == Type::Int && rhs == Type::Bit) {
                    let int_expr = if lhs == Type::Int { left } else { right };
                    let int_stage = if lhs == Type::Int { lhs_stage } else { rhs_stage };
                    if int_stage == ValueStage::Runtime {
                        self.push_error(
                            SemanticErrorKind::StageMismatch,
                            "Bit equality comparison requires a compile-time 0 or 1 operand",
                            int_expr.get_span(),
                        );
                    } else if let Expr::IntLiteral { value, span: lit_span } = int_expr {
                        if *value != 0 && *value != 1 {
                            self.push_error(
                                SemanticErrorKind::InvalidArguments,
                                format!("Bit can only be compared with 0 or 1, found {}", value),
                                *lit_span,
                            );
                        }
                    }
                    return (Type::Bool, ValueStage::Runtime);
                }
                if lhs == Type::Bit && rhs == Type::Bit {
                    return (Type::Bool, ValueStage::Runtime);
                }
                if !lhs.is_compatible_with(&rhs) && !rhs.is_compatible_with(&lhs) {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("Cannot compare incompatible types {} and {}", lhs, rhs),
                        span,
                    );
                }
                (Type::Bool, combined_stage)
            }
            BinaryOp::And | BinaryOp::Or => {
                let lhs_ok = lhs == Type::Bool || lhs == Type::Bit;
                let rhs_ok = rhs == Type::Bool || rhs == Type::Bit;
                if !lhs_ok || !rhs_ok {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("Logical operator requires Bool or Bit operands, found {} and {}", lhs, rhs),
                        span,
                    );
                }
                let out_stage = if lhs == Type::Bit || rhs == Type::Bit {
                    ValueStage::Runtime
                } else {
                    combined_stage
                };
                (Type::Bool, out_stage)
            }
        }
    }

    /// Type-checks direct calls: built-in constructors, quantum gates, `measure`, `measureBit`, `reset`, and `circuit`s.
    ///
    /// @param callee Function/gate/circuit identifier.
    /// @param arguments Call arguments slice.
    /// @param span Source span of the call.
    /// @return `(Type, ValueStage)` result pair.
    fn check_call_staged(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> (Type, ValueStage) {
        match callee {
            "measureBit" => {
                self.check_operation_effect(CircuitEffect::General, "measureBit", span);
                if arguments.len() != 1 {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!("'measureBit' expects 1 Qubit argument, found {}", arguments.len()),
                        span,
                    );
                    for arg in arguments {
                        self.check_expr(arg.get_value());
                    }
                    return (Type::Bit, ValueStage::Runtime);
                }
                let arg_ty = self.check_expr(arguments[0].get_value());
                self.reject_const_mutation(arguments[0].get_value(), "measureBit", span);
                if let Some(dep_key) = self.extract_dependency_key(arguments[0].get_value()) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if arg_ty != Type::Qubit {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("measureBit(...) expects Qubit, found {}", arg_ty),
                        arguments[0].get_span(),
                    );
                } else if let Expr::Identifier { name, .. } = arguments[0].get_value() {
                    self.mark_consumed(name, ConsumptionReason::Measured, arguments[0].get_span());
                }
                (Type::Bit, ValueStage::Runtime)
            }
            "reset" => {
                self.check_operation_effect(CircuitEffect::General, "reset", span);
                if arguments.len() != 1 {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!("'reset' expects 1 Qubit argument, found {}", arguments.len()),
                        span,
                    );
                    for arg in arguments {
                        self.check_expr(arg.get_value());
                    }
                    return (Type::Void, ValueStage::Comptime);
                }
                self.check_reset_target(arguments[0].get_value(), span);
                (Type::Void, ValueStage::Comptime)
            }
            _ => {
                let ty = self.check_call(callee, arguments, span);
                let stage = if ty == Type::Bit {
                    ValueStage::Runtime
                } else {
                    ValueStage::Comptime
                };
                (ty, stage)
            }
        }
    }

    /// Type-checks direct calls: built-in constructors, quantum gates, `measure`, and `circuit`s.
    ///
    /// @param callee Function/gate/circuit identifier.
    /// @param arguments Call arguments slice.
    /// @param span Source span of the call.
    /// @return Result semantic type.
    fn check_call(&mut self, callee: &str, arguments: &[CallArgument], span: Span) -> Type {
        match callee {
            "Qubit" => {
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "Qubit() takes 0 arguments",
                        span,
                    );
                }
                Type::Qubit
            }
            "QRegister" => {
                self.expect_positional_types(callee, arguments, &[Type::Int], span);
                Type::QRegister
            }
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                self.expect_positional_types(callee, arguments, &[Type::Qubit], span);
                if let Some(arg) = arguments.first() {
                    self.check_single_qubit_gate_effects(callee, arg.get_value(), span);
                }
                Type::Void
            }
            "rx" | "ry" | "rz" | "phase" => {
                self.expect_positional_types(callee, arguments, &[Type::Qubit, Type::Param], span);
                if let Some(arg) = arguments.first() {
                    self.check_single_qubit_gate_effects(callee, arg.get_value(), span);
                }
                Type::Void
            }
            "cx" | "cnot" | "cz" | "swap" => {
                self.expect_positional_types(callee, arguments, &[Type::Qubit, Type::Qubit], span);
                self.reject_duplicate_quantum_operands(callee, arguments, span);
                if arguments.len() == 2 {
                    self.check_two_qubit_gate_effects(
                        callee,
                        arguments[0].get_value(),
                        arguments[1].get_value(),
                        span,
                    );
                }
                Type::Void
            }
            "cphase" => {
                self.expect_positional_types(
                    callee,
                    arguments,
                    &[Type::Qubit, Type::Qubit, Type::Param],
                    span,
                );
                self.reject_duplicate_quantum_operands(
                    callee,
                    &arguments[..arguments.len().min(2)],
                    span,
                );
                if arguments.len() >= 2 {
                    self.check_two_qubit_gate_effects(
                        callee,
                        arguments[0].get_value(),
                        arguments[1].get_value(),
                        span,
                    );
                }
                Type::Void
            }
            "ccx" | "toffoli" => {
                self.expect_positional_types(
                    callee,
                    arguments,
                    &[Type::Qubit, Type::Qubit, Type::Qubit],
                    span,
                );
                self.reject_duplicate_quantum_operands(callee, arguments, span);
                if arguments.len() == 3 {
                    self.check_operation_effect(CircuitEffect::QFree, callee, span);
                    self.reject_const_mutation(arguments[2].get_value(), callee, span);
                    self.record_qfree_write(
                        arguments[2].get_value(),
                        &[arguments[0].get_value(), arguments[1].get_value()],
                        span,
                    );
                }
                Type::Void
            }
            "measure" => {
                self.check_operation_effect(CircuitEffect::General, "measure", span);
                if arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "measure(...) requires at least one Qubit or QRegister argument",
                        span,
                    );
                    return Type::Measurement;
                }
                self.reject_duplicate_quantum_operands(callee, arguments, span);
                for arg in arguments {
                    let arg_ty = self.check_expr(arg.get_value());
                    if !arg_ty.is_quantum_resource() {
                        self.push_error(
                            SemanticErrorKind::TypeMismatch,
                            format!(
                                "measure(...) expects Qubit or QRegister, found {}",
                                arg_ty
                            ),
                            arg.get_span(),
                        );
                    } else {
                        self.reject_const_mutation(arg.get_value(), "measure", arg.get_span());
                        if let Some(dep_key) = self.extract_dependency_key(arg.get_value()) {
                            self.notify_basis_mutation(&dep_key, arg.get_span());
                        }
                        if let Expr::Identifier { name, .. } = arg.get_value() {
                            self.mark_consumed(name, ConsumptionReason::Measured, arg.get_span());
                        }
                    }
                }
                Type::Measurement
            }
            "applyChannel" => {
                self.check_operation_effect(CircuitEffect::General, "applyChannel", span);
                if arguments.len() < 2 {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "applyChannel(channel, target...) requires a Channel and at least one Qubit or QRegister",
                        span,
                    );
                    for arg in arguments {
                        self.check_expr(arg.get_value());
                    }
                    return Type::Void;
                }
                let ch_ty = self.check_expr(arguments[0].get_value());
                if ch_ty != Type::Channel {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!("First argument to applyChannel expects Channel, found {}", ch_ty),
                        arguments[0].get_span(),
                    );
                }
                self.check_channel_target_args("applyChannel", &arguments[1..], span);
                Type::Void
            }
            "measurePovm" => {
                self.check_operation_effect(CircuitEffect::General, "measurePovm", span);
                if arguments.len() != 2 {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "measurePovm(target, povm) expects 2 arguments",
                        span,
                    );
                    for arg in arguments {
                        self.check_expr(arg.get_value());
                    }
                    return Type::Measurement;
                }
                let target_ty = self.check_expr(arguments[0].get_value());
                if !target_ty.is_quantum_resource() {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!(
                            "measurePovm first argument expects Qubit or QRegister, found {}",
                            target_ty
                        ),
                        arguments[0].get_span(),
                    );
                } else {
                    self.reject_const_mutation(
                        arguments[0].get_value(),
                        "measurePovm",
                        arguments[0].get_span(),
                    );
                    if let Some(dep_key) = self.extract_dependency_key(arguments[0].get_value()) {
                        self.notify_basis_mutation(&dep_key, arguments[0].get_span());
                    }
                    if let Expr::Identifier { name, .. } = arguments[0].get_value() {
                        self.mark_consumed(
                            name,
                            ConsumptionReason::Measured,
                            arguments[0].get_span(),
                        );
                    }
                }
                let povm_ty = self.check_expr(arguments[1].get_value());
                if povm_ty != Type::Povm {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!(
                            "measurePovm second argument expects POVM, found {}",
                            povm_ty
                        ),
                        arguments[1].get_span(),
                    );
                }
                Type::Measurement
            }
            _ => self.check_user_circuit_call(callee, arguments, span),
        }
    }

    /// Type-checks an `adjoint circuitName(args...)` unitary inverse call.
    ///
    /// @param callee Target circuit identifier.
    /// @param arguments Call arguments.
    /// @param span Source span of the adjoint call.
    /// @return `Type::Void`.
    fn check_adjoint_call(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        let Some(signature) = self.circuits.get(callee).cloned() else {
            self.push_error(
                SemanticErrorKind::UndefinedSymbol,
                format!("Undefined circuit '{}' in adjoint call", callee),
                span,
            );
            return Type::Void;
        };

        if signature.effect == CircuitEffect::General {
            self.push_error(
                SemanticErrorKind::EffectViolation,
                format!(
                    "Cannot take adjoint of general circuit '{}'; mark it 'mfree' or 'qfree'",
                    callee
                ),
                span,
            );
        }
        if signature.return_type != Type::Void {
            self.push_error(
                SemanticErrorKind::InvalidArguments,
                format!(
                    "Adjoint call requires a Void-returning unitary circuit, but '{}' returns {}",
                    callee, signature.return_type
                ),
                span,
            );
        }

        self.check_user_circuit_call(callee, arguments, span);
        Type::Void
    }

    /// Type-checks a call to a user-defined `circuit` and checks effects, `const`, duplicate,
    /// consumed, and ancilla-dependency rules.
    ///
    /// @param callee Circuit identifier.
    /// @param arguments Call arguments.
    /// @param span Source span.
    /// @return Declared return type of the circuit.
    fn check_user_circuit_call(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        let Some(signature) = self.circuits.get(callee).cloned() else {
            self.push_error(
                SemanticErrorKind::UndefinedSymbol,
                format!("Undefined function or circuit '{}'", callee),
                span,
            );
            return Type::Void;
        };

        self.check_operation_effect(signature.effect, callee, span);

        if arguments.len() != signature.param_types.len() {
            self.push_error(
                SemanticErrorKind::InvalidArguments,
                format!(
                    "Circuit '{}' expects {} argument(s), found {}",
                    callee,
                    signature.param_types.len(),
                    arguments.len()
                ),
                span,
            );
            return signature.return_type;
        }

        self.reject_duplicate_quantum_operands(callee, arguments, span);

        let mut const_quantum_exprs: Vec<&Expr> = Vec::new();
        let mut mutable_quantum_exprs: Vec<&Expr> = Vec::new();

        for (index, (arg, expected)) in arguments
            .iter()
            .zip(signature.param_types.iter())
            .enumerate()
        {
            let (actual, arg_stage) = self.check_expr_staged(arg.get_value());
            if arg_stage == ValueStage::Runtime && *expected != Type::Bit {
                self.push_error(
                    SemanticErrorKind::StageMismatch,
                    format!(
                        "Argument {} to circuit '{}' requires compile-time {}, found runtime {}",
                        index + 1,
                        callee,
                        expected,
                        actual
                    ),
                    arg.get_span(),
                );
            } else if !actual.is_compatible_with(expected) {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!(
                        "Argument {} to circuit '{}' expects {}, found {}",
                        index + 1,
                        callee,
                        expected,
                        actual
                    ),
                    arg.get_span(),
                );
            }
            let param_is_const = signature.param_const.get(index).copied().unwrap_or(false);
            if expected.is_quantum_resource() {
                if param_is_const {
                    const_quantum_exprs.push(arg.get_value());
                } else {
                    self.reject_const_mutation(
                        arg.get_value(),
                        &format!("non-const parameter {} of '{}'", index + 1, callee),
                        arg.get_span(),
                    );
                    mutable_quantum_exprs.push(arg.get_value());
                }
            }
            if !param_is_const && signature.param_consumed.get(index).copied().unwrap_or(false) {
                if let Some(dep_key) = self.extract_dependency_key(arg.get_value()) {
                    self.notify_basis_mutation(&dep_key, arg.get_span());
                }
                if let Expr::Identifier { name, .. } = arg.get_value() {
                    self.mark_consumed(
                        name,
                        ConsumptionReason::ConsumedByCircuit {
                            circuit_name: callee.to_string(),
                        },
                        arg.get_span(),
                    );
                }
            }
        }

        // Propagate ancilla writes and dependency mutations for non-`const` quantum arguments.
        if signature.effect == CircuitEffect::QFree && mutable_quantum_exprs.len() == 1 {
            self.record_qfree_write(mutable_quantum_exprs[0], &const_quantum_exprs, span);
        } else {
            for target_expr in mutable_quantum_exprs {
                self.record_non_qfree_write(target_expr, callee, span);
            }
        }

        signature.return_type
    }

    /// Type-checks dot-operator method invocations and propagates evaluation stages.
    ///
    /// Special-cases `q.reset()` so a `Measured` qubit can be restored to `Available`
    /// without triggering `UseAfterMeasure`, while still rejecting `Moved` qubits.
    ///
    /// @param receiver Receiver expression before `.`.
    /// @param method Method name after `.`.
    /// @param arguments Positional or named call arguments.
    /// @param span Source span of the method call.
    /// @return `(Type, ValueStage)` result pair.
    fn check_method_call_staged(
        &mut self,
        receiver: &Expr,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> (Type, ValueStage) {
        if method == "reset" {
            if let Expr::Identifier { name, .. } = receiver {
                if let Some(binding) = self.lookup_binding(name).cloned() {
                    if binding.value_type == Type::Qubit {
                        if !arguments.is_empty() {
                            self.push_error(
                                SemanticErrorKind::InvalidArguments,
                                "Qubit.reset() takes 0 arguments",
                                span,
                            );
                            for arg in arguments {
                                self.check_expr(arg.get_value());
                            }
                        }
                        self.check_reset_target(receiver, span);
                        return (Type::Void, ValueStage::Comptime);
                    }
                }
            }
        }
        let ty = self.check_method_call(receiver, method, arguments, span);
        let stage = if ty == Type::Bit {
            ValueStage::Runtime
        } else {
            ValueStage::Comptime
        };
        (ty, stage)
    }

    /// Type-checks dot-operator method invocations on `Graph`, `Array<T>`, and `QRegister`.
    ///
    /// @param receiver Receiver expression before `.`.
    /// @param method Method name after `.`.
    /// @param arguments Positional or named call arguments.
    /// @param span Source span of the method call.
    /// @return Return semantic type of the method.
    fn check_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        let receiver_ty = self.check_expr(receiver);
        match receiver_ty {
            Type::GraphNamespace => self.check_graph_static_method(method, arguments, span),
            Type::Graph => self.check_graph_instance_method(method, arguments, span),
            Type::HypergraphNamespace => {
                self.check_hypergraph_static_method(method, arguments, span)
            }
            Type::Hypergraph => self.check_hypergraph_instance_method(method, arguments, span),
            Type::InitNamespace => self.check_init_static_method(method, arguments, span),
            Type::DensityMatrixNamespace => {
                self.check_density_matrix_static_method(method, arguments, span)
            }
            Type::DensityMatrix => self.check_density_matrix_instance_method(method, arguments, span),
            Type::ChannelNamespace => self.check_channel_static_method(method, arguments, span),
            Type::Channel => self.check_channel_instance_method(method, arguments, span),
            Type::PovmNamespace => self.check_povm_static_method(method, arguments, span),
            Type::Povm => self.check_povm_instance_method(method, arguments, span),
            Type::Qubit => self.check_qubit_method(receiver, method, arguments, span),
            Type::Array(_) => self.check_array_method(method, arguments, span),
            Type::QRegister => self.check_register_method(receiver, method, arguments, span),
            other => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Type {} has no method '{}'", other, method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks static `Graph.*` factory constructors.
    ///
    /// @param method Constructor name (`complete`, `cycle`, `hypercube`, `fromEdges`).
    /// @param arguments Constructor arguments.
    /// @param span Source span.
    /// @return `Type::Graph`.
    fn check_graph_static_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "complete" | "cycle" | "hypercube" | "productState" | "lattice2d" => {
                self.expect_positional_types(
                    &format!("Graph.{}", method),
                    arguments,
                    &[Type::Int],
                    span,
                );
                Type::Graph
            }
            "erdosRenyi" => {
                self.check_named_or_positional(
                    "Graph.erdosRenyi",
                    arguments,
                    &[
                        ("n", Type::Int, true),
                        ("avgDegree", Type::Float, true),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
                Type::Graph
            }
            "brickwork" => {
                self.expect_positional_types(
                    "Graph.brickwork",
                    arguments,
                    &[Type::Int, Type::Int],
                    span,
                );
                Type::Graph
            }
            "fromEdges" => {
                self.expect_positional_types(
                    "Graph.fromEdges",
                    arguments,
                    &[Type::Int, Type::Array(Box::new(Type::Array(Box::new(Type::Int))))],
                    span,
                );
                Type::Graph
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Graph has no static constructor '{}'", method),
                    span,
                );
                Type::Graph
            }
        }
    }

    /// Type-checks dot-operator quantum walk methods on a `Graph` instance.
    ///
    /// @param method Method name (`quantumWalk`, `continuousQuantumWalk`).
    /// @param arguments Positional or named arguments.
    /// @param span Source span.
    /// @return `Type::WalkResult`.
    fn check_graph_instance_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "quantumWalk" => {
                self.check_operation_effect(CircuitEffect::General, "Graph.quantumWalk", span);
                self.check_named_or_positional(
                    "Graph.quantumWalk",
                    arguments,
                    &[
                        ("marked", Type::Array(Box::new(Type::Int)), true),
                        ("steps", Type::Int, true),
                    ],
                    span,
                );
                Type::WalkResult
            }
            "continuousQuantumWalk" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "Graph.continuousQuantumWalk",
                    span,
                );
                self.check_named_or_positional(
                    "Graph.continuousQuantumWalk",
                    arguments,
                    &[
                        ("marked", Type::Array(Box::new(Type::Int)), true),
                        ("time", Type::Float, true),
                        ("gamma", Type::Float, false),
                    ],
                    span,
                );
                Type::WalkResult
            }
            "toGraphState" => {
                self.check_operation_effect(CircuitEffect::MFree, "Graph.toGraphState", span);
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "Graph.toGraphState() takes 0 arguments",
                        span,
                    );
                }
                Type::QRegister
            }
            "maxCutAdiabatic" => {
                self.check_operation_effect(CircuitEffect::General, "Graph.maxCutAdiabatic", span);
                self.check_named_or_positional(
                    "Graph.maxCutAdiabatic",
                    arguments,
                    &[("time", Type::Float, true), ("steps", Type::Int, true)],
                    span,
                );
                Type::Measurement
            }
            "numVertices" | "numEdges" => {
                self.expect_positional_types(&format!("Graph.{}", method), arguments, &[], span);
                Type::Int
            }
            "toHypergraph" => {
                self.expect_positional_types("Graph.toHypergraph", arguments, &[], span);
                Type::Hypergraph
            }
            "iqp" => {
                self.check_operation_effect(CircuitEffect::General, "Graph.iqp", span);
                self.check_named_or_positional(
                    "Graph.iqp",
                    arguments,
                    &[("init", Type::Init, true)],
                    span,
                );
                Type::Measurement
            }
            "toIqpState" => {
                self.check_operation_effect(CircuitEffect::MFree, "Graph.toIqpState", span);
                self.check_named_or_positional(
                    "Graph.toIqpState",
                    arguments,
                    &[("init", Type::Init, true)],
                    span,
                );
                Type::QRegister
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Graph has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks static `Hypergraph.*` connectivity family factories.
    ///
    /// @param method Factory method name.
    /// @param arguments Factory arguments.
    /// @param span Source span.
    /// @return `Type::Hypergraph`.
    fn check_hypergraph_static_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "productState" | "lattice2d" | "complete" => {
                self.expect_positional_types(
                    &format!("Hypergraph.{}", method),
                    arguments,
                    &[Type::Int],
                    span,
                );
            }
            "erdosRenyi" => {
                self.check_named_or_positional(
                    "Hypergraph.erdosRenyi",
                    arguments,
                    &[
                        ("n", Type::Int, true),
                        ("avgDegree", Type::Float, true),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
            }
            "fromGraph" => {
                self.expect_positional_types(
                    "Hypergraph.fromGraph",
                    arguments,
                    &[Type::Graph],
                    span,
                );
            }
            "fromGenerators" => {
                self.expect_positional_types(
                    "Hypergraph.fromGenerators",
                    arguments,
                    &[
                        Type::Int,
                        Type::Array(Box::new(Type::Array(Box::new(Type::Int)))),
                    ],
                    span,
                );
            }
            "boundedDegree" => {
                self.check_named_or_positional(
                    "Hypergraph.boundedDegree",
                    arguments,
                    &[
                        ("n", Type::Int, true),
                        ("m", Type::Int, true),
                        ("maxWeight", Type::Int, true),
                        ("maxDegree", Type::Int, true),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
            }
            "dense" => {
                self.check_named_or_positional(
                    "Hypergraph.dense",
                    arguments,
                    &[
                        ("n", Type::Int, true),
                        ("m", Type::Int, true),
                        ("expectedWeight", Type::Float, true),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
            }
            "community" => {
                self.check_named_or_positional(
                    "Hypergraph.community",
                    arguments,
                    &[
                        ("n", Type::Int, true),
                        ("m", Type::Int, true),
                        ("numBlocks", Type::Int, true),
                        ("pIntra", Type::Float, true),
                        ("pInter", Type::Float, true),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
            }
            "symmetric" => {
                self.check_named_or_positional(
                    "Hypergraph.symmetric",
                    arguments,
                    &[
                        ("n", Type::Int, true),
                        ("m", Type::Int, true),
                        ("parity", Type::String, true),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Hypergraph has no static constructor '{}'", method),
                    span,
                );
            }
        }
        Type::Hypergraph
    }

    /// Type-checks instance methods on `Hypergraph` (`iqp`, `toIqpState`, `expectation`, dimensions).
    ///
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_hypergraph_instance_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "numQubits" | "numGenerators" => {
                self.expect_positional_types(
                    &format!("Hypergraph.{}", method),
                    arguments,
                    &[],
                    span,
                );
                Type::Int
            }
            "iqp" => {
                self.check_operation_effect(CircuitEffect::General, "Hypergraph.iqp", span);
                self.check_named_or_positional(
                    "Hypergraph.iqp",
                    arguments,
                    &[("init", Type::Init, true)],
                    span,
                );
                Type::Measurement
            }
            "toIqpState" => {
                self.check_operation_effect(CircuitEffect::MFree, "Hypergraph.toIqpState", span);
                self.check_named_or_positional(
                    "Hypergraph.toIqpState",
                    arguments,
                    &[("init", Type::Init, true)],
                    span,
                );
                Type::QRegister
            }
            "expectation" => {
                self.check_named_or_positional(
                    "Hypergraph.expectation",
                    arguments,
                    &[
                        ("init", Type::Init, true),
                        ("zWord", Type::Array(Box::new(Type::Int)), true),
                        ("samples", Type::Int, false),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
                Type::Float
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Hypergraph has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks static `Init.*` parameter initialization factories (`I1`–`I3`, zeros, constant, explicit).
    ///
    /// @param method Factory name.
    /// @param arguments Factory arguments.
    /// @param span Source span.
    /// @return `Type::Init`.
    fn check_init_static_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "uniform" => {
                self.check_named_or_positional(
                    "Init.uniform",
                    arguments,
                    &[
                        ("low", Type::Float, false),
                        ("high", Type::Float, false),
                        ("seed", Type::Int, false),
                    ],
                    span,
                );
            }
            "smallAngle" => {
                self.check_named_or_positional(
                    "Init.smallAngle",
                    arguments,
                    &[("std", Type::Float, true), ("seed", Type::Int, false)],
                    span,
                );
            }
            "dataDependent" => {
                self.check_named_or_positional(
                    "Init.dataDependent",
                    arguments,
                    &[
                        (
                            "samples",
                            Type::Array(Box::new(Type::Array(Box::new(Type::Int)))),
                            true,
                        ),
                        ("scale", Type::Float, false),
                    ],
                    span,
                );
            }
            "zeros" => {
                self.expect_positional_types("Init.zeros", arguments, &[], span);
            }
            "constant" => {
                self.expect_positional_types("Init.constant", arguments, &[Type::Float], span);
            }
            "fromValues" => {
                self.expect_positional_types(
                    "Init.fromValues",
                    arguments,
                    &[Type::Array(Box::new(Type::Float))],
                    span,
                );
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Init has no static constructor '{}'", method),
                    span,
                );
            }
        }
        Type::Init
    }

    /// Type-checks dot-operator methods on `Array<T>` such as `quantumSearch`.
    ///
    /// @param method Method name (`quantumSearch`, `length`).
    /// @param arguments Positional or named arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_array_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "quantumSearch" => {
                self.check_operation_effect(CircuitEffect::General, "Array.quantumSearch", span);
                self.check_named_or_positional(
                    "Array.quantumSearch",
                    arguments,
                    &[
                        ("marked", Type::Array(Box::new(Type::Int)), true),
                        ("iterations", Type::Int, false),
                    ],
                    span,
                );
                Type::SearchResult
            }
            "length" | "size" => {
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!("Array.{}() takes 0 arguments", method),
                        span,
                    );
                }
                Type::Int
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Array has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks dot-operator methods on `QRegister` (gates, QFT, QPE, measurement).
    ///
    /// @param receiver Register expression (checked for consumption on `measureAll` / `qpe`).
    /// @param method Register method name.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_register_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "size" | "length" => {
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!("QRegister.{}() takes 0 arguments", method),
                        span,
                    );
                }
                Type::Int
            }
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                let op_label = format!("QRegister.{}", method);
                self.expect_positional_types(&op_label, arguments, &[Type::Int], span);
                self.check_register_single_gate_effects(receiver, method, arguments.first(), span);
                Type::Void
            }
            "rx" | "ry" | "rz" | "phase" => {
                let op_label = format!("QRegister.{}", method);
                self.expect_positional_types(&op_label, arguments, &[Type::Int, Type::Param], span);
                self.check_register_single_gate_effects(receiver, method, arguments.first(), span);
                Type::Void
            }
            "cphase" => {
                self.expect_positional_types(
                    "QRegister.cphase",
                    arguments,
                    &[Type::Int, Type::Int, Type::Param],
                    span,
                );
                if arguments.len() >= 2 {
                    if let (
                        Expr::IntLiteral { value: a, .. },
                        Expr::IntLiteral { value: b, .. },
                    ) = (arguments[0].get_value(), arguments[1].get_value())
                    {
                        if a == b {
                            self.push_error(
                                SemanticErrorKind::NoCloningViolation,
                                format!(
                                    "No-cloning violation: QRegister.cphase cannot target qubit index {} twice",
                                    a
                                ),
                                span,
                            );
                        }
                    }
                    self.check_register_two_gate_effects(
                        receiver,
                        "cphase",
                        arguments[0].get_value(),
                        arguments[1].get_value(),
                        span,
                    );
                }
                Type::Void
            }
            "cx" | "cnot" | "cz" | "swap" => {
                self.expect_positional_types(
                    &format!("QRegister.{}", method),
                    arguments,
                    &[Type::Int, Type::Int],
                    span,
                );
                // Catch identical literal indices like `reg.cx(0, 0)` at compile time.
                if arguments.len() == 2 {
                    if let (
                        Expr::IntLiteral { value: a, .. },
                        Expr::IntLiteral { value: b, .. },
                    ) = (arguments[0].get_value(), arguments[1].get_value())
                    {
                        if a == b {
                            self.push_error(
                                SemanticErrorKind::NoCloningViolation,
                                format!(
                                    "No-cloning violation: QRegister.{} cannot target qubit index {} twice",
                                    method, a
                                ),
                                span,
                            );
                        }
                    }
                    self.check_register_two_gate_effects(
                        receiver,
                        method,
                        arguments[0].get_value(),
                        arguments[1].get_value(),
                        span,
                    );
                }
                Type::Void
            }
            "qft" | "inverseQft" => {
                let op_label = format!("QRegister.{}", method);
                self.check_operation_effect(CircuitEffect::MFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
                self.record_non_qfree_write(receiver, &op_label, span);
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!("QRegister.{}() takes 0 arguments", method),
                        span,
                    );
                }
                Type::Void
            }
            "qpe" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.qpe", span);
                self.reject_const_mutation(receiver, "QRegister.qpe", span);
                self.check_named_or_positional(
                    "QRegister.qpe",
                    arguments,
                    &[("phase", Type::Float, true)],
                    span,
                );
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::PhaseResult
            }
            "bernsteinVazirani" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "QRegister.bernsteinVazirani",
                    span,
                );
                self.reject_const_mutation(receiver, "QRegister.bernsteinVazirani", span);
                self.check_named_or_positional(
                    "QRegister.bernsteinVazirani",
                    arguments,
                    &[
                        ("secret", Type::Int, true),
                        ("mode", Type::String, false),
                    ],
                    span,
                );
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::Measurement
            }
            "measureAll" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.measureAll", span);
                self.reject_const_mutation(receiver, "QRegister.measureAll", span);
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "QRegister.measureAll() takes 0 arguments",
                        span,
                    );
                }
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::Measurement
            }
            "apply" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.apply", span);
                self.reject_const_mutation(receiver, "QRegister.apply", span);
                self.record_non_qfree_write(receiver, "QRegister.apply", span);
                self.expect_positional_types("QRegister.apply", arguments, &[Type::Channel], span);
                Type::Void
            }
            "applyChannel" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.applyChannel", span);
                self.reject_const_mutation(receiver, "QRegister.applyChannel", span);
                self.record_non_qfree_write(receiver, "QRegister.applyChannel", span);
                self.expect_positional_types(
                    "QRegister.applyChannel",
                    arguments,
                    &[Type::Channel, Type::Int],
                    span,
                );
                Type::Void
            }
            "applyChannelAll" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "QRegister.applyChannelAll",
                    span,
                );
                self.reject_const_mutation(receiver, "QRegister.applyChannelAll", span);
                self.record_non_qfree_write(receiver, "QRegister.applyChannelAll", span);
                self.expect_positional_types(
                    "QRegister.applyChannelAll",
                    arguments,
                    &[Type::Channel],
                    span,
                );
                Type::Void
            }
            "measurePovm" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.measurePovm", span);
                self.reject_const_mutation(receiver, "QRegister.measurePovm", span);
                self.expect_positional_types(
                    "QRegister.measurePovm",
                    arguments,
                    &[Type::Povm],
                    span,
                );
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::Measurement
            }
            "measureBit" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.measureBit", span);
                self.reject_const_mutation(receiver, "QRegister.measureBit", span);
                self.expect_positional_types(
                    "QRegister.measureBit",
                    arguments,
                    &[Type::Int],
                    span,
                );
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                Type::Bit
            }
            "reset" => {
                self.check_operation_effect(CircuitEffect::General, "QRegister.reset", span);
                self.reject_const_mutation(receiver, "QRegister.reset", span);
                self.expect_positional_types(
                    "QRegister.reset",
                    arguments,
                    &[Type::Int],
                    span,
                );
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                Type::Void
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("QRegister has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks dot-operator methods on a physical `Qubit` (`apply`, `measure`, `measurePovm`).
    ///
    /// @param receiver Qubit receiver expression (consumed on `measure` / `measurePovm`).
    /// @param method Method identifier.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_qubit_method(
        &mut self,
        receiver: &Expr,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" => {
                self.expect_positional_types(
                    &format!("Qubit.{}", method),
                    arguments,
                    &[],
                    span,
                );
                self.check_single_qubit_gate_effects(method, receiver, span);
                Type::Void
            }
            "rx" | "ry" | "rz" | "phase" => {
                self.expect_positional_types(
                    &format!("Qubit.{}", method),
                    arguments,
                    &[Type::Param],
                    span,
                );
                self.check_single_qubit_gate_effects(method, receiver, span);
                Type::Void
            }
            "cx" | "cnot" | "cz" | "swap" => {
                self.expect_positional_types(
                    &format!("Qubit.{}", method),
                    arguments,
                    &[Type::Qubit],
                    span,
                );
                self.reject_duplicate_receiver_and_args(
                    &format!("Qubit.{}", method),
                    receiver,
                    arguments,
                    span,
                );
                if let Some(other) = arguments.first() {
                    self.check_two_qubit_gate_effects(method, receiver, other.get_value(), span);
                }
                Type::Void
            }
            "cphase" => {
                self.expect_positional_types(
                    "Qubit.cphase",
                    arguments,
                    &[Type::Qubit, Type::Param],
                    span,
                );
                self.reject_duplicate_receiver_and_args(
                    "Qubit.cphase",
                    receiver,
                    &arguments[..arguments.len().min(1)],
                    span,
                );
                if let Some(other) = arguments.first() {
                    self.check_two_qubit_gate_effects("cphase", receiver, other.get_value(), span);
                }
                Type::Void
            }
            "ccx" | "toffoli" => {
                self.expect_positional_types(
                    &format!("Qubit.{}", method),
                    arguments,
                    &[Type::Qubit, Type::Qubit],
                    span,
                );
                self.reject_duplicate_receiver_and_args(
                    &format!("Qubit.{}", method),
                    receiver,
                    arguments,
                    span,
                );
                if arguments.len() == 2 {
                    self.check_operation_effect(CircuitEffect::QFree, method, span);
                    self.reject_const_mutation(arguments[1].get_value(), method, span);
                    self.record_qfree_write(
                        arguments[1].get_value(),
                        &[receiver, arguments[0].get_value()],
                        span,
                    );
                }
                Type::Void
            }
            "apply" => {
                self.check_operation_effect(CircuitEffect::General, "Qubit.apply", span);
                self.reject_const_mutation(receiver, "Qubit.apply", span);
                self.record_non_qfree_write(receiver, "Qubit.apply", span);
                self.expect_positional_types("Qubit.apply", arguments, &[Type::Channel], span);
                Type::Void
            }
            "measure" => {
                self.check_operation_effect(CircuitEffect::General, "Qubit.measure", span);
                self.reject_const_mutation(receiver, "Qubit.measure", span);
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "Qubit.measure() takes 0 arguments",
                        span,
                    );
                }
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::Measurement
            }
            "measureBit" => {
                self.check_operation_effect(CircuitEffect::General, "Qubit.measureBit", span);
                self.reject_const_mutation(receiver, "Qubit.measureBit", span);
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "Qubit.measureBit() takes 0 arguments",
                        span,
                    );
                }
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::Bit
            }
            "reset" => {
                self.check_operation_effect(CircuitEffect::General, "Qubit.reset", span);
                self.reject_const_mutation(receiver, "Qubit.reset", span);
                if !arguments.is_empty() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "Qubit.reset() takes 0 arguments",
                        span,
                    );
                }
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                Type::Void
            }
            "measurePovm" => {
                self.check_operation_effect(CircuitEffect::General, "Qubit.measurePovm", span);
                self.reject_const_mutation(receiver, "Qubit.measurePovm", span);
                self.expect_positional_types("Qubit.measurePovm", arguments, &[Type::Povm], span);
                if let Some(dep_key) = self.extract_dependency_key(receiver) {
                    self.notify_basis_mutation(&dep_key, span);
                }
                if let Expr::Identifier { name, .. } = receiver {
                    self.mark_consumed(name, ConsumptionReason::Measured, span);
                }
                Type::Measurement
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Qubit has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks static `DensityMatrix.*` factories.
    ///
    /// @param method Static factory name.
    /// @param arguments Factory arguments.
    /// @param span Source span.
    /// @return `Type::DensityMatrix`.
    fn check_density_matrix_static_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        let float_mat = Type::Array(Box::new(Type::Array(Box::new(Type::Float))));
        match method {
            "basis" => {
                self.expect_positional_types(
                    "DensityMatrix.basis",
                    arguments,
                    &[Type::Int, Type::Int],
                    span,
                );
            }
            "plus" | "minus" | "bellPhiPlus" | "bellPsiMinus" => {
                self.expect_positional_types(
                    &format!("DensityMatrix.{}", method),
                    arguments,
                    &[],
                    span,
                );
            }
            "maximallyMixed" => {
                self.expect_positional_types(
                    "DensityMatrix.maximallyMixed",
                    arguments,
                    &[Type::Int],
                    span,
                );
            }
            "werner" => {
                self.expect_positional_types(
                    "DensityMatrix.werner",
                    arguments,
                    &[Type::Float],
                    span,
                );
            }
            "mix" => {
                self.expect_positional_types(
                    "DensityMatrix.mix",
                    arguments,
                    &[
                        Type::Array(Box::new(Type::Float)),
                        Type::Array(Box::new(Type::DensityMatrix)),
                    ],
                    span,
                );
            }
            "fromKet" => {
                self.expect_positional_types(
                    "DensityMatrix.fromKet",
                    arguments,
                    &[Type::Array(Box::new(Type::Float))],
                    span,
                );
            }
            "fromMatrix" => {
                self.expect_positional_types(
                    "DensityMatrix.fromMatrix",
                    arguments,
                    &[float_mat],
                    span,
                );
            }
            "fromComplexMatrix" => {
                self.expect_positional_types(
                    "DensityMatrix.fromComplexMatrix",
                    arguments,
                    &[float_mat.clone(), float_mat],
                    span,
                );
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("DensityMatrix has no static constructor '{}'", method),
                    span,
                );
            }
        }
        Type::DensityMatrix
    }

    /// Type-checks instance methods on `DensityMatrix`.
    ///
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_density_matrix_instance_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "apply" => {
                self.expect_positional_types(
                    "DensityMatrix.apply",
                    arguments,
                    &[Type::Channel],
                    span,
                );
                Type::DensityMatrix
            }
            "tensor" => {
                self.expect_positional_types(
                    "DensityMatrix.tensor",
                    arguments,
                    &[Type::DensityMatrix],
                    span,
                );
                Type::DensityMatrix
            }
            "partialTraceA" | "partialTraceB" => {
                self.expect_positional_types(
                    &format!("DensityMatrix.{}", method),
                    arguments,
                    &[Type::Int, Type::Int],
                    span,
                );
                Type::DensityMatrix
            }
            "purify" => {
                self.expect_positional_types("DensityMatrix.purify", arguments, &[], span);
                Type::DensityMatrix
            }
            "purity" | "entropy" | "concurrence" | "chshWinProbability" => {
                self.expect_positional_types(
                    &format!("DensityMatrix.{}", method),
                    arguments,
                    &[],
                    span,
                );
                Type::Float
            }
            "traceDistance" | "fidelity" => {
                self.expect_positional_types(
                    &format!("DensityMatrix.{}", method),
                    arguments,
                    &[Type::DensityMatrix],
                    span,
                );
                Type::Float
            }
            "isPpt" => {
                self.expect_positional_types(
                    "DensityMatrix.isPpt",
                    arguments,
                    &[Type::Int, Type::Int],
                    span,
                );
                Type::Bool
            }
            "negativity" | "mutualInformation" | "coherentInformation" => {
                self.expect_positional_types(
                    &format!("DensityMatrix.{}", method),
                    arguments,
                    &[Type::Int, Type::Int],
                    span,
                );
                Type::Float
            }
            "dim" => {
                self.expect_positional_types("DensityMatrix.dim", arguments, &[], span);
                Type::Int
            }
            "toQubit" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "DensityMatrix.toQubit",
                    span,
                );
                self.expect_positional_types("DensityMatrix.toQubit", arguments, &[], span);
                Type::Qubit
            }
            "toRegister" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "DensityMatrix.toRegister",
                    span,
                );
                self.expect_positional_types("DensityMatrix.toRegister", arguments, &[], span);
                Type::QRegister
            }
            "measure" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "DensityMatrix.measure",
                    span,
                );
                self.expect_positional_types("DensityMatrix.measure", arguments, &[], span);
                Type::Measurement
            }
            "measurePovm" => {
                self.check_operation_effect(
                    CircuitEffect::General,
                    "DensityMatrix.measurePovm",
                    span,
                );
                self.expect_positional_types(
                    "DensityMatrix.measurePovm",
                    arguments,
                    &[Type::Povm],
                    span,
                );
                Type::Measurement
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("DensityMatrix has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks static `Channel.*` factories.
    ///
    /// @param method Static factory name.
    /// @param arguments Factory arguments.
    /// @param span Source span.
    /// @return `Type::Channel`.
    fn check_channel_static_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        let float_mat = Type::Array(Box::new(Type::Array(Box::new(Type::Float))));
        let kraus_list = Type::Array(Box::new(float_mat.clone()));
        match method {
            "depolarizing" | "amplitudeDamping" | "phaseDamping" | "bitFlip" | "phaseFlip" => {
                self.expect_positional_types(
                    &format!("Channel.{}", method),
                    arguments,
                    &[Type::Float],
                    span,
                );
            }
            "completelyDephasing" => {
                self.expect_positional_types(
                    "Channel.completelyDephasing",
                    arguments,
                    &[Type::Int],
                    span,
                );
            }
            "unitary" => {
                self.expect_positional_types("Channel.unitary", arguments, &[float_mat], span);
            }
            "fromKraus" => {
                self.expect_positional_types(
                    "Channel.fromKraus",
                    arguments,
                    &[kraus_list],
                    span,
                );
            }
            "fromComplexKraus" => {
                self.expect_positional_types(
                    "Channel.fromComplexKraus",
                    arguments,
                    &[kraus_list.clone(), kraus_list],
                    span,
                );
            }
            "fromChoi" => {
                self.expect_positional_types(
                    "Channel.fromChoi",
                    arguments,
                    &[float_mat, Type::Int, Type::Int],
                    span,
                );
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Channel has no static constructor '{}'", method),
                    span,
                );
            }
        }
        Type::Channel
    }

    /// Type-checks instance methods on `Channel`.
    ///
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_channel_instance_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "apply" => {
                self.check_operation_effect(CircuitEffect::General, "Channel.apply", span);
                self.check_channel_target_args("Channel.apply", arguments, span);
                Type::Void
            }
            "evolve" | "stinespringEvolve" | "complementary" => {
                self.expect_positional_types(
                    &format!("Channel.{}", method),
                    arguments,
                    &[Type::DensityMatrix],
                    span,
                );
                Type::DensityMatrix
            }
            "compose" | "tensor" => {
                self.expect_positional_types(
                    &format!("Channel.{}", method),
                    arguments,
                    &[Type::Channel],
                    span,
                );
                Type::Channel
            }
            "isCptp"
            | "isCompletelyPositive"
            | "isTracePreserving"
            | "isEntanglementBreaking" => {
                self.expect_positional_types(
                    &format!("Channel.{}", method),
                    arguments,
                    &[],
                    span,
                );
                Type::Bool
            }
            "krausRank" | "envDim" | "inputDim" | "outputDim" => {
                self.expect_positional_types(
                    &format!("Channel.{}", method),
                    arguments,
                    &[],
                    span,
                );
                Type::Int
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("Channel has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Validates target qubit/register arguments for `Channel.apply(...)` and `applyChannel(...)`,
    /// rejecting duplicate quantum operands to enforce no-cloning.
    ///
    /// @param op_name Display name of the channel application operation.
    /// @param targets Target argument slice (either one `QRegister` or one or more `Qubit`s).
    /// @param span Source span.
    fn check_channel_target_args(
        &mut self,
        op_name: &str,
        targets: &[CallArgument],
        span: Span,
    ) {
        if targets.is_empty() {
            self.push_error(
                SemanticErrorKind::InvalidArguments,
                format!("'{}' requires at least one Qubit or QRegister target", op_name),
                span,
            );
            return;
        }
        self.reject_duplicate_quantum_operands(op_name, targets, span);
        for arg in targets {
            let ty = self.check_expr(arg.get_value());
            if !ty.is_quantum_resource() {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!("'{}' expects Qubit or QRegister targets, found {}", op_name, ty),
                    arg.get_span(),
                );
            } else {
                self.reject_const_mutation(arg.get_value(), op_name, arg.get_span());
                self.record_non_qfree_write(arg.get_value(), op_name, arg.get_span());
            }
        }
    }

    /// Type-checks static `POVM.*` factories.
    ///
    /// @param method Static factory name.
    /// @param arguments Factory arguments.
    /// @param span Source span.
    /// @return `Type::Povm`.
    fn check_povm_static_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        let effect_list = Type::Array(Box::new(Type::Array(Box::new(Type::Array(Box::new(
            Type::Float,
        ))))));
        match method {
            "usdZeroVsPlus" | "pauliX" | "pauliY" | "pauliZ" => {
                self.expect_positional_types(&format!("POVM.{}", method), arguments, &[], span);
            }
            "computational" => {
                self.expect_positional_types("POVM.computational", arguments, &[Type::Int], span);
            }
            "fromEffects" => {
                self.expect_positional_types("POVM.fromEffects", arguments, &[effect_list], span);
            }
            "fromComplexEffects" => {
                self.expect_positional_types(
                    "POVM.fromComplexEffects",
                    arguments,
                    &[effect_list.clone(), effect_list],
                    span,
                );
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("POVM has no static constructor '{}'", method),
                    span,
                );
            }
        }
        Type::Povm
    }

    /// Type-checks instance methods on `POVM`.
    ///
    /// @param method Instance method name.
    /// @param arguments Method arguments.
    /// @param span Source span.
    /// @return Result semantic type.
    fn check_povm_instance_method(
        &mut self,
        method: &str,
        arguments: &[CallArgument],
        span: Span,
    ) -> Type {
        match method {
            "probabilities" => {
                self.expect_positional_types(
                    "POVM.probabilities",
                    arguments,
                    &[Type::DensityMatrix],
                    span,
                );
                Type::Array(Box::new(Type::Float))
            }
            "postState" => {
                self.expect_positional_types(
                    "POVM.postState",
                    arguments,
                    &[Type::DensityMatrix, Type::Int],
                    span,
                );
                Type::DensityMatrix
            }
            "asChannel" => {
                self.expect_positional_types("POVM.asChannel", arguments, &[], span);
                Type::Channel
            }
            "measure" => {
                self.check_operation_effect(CircuitEffect::General, "POVM.measure", span);
                if arguments.len() != 1 {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        "POVM.measure(target) expects 1 Qubit or QRegister argument",
                        span,
                    );
                    for arg in arguments {
                        self.check_expr(arg.get_value());
                    }
                    return Type::Measurement;
                }
                let ty = self.check_expr(arguments[0].get_value());
                if !ty.is_quantum_resource() {
                    self.push_error(
                        SemanticErrorKind::TypeMismatch,
                        format!(
                            "POVM.measure expects Qubit or QRegister, found {}",
                            ty
                        ),
                        arguments[0].get_span(),
                    );
                } else {
                    self.reject_const_mutation(
                        arguments[0].get_value(),
                        "POVM.measure",
                        arguments[0].get_span(),
                    );
                    if let Some(dep_key) = self.extract_dependency_key(arguments[0].get_value()) {
                        self.notify_basis_mutation(&dep_key, arguments[0].get_span());
                    }
                    if let Expr::Identifier { name, .. } = arguments[0].get_value() {
                        self.mark_consumed(
                            name,
                            ConsumptionReason::Measured,
                            arguments[0].get_span(),
                        );
                    }
                }
                Type::Measurement
            }
            "numEffects" | "dim" => {
                self.expect_positional_types(&format!("POVM.{}", method), arguments, &[], span);
                Type::Int
            }
            _ => {
                self.push_error(
                    SemanticErrorKind::UnknownMethod,
                    format!("POVM has no method '{}'", method),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Type-checks indexed access `target[index]` on `QRegister` or `Array<T>`.
    ///
    /// @param target Indexed collection or quantum register.
    /// @param index Index expression (must be `Int`).
    /// @param span Source span.
    /// @return Element type (`Qubit` for `QRegister`, `T` for `Array<T>`).
    fn check_index(&mut self, target: &Expr, index: &Expr, span: Span) -> Type {
        let target_ty = self.check_expr(target);
        let (index_ty, index_stage) = self.check_expr_staged(index);
        if index_stage == ValueStage::Runtime {
            self.push_error(
                SemanticErrorKind::StageMismatch,
                "Index must be a compile-time Int, not a runtime measurement value",
                index.get_span(),
            );
        } else if index_ty != Type::Int {
            self.push_error(
                SemanticErrorKind::TypeMismatch,
                format!("Index must be Int, found {}", index_ty),
                index.get_span(),
            );
        }
        match target_ty {
            Type::QRegister => Type::Qubit,
            Type::Array(inner) => *inner,
            other => {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!("Type {} does not support indexing", other),
                    span,
                );
                Type::Void
            }
        }
    }

    /// Checks a fixed positional signature against supplied call arguments.
    ///
    /// @param name Display name of the callable.
    /// @param arguments Supplied call arguments.
    /// @param expected Ordered slice of expected parameter types.
    /// @param span Call span.
    fn expect_positional_types(
        &mut self,
        name: &str,
        arguments: &[CallArgument],
        expected: &[Type],
        span: Span,
    ) {
        if arguments.len() != expected.len() {
            self.push_error(
                SemanticErrorKind::InvalidArguments,
                format!(
                    "'{}' expects {} argument(s), found {}",
                    name,
                    expected.len(),
                    arguments.len()
                ),
                span,
            );
            for arg in arguments {
                self.check_expr(arg.get_value());
            }
            return;
        }
        for (idx, (arg, exp_ty)) in arguments.iter().zip(expected.iter()).enumerate() {
            let (actual, arg_stage) = self.check_expr_staged(arg.get_value());
            if arg_stage == ValueStage::Runtime && *exp_ty != Type::Bit {
                self.push_error(
                    SemanticErrorKind::StageMismatch,
                    format!(
                        "Argument {} of '{}' requires compile-time {}, found runtime {}",
                        idx + 1,
                        name,
                        exp_ty,
                        actual
                    ),
                    arg.get_span(),
                );
            } else if !actual.is_compatible_with(exp_ty) {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!(
                        "Argument {} of '{}' expects {}, found {}",
                        idx + 1,
                        name,
                        exp_ty,
                        actual
                    ),
                    arg.get_span(),
                );
            }
        }
    }

    /// Validates a method signature that accepts either positional or named arguments.
    ///
    /// @param name Display name of the method.
    /// @param arguments Supplied call arguments.
    /// @param spec Slice of `(param_name, expected_type, is_required)` descriptors.
    /// @param span Call span.
    fn check_named_or_positional(
        &mut self,
        name: &str,
        arguments: &[CallArgument],
        spec: &[(&str, Type, bool)],
        span: Span,
    ) {
        let mut provided = vec![false; spec.len()];
        let mut next_positional = 0usize;

        for arg in arguments {
            let (actual, arg_stage) = self.check_expr_staged(arg.get_value());
            let slot = if let Some(label) = arg.get_name() {
                match spec.iter().position(|(param, _, _)| *param == label) {
                    Some(idx) => idx,
                    None => {
                        self.push_error(
                            SemanticErrorKind::InvalidArguments,
                            format!("Unknown named argument '{}' for '{}'", label, name),
                            arg.get_span(),
                        );
                        continue;
                    }
                }
            } else {
                while next_positional < spec.len() && provided[next_positional] {
                    next_positional += 1;
                }
                if next_positional >= spec.len() {
                    self.push_error(
                        SemanticErrorKind::InvalidArguments,
                        format!("Too many arguments provided to '{}'", name),
                        arg.get_span(),
                    );
                    continue;
                }
                let idx = next_positional;
                next_positional += 1;
                idx
            };

            if provided[slot] {
                self.push_error(
                    SemanticErrorKind::InvalidArguments,
                    format!("Duplicate argument '{}' for '{}'", spec[slot].0, name),
                    arg.get_span(),
                );
                continue;
            }
            provided[slot] = true;

            if arg_stage == ValueStage::Runtime && spec[slot].1 != Type::Bit {
                self.push_error(
                    SemanticErrorKind::StageMismatch,
                    format!(
                        "Argument '{}' of '{}' requires compile-time {}, found runtime {}",
                        spec[slot].0, name, spec[slot].1, actual
                    ),
                    arg.get_span(),
                );
            } else if !actual.is_compatible_with(&spec[slot].1) {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!(
                        "Argument '{}' of '{}' expects {}, found {}",
                        spec[slot].0, name, spec[slot].1, actual
                    ),
                    arg.get_span(),
                );
            }
        }

        for (idx, (param_name, _, required)) in spec.iter().enumerate() {
            if *required && !provided[idx] {
                self.push_error(
                    SemanticErrorKind::InvalidArguments,
                    format!("Missing required argument '{}' for '{}'", param_name, name),
                    span,
                );
            }
        }
    }

    /// Rejects multi-qubit gates or calls that pass the same quantum resource twice.
    ///
    /// @param callee Operation name for error reporting.
    /// @param arguments Call arguments to inspect for aliasing.
    /// @param span Call span.
    fn reject_duplicate_quantum_operands(
        &mut self,
        callee: &str,
        arguments: &[CallArgument],
        span: Span,
    ) {
        let mut seen = HashSet::new();
        for arg in arguments {
            if let Some(target) = self.extract_quantum_target(arg.get_value()) {
                if !seen.insert(target.clone()) {
                    let label = match target {
                        QuantumTarget::Variable(var) => var,
                        QuantumTarget::Indexed { register, index } => {
                            format!("{}[{}]", register, index)
                        }
                    };
                    self.push_error(
                        SemanticErrorKind::NoCloningViolation,
                        format!(
                            "No-cloning violation: '{}' cannot use quantum operand '{}' more than once",
                            callee, label
                        ),
                        span,
                    );
                }
            }
        }
    }

    /// Rejects dot-operator multi-qubit gates when `receiver` aliases any argument or two arguments alias each other.
    ///
    /// @param op_name Display name of the dot-operator gate (e.g., `"Qubit.cx"`).
    /// @param receiver Receiver expression before `.`.
    /// @param arguments Quantum argument expressions.
    /// @param span Call span.
    fn reject_duplicate_receiver_and_args(
        &mut self,
        op_name: &str,
        receiver: &Expr,
        arguments: &[CallArgument],
        span: Span,
    ) {
        let mut seen = HashSet::new();
        if let Some(recv_target) = self.extract_quantum_target(receiver) {
            seen.insert(recv_target);
        }
        for arg in arguments {
            if let Some(target) = self.extract_quantum_target(arg.get_value()) {
                if !seen.insert(target.clone()) {
                    let label = match target {
                        QuantumTarget::Variable(var) => var,
                        QuantumTarget::Indexed { register, index } => {
                            format!("{}[{}]", register, index)
                        }
                    };
                    self.push_error(
                        SemanticErrorKind::NoCloningViolation,
                        format!(
                            "No-cloning violation: '{}' cannot use quantum operand '{}' more than once",
                            op_name, label
                        ),
                        span,
                    );
                }
            }
        }
    }

    /// Extracts a canonical quantum operand identifier from an expression if applicable.
    ///
    /// @param expr Argument expression.
    /// @return `Some(QuantumTarget)` for quantum variables or statically indexed register elements.
    fn extract_quantum_target(&self, expr: &Expr) -> Option<QuantumTarget> {
        match expr {
            Expr::Identifier { name, .. } => {
                let binding = self.lookup_binding(name)?;
                if binding.value_type.is_quantum_resource() {
                    Some(QuantumTarget::Variable(name.clone()))
                } else {
                    None
                }
            }
            Expr::Index { target, index, .. } => {
                if let (
                    Expr::Identifier { name, .. },
                    Expr::IntLiteral { value, .. },
                ) = (target.as_ref(), index.as_ref())
                {
                    let binding = self.lookup_binding(name)?;
                    if binding.value_type == Type::QRegister {
                        return Some(QuantumTarget::Indexed {
                            register: name.clone(),
                            index: *value,
                        });
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Validates a `reset(q)` or `q.reset()` target, restoring `Measured` qubits to `Available`
    /// while rejecting `Moved` qubits (upholding affine no-cloning).
    ///
    /// @param target Qubit expression to reset.
    /// @param span Source span of the reset operation.
    fn check_reset_target(&mut self, target: &Expr, span: Span) {
        self.check_operation_effect(CircuitEffect::General, "reset", span);
        self.reject_const_mutation(target, "reset", span);
        if let Some(dep_key) = self.extract_dependency_key(target) {
            self.notify_basis_mutation(&dep_key, span);
        }
        if let Expr::Identifier { name, span: id_span } = target {
            let Some(binding) = self.lookup_binding(name).cloned() else {
                self.push_error(
                    SemanticErrorKind::UndefinedSymbol,
                    format!("Undefined identifier '{}'", name),
                    *id_span,
                );
                return;
            };
            if binding.value_type != Type::Qubit {
                self.push_error(
                    SemanticErrorKind::TypeMismatch,
                    format!("reset(...) expects Qubit, found {}", binding.value_type),
                    *id_span,
                );
                return;
            }
            match &binding.ownership {
                OwnershipState::Available
                | OwnershipState::Consumed {
                    reason: ConsumptionReason::Measured,
                    ..
                } => {
                    self.mark_available(name);
                }
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Moved { target: moved_to },
                    at,
                } => {
                    self.push_error(
                        SemanticErrorKind::NoCloningViolation,
                        format!(
                            "No-cloning violation: cannot reset qubit '{}' because it was moved into '{}' at {}",
                            name, moved_to, at
                        ),
                        span,
                    );
                }
                OwnershipState::Consumed {
                    reason: ConsumptionReason::ConsumedByCircuit { circuit_name },
                    at,
                } => {
                    self.push_error(
                        SemanticErrorKind::UseAfterMeasure,
                        format!(
                            "Cannot reset qubit '{}' because it was consumed by circuit '{}' at {}",
                            name, circuit_name, at
                        ),
                        span,
                    );
                }
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Returned,
                    at,
                } => {
                    self.push_error(
                        SemanticErrorKind::NoCloningViolation,
                        format!(
                            "No-cloning violation: cannot reset qubit '{}' because it was returned at {}",
                            name, at
                        ),
                        span,
                    );
                }
            }
            return;
        }

        let target_ty = self.check_expr(target);
        if target_ty != Type::Qubit {
            self.push_error(
                SemanticErrorKind::TypeMismatch,
                format!("reset(...) expects Qubit, found {}", target_ty),
                target.get_span(),
            );
        }
    }

    /// Captures the ownership state of every quantum resource across all active scopes.
    ///
    /// @return Vector of `(scope_index, var_name, OwnershipState)` entries.
    fn snapshot_quantum_ownership(&self) -> Vec<(usize, String, OwnershipState)> {
        let mut snapshot = Vec::new();
        for (scope_idx, frame) in self.scopes.iter().enumerate() {
            for (name, binding) in frame {
                if binding.value_type.is_quantum_resource() {
                    snapshot.push((scope_idx, name.clone(), binding.ownership.clone()));
                }
            }
        }
        snapshot.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        snapshot
    }

    /// Restores quantum ownership states from a previously captured snapshot.
    ///
    /// @param snapshot Snapshot captured via `snapshot_quantum_ownership`.
    fn restore_quantum_ownership(&mut self, snapshot: &[(usize, String, OwnershipState)]) {
        for (scope_idx, name, state) in snapshot {
            if let Some(frame) = self.scopes.get_mut(*scope_idx) {
                if let Some(binding) = frame.get_mut(name) {
                    binding.ownership = state.clone();
                }
            }
        }
    }

    /// Checks whether two ownership states represent the same affine availability class.
    ///
    /// @param lhs First branch ownership state.
    /// @param rhs Second branch ownership state.
    /// @return `true` when both branches leave the quantum variable in compatible states.
    fn ownership_states_match(lhs: &OwnershipState, rhs: &OwnershipState) -> bool {
        match (lhs, rhs) {
            (OwnershipState::Available, OwnershipState::Available) => true,
            (
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Measured,
                    ..
                },
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Measured,
                    ..
                },
            ) => true,
            (
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Moved { .. },
                    ..
                },
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Moved { .. },
                    ..
                },
            ) => true,
            (
                OwnershipState::Consumed {
                    reason: ConsumptionReason::ConsumedByCircuit { .. },
                    ..
                },
                OwnershipState::Consumed {
                    reason: ConsumptionReason::ConsumedByCircuit { .. },
                    ..
                },
            ) => true,
            (
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Returned,
                    ..
                },
                OwnershipState::Consumed {
                    reason: ConsumptionReason::Returned,
                    ..
                },
            ) => true,
            _ => false,
        }
    }

    /// Formats a human-readable label for an ownership state in branch mismatch diagnostics.
    ///
    /// @param state Ownership state to describe.
    /// @return Short state label string.
    fn format_ownership_label(state: &OwnershipState) -> &'static str {
        match state {
            OwnershipState::Available => "Available",
            OwnershipState::Consumed {
                reason: ConsumptionReason::Measured,
                ..
            } => "Consumed (Measured)",
            OwnershipState::Consumed {
                reason: ConsumptionReason::Moved { .. },
                ..
            } => "Consumed (Moved)",
            OwnershipState::Consumed {
                reason: ConsumptionReason::ConsumedByCircuit { .. },
                ..
            } => "Consumed (ByCircuit)",
            OwnershipState::Consumed {
                reason: ConsumptionReason::Returned,
                ..
            } => "Consumed (Returned)",
        }
    }

    /// Verifies that every outer quantum variable ends in identical ownership state across both branches of a runtime `if`.
    ///
    /// @param then_snap Ownership snapshot after checking `then` branch.
    /// @param else_snap Ownership snapshot after checking `else` branch.
    /// @param span Source span of the `if` statement.
    fn verify_balanced_branches(
        &mut self,
        then_snap: &[(usize, String, OwnershipState)],
        else_snap: &[(usize, String, OwnershipState)],
        span: Span,
    ) {
        for ((_, name, then_state), (_, _, else_state)) in then_snap.iter().zip(else_snap.iter()) {
            if !Self::ownership_states_match(then_state, else_state) {
                self.push_error(
                    SemanticErrorKind::BranchOwnershipMismatch,
                    format!(
                        "Branch ownership divergence for quantum variable '{}': 'then' branch leaves it {} while 'else' branch leaves it {}",
                        name,
                        Self::format_ownership_label(then_state),
                        Self::format_ownership_label(else_state)
                    ),
                    span,
                );
            }
        }
    }

    /// Verifies that a runtime `while` loop body preserves the entry ownership state of every outer quantum variable.
    ///
    /// @param pre_snap Ownership snapshot before loop entry.
    /// @param post_snap Ownership snapshot after one execution of loop body.
    /// @param span Source span of the `while` statement.
    fn verify_while_loop_invariant(
        &mut self,
        pre_snap: &[(usize, String, OwnershipState)],
        post_snap: &[(usize, String, OwnershipState)],
        span: Span,
    ) {
        for ((_, name, pre_state), (_, _, post_state)) in pre_snap.iter().zip(post_snap.iter()) {
            if !Self::ownership_states_match(pre_state, post_state) {
                self.push_error(
                    SemanticErrorKind::BranchOwnershipMismatch,
                    format!(
                        "While loop ownership divergence for quantum variable '{}': enters loop as {} but body exits as {} (reset or re-measure before loop exit)",
                        name,
                        Self::format_ownership_label(pre_state),
                        Self::format_ownership_label(post_state)
                    ),
                    span,
                );
            }
        }
    }

    /// Enforces circuit effect boundaries (`qfree`, `mfree`, `general`) for an operation.
    ///
    /// @param op_effect Minimum circuit effect required by the operation.
    /// @param op_name Human-readable operation name for diagnostics.
    /// @param span Source span of the operation.
    fn check_operation_effect(&mut self, op_effect: CircuitEffect, op_name: &str, span: Span) {
        let Some(current) = self.current_circuit_effect else {
            return;
        };
        let allowed = match current {
            CircuitEffect::General => true,
            CircuitEffect::MFree => {
                matches!(op_effect, CircuitEffect::QFree | CircuitEffect::MFree)
            }
            CircuitEffect::QFree => matches!(op_effect, CircuitEffect::QFree),
        };
        if !allowed {
            let circuit_name = self.current_circuit_name.as_deref().unwrap_or("<circuit>");
            self.push_error(
                SemanticErrorKind::EffectViolation,
                format!(
                    "Effect violation in {} circuit '{}': '{}' is not permitted (requires {} circuit)",
                    current, circuit_name, op_name, op_effect
                ),
                span,
            );
        }
    }

    /// Checks effect, `const`, and ancilla safety for a single-qubit gate (`h`, `x`, `y`, `z`,
    /// `s`, `sdg`, `t`, `tdg`, `rx`, `ry`, `rz`, `phase`).
    ///
    /// @param gate_name Gate identifier.
    /// @param target_expr Target qubit expression.
    /// @param span Source span.
    fn check_single_qubit_gate_effects(&mut self, gate_name: &str, target_expr: &Expr, span: Span) {
        match gate_name {
            "x" => {
                self.check_operation_effect(CircuitEffect::QFree, gate_name, span);
                self.reject_const_mutation(target_expr, gate_name, span);
                self.record_qfree_write(target_expr, &[], span);
            }
            "z" | "s" | "sdg" | "t" | "tdg" | "rz" | "phase" => {
                // Diagonal phase gates preserve computational basis states up to phase, so they
                // do not corrupt auto-uncomputed ancillas or invalidate basis dependencies.
                self.check_operation_effect(CircuitEffect::MFree, gate_name, span);
                self.reject_const_mutation(target_expr, gate_name, span);
            }
            _ => {
                // Non-diagonal basis-changing gates (`h`, `y`, `rx`, `ry`).
                self.check_operation_effect(CircuitEffect::MFree, gate_name, span);
                self.reject_const_mutation(target_expr, gate_name, span);
                self.record_non_qfree_write(target_expr, gate_name, span);
            }
        }
    }

    /// Checks effect, `const`, and ancilla safety for a two-qubit gate (`cx`, `cnot`, `cz`, `cphase`, `swap`).
    ///
    /// @param gate_name Gate identifier.
    /// @param first_expr First qubit operand (control for `cx`/`cz`/`cphase`, first wire for `swap`).
    /// @param second_expr Second qubit operand (target for `cx`/`cz`/`cphase`, second wire for `swap`).
    /// @param span Source span.
    fn check_two_qubit_gate_effects(
        &mut self,
        gate_name: &str,
        first_expr: &Expr,
        second_expr: &Expr,
        span: Span,
    ) {
        match gate_name {
            "cx" | "cnot" => {
                self.check_operation_effect(CircuitEffect::QFree, gate_name, span);
                self.reject_const_mutation(second_expr, gate_name, span);
                self.record_qfree_write(second_expr, &[first_expr], span);
            }
            "cz" | "cphase" => {
                // Diagonal controlled phase gates preserve computational basis states.
                self.check_operation_effect(CircuitEffect::MFree, gate_name, span);
                self.reject_const_mutation(second_expr, gate_name, span);
            }
            "swap" => {
                self.check_operation_effect(CircuitEffect::QFree, gate_name, span);
                self.reject_const_mutation(first_expr, gate_name, span);
                self.reject_const_mutation(second_expr, gate_name, span);
                self.record_non_qfree_write(first_expr, gate_name, span);
                self.record_non_qfree_write(second_expr, gate_name, span);
            }
            _ => {}
        }
    }

    /// Checks effect, `const`, and ancilla safety for a single-qubit `QRegister` method gate.
    ///
    /// @param receiver Register expression.
    /// @param method Gate method name.
    /// @param index_arg Optional index argument expression.
    /// @param span Source span.
    fn check_register_single_gate_effects(
        &mut self,
        receiver: &Expr,
        method: &str,
        index_arg: Option<&CallArgument>,
        span: Span,
    ) {
        let op_label = format!("QRegister.{}", method);
        let idx = index_arg.and_then(|arg| Self::static_int_literal(arg.get_value()));
        let key = self.extract_register_element_key(receiver, idx);

        match method {
            "x" => {
                self.check_operation_effect(CircuitEffect::QFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
                if let Some(target_key) = key {
                    self.record_qfree_write_key(&target_key, &[], span);
                }
            }
            "z" | "s" | "sdg" | "t" | "tdg" | "rz" | "phase" => {
                self.check_operation_effect(CircuitEffect::MFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
            }
            _ => {
                self.check_operation_effect(CircuitEffect::MFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
                if let Some(target_key) = key {
                    self.record_non_qfree_write_key(&target_key, &op_label, span);
                }
            }
        }
    }

    /// Checks effect, `const`, and ancilla safety for a two-qubit `QRegister` method gate.
    ///
    /// @param receiver Register expression.
    /// @param method Gate method name (`cx`, `cnot`, `cz`, `cphase`, `swap`).
    /// @param first_idx_expr First index argument expression.
    /// @param second_idx_expr Second index argument expression.
    /// @param span Source span.
    fn check_register_two_gate_effects(
        &mut self,
        receiver: &Expr,
        method: &str,
        first_idx_expr: &Expr,
        second_idx_expr: &Expr,
        span: Span,
    ) {
        let op_label = format!("QRegister.{}", method);
        let first_key =
            self.extract_register_element_key(receiver, Self::static_int_literal(first_idx_expr));
        let second_key =
            self.extract_register_element_key(receiver, Self::static_int_literal(second_idx_expr));

        match method {
            "cx" | "cnot" => {
                self.check_operation_effect(CircuitEffect::QFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
                if let Some(target_key) = second_key {
                    let controls: Vec<DependencyKey> = first_key.into_iter().collect();
                    self.record_qfree_write_key(&target_key, &controls, span);
                }
            }
            "cz" | "cphase" => {
                self.check_operation_effect(CircuitEffect::MFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
            }
            "swap" => {
                self.check_operation_effect(CircuitEffect::QFree, &op_label, span);
                self.reject_const_mutation(receiver, &op_label, span);
                if let Some(k) = first_key {
                    self.record_non_qfree_write_key(&k, &op_label, span);
                }
                if let Some(k) = second_key {
                    self.record_non_qfree_write_key(&k, &op_label, span);
                }
            }
            _ => {}
        }
    }

    /// Infers initial `AncillaProvenance` for a newly allocated local quantum binding inside a circuit.
    ///
    /// @param value Initializer expression on the RHS of `let`.
    /// @param span Source span of the `let` statement.
    /// @return Initial `AncillaProvenance`.
    fn infer_ancilla_provenance(&self, value: &Expr, span: Span) -> AncillaProvenance {
        match value {
            Expr::Call {
                callee, arguments, ..
            } => {
                if callee == "Qubit" || callee == "QRegister" {
                    return AncillaProvenance::clean(span);
                }
                if let Some(sig) = self.circuits.get(callee) {
                    let has_mutable_quantum = sig
                        .param_types
                        .iter()
                        .zip(sig.param_const.iter())
                        .any(|(ty, is_c)| ty.is_quantum_resource() && !*is_c);
                    if sig.effect == CircuitEffect::QFree && !has_mutable_quantum {
                        let mut prov = AncillaProvenance::clean(span);
                        for arg in arguments {
                            if let Some(dep) = self.extract_dependency_key(arg.get_value()) {
                                prov.add_dependency(dep);
                            }
                        }
                        return prov;
                    }
                }
                AncillaProvenance::non_qfree(span, format!("call to '{}'", callee))
            }
            Expr::ArrayLiteral { elements, .. } => {
                let mut prov = AncillaProvenance::clean(span);
                for elem in elements {
                    if let Expr::Identifier { name, .. } = elem {
                        if let Some(binding) = self.lookup_binding(name) {
                            if let Some(elem_anc) = &binding.ancilla {
                                if prov.non_qfree_mutated.is_none() {
                                    prov.non_qfree_mutated = elem_anc.non_qfree_mutated.clone();
                                }
                                if prov.invalidated_dependency.is_none() {
                                    prov.invalidated_dependency =
                                        elem_anc.invalidated_dependency.clone();
                                }
                                for dep in &elem_anc.dependencies {
                                    prov.add_dependency(dep.clone());
                                }
                            } else {
                                return AncillaProvenance::non_qfree(
                                    span,
                                    "register packing non-ancilla qubit",
                                );
                            }
                        }
                    } else {
                        return AncillaProvenance::non_qfree(span, "register literal");
                    }
                }
                prov
            }
            _ => AncillaProvenance::non_qfree(span, "non-qfree quantum initializer"),
        }
    }

    /// Returns `true` if `expr` references a `const` quantum parameter (directly or via indexing).
    ///
    /// @param expr Quantum operand expression.
    /// @return `true` if the underlying binding is declared `const`.
    fn is_expr_const(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Identifier { name, .. } => self.lookup_binding(name).is_some_and(|b| b.is_const),
            Expr::Index { target, .. } => self.is_expr_const(target),
            _ => false,
        }
    }

    /// Emits `SemanticErrorKind::ConstViolation` if `expr` refers to a `const` parameter.
    ///
    /// @param expr Operand being mutated or consumed.
    /// @param op_name Name of the mutating operation for diagnostics.
    /// @param span Source span.
    fn reject_const_mutation(&mut self, expr: &Expr, op_name: &str, span: Span) {
        if self.is_expr_const(expr) {
            let label = self
                .extract_dependency_key(expr)
                .map(|k| k.label)
                .unwrap_or_else(|| "const parameter".to_string());
            self.push_error(
                SemanticErrorKind::ConstViolation,
                format!(
                    "Const violation: cannot mutate or consume const quantum parameter '{}' via '{}'",
                    label, op_name
                ),
                span,
            );
        }
    }

    /// Extracts a `DependencyKey` from a quantum expression if it resolves to a live binding.
    ///
    /// @param expr Quantum expression (`q` or `reg[idx]`).
    /// @return `Some(DependencyKey)` or `None`.
    fn extract_dependency_key(&self, expr: &Expr) -> Option<DependencyKey> {
        match expr {
            Expr::Identifier { name, .. } => {
                let binding = self.lookup_binding(name)?;
                if binding.value_type.is_quantum_resource() {
                    Some(DependencyKey {
                        binding_id: binding.id,
                        index: None,
                        label: name.clone(),
                    })
                } else {
                    None
                }
            }
            Expr::Index { target, index, .. } => {
                self.extract_register_element_key(target, Self::static_int_literal(index))
            }
            _ => None,
        }
    }

    /// Builds a `DependencyKey` for a `QRegister` receiver and an optional static element index.
    ///
    /// @param receiver Register expression.
    /// @param index Optional constant element index.
    /// @return `Some(DependencyKey)` if `receiver` is a `QRegister` identifier.
    fn extract_register_element_key(
        &self,
        receiver: &Expr,
        index: Option<i64>,
    ) -> Option<DependencyKey> {
        if let Expr::Identifier { name, .. } = receiver {
            let binding = self.lookup_binding(name)?;
            if binding.value_type == Type::QRegister {
                let label = match index {
                    Some(i) => format!("{}[{}]", name, i),
                    None => name.clone(),
                };
                return Some(DependencyKey {
                    binding_id: binding.id,
                    index,
                    label,
                });
            }
        }
        None
    }

    /// Returns the integer literal value if `expr` is a static `IntLiteral`.
    ///
    /// @param expr Expression to inspect.
    /// @return `Some(i64)` for an integer literal, else `None`.
    fn static_int_literal(expr: &Expr) -> Option<i64> {
        match expr {
            Expr::IntLiteral { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// Notifies all live ancillas across active scopes that `mutated` underwent a basis-changing op.
    ///
    /// @param mutated Key of the qubit or register that was modified.
    /// @param span Source span of the mutation.
    fn notify_basis_mutation(&mut self, mutated: &DependencyKey, span: Span) {
        for frame in self.scopes.iter_mut() {
            for binding in frame.values_mut() {
                if !matches!(binding.ownership, OwnershipState::Available) {
                    continue;
                }
                if let Some(ancilla) = binding.ancilla.as_mut() {
                    if ancilla.invalidated_dependency.is_none()
                        && ancilla
                            .dependencies
                            .iter()
                            .any(|dep| dep.conflicts_with(mutated))
                    {
                        ancilla.invalidated_dependency = Some((mutated.label.clone(), span));
                    }
                }
            }
        }
    }

    /// Records a clean `qfree` basis-permutation write onto `target_expr` controlled by `controls`.
    ///
    /// @param target_expr Written target qubit expression.
    /// @param control_exprs Read-only control qubit expressions.
    /// @param span Source span.
    fn record_qfree_write(&mut self, target_expr: &Expr, control_exprs: &[&Expr], span: Span) {
        let Some(target_key) = self.extract_dependency_key(target_expr) else {
            return;
        };
        let control_keys: Vec<DependencyKey> = control_exprs
            .iter()
            .filter_map(|e| self.extract_dependency_key(e))
            .collect();
        self.record_qfree_write_key(&target_key, &control_keys, span);
    }

    /// Records a clean `qfree` write by resolved `DependencyKey`s.
    ///
    /// @param target_key Written target key.
    /// @param control_keys Read-only control keys.
    /// @param span Source span.
    fn record_qfree_write_key(
        &mut self,
        target_key: &DependencyKey,
        control_keys: &[DependencyKey],
        span: Span,
    ) {
        self.notify_basis_mutation(target_key, span);
        for frame in self.scopes.iter_mut().rev() {
            for binding in frame.values_mut() {
                if binding.id == target_key.binding_id {
                    if let Some(ancilla) = binding.ancilla.as_mut() {
                        for ctrl in control_keys {
                            ancilla.add_dependency(ctrl.clone());
                        }
                    }
                    return;
                }
            }
        }
    }

    /// Records a non-`qfree` (or non-uncomputable) mutation on `target_expr`.
    ///
    /// @param target_expr Mutated quantum expression.
    /// @param op_name Name of the mutating operation.
    /// @param span Source span.
    fn record_non_qfree_write(&mut self, target_expr: &Expr, op_name: &str, span: Span) {
        if let Some(target_key) = self.extract_dependency_key(target_expr) {
            self.record_non_qfree_write_key(&target_key, op_name, span);
        }
    }

    /// Records a non-`qfree` mutation by resolved `DependencyKey`.
    ///
    /// @param target_key Key of the mutated quantum resource.
    /// @param op_name Name of the mutating operation.
    /// @param span Source span.
    fn record_non_qfree_write_key(
        &mut self,
        target_key: &DependencyKey,
        op_name: &str,
        span: Span,
    ) {
        self.notify_basis_mutation(target_key, span);
        for frame in self.scopes.iter_mut().rev() {
            for binding in frame.values_mut() {
                if binding.id == target_key.binding_id {
                    if let Some(ancilla) = binding.ancilla.as_mut() {
                        if ancilla.non_qfree_mutated.is_none() {
                            ancilla.non_qfree_mutated = Some((op_name.to_string(), span));
                        }
                    }
                    return;
                }
            }
        }
    }

    /// Pops a nested block scope, validating local ancillas if inside a `circuit`.
    fn pop_block_scope(&mut self) {
        if self.current_circuit_effect.is_some() {
            self.validate_and_pop_circuit_scope();
        } else {
            self.pop_scope();
        }
    }

    /// Validates that every unconsumed local ancilla exiting the innermost circuit scope can be
    /// safely automatically uncomputed, then pops the scope.
    fn validate_and_pop_circuit_scope(&mut self) {
        let Some(frame) = self.scopes.pop() else {
            return;
        };

        let mut uncomputed_keys = Vec::new();
        let mut entries: Vec<(String, Binding)> = frame.into_iter().collect();
        entries.sort_by_key(|(_, b)| b.id);

        for (name, binding) in entries {
            if !matches!(binding.ownership, OwnershipState::Available) {
                continue;
            }
            let Some(ancilla) = binding.ancilla else {
                continue;
            };
            if let Some((op_name, op_span)) = ancilla.non_qfree_mutated {
                self.push_error(
                    SemanticErrorKind::UnsafeUncomputation,
                    format!(
                        "Unsafe automatic uncomputation of local ancilla '{}': non-qfree operation '{}' was applied at {}",
                        name, op_name, op_span
                    ),
                    op_span,
                );
            } else if let Some((dep_name, dep_span)) = ancilla.invalidated_dependency {
                self.push_error(
                    SemanticErrorKind::UnsafeUncomputation,
                    format!(
                        "Unsafe automatic uncomputation of local ancilla '{}': dependency '{}' was modified at {} before scope exit",
                        name, dep_name, dep_span
                    ),
                    dep_span,
                );
            }
            uncomputed_keys.push((
                DependencyKey {
                    binding_id: binding.id,
                    index: None,
                    label: name,
                },
                ancilla.decl_span,
            ));
        }

        // Uncomputing an inner-block ancilla resets it to |0>, which invalidates any outer ancilla
        // that still depends on it.
        for (key, span) in uncomputed_keys {
            self.notify_basis_mutation(&key, span);
        }
    }

    /// Pushes a new nested lexical scope frame.
    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    /// Pops the innermost lexical scope frame.
    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Inserts a fresh mutable, non-ancilla binding into the innermost lexical scope with inferred default stage.
    ///
    /// @param name Variable identifier.
    /// @param value_type Static type of the binding.
    fn define_binding(&mut self, name: String, value_type: Type) {
        let stage = if value_type == Type::Bit {
            ValueStage::Runtime
        } else {
            ValueStage::Comptime
        };
        self.define_binding_full_staged(name, value_type, stage, false, None, None);
    }

    /// Inserts a binding with explicit `const`, ancilla provenance, and optional inherited ID.
    ///
    /// @param name Variable identifier.
    /// @param value_type Static type of the binding.
    /// @param is_const Whether the binding is a read-only `const` borrow.
    /// @param ancilla Optional local ancilla provenance for auto-uncomputation.
    /// @param reuse_id Optional existing binding ID (used when moving an ancilla).
    fn define_binding_full(
        &mut self,
        name: String,
        value_type: Type,
        is_const: bool,
        ancilla: Option<AncillaProvenance>,
        reuse_id: Option<usize>,
    ) {
        let stage = if value_type == Type::Bit {
            ValueStage::Runtime
        } else {
            ValueStage::Comptime
        };
        self.define_binding_full_staged(name, value_type, stage, is_const, ancilla, reuse_id);
    }

    /// Inserts a binding with explicit evaluation stage, `const`, ancilla provenance, and optional inherited ID.
    ///
    /// @param name Variable identifier.
    /// @param value_type Static type of the binding.
    /// @param stage Evaluation stage (`Comptime` or `Runtime`).
    /// @param is_const Whether the binding is a read-only `const` borrow.
    /// @param ancilla Optional local ancilla provenance for auto-uncomputation.
    /// @param reuse_id Optional existing binding ID (used when moving an ancilla).
    fn define_binding_full_staged(
        &mut self,
        name: String,
        value_type: Type,
        stage: ValueStage,
        is_const: bool,
        ancilla: Option<AncillaProvenance>,
        reuse_id: Option<usize>,
    ) {
        let id = match reuse_id {
            Some(existing) => existing,
            None => {
                let assigned = self.next_binding_id;
                self.next_binding_id += 1;
                assigned
            }
        };
        if let Some(frame) = self.scopes.last_mut() {
            frame.insert(
                name,
                Binding {
                    id,
                    value_type,
                    ownership: OwnershipState::Available,
                    stage,
                    is_const,
                    ancilla,
                },
            );
        }
    }

    /// Looks up a variable binding from innermost to outermost lexical scope.
    ///
    /// @param name Variable identifier.
    /// @return Shared reference to `Binding` if defined.
    fn lookup_binding(&self, name: &str) -> Option<&Binding> {
        for frame in self.scopes.iter().rev() {
            if let Some(binding) = frame.get(name) {
                return Some(binding);
            }
        }
        None
    }

    /// Marks the innermost visible binding named `name` as consumed.
    ///
    /// @param name Variable identifier to consume.
    /// @param reason Why the binding was consumed (move, measurement, circuit).
    /// @param span Source location of the consuming operation.
    fn mark_consumed(&mut self, name: &str, reason: ConsumptionReason, span: Span) {
        for frame in self.scopes.iter_mut().rev() {
            if let Some(binding) = frame.get_mut(name) {
                binding.ownership = OwnershipState::Consumed { reason, at: span };
                return;
            }
        }
    }

    /// Restores the innermost visible binding named `name` back to `OwnershipState::Available`.
    ///
    /// @param name Variable identifier to restore (used by `reset`).
    fn mark_available(&mut self, name: &str) {
        for frame in self.scopes.iter_mut().rev() {
            if let Some(binding) = frame.get_mut(name) {
                binding.ownership = OwnershipState::Available;
                return;
            }
        }
    }

    /// Appends a diagnostic to the error buffer.
    ///
    /// @param kind Error category.
    /// @param message Human-readable description.
    /// @param span Source location.
    fn push_error(&mut self, kind: SemanticErrorKind, message: impl Into<String>, span: Span) {
        self.errors.push(SemanticError::new(kind, message, span));
    }
}

impl Default for TypeChecker {
    /// Creates a default `TypeChecker` with built-in symbols.
    ///
    /// @return Fresh `TypeChecker`.
    fn default() -> Self {
        Self::new()
    }
}
