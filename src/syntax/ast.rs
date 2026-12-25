//! Abstract Syntax Tree (AST) definitions for the `.ql` surface language.
//!
//! Mirrors the PLAI surface-AST separation: ergonomic TypeScript/Java-style
//! constructs (dot-operator algorithm calls, named arguments, `for` loops,
//! `circuit` declarations) are represented cleanly here before static type
//! checking and desugaring into the Core Quantum IR.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax::span

use crate::syntax::span::Span;
use std::fmt;

/// Static type annotations recognized in `.ql` source code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeAnnotation {
    Int,
    Float,
    Param,
    Bool,
    Bit,
    String,
    Graph,
    Hypergraph,
    Init,
    Qubit,
    QRegister,
    DensityMatrix,
    Channel,
    Povm,
    Measurement,
    WalkResult,
    SearchResult,
    PhaseResult,
    Void,
    Array(Box<TypeAnnotation>),
}

impl fmt::Display for TypeAnnotation {
    /// Formats a type annotation in surface `.ql` syntax.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeAnnotation::Int => write!(f, "Int"),
            TypeAnnotation::Float => write!(f, "Float"),
            TypeAnnotation::Param => write!(f, "Param"),
            TypeAnnotation::Bool => write!(f, "Bool"),
            TypeAnnotation::Bit => write!(f, "Bit"),
            TypeAnnotation::String => write!(f, "String"),
            TypeAnnotation::Graph => write!(f, "Graph"),
            TypeAnnotation::Hypergraph => write!(f, "Hypergraph"),
            TypeAnnotation::Init => write!(f, "Init"),
            TypeAnnotation::Qubit => write!(f, "Qubit"),
            TypeAnnotation::QRegister => write!(f, "QRegister"),
            TypeAnnotation::DensityMatrix => write!(f, "DensityMatrix"),
            TypeAnnotation::Channel => write!(f, "Channel"),
            TypeAnnotation::Povm => write!(f, "POVM"),
            TypeAnnotation::Measurement => write!(f, "Measurement"),
            TypeAnnotation::WalkResult => write!(f, "WalkResult"),
            TypeAnnotation::SearchResult => write!(f, "SearchResult"),
            TypeAnnotation::PhaseResult => write!(f, "PhaseResult"),
            TypeAnnotation::Void => write!(f, "Void"),
            TypeAnnotation::Array(inner) => write!(f, "Array<{}>", inner),
        }
    }
}

/// Top-level compiled `.ql` program consisting of circuit definitions and statements.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    circuits: Vec<CircuitDecl>,
    statements: Vec<Statement>,
}

impl Program {
    /// Constructs a new `Program` AST root.
    ///
    /// @param circuits Reusable `circuit` declarations defined in the file.
    /// @param statements Top-level executable statements.
    /// @return An immutable `Program`.
    pub fn new(circuits: Vec<CircuitDecl>, statements: Vec<Statement>) -> Self {
        Self {
            circuits,
            statements,
        }
    }

    /// Returns a slice of all top-level circuit declarations.
    ///
    /// @return Slice of `CircuitDecl`.
    pub fn get_circuits(&self) -> &[CircuitDecl] {
        &self.circuits
    }

    /// Returns a slice of all top-level executable statements.
    ///
    /// @return Slice of `Statement`.
    pub fn get_statements(&self) -> &[Statement] {
        &self.statements
    }
}

/// Static effect annotation governing permitted quantum operations inside a `circuit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CircuitEffect {
    /// Default unconstrained circuit (permits arbitrary gates, measurements, and channels).
    #[default]
    General,
    /// Measurement-free and channel-free circuit (strictly unitary).
    MFree,
    /// Classical basis-preserving reversible circuit (only `X`, `CX`, `CCX`, `Swap`, and `qfree` calls).
    QFree,
}

impl fmt::Display for CircuitEffect {
    /// Formats a circuit effect annotation in surface `.ql` syntax.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CircuitEffect::General => write!(f, "general"),
            CircuitEffect::MFree => write!(f, "mfree"),
            CircuitEffect::QFree => write!(f, "qfree"),
        }
    }
}

/// Formal parameter in a `circuit` declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    name: String,
    type_annotation: TypeAnnotation,
    is_const: bool,
    span: Span,
}

impl Parameter {
    /// Constructs a mutable (non-`const`) formal parameter.
    ///
    /// @param name Parameter identifier.
    /// @param type_annotation Declared static type of the parameter.
    /// @param span Source location of the parameter.
    /// @return An immutable `Parameter`.
    pub fn new(name: String, type_annotation: TypeAnnotation, span: Span) -> Self {
        Self {
            name,
            type_annotation,
            is_const: false,
            span,
        }
    }

    /// Constructs a formal parameter with an explicit `const` borrow modifier.
    ///
    /// @param name Parameter identifier.
    /// @param type_annotation Declared static type of the parameter.
    /// @param is_const Whether the parameter is declared `const` (read-only borrow).
    /// @param span Source location of the parameter.
    /// @return An immutable `Parameter`.
    pub fn with_const(
        name: String,
        type_annotation: TypeAnnotation,
        is_const: bool,
        span: Span,
    ) -> Self {
        Self {
            name,
            type_annotation,
            is_const,
            span,
        }
    }

    /// Returns the parameter identifier.
    ///
    /// @return Parameter name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the declared type annotation.
    ///
    /// @return Reference to `TypeAnnotation`.
    pub fn get_type_annotation(&self) -> &TypeAnnotation {
        &self.type_annotation
    }

    /// Returns `true` if the parameter is annotated `const` (read-only borrow).
    ///
    /// @return Whether the parameter is `const`.
    pub fn is_const(&self) -> bool {
        self.is_const
    }

    /// Returns the source span of this parameter.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        self.span
    }
}

/// Reusable parameterized quantum circuit declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct CircuitDecl {
    name: String,
    effect: CircuitEffect,
    parameters: Vec<Parameter>,
    return_type: TypeAnnotation,
    body: Vec<Statement>,
    span: Span,
}

impl CircuitDecl {
    /// Constructs a new `General` circuit declaration node.
    ///
    /// @param name Circuit identifier.
    /// @param parameters Formal parameter list.
    /// @param return_type Declared return type (defaults to `Void` if omitted).
    /// @param body Ordered statements forming the circuit body.
    /// @param span Source span covering the declaration.
    /// @return An immutable `CircuitDecl`.
    pub fn new(
        name: String,
        parameters: Vec<Parameter>,
        return_type: TypeAnnotation,
        body: Vec<Statement>,
        span: Span,
    ) -> Self {
        Self::with_effect(
            name,
            CircuitEffect::General,
            parameters,
            return_type,
            body,
            span,
        )
    }

    /// Constructs a new circuit declaration node with an explicit `CircuitEffect`.
    ///
    /// @param name Circuit identifier.
    /// @param effect Static effect qualifier (`General`, `MFree`, or `QFree`).
    /// @param parameters Formal parameter list.
    /// @param return_type Declared return type (defaults to `Void` if omitted).
    /// @param body Ordered statements forming the circuit body.
    /// @param span Source span covering the declaration.
    /// @return An immutable `CircuitDecl`.
    pub fn with_effect(
        name: String,
        effect: CircuitEffect,
        parameters: Vec<Parameter>,
        return_type: TypeAnnotation,
        body: Vec<Statement>,
        span: Span,
    ) -> Self {
        Self {
            name,
            effect,
            parameters,
            return_type,
            body,
            span,
        }
    }

    /// Returns the circuit name.
    ///
    /// @return Circuit identifier slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the circuit's declared effect qualifier.
    ///
    /// @return Copy of `CircuitEffect`.
    pub fn get_effect(&self) -> CircuitEffect {
        self.effect
    }

    /// Returns the formal parameters.
    ///
    /// @return Slice of `Parameter`.
    pub fn get_parameters(&self) -> &[Parameter] {
        &self.parameters
    }

    /// Returns the declared return type.
    ///
    /// @return Reference to `TypeAnnotation`.
    pub fn get_return_type(&self) -> &TypeAnnotation {
        &self.return_type
    }

    /// Returns the body statements.
    ///
    /// @return Slice of `Statement`.
    pub fn get_body(&self) -> &[Statement] {
        &self.body
    }

    /// Returns the source span of this declaration.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        self.span
    }
}

/// Update clause in a C/Java/TypeScript-style `for` loop header.
#[derive(Debug, Clone, PartialEq)]
pub enum LoopUpdate {
    /// Postfix or prefix increment (`i++` or `++i`).
    Increment,
    /// Postfix or prefix decrement (`i--` or `--i`).
    Decrement,
    /// Compound addition (`i += expr`).
    AddAssign(Expr),
    /// Compound subtraction (`i -= expr`).
    SubAssign(Expr),
    /// Direct reassignment (`i = expr`).
    Assign(Expr),
}

/// Statement variants in the `.ql` surface language.
#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    /// Immutable variable binding: `let name[: Type] = value;`
    Let {
        name: String,
        type_annotation: Option<TypeAnnotation>,
        value: Expr,
        span: Span,
    },
    /// Symbolic variational parameter declaration: `param theta;` or `param theta[n];`
    ParamDecl {
        name: String,
        count: Option<Expr>,
        span: Span,
    },
    /// Bare expression statement (typically a gate call or method invocation).
    Expression { expr: Expr, span: Span },
    /// Return statement inside a circuit block.
    Return { value: Option<Expr>, span: Span },
    /// Bounded classical range loop: `for i in start..end { ... }`
    ForRange {
        variable: String,
        start: Expr,
        end: Expr,
        body: Vec<Statement>,
        span: Span,
    },
    /// C/Java/TypeScript-style classical loop: `for (let i = 0; i < n; i++) { ... }`
    ForCStyle {
        variable: String,
        init: Expr,
        condition: Expr,
        update_var: String,
        update: LoopUpdate,
        body: Vec<Statement>,
        span: Span,
    },
    /// Classical conditional branch: `if (cond) { ... } else { ... }`
    If {
        condition: Expr,
        then_branch: Vec<Statement>,
        else_branch: Vec<Statement>,
        span: Span,
    },
    /// Bounded runtime classical feedback loop: `while (cond[, max: N]) { ... }`
    While {
        condition: Expr,
        max_iterations: Option<Expr>,
        body: Vec<Statement>,
        span: Span,
    },
    /// Reassignment of a runtime classical `Bit` variable: `b = q.measureBit();`
    Assign {
        name: String,
        value: Expr,
        span: Span,
    },
}

impl Statement {
    /// Returns the source span of this statement.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        match self {
            Statement::Let { span, .. }
            | Statement::ParamDecl { span, .. }
            | Statement::Expression { span, .. }
            | Statement::Return { span, .. }
            | Statement::ForRange { span, .. }
            | Statement::ForCStyle { span, .. }
            | Statement::If { span, .. }
            | Statement::While { span, .. }
            | Statement::Assign { span, .. } => *span,
        }
    }
}

/// Call argument supporting both positional (`expr`) and named (`label: expr`) syntax.
#[derive(Debug, Clone, PartialEq)]
pub struct CallArgument {
    name: Option<String>,
    value: Expr,
    span: Span,
}

impl CallArgument {
    /// Constructs a call argument.
    ///
    /// @param name Optional parameter label for named arguments (e.g., `marked`).
    /// @param value Argument expression.
    /// @param span Source span of the argument.
    /// @return An immutable `CallArgument`.
    pub fn new(name: Option<String>, value: Expr, span: Span) -> Self {
        Self { name, value, span }
    }

    /// Returns the optional argument label.
    ///
    /// @return `Some(&str)` if named, `None` if positional.
    pub fn get_name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Returns a reference to the argument expression.
    ///
    /// @return Reference to `Expr`.
    pub fn get_value(&self) -> &Expr {
        &self.value
    }

    /// Returns the source span of the argument.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        self.span
    }
}

/// Unary prefix operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Negate,
    Not,
}

/// Binary infix operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
    And,
    Or,
}

/// Expression variants in the `.ql` surface language.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    IntLiteral {
        value: i64,
        span: Span,
    },
    FloatLiteral {
        value: f64,
        span: Span,
    },
    BoolLiteral {
        value: bool,
        span: Span,
    },
    StringLiteral {
        value: String,
        span: Span,
    },
    Identifier {
        name: String,
        span: Span,
    },
    ArrayLiteral {
        elements: Vec<Expr>,
        span: Span,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
        span: Span,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
        span: Span,
    },
    /// Function, gate, constructor, or circuit invocation: `callee(args...)`
    Call {
        callee: String,
        arguments: Vec<CallArgument>,
        span: Span,
    },
    /// Adjoint (exact unitary inverse) invocation of an `mfree` or `qfree` circuit: `adjoint callee(args...)`
    AdjointCall {
        callee: String,
        arguments: Vec<CallArgument>,
        span: Span,
    },
    /// Dot-operator method call: `receiver.method(args...)`
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        arguments: Vec<CallArgument>,
        span: Span,
    },
    /// Indexed access: `target[index]`
    Index {
        target: Box<Expr>,
        index: Box<Expr>,
        span: Span,
    },
}

impl Expr {
    /// Returns the source span of this expression.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        match self {
            Expr::IntLiteral { span, .. }
            | Expr::FloatLiteral { span, .. }
            | Expr::BoolLiteral { span, .. }
            | Expr::StringLiteral { span, .. }
            | Expr::Identifier { span, .. }
            | Expr::ArrayLiteral { span, .. }
            | Expr::Unary { span, .. }
            | Expr::Binary { span, .. }
            | Expr::Call { span, .. }
            | Expr::AdjointCall { span, .. }
            | Expr::MethodCall { span, .. }
            | Expr::Index { span, .. } => *span,
        }
    }
}
