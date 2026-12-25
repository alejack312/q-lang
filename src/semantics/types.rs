//! Static type representation and ownership states for `.ql` semantic analysis.
//!
//! Distinguishes classical copyable types from affine quantum resources
//! (`Qubit`, `QRegister`) whose ownership rules enforce the quantum
//! no-cloning theorem at compile time.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax::ast, syntax::span

use crate::syntax::ast::TypeAnnotation;
use crate::syntax::span::Span;
use std::fmt;

pub use crate::syntax::ast::CircuitEffect;

/// Internal resolved static type of an expression or binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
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
    /// Namespace sentinel representing the static `Graph` type constructor.
    GraphNamespace,
    /// Namespace sentinel representing the static `Hypergraph` type constructor.
    HypergraphNamespace,
    /// Namespace sentinel representing the static `Init` type constructor.
    InitNamespace,
    /// Namespace sentinel representing the static `DensityMatrix` type constructor.
    DensityMatrixNamespace,
    /// Namespace sentinel representing the static `Channel` type constructor.
    ChannelNamespace,
    /// Namespace sentinel representing the static `POVM` type constructor.
    PovmNamespace,
    Array(Box<Type>),
}

impl Type {
    /// Converts a surface `TypeAnnotation` AST node into a semantic `Type`.
    ///
    /// @param annotation Parsed type annotation from source syntax.
    /// @return Resolved semantic `Type`.
    pub fn from_annotation(annotation: &TypeAnnotation) -> Self {
        match annotation {
            TypeAnnotation::Int => Type::Int,
            TypeAnnotation::Float => Type::Float,
            TypeAnnotation::Param => Type::Param,
            TypeAnnotation::Bool => Type::Bool,
            TypeAnnotation::Bit => Type::Bit,
            TypeAnnotation::String => Type::String,
            TypeAnnotation::Graph => Type::Graph,
            TypeAnnotation::Hypergraph => Type::Hypergraph,
            TypeAnnotation::Init => Type::Init,
            TypeAnnotation::Qubit => Type::Qubit,
            TypeAnnotation::QRegister => Type::QRegister,
            TypeAnnotation::DensityMatrix => Type::DensityMatrix,
            TypeAnnotation::Channel => Type::Channel,
            TypeAnnotation::Povm => Type::Povm,
            TypeAnnotation::Measurement => Type::Measurement,
            TypeAnnotation::WalkResult => Type::WalkResult,
            TypeAnnotation::SearchResult => Type::SearchResult,
            TypeAnnotation::PhaseResult => Type::PhaseResult,
            TypeAnnotation::Void => Type::Void,
            TypeAnnotation::Array(inner) => Type::Array(Box::new(Self::from_annotation(inner))),
        }
    }

    /// Returns `true` if values of this type are affine quantum resources that cannot be cloned.
    ///
    /// @return `true` for `Qubit` and `QRegister`, `false` for classical types.
    pub fn is_quantum_resource(&self) -> bool {
        matches!(self, Type::Qubit | Type::QRegister)
    }

    /// Returns `true` if `self` is numeric (`Int` or `Float`).
    ///
    /// @return Whether the type is numeric.
    pub fn is_numeric(&self) -> bool {
        matches!(self, Type::Int | Type::Float)
    }

    /// Checks whether a value of type `self` is assignable to `expected` (allowing `Int -> Float`,
    /// numeric `Int`/`Float -> Param` for symbolic angle slots, and recursively across nested `Array<...>`).
    ///
    /// Note that `Type::Param` is intentionally NOT compatible with `Type::Float` so symbolic
    /// parameters cannot escape into compile-time-only positions.
    ///
    /// @param expected Target type required by an annotation or parameter.
    /// @return `true` when compatible.
    pub fn is_compatible_with(&self, expected: &Type) -> bool {
        if self == expected {
            return true;
        }
        match (self, expected) {
            (Type::Int, Type::Float) => true,
            (Type::Int, Type::Param) | (Type::Float, Type::Param) => true,
            (Type::Array(a), Type::Array(b)) => a.is_compatible_with(b),
            _ => false,
        }
    }

    /// Computes the widened common type for two array elements when numeric promotion applies.
    ///
    /// @param other Another element type in the same array literal.
    /// @return `Some(widened)` if compatible, or `None` if incompatible.
    pub fn widen_with(&self, other: &Type) -> Option<Type> {
        if self == other {
            return Some(self.clone());
        }
        match (self, other) {
            (Type::Int, Type::Float) | (Type::Float, Type::Int) => Some(Type::Float),
            (Type::Int, Type::Param)
            | (Type::Param, Type::Int)
            | (Type::Float, Type::Param)
            | (Type::Param, Type::Float) => Some(Type::Param),
            (Type::Array(a), Type::Array(b)) => a.widen_with(b).map(|t| Type::Array(Box::new(t))),
            _ => None,
        }
    }
}

impl fmt::Display for Type {
    /// Renders the semantic type name for compiler diagnostics.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => write!(f, "Int"),
            Type::Float => write!(f, "Float"),
            Type::Param => write!(f, "Param"),
            Type::Bool => write!(f, "Bool"),
            Type::Bit => write!(f, "Bit"),
            Type::String => write!(f, "String"),
            Type::Graph => write!(f, "Graph"),
            Type::Hypergraph => write!(f, "Hypergraph"),
            Type::Init => write!(f, "Init"),
            Type::Qubit => write!(f, "Qubit"),
            Type::QRegister => write!(f, "QRegister"),
            Type::DensityMatrix => write!(f, "DensityMatrix"),
            Type::Channel => write!(f, "Channel"),
            Type::Povm => write!(f, "POVM"),
            Type::Measurement => write!(f, "Measurement"),
            Type::WalkResult => write!(f, "WalkResult"),
            Type::SearchResult => write!(f, "SearchResult"),
            Type::PhaseResult => write!(f, "PhaseResult"),
            Type::Void => write!(f, "Void"),
            Type::GraphNamespace => write!(f, "Graph (namespace)"),
            Type::HypergraphNamespace => write!(f, "Hypergraph (namespace)"),
            Type::InitNamespace => write!(f, "Init (namespace)"),
            Type::DensityMatrixNamespace => write!(f, "DensityMatrix (namespace)"),
            Type::ChannelNamespace => write!(f, "Channel (namespace)"),
            Type::PovmNamespace => write!(f, "POVM (namespace)"),
            Type::Array(inner) => write!(f, "Array<{}>", inner),
        }
    }
}

/// Evaluation stage distinguishing compile-time constants from runtime measurement values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueStage {
    /// Known statically at circuit compilation time (register sizes, loop bounds, angles).
    Comptime,
    /// Produced by mid-circuit quantum measurement and resolved only during execution.
    Runtime,
}

impl ValueStage {
    /// Combines two operand stages, yielding `Runtime` if either operand is `Runtime`.
    ///
    /// @param other Second operand's evaluation stage.
    /// @return Combined `ValueStage`.
    pub fn combine(self, other: Self) -> Self {
        match (self, other) {
            (ValueStage::Comptime, ValueStage::Comptime) => ValueStage::Comptime,
            _ => ValueStage::Runtime,
        }
    }
}

/// Reason a quantum resource binding is no longer available for use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsumptionReason {
    Moved { target: String },
    Measured,
    Returned,
    ConsumedByCircuit { circuit_name: String },
}

/// Affine ownership state tracked for every live binding in the type environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnershipState {
    Available,
    Consumed { reason: ConsumptionReason, at: Span },
}

/// Categorization of semantic and quantum-safety errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticErrorKind {
    TypeMismatch,
    UndefinedSymbol,
    DuplicateDefinition,
    NoCloningViolation,
    UseAfterMeasure,
    InvalidArguments,
    UnknownMethod,
    StageMismatch,
    BranchOwnershipMismatch,
    EffectViolation,
    ConstViolation,
    UnsafeUncomputation,
}

/// Immutable diagnostic emitted by the static type and affine checker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticError {
    kind: SemanticErrorKind,
    message: String,
    span: Span,
}

impl SemanticError {
    /// Constructs a new semantic diagnostic.
    ///
    /// @param kind Specific semantic error category.
    /// @param message Human-readable explanation of the violation.
    /// @param span Source location of the offending expression or statement.
    /// @return An immutable `SemanticError`.
    pub fn new(kind: SemanticErrorKind, message: impl Into<String>, span: Span) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
        }
    }

    /// Returns the semantic error category.
    ///
    /// @return Reference to `SemanticErrorKind`.
    pub fn get_kind(&self) -> &SemanticErrorKind {
        &self.kind
    }

    /// Returns the diagnostic message.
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

impl fmt::Display for SemanticError {
    /// Formats the semantic error with source span and error category.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {:?}: {}", self.span, self.kind, self.message)
    }
}

impl std::error::Error for SemanticError {}
