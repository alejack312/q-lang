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

/// Internal resolved static type of an expression or binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Int,
    Float,
    Bool,
    String,
    Graph,
    Qubit,
    QRegister,
    Measurement,
    WalkResult,
    SearchResult,
    PhaseResult,
    Void,
    /// Namespace sentinel representing the static `Graph` type constructor.
    GraphNamespace,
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
            TypeAnnotation::Bool => Type::Bool,
            TypeAnnotation::String => Type::String,
            TypeAnnotation::Graph => Type::Graph,
            TypeAnnotation::Qubit => Type::Qubit,
            TypeAnnotation::QRegister => Type::QRegister,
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

    /// Checks whether a value of type `self` is assignable to `expected` (allowing `Int -> Float`).
    ///
    /// @param expected Target type required by an annotation or parameter.
    /// @return `true` when compatible.
    pub fn is_compatible_with(&self, expected: &Type) -> bool {
        if self == expected {
            return true;
        }
        matches!((self, expected), (Type::Int, Type::Float))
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
            Type::Bool => write!(f, "Bool"),
            Type::String => write!(f, "String"),
            Type::Graph => write!(f, "Graph"),
            Type::Qubit => write!(f, "Qubit"),
            Type::QRegister => write!(f, "QRegister"),
            Type::Measurement => write!(f, "Measurement"),
            Type::WalkResult => write!(f, "WalkResult"),
            Type::SearchResult => write!(f, "SearchResult"),
            Type::PhaseResult => write!(f, "PhaseResult"),
            Type::Void => write!(f, "Void"),
            Type::GraphNamespace => write!(f, "Graph (namespace)"),
            Type::Array(inner) => write!(f, "Array<{}>", inner),
        }
    }
}

/// Reason a quantum resource binding is no longer available for use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsumptionReason {
    Moved { target: String },
    Measured,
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
