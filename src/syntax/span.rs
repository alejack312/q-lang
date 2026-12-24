//! Source-code location tracking for diagnostics, AST nodes, and type errors.
//!
//! Provides immutable byte-offset and line/column spans attached to tokens,
//! abstract syntax tree nodes, and compiler diagnostics.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends std::fmt

use std::fmt;

/// Immutable half-open source span locating a token or AST node.
///
/// Tracks zero-based byte offsets alongside one-based line and column indices
/// so error messages can pinpoint mistakes accurately for the programmer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    start_byte: usize,
    end_byte: usize,
    line: usize,
    column: usize,
}

impl Span {
    /// Constructs a new source span.
    ///
    /// @param start_byte Zero-based inclusive starting byte offset in source text.
    /// @param end_byte Zero-based exclusive ending byte offset in source text.
    /// @param line One-based line number where the span begins.
    /// @param column One-based column number where the span begins.
    /// @return An immutable `Span` covering `[start_byte, end_byte)`.
    pub fn new(start_byte: usize, end_byte: usize, line: usize, column: usize) -> Self {
        Self {
            start_byte,
            end_byte,
            line,
            column,
        }
    }

    /// Creates a synthetic span for compiler-generated or built-in constructs.
    ///
    /// @return A zero-width `Span` at line 1, column 1.
    pub fn synthetic() -> Self {
        Self {
            start_byte: 0,
            end_byte: 0,
            line: 1,
            column: 1,
        }
    }

    /// Merges two spans into a single span extending from `self` to `other`.
    ///
    /// @param other The ending span whose `end_byte` bounds the merged span.
    /// @return A combined `Span` preserving the starting line/column of `self`.
    pub fn merge(self, other: Span) -> Self {
        Self {
            start_byte: self.start_byte.min(other.start_byte),
            end_byte: self.end_byte.max(other.end_byte),
            line: self.line,
            column: self.column,
        }
    }

    /// Returns the inclusive starting byte offset.
    ///
    /// @return Zero-based byte index.
    pub fn get_start_byte(&self) -> usize {
        self.start_byte
    }

    /// Returns the exclusive ending byte offset.
    ///
    /// @return Zero-based byte index.
    pub fn get_end_byte(&self) -> usize {
        self.end_byte
    }

    /// Returns the one-based starting line number.
    ///
    /// @return One-based line number.
    pub fn get_line(&self) -> usize {
        self.line
    }

    /// Returns the one-based starting column number.
    ///
    /// @return One-based column number.
    pub fn get_column(&self) -> usize {
        self.column
    }
}

impl fmt::Display for Span {
    /// Formats the span as `line:column` for human-readable diagnostics.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}
