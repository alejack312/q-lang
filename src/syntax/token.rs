//! Lexical token definitions for the `.ql` surface language.
//!
//! Defines the `TokenKind` enumeration and `Token` structure produced by the
//! lexer and consumed by the recursive-descent parser.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax::span

use crate::syntax::span::Span;
use std::fmt;

/// Discriminant identifying each lexical category in `.ql` source code.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Let,
    Param,
    Circuit,
    QFree,
    MFree,
    Const,
    Return,
    For,
    In,
    While,
    If,
    Else,
    True,
    False,

    // Identifiers and literals
    Identifier(String),
    IntLiteral(i64),
    FloatLiteral(f64),
    StringLiteral(String),

    // Punctuation and delimiters
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Semicolon,
    Dot,
    DotDot,

    // Operators
    Plus,
    PlusPlus,
    PlusEqual,
    Minus,
    MinusMinus,
    MinusEqual,
    Star,
    Slash,
    Percent,
    Equal,
    EqualEqual,
    Bang,
    BangEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    AmpAmp,
    PipePipe,

    // End of input sentinel
    Eof,
}

/// Immutable token pairing a `TokenKind` with its `Span` in the source file.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    kind: TokenKind,
    span: Span,
}

impl Token {
    /// Constructs a new token with its kind and source location.
    ///
    /// @param kind Lexical discriminant of the token.
    /// @param span Source location of the token.
    /// @return An immutable `Token`.
    pub fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// Returns a shared reference to the token's lexical kind.
    ///
    /// @return Reference to `TokenKind`.
    pub fn get_kind(&self) -> &TokenKind {
        &self.kind
    }

    /// Returns the source span of this token.
    ///
    /// @return Copy of the token's `Span`.
    pub fn get_span(&self) -> Span {
        self.span
    }
}

impl fmt::Display for TokenKind {
    /// Renders a readable label for parser error messages.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenKind::Let => write!(f, "'let'"),
            TokenKind::Param => write!(f, "'param'"),
            TokenKind::Circuit => write!(f, "'circuit'"),
            TokenKind::QFree => write!(f, "'qfree'"),
            TokenKind::MFree => write!(f, "'mfree'"),
            TokenKind::Const => write!(f, "'const'"),
            TokenKind::Return => write!(f, "'return'"),
            TokenKind::For => write!(f, "'for'"),
            TokenKind::In => write!(f, "'in'"),
            TokenKind::While => write!(f, "'while'"),
            TokenKind::If => write!(f, "'if'"),
            TokenKind::Else => write!(f, "'else'"),
            TokenKind::True => write!(f, "'true'"),
            TokenKind::False => write!(f, "'false'"),
            TokenKind::Identifier(name) => write!(f, "identifier '{}'", name),
            TokenKind::IntLiteral(value) => write!(f, "integer {}", value),
            TokenKind::FloatLiteral(value) => write!(f, "float {}", value),
            TokenKind::StringLiteral(text) => write!(f, "string \"{}\"", text),
            TokenKind::LParen => write!(f, "'('"),
            TokenKind::RParen => write!(f, "')'"),
            TokenKind::LBrace => write!(f, "'{{'"),
            TokenKind::RBrace => write!(f, "'}}'"),
            TokenKind::LBracket => write!(f, "'['"),
            TokenKind::RBracket => write!(f, "']'"),
            TokenKind::Comma => write!(f, "','"),
            TokenKind::Colon => write!(f, "':'"),
            TokenKind::Semicolon => write!(f, "';'"),
            TokenKind::Dot => write!(f, "'.'"),
            TokenKind::DotDot => write!(f, "'..'"),
            TokenKind::Plus => write!(f, "'+'"),
            TokenKind::PlusPlus => write!(f, "'++'"),
            TokenKind::PlusEqual => write!(f, "'+='"),
            TokenKind::Minus => write!(f, "'-'"),
            TokenKind::MinusMinus => write!(f, "'--'"),
            TokenKind::MinusEqual => write!(f, "'-='"),
            TokenKind::Star => write!(f, "'*'"),
            TokenKind::Slash => write!(f, "'/'"),
            TokenKind::Percent => write!(f, "'%'"),
            TokenKind::Equal => write!(f, "'='"),
            TokenKind::EqualEqual => write!(f, "'=='"),
            TokenKind::Bang => write!(f, "'!'"),
            TokenKind::BangEqual => write!(f, "'!='"),
            TokenKind::Less => write!(f, "'<'"),
            TokenKind::LessEqual => write!(f, "'<='"),
            TokenKind::Greater => write!(f, "'>'"),
            TokenKind::GreaterEqual => write!(f, "'>='"),
            TokenKind::AmpAmp => write!(f, "'&&'"),
            TokenKind::PipePipe => write!(f, "'||'"),
            TokenKind::Eof => write!(f, "end of file"),
        }
    }
}
