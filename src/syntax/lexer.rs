//! Hand-written single-pass lexer for `.ql` source code.
//!
//! Converts raw UTF-8 source text into a vector of span-annotated `Token`s,
//! supporting line comments (`//`), block comments (`/* ... */`), numeric
//! literals (integers and floats), string literals, operators, and keywords.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax::span, syntax::token

use crate::syntax::span::Span;
use crate::syntax::token::{Token, TokenKind};
use std::fmt;

/// Error raised when the lexer encounters invalid syntax at the character level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    message: String,
    span: Span,
}

impl LexError {
    /// Constructs a new lexical error.
    ///
    /// @param message Human-readable description of the lexical problem.
    /// @param span Source location where the error occurred.
    /// @return An immutable `LexError`.
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    /// Returns the error description.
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

impl fmt::Display for LexError {
    /// Formats the lexical error with its `line:column` prefix.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] LexError: {}", self.span, self.message)
    }
}

impl std::error::Error for LexError {}

/// Single-pass scanner converting `.ql` text into tokens.
pub struct Lexer<'a> {
    source: &'a str,
    bytes: &'a [u8],
    position: usize,
    line: usize,
    column: usize,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer positioned at the start of `source`.
    ///
    /// @param source Full `.ql` source text to tokenize.
    /// @return A fresh `Lexer`.
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            bytes: source.as_bytes(),
            position: 0,
            line: 1,
            column: 1,
        }
    }

    /// Scans the entire source string into a vector of tokens ending with `TokenKind::Eof`.
    ///
    /// @return `Ok(Vec<Token>)` on success, or `Err(LexError)` on invalid characters/literals.
    pub fn tokenize(mut self) -> Result<Vec<Token>, LexError> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace_and_comments()?;
            if self.is_at_end() {
                let eof_span = Span::new(self.position, self.position, self.line, self.column);
                tokens.push(Token::new(TokenKind::Eof, eof_span));
                break;
            }
            tokens.push(self.scan_next_token()?);
        }
        Ok(tokens)
    }

    /// Returns `true` when all input bytes have been consumed.
    ///
    /// @return Whether the cursor has reached EOF.
    fn is_at_end(&self) -> bool {
        self.position >= self.bytes.len()
    }

    /// Returns the current byte without advancing the cursor.
    ///
    /// @return `Some(u8)` if not at EOF, otherwise `None`.
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    /// Returns the byte immediately following the current byte without advancing.
    ///
    /// @return `Some(u8)` if within bounds, otherwise `None`.
    fn peek_next(&self) -> Option<u8> {
        self.bytes.get(self.position + 1).copied()
    }

    /// Consumes and returns the current byte, updating line and column counters.
    ///
    /// @return Consumed byte, or `None` at EOF.
    fn advance(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.position += 1;
        if byte == b'\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
        Some(byte)
    }

    /// Advances past whitespace, `//` line comments, and `/* ... */` block comments.
    ///
    /// @return `Ok(())` or `Err(LexError)` if a block comment is unterminated.
    fn skip_whitespace_and_comments(&mut self) -> Result<(), LexError> {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.advance();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'/') && self.peek_next() == Some(b'/') {
                while let Some(b) = self.peek() {
                    if b == b'\n' {
                        break;
                    }
                    self.advance();
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek_next() == Some(b'*') {
                let start_pos = self.position;
                let start_line = self.line;
                let start_col = self.column;
                self.advance();
                self.advance();
                let mut closed = false;
                while !self.is_at_end() {
                    if self.peek() == Some(b'*') && self.peek_next() == Some(b'/') {
                        self.advance();
                        self.advance();
                        closed = true;
                        break;
                    }
                    self.advance();
                }
                if !closed {
                    let span = Span::new(start_pos, self.position, start_line, start_col);
                    return Err(LexError::new("Unterminated block comment", span));
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    /// Scans one token starting at the current non-whitespace byte.
    ///
    /// @return The scanned `Token`, or `Err(LexError)` on unrecognized input.
    fn scan_next_token(&mut self) -> Result<Token, LexError> {
        let start_pos = self.position;
        let start_line = self.line;
        let start_col = self.column;
        let byte = self.peek().ok_or_else(|| {
            LexError::new(
                "Unexpected end of input",
                Span::new(start_pos, start_pos, start_line, start_col),
            )
        })?;

        if byte.is_ascii_alphabetic() || byte == b'_' {
            return Ok(self.scan_identifier_or_keyword(start_pos, start_line, start_col));
        }
        if byte.is_ascii_digit() {
            return self.scan_number(start_pos, start_line, start_col);
        }
        if byte == b'"' {
            return self.scan_string(start_pos, start_line, start_col);
        }

        self.scan_punctuation_or_operator(start_pos, start_line, start_col)
    }

    /// Scans an identifier or reserved keyword.
    ///
    /// @param start_pos Starting byte offset.
    /// @param start_line Starting line number.
    /// @param start_col Starting column number.
    /// @return Keyword or identifier `Token`.
    fn scan_identifier_or_keyword(
        &mut self,
        start_pos: usize,
        start_line: usize,
        start_col: usize,
    ) -> Token {
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance();
            } else {
                break;
            }
        }
        let lexeme = &self.source[start_pos..self.position];
        let kind = match lexeme {
            "let" => TokenKind::Let,
            "param" => TokenKind::Param,
            "circuit" => TokenKind::Circuit,
            "qfree" => TokenKind::QFree,
            "mfree" => TokenKind::MFree,
            "const" => TokenKind::Const,
            "return" => TokenKind::Return,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "while" => TokenKind::While,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            _ => TokenKind::Identifier(lexeme.to_string()),
        };
        Token::new(kind, Span::new(start_pos, self.position, start_line, start_col))
    }

    /// Scans an integer or floating-point literal (avoiding consumption of `..` range tokens).
    ///
    /// @param start_pos Starting byte offset.
    /// @param start_line Starting line number.
    /// @param start_col Starting column number.
    /// @return `IntLiteral` or `FloatLiteral` token, or `Err(LexError)` on parse failure.
    fn scan_number(
        &mut self,
        start_pos: usize,
        start_line: usize,
        start_col: usize,
    ) -> Result<Token, LexError> {
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.advance();
            } else {
                break;
            }
        }

        // Only consume '.' as a decimal point when followed by a digit so '0..4' stays a range.
        let mut is_float = false;
        if self.peek() == Some(b'.') && self.peek_next().is_some_and(|b| b.is_ascii_digit()) {
            is_float = true;
            self.advance();
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.advance();
                } else {
                    break;
                }
            }
        }

        let lexeme = &self.source[start_pos..self.position];
        let span = Span::new(start_pos, self.position, start_line, start_col);
        if is_float {
            let value = lexeme
                .parse::<f64>()
                .map_err(|_| LexError::new(format!("Invalid float literal '{}'", lexeme), span))?;
            Ok(Token::new(TokenKind::FloatLiteral(value), span))
        } else {
            let value = lexeme
                .parse::<i64>()
                .map_err(|_| LexError::new(format!("Invalid integer literal '{}'", lexeme), span))?;
            Ok(Token::new(TokenKind::IntLiteral(value), span))
        }
    }

    /// Scans a double-quoted string literal with basic escape sequences.
    ///
    /// @param start_pos Starting byte offset of the opening quote.
    /// @param start_line Starting line number.
    /// @param start_col Starting column number.
    /// @return `StringLiteral` token, or `Err(LexError)` if unterminated or invalid escape.
    fn scan_string(
        &mut self,
        start_pos: usize,
        start_line: usize,
        start_col: usize,
    ) -> Result<Token, LexError> {
        self.advance(); // consume opening '"'
        let mut raw_bytes = Vec::new();
        while let Some(b) = self.advance() {
            match b {
                b'"' => {
                    let span = Span::new(start_pos, self.position, start_line, start_col);
                    let content = String::from_utf8(raw_bytes)
                        .map_err(|_| LexError::new("Invalid UTF-8 in string literal", span))?;
                    return Ok(Token::new(TokenKind::StringLiteral(content), span));
                }
                b'\\' => {
                    let escaped = self.advance().ok_or_else(|| {
                        LexError::new(
                            "Unterminated escape sequence in string literal",
                            Span::new(start_pos, self.position, start_line, start_col),
                        )
                    })?;
                    match escaped {
                        b'n' => raw_bytes.push(b'\n'),
                        b't' => raw_bytes.push(b'\t'),
                        b'"' => raw_bytes.push(b'"'),
                        b'\\' => raw_bytes.push(b'\\'),
                        other => {
                            return Err(LexError::new(
                                format!("Unsupported escape sequence '\\{}'", other as char),
                                Span::new(start_pos, self.position, start_line, start_col),
                            ));
                        }
                    }
                }
                b'\n' => {
                    return Err(LexError::new(
                        "Unterminated string literal before newline",
                        Span::new(start_pos, self.position, start_line, start_col),
                    ));
                }
                other => raw_bytes.push(other),
            }
        }
        Err(LexError::new(
            "Unterminated string literal",
            Span::new(start_pos, self.position, start_line, start_col),
        ))
    }

    /// Scans one-character or two-character punctuation and operator tokens.
    ///
    /// @param start_pos Starting byte offset.
    /// @param start_line Starting line number.
    /// @param start_col Starting column number.
    /// @return Punctuation or operator `Token`, or `Err(LexError)` on unknown symbol.
    fn scan_punctuation_or_operator(
        &mut self,
        start_pos: usize,
        start_line: usize,
        start_col: usize,
    ) -> Result<Token, LexError> {
        let first = self.advance().unwrap_or(0);
        let kind = match first {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b';' => TokenKind::Semicolon,
            b'+' => {
                if self.peek() == Some(b'+') {
                    self.advance();
                    TokenKind::PlusPlus
                } else if self.peek() == Some(b'=') {
                    self.advance();
                    TokenKind::PlusEqual
                } else {
                    TokenKind::Plus
                }
            }
            b'-' => {
                if self.peek() == Some(b'-') {
                    self.advance();
                    TokenKind::MinusMinus
                } else if self.peek() == Some(b'=') {
                    self.advance();
                    TokenKind::MinusEqual
                } else {
                    TokenKind::Minus
                }
            }
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'%' => TokenKind::Percent,
            b'.' => {
                if self.peek() == Some(b'.') {
                    self.advance();
                    TokenKind::DotDot
                } else {
                    TokenKind::Dot
                }
            }
            b'=' => {
                if self.peek() == Some(b'=') {
                    self.advance();
                    TokenKind::EqualEqual
                } else {
                    TokenKind::Equal
                }
            }
            b'!' => {
                if self.peek() == Some(b'=') {
                    self.advance();
                    TokenKind::BangEqual
                } else {
                    TokenKind::Bang
                }
            }
            b'<' => {
                if self.peek() == Some(b'=') {
                    self.advance();
                    TokenKind::LessEqual
                } else {
                    TokenKind::Less
                }
            }
            b'>' => {
                if self.peek() == Some(b'=') {
                    self.advance();
                    TokenKind::GreaterEqual
                } else {
                    TokenKind::Greater
                }
            }
            b'&' if self.peek() == Some(b'&') => {
                self.advance();
                TokenKind::AmpAmp
            }
            b'|' if self.peek() == Some(b'|') => {
                self.advance();
                TokenKind::PipePipe
            }
            other => {
                let span = Span::new(start_pos, self.position, start_line, start_col);
                return Err(LexError::new(
                    format!("Unexpected character '{}'", other as char),
                    span,
                ));
            }
        };
        Ok(Token::new(
            kind,
            Span::new(start_pos, self.position, start_line, start_col),
        ))
    }
}
