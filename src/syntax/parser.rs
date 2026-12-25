//! Recursive-descent parser for the `.ql` surface language.
//!
//! Consumes tokens from `Lexer` and constructs a strongly structured `Program`
//! AST with standard operator precedence (logical OR < logical AND < equality
//! < comparison < additive < multiplicative < unary < postfix dot/call/index).
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax::ast, syntax::lexer, syntax::span, syntax::token

use crate::syntax::ast::{
    BinaryOp, CallArgument, CircuitDecl, CircuitEffect, Expr, LoopUpdate, Parameter, Program,
    Statement, TypeAnnotation, UnaryOp,
};
use crate::syntax::lexer::{LexError, Lexer};
use crate::syntax::span::Span;
use crate::syntax::token::{Token, TokenKind};
use std::fmt;

/// Error raised when a token sequence violates the `.ql` grammar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    message: String,
    span: Span,
}

impl ParseError {
    /// Constructs a new parse error.
    ///
    /// @param message Human-readable syntax diagnostic.
    /// @param span Source location of the offending token.
    /// @return An immutable `ParseError`.
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    /// Returns the diagnostic message.
    ///
    /// @return Message slice.
    pub fn get_message(&self) -> &str {
        &self.message
    }

    /// Returns the source span where parsing failed.
    ///
    /// @return Copy of `Span`.
    pub fn get_span(&self) -> Span {
        self.span
    }
}

impl fmt::Display for ParseError {
    /// Formats the parse error with its `line:column` prefix.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] ParseError: {}", self.span, self.message)
    }
}

impl std::error::Error for ParseError {}

impl From<LexError> for ParseError {
    /// Converts a lexical error into a unified `ParseError`.
    ///
    /// @param err Lexical failure from the scanner.
    /// @return Corresponding `ParseError` preserving message and span.
    fn from(err: LexError) -> Self {
        Self::new(err.get_message().to_string(), err.get_span())
    }
}

/// Parses `.ql` source code end-to-end into a `Program` AST.
///
/// @param source Full UTF-8 `.ql` program source.
/// @return `Ok(Program)` if lexing and parsing succeed, else `Err(ParseError)`.
pub fn parse_source(source: &str) -> Result<Program, ParseError> {
    let tokens = Lexer::new(source).tokenize()?;
    Parser::new(tokens).parse_program()
}

/// Recursive-descent parser over a flat token slice.
pub struct Parser {
    tokens: Vec<Token>,
    cursor: usize,
}

impl Parser {
    /// Constructs a parser starting at the first token.
    ///
    /// @param tokens Complete token list ending with `TokenKind::Eof`.
    /// @return A fresh `Parser`.
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, cursor: 0 }
    }

    /// Parses a full `.ql` program containing `circuit` declarations and statements.
    ///
    /// @return Parsed `Program` AST or `Err(ParseError)`.
    pub fn parse_program(mut self) -> Result<Program, ParseError> {
        let mut circuits = Vec::new();
        let mut statements = Vec::new();

        while !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Circuit)
                || self.check(&TokenKind::QFree)
                || self.check(&TokenKind::MFree)
            {
                circuits.push(self.parse_circuit_decl()?);
            } else {
                statements.push(self.parse_statement()?);
            }
        }

        Ok(Program::new(circuits, statements))
    }

    /// Parses a `[qfree | mfree] circuit name([const] params...): ReturnType { body }` declaration.
    ///
    /// @return Parsed `CircuitDecl` or `Err(ParseError)`.
    fn parse_circuit_decl(&mut self) -> Result<CircuitDecl, ParseError> {
        let (effect, prefix_span) = if let Some(span) = self.match_span(&TokenKind::QFree) {
            (CircuitEffect::QFree, Some(span))
        } else if let Some(span) = self.match_span(&TokenKind::MFree) {
            (CircuitEffect::MFree, Some(span))
        } else {
            (CircuitEffect::General, None)
        };
        let circuit_span = self.expect(&TokenKind::Circuit)?.get_span();
        let start_span = prefix_span.unwrap_or(circuit_span);
        let (name, _) = self.expect_identifier("circuit name")?;
        self.expect(&TokenKind::LParen)?;

        let mut parameters = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                let const_span = self.match_span(&TokenKind::Const);
                let is_const = const_span.is_some();
                let (param_name, name_span) = self.expect_identifier("parameter name")?;
                let param_span = match const_span {
                    Some(cs) => cs.merge(name_span),
                    None => name_span,
                };
                self.expect(&TokenKind::Colon)?;
                let type_annotation = self.parse_type_annotation()?;
                parameters.push(Parameter::with_const(
                    param_name,
                    type_annotation,
                    is_const,
                    param_span,
                ));
                if !self.match_kind(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen)?;

        let return_type = if self.match_kind(&TokenKind::Colon) {
            self.parse_type_annotation()?
        } else {
            TypeAnnotation::Void
        };

        let (body, end_span) = self.parse_block()?;
        Ok(CircuitDecl::with_effect(
            name,
            effect,
            parameters,
            return_type,
            body,
            start_span.merge(end_span),
        ))
    }

    /// Parses a curly-braced `{ stmt* }` block.
    ///
    /// @return Tuple of `(Vec<Statement>, closing_brace_span)` or `Err(ParseError)`.
    fn parse_block(&mut self) -> Result<(Vec<Statement>, Span), ParseError> {
        self.expect(&TokenKind::LBrace)?;
        let mut statements = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            statements.push(self.parse_statement()?);
        }
        let end_span = self.expect(&TokenKind::RBrace)?.get_span();
        Ok((statements, end_span))
    }

    /// Parses a single statement (`let`, `return`, `for`, `while`, `if`, assignment, or expression).
    ///
    /// @return Parsed `Statement` or `Err(ParseError)`.
    fn parse_statement(&mut self) -> Result<Statement, ParseError> {
        match self.current_kind() {
            TokenKind::Let => self.parse_let_statement(),
            TokenKind::Param => self.parse_param_statement(),
            TokenKind::Return => self.parse_return_statement(),
            TokenKind::For => self.parse_for_statement(),
            TokenKind::While => self.parse_while_statement(),
            TokenKind::If => self.parse_if_statement(),
            TokenKind::Identifier(_) if matches!(self.peek_next_kind(), Some(TokenKind::Equal)) => {
                self.parse_assign_statement()
            }
            _ => {
                let expr = self.parse_expression()?;
                let semi = self.expect(&TokenKind::Semicolon)?.get_span();
                let span = expr.get_span().merge(semi);
                Ok(Statement::Expression { expr, span })
            }
        }
    }

    /// Parses a classical variable reassignment statement `name = expr;`.
    ///
    /// @return `Statement::Assign` or `Err(ParseError)`.
    fn parse_assign_statement(&mut self) -> Result<Statement, ParseError> {
        let (name, start_span) = self.expect_identifier("variable name")?;
        self.expect(&TokenKind::Equal)?;
        let value = self.parse_expression()?;
        let end_span = self.expect(&TokenKind::Semicolon)?.get_span();
        Ok(Statement::Assign {
            name,
            value,
            span: start_span.merge(end_span),
        })
    }

    /// Parses a bounded runtime feedback loop: `while (cond)` or `while (cond, max: N) { ... }`.
    ///
    /// @return `Statement::While` or `Err(ParseError)`.
    fn parse_while_statement(&mut self) -> Result<Statement, ParseError> {
        let start_span = self.expect(&TokenKind::While)?.get_span();
        self.expect(&TokenKind::LParen)?;
        let condition = self.parse_expression()?;
        let max_iterations = if self.match_kind(&TokenKind::Comma) {
            let is_named_max = matches!(self.current_kind(), TokenKind::Identifier(n) if n == "max")
                && matches!(self.peek_next_kind(), Some(TokenKind::Colon));
            if is_named_max {
                self.advance();
                self.expect(&TokenKind::Colon)?;
            }
            Some(self.parse_expression()?)
        } else {
            None
        };
        self.expect(&TokenKind::RParen)?;
        let (body, end_span) = self.parse_block()?;
        Ok(Statement::While {
            condition,
            max_iterations,
            body,
            span: start_span.merge(end_span),
        })
    }

    /// Parses `param name[: Float];` or `param name[count];` or `param name: Float[count];`.
    ///
    /// @return `Statement::ParamDecl` or `Err(ParseError)`.
    fn parse_param_statement(&mut self) -> Result<Statement, ParseError> {
        let start_span = self.expect(&TokenKind::Param)?.get_span();
        let (name, _) = self.expect_identifier("parameter name")?;
        let mut count = None;
        if self.match_kind(&TokenKind::LBracket) {
            let expr = self.parse_expression()?;
            self.expect(&TokenKind::RBracket)?;
            count = Some(expr);
        } else if self.match_kind(&TokenKind::Colon) {
            let (ty_name, ty_span) = self.expect_identifier("parameter type")?;
            if ty_name != "Float" && ty_name != "Param" {
                return Err(ParseError::new(
                    format!(
                        "Symbolic parameter must have type Float, found '{}'",
                        ty_name
                    ),
                    ty_span,
                ));
            }
            if self.match_kind(&TokenKind::LBracket) {
                let expr = self.parse_expression()?;
                self.expect(&TokenKind::RBracket)?;
                count = Some(expr);
            }
        }
        let end_span = self.expect(&TokenKind::Semicolon)?.get_span();
        Ok(Statement::ParamDecl {
            name,
            count,
            span: start_span.merge(end_span),
        })
    }

    /// Parses `let name[: Type] = expr;`.
    ///
    /// @return `Statement::Let` or `Err(ParseError)`.
    fn parse_let_statement(&mut self) -> Result<Statement, ParseError> {
        let start_span = self.expect(&TokenKind::Let)?.get_span();
        let (name, _) = self.expect_identifier("variable name")?;
        let type_annotation = if self.match_kind(&TokenKind::Colon) {
            Some(self.parse_type_annotation()?)
        } else {
            None
        };
        self.expect(&TokenKind::Equal)?;
        let value = self.parse_expression()?;
        let end_span = self.expect(&TokenKind::Semicolon)?.get_span();
        Ok(Statement::Let {
            name,
            type_annotation,
            value,
            span: start_span.merge(end_span),
        })
    }

    /// Parses `return [expr];`.
    ///
    /// @return `Statement::Return` or `Err(ParseError)`.
    fn parse_return_statement(&mut self) -> Result<Statement, ParseError> {
        let start_span = self.expect(&TokenKind::Return)?.get_span();
        let value = if self.check(&TokenKind::Semicolon) {
            None
        } else {
            Some(self.parse_expression()?)
        };
        let end_span = self.expect(&TokenKind::Semicolon)?.get_span();
        Ok(Statement::Return {
            value,
            span: start_span.merge(end_span),
        })
    }

    /// Parses either a range loop (`for i in start..end { ... }`) or a C/Java/TS-style loop
    /// (`for (let i = 0; i < n; i++) { ... }` or `for (int i = 0; i < n; i++) { ... }`).
    ///
    /// @return `Statement::ForRange`, `Statement::ForCStyle`, or `Err(ParseError)`.
    fn parse_for_statement(&mut self) -> Result<Statement, ParseError> {
        let start_span = self.expect(&TokenKind::For)?.get_span();

        // Parenthesized C/Java/TS-style loop: `for (init; cond; update) { ... }`
        if self.match_kind(&TokenKind::LParen) {
            return self.parse_c_style_for_rest(start_span, true);
        }

        // Unparenthesized C/Java/TS-style loop: `for let i = 0; ...` or `for int i = 0; ...`
        let is_unparen_c_style = match self.current_kind() {
            TokenKind::Let => true,
            TokenKind::Identifier(name) if name == "int" || name == "Int" => {
                matches!(self.peek_next_kind(), Some(TokenKind::Identifier(_)))
            }
            _ => false,
        };
        if is_unparen_c_style {
            return self.parse_c_style_for_rest(start_span, false);
        }

        // Range-style loop: `for variable in start..end { body }`
        let (variable, _) = self.expect_identifier("loop variable")?;
        self.expect(&TokenKind::In)?;
        let start = self.parse_expression()?;
        self.expect(&TokenKind::DotDot)?;
        let end = self.parse_expression()?;
        let (body, end_span) = self.parse_block()?;
        Ok(Statement::ForRange {
            variable,
            start,
            end,
            body,
            span: start_span.merge(end_span),
        })
    }

    /// Parses the header and body of a C/Java/TypeScript-style `for` loop after `for` (and optional `(`).
    ///
    /// Supports `let i = 0`, `let i: Int = 0`, `int i = 0`, `Int i = 0`, or `i = 0` initializers,
    /// arbitrary boolean condition expressions, and `i++`, `i--`, `++i`, `--i`, `i += e`, `i -= e`,
    /// or `i = e` update clauses.
    ///
    /// @param start_span Span of the leading `for` keyword.
    /// @param expect_rparen Whether a closing `)` must follow the update clause.
    /// @return `Statement::ForCStyle` or `Err(ParseError)`.
    fn parse_c_style_for_rest(
        &mut self,
        start_span: Span,
        expect_rparen: bool,
    ) -> Result<Statement, ParseError> {
        // Optional `let`, `int`, or `Int` prefix before the loop variable
        if self.match_kind(&TokenKind::Let) {
            // consumed `let`
        } else if let TokenKind::Identifier(name) = self.current_kind() {
            if (name == "int" || name == "Int")
                && matches!(self.peek_next_kind(), Some(TokenKind::Identifier(_)))
            {
                self.advance();
            }
        }

        let (variable, _) = self.expect_identifier("loop variable")?;
        if self.match_kind(&TokenKind::Colon) {
            let ann = self.parse_type_annotation()?;
            if ann != TypeAnnotation::Int {
                return Err(ParseError::new(
                    format!("C-style loop variable must have type Int, found {}", ann),
                    start_span,
                ));
            }
        }
        self.expect(&TokenKind::Equal)?;
        let init = self.parse_expression()?;
        self.expect(&TokenKind::Semicolon)?;

        let condition = self.parse_expression()?;
        self.expect(&TokenKind::Semicolon)?;

        let (update_var, update) = self.parse_loop_update()?;
        if expect_rparen {
            self.expect(&TokenKind::RParen)?;
        }

        let (body, end_span) = self.parse_block()?;
        Ok(Statement::ForCStyle {
            variable,
            init,
            condition,
            update_var,
            update,
            body,
            span: start_span.merge(end_span),
        })
    }

    /// Parses a C/Java/TS loop update expression (`i++`, `i--`, `++i`, `--i`, `i += e`, `i -= e`, `i = e`).
    ///
    /// @return `(updated_var_name, LoopUpdate)` tuple or `Err(ParseError)`.
    fn parse_loop_update(&mut self) -> Result<(String, LoopUpdate), ParseError> {
        if self.match_kind(&TokenKind::PlusPlus) {
            let (name, _) = self.expect_identifier("loop variable after '++'")?;
            return Ok((name, LoopUpdate::Increment));
        }
        if self.match_kind(&TokenKind::MinusMinus) {
            let (name, _) = self.expect_identifier("loop variable after '--'")?;
            return Ok((name, LoopUpdate::Decrement));
        }
        let (name, span) = self.expect_identifier("loop update variable")?;
        if self.match_kind(&TokenKind::PlusPlus) {
            Ok((name, LoopUpdate::Increment))
        } else if self.match_kind(&TokenKind::MinusMinus) {
            Ok((name, LoopUpdate::Decrement))
        } else if self.match_kind(&TokenKind::PlusEqual) {
            let rhs = self.parse_expression()?;
            Ok((name, LoopUpdate::AddAssign(rhs)))
        } else if self.match_kind(&TokenKind::MinusEqual) {
            let rhs = self.parse_expression()?;
            Ok((name, LoopUpdate::SubAssign(rhs)))
        } else if self.match_kind(&TokenKind::Equal) {
            let rhs = self.parse_expression()?;
            Ok((name, LoopUpdate::Assign(rhs)))
        } else {
            Err(ParseError::new(
                format!(
                    "Expected loop update operator ('++', '--', '+=', '-=', or '='), found {}",
                    self.current_kind()
                ),
                span,
            ))
        }
    }

    /// Parses `if (cond) { ... } [else if (...) { ... } | else { ... }]`.
    ///
    /// @return `Statement::If` or `Err(ParseError)`.
    fn parse_if_statement(&mut self) -> Result<Statement, ParseError> {
        let start_span = self.expect(&TokenKind::If)?.get_span();
        self.expect(&TokenKind::LParen)?;
        let condition = self.parse_expression()?;
        self.expect(&TokenKind::RParen)?;
        let (then_branch, mut end_span) = self.parse_block()?;
        let else_branch = if self.match_kind(&TokenKind::Else) {
            if self.check(&TokenKind::If) {
                let nested = self.parse_if_statement()?;
                end_span = nested.get_span();
                vec![nested]
            } else {
                let (branch, else_end) = self.parse_block()?;
                end_span = else_end;
                branch
            }
        } else {
            Vec::new()
        };
        Ok(Statement::If {
            condition,
            then_branch,
            else_branch,
            span: start_span.merge(end_span),
        })
    }

    /// Parses a static type annotation including parameterized `Array<T>`.
    ///
    /// @return Parsed `TypeAnnotation` or `Err(ParseError)`.
    fn parse_type_annotation(&mut self) -> Result<TypeAnnotation, ParseError> {
        let (name, span) = self.expect_identifier("type name")?;
        match name.as_str() {
            "Int" => Ok(TypeAnnotation::Int),
            "Float" => Ok(TypeAnnotation::Float),
            "Param" => Ok(TypeAnnotation::Param),
            "Bool" => Ok(TypeAnnotation::Bool),
            "Bit" => Ok(TypeAnnotation::Bit),
            "String" => Ok(TypeAnnotation::String),
            "Graph" => Ok(TypeAnnotation::Graph),
            "Hypergraph" => Ok(TypeAnnotation::Hypergraph),
            "Init" => Ok(TypeAnnotation::Init),
            "Qubit" => {
                if self.match_kind(&TokenKind::LBracket) {
                    self.expect(&TokenKind::RBracket)?;
                    Ok(TypeAnnotation::QRegister)
                } else {
                    Ok(TypeAnnotation::Qubit)
                }
            }
            "QRegister" => Ok(TypeAnnotation::QRegister),
            "DensityMatrix" => Ok(TypeAnnotation::DensityMatrix),
            "Channel" => Ok(TypeAnnotation::Channel),
            "POVM" => Ok(TypeAnnotation::Povm),
            "Measurement" => Ok(TypeAnnotation::Measurement),
            "WalkResult" => Ok(TypeAnnotation::WalkResult),
            "SearchResult" => Ok(TypeAnnotation::SearchResult),
            "PhaseResult" => Ok(TypeAnnotation::PhaseResult),
            "Void" => Ok(TypeAnnotation::Void),
            "Array" => {
                self.expect(&TokenKind::Less)?;
                let inner = self.parse_type_annotation()?;
                self.expect(&TokenKind::Greater)?;
                Ok(TypeAnnotation::Array(Box::new(inner)))
            }
            _ => Err(ParseError::new(format!("Unknown type '{}'", name), span)),
        }
    }

    /// Entry point for expression parsing (lowest precedence: logical OR).
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_expression(&mut self) -> Result<Expr, ParseError> {
        self.parse_logical_or()
    }

    /// Parses left-associative `||` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_logical_or(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_logical_and()?;
        while self.match_kind(&TokenKind::PipePipe) {
            let right = self.parse_logical_and()?;
            let span = expr.get_span().merge(right.get_span());
            expr = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(expr),
                right: Box::new(right),
                span,
            };
        }
        Ok(expr)
    }

    /// Parses left-associative `&&` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_logical_and(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_equality()?;
        while self.match_kind(&TokenKind::AmpAmp) {
            let right = self.parse_equality()?;
            let span = expr.get_span().merge(right.get_span());
            expr = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(expr),
                right: Box::new(right),
                span,
            };
        }
        Ok(expr)
    }

    /// Parses left-associative `==` and `!=` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_equality(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_comparison()?;
        loop {
            let op = if self.match_kind(&TokenKind::EqualEqual) {
                BinaryOp::Eq
            } else if self.match_kind(&TokenKind::BangEqual) {
                BinaryOp::Neq
            } else {
                break;
            };
            let right = self.parse_comparison()?;
            let span = expr.get_span().merge(right.get_span());
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
                span,
            };
        }
        Ok(expr)
    }

    /// Parses left-associative `<`, `<=`, `>`, `>=` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_comparison(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_additive()?;
        loop {
            let op = if self.match_kind(&TokenKind::Less) {
                BinaryOp::Lt
            } else if self.match_kind(&TokenKind::LessEqual) {
                BinaryOp::Lte
            } else if self.match_kind(&TokenKind::Greater) {
                BinaryOp::Gt
            } else if self.match_kind(&TokenKind::GreaterEqual) {
                BinaryOp::Gte
            } else {
                break;
            };
            let right = self.parse_additive()?;
            let span = expr.get_span().merge(right.get_span());
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
                span,
            };
        }
        Ok(expr)
    }

    /// Parses left-associative `+` and `-` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_additive(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_multiplicative()?;
        loop {
            let op = if self.match_kind(&TokenKind::Plus) {
                BinaryOp::Add
            } else if self.match_kind(&TokenKind::Minus) {
                BinaryOp::Sub
            } else {
                break;
            };
            let right = self.parse_multiplicative()?;
            let span = expr.get_span().merge(right.get_span());
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
                span,
            };
        }
        Ok(expr)
    }

    /// Parses left-associative `*`, `/`, and `%` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_multiplicative(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_unary()?;
        loop {
            let op = if self.match_kind(&TokenKind::Star) {
                BinaryOp::Mul
            } else if self.match_kind(&TokenKind::Slash) {
                BinaryOp::Div
            } else if self.match_kind(&TokenKind::Percent) {
                BinaryOp::Rem
            } else {
                break;
            };
            let right = self.parse_unary()?;
            let span = expr.get_span().merge(right.get_span());
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
                span,
            };
        }
        Ok(expr)
    }

    /// Parses unary prefix `-` and `!` expressions.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        if let Some(tok_span) = self.match_span(&TokenKind::Minus) {
            let operand = self.parse_unary()?;
            let span = tok_span.merge(operand.get_span());
            return Ok(Expr::Unary {
                op: UnaryOp::Negate,
                operand: Box::new(operand),
                span,
            });
        }
        if let Some(tok_span) = self.match_span(&TokenKind::Bang) {
            let operand = self.parse_unary()?;
            let span = tok_span.merge(operand.get_span());
            return Ok(Expr::Unary {
                op: UnaryOp::Not,
                operand: Box::new(operand),
                span,
            });
        }
        self.parse_postfix()
    }

    /// Parses postfix chains: dot-operator method calls `x.m(args)` and indexing `x[i]`.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.match_kind(&TokenKind::Dot) {
                let (method, _) = self.expect_identifier("method name after '.'")?;
                let (arguments, end_span) = self.parse_argument_list()?;
                let span = expr.get_span().merge(end_span);
                expr = Expr::MethodCall {
                    receiver: Box::new(expr),
                    method,
                    arguments,
                    span,
                };
            } else if self.match_kind(&TokenKind::LBracket) {
                let index = self.parse_expression()?;
                let end_span = self.expect(&TokenKind::RBracket)?.get_span();
                let span = expr.get_span().merge(end_span);
                expr = Expr::Index {
                    target: Box::new(expr),
                    index: Box::new(index),
                    span,
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    /// Parses primary atoms: literals, identifiers, direct calls, array literals, and grouping.
    ///
    /// @return Parsed `Expr` or `Err(ParseError)`.
    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let token = self.current().clone();
        match token.get_kind() {
            TokenKind::IntLiteral(value) => {
                self.advance();
                Ok(Expr::IntLiteral {
                    value: *value,
                    span: token.get_span(),
                })
            }
            TokenKind::FloatLiteral(value) => {
                self.advance();
                Ok(Expr::FloatLiteral {
                    value: *value,
                    span: token.get_span(),
                })
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::BoolLiteral {
                    value: true,
                    span: token.get_span(),
                })
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::BoolLiteral {
                    value: false,
                    span: token.get_span(),
                })
            }
            TokenKind::StringLiteral(value) => {
                self.advance();
                Ok(Expr::StringLiteral {
                    value: value.clone(),
                    span: token.get_span(),
                })
            }
            TokenKind::Identifier(name) => {
                let name_owned = name.clone();
                let ident_span = token.get_span();
                if name_owned == "adjoint"
                    && matches!(self.peek_next_kind(), Some(TokenKind::Identifier(_)))
                    && matches!(self.peek_at_kind(2), Some(TokenKind::LParen))
                {
                    self.advance(); // consume contextual 'adjoint'
                    let (callee, _) = self.expect_identifier("circuit name after 'adjoint'")?;
                    let (arguments, end_span) = self.parse_argument_list()?;
                    return Ok(Expr::AdjointCall {
                        callee,
                        arguments,
                        span: ident_span.merge(end_span),
                    });
                }
                self.advance();
                if self.check(&TokenKind::LParen) {
                    let (arguments, end_span) = self.parse_argument_list()?;
                    Ok(Expr::Call {
                        callee: name_owned,
                        arguments,
                        span: ident_span.merge(end_span),
                    })
                } else {
                    Ok(Expr::Identifier {
                        name: name_owned,
                        span: ident_span,
                    })
                }
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expression()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::LBracket => {
                let start_span = token.get_span();
                self.advance();
                let mut elements = Vec::new();
                if !self.check(&TokenKind::RBracket) {
                    loop {
                        elements.push(self.parse_expression()?);
                        if !self.match_kind(&TokenKind::Comma) {
                            break;
                        }
                    }
                }
                let end_span = self.expect(&TokenKind::RBracket)?.get_span();
                Ok(Expr::ArrayLiteral {
                    elements,
                    span: start_span.merge(end_span),
                })
            }
            other => Err(ParseError::new(
                format!("Expected expression, found {}", other),
                token.get_span(),
            )),
        }
    }

    /// Parses `(arg1, label: arg2, ...)` supporting optional named arguments.
    ///
    /// @return Tuple of `(Vec<CallArgument>, closing_paren_span)` or `Err(ParseError)`.
    fn parse_argument_list(&mut self) -> Result<(Vec<CallArgument>, Span), ParseError> {
        self.expect(&TokenKind::LParen)?;
        let mut arguments = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                let is_named = matches!(self.current_kind(), TokenKind::Identifier(_))
                    && matches!(self.peek_next_kind(), Some(TokenKind::Colon));
                if is_named {
                    let (label, label_span) = self.expect_identifier("argument label")?;
                    self.expect(&TokenKind::Colon)?;
                    let value = self.parse_expression()?;
                    let span = label_span.merge(value.get_span());
                    arguments.push(CallArgument::new(Some(label), value, span));
                } else {
                    let value = self.parse_expression()?;
                    let span = value.get_span();
                    arguments.push(CallArgument::new(None, value, span));
                }
                if !self.match_kind(&TokenKind::Comma) {
                    break;
                }
            }
        }
        let end_span = self.expect(&TokenKind::RParen)?.get_span();
        Ok((arguments, end_span))
    }

    /// Returns a reference to the current token (clamped to the trailing `Eof` token).
    ///
    /// @return Reference to current `Token`.
    fn current(&self) -> &Token {
        &self.tokens[self.cursor.min(self.tokens.len().saturating_sub(1))]
    }

    /// Returns the `TokenKind` of the current token.
    ///
    /// @return Reference to current `TokenKind`.
    fn current_kind(&self) -> &TokenKind {
        self.current().get_kind()
    }

    /// Returns the `TokenKind` immediately following the current token, if any.
    ///
    /// @return `Some(&TokenKind)` if lookahead exists, otherwise `None`.
    fn peek_next_kind(&self) -> Option<&TokenKind> {
        self.peek_at_kind(1)
    }

    /// Returns the `TokenKind` at `offset` tokens ahead of the current token, if any.
    ///
    /// @param offset Lookahead distance from the current cursor.
    /// @return `Some(&TokenKind)` if within bounds, otherwise `None`.
    fn peek_at_kind(&self, offset: usize) -> Option<&TokenKind> {
        self.tokens.get(self.cursor + offset).map(Token::get_kind)
    }

    /// Advances the token cursor by one position unless already at EOF.
    ///
    /// @return Reference to the previously current token.
    fn advance(&mut self) -> &Token {
        let prev = self.cursor.min(self.tokens.len().saturating_sub(1));
        if self.cursor + 1 < self.tokens.len() {
            self.cursor += 1;
        }
        &self.tokens[prev]
    }

    /// Tests whether the current token matches `expected` without consuming it.
    ///
    /// @param expected Token discriminant to compare against.
    /// @return `true` if the current token equals `expected`.
    fn check(&self, expected: &TokenKind) -> bool {
        self.current_kind() == expected
    }

    /// Consumes the current token if it matches `expected`.
    ///
    /// @param expected Token discriminant to match.
    /// @return `true` if matched and consumed, `false` otherwise.
    fn match_kind(&mut self, expected: &TokenKind) -> bool {
        if self.check(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consumes the current token if it matches `expected` and returns its span.
    ///
    /// @param expected Token discriminant to match.
    /// @return `Some(Span)` if matched, otherwise `None`.
    fn match_span(&mut self, expected: &TokenKind) -> Option<Span> {
        if self.check(expected) {
            let span = self.current().get_span();
            self.advance();
            Some(span)
        } else {
            None
        }
    }

    /// Consumes the current token if it equals `expected`, or raises a `ParseError`.
    ///
    /// @param expected Required token discriminant.
    /// @return Consumed `Token` clone or `Err(ParseError)`.
    fn expect(&mut self, expected: &TokenKind) -> Result<Token, ParseError> {
        if self.check(expected) {
            Ok(self.advance().clone())
        } else {
            let found = self.current();
            Err(ParseError::new(
                format!("Expected {}, found {}", expected, found.get_kind()),
                found.get_span(),
            ))
        }
    }

    /// Consumes an identifier token or raises a descriptive `ParseError`.
    ///
    /// @param role Human-readable role of the expected identifier (e.g., "variable name").
    /// @return Tuple of `(identifier_string, Span)` or `Err(ParseError)`.
    fn expect_identifier(&mut self, role: &str) -> Result<(String, Span), ParseError> {
        let token = self.current().clone();
        match token.get_kind() {
            TokenKind::Identifier(name) => {
                self.advance();
                Ok((name.clone(), token.get_span()))
            }
            other => Err(ParseError::new(
                format!("Expected {}, found {}", role, other),
                token.get_span(),
            )),
        }
    }
}
