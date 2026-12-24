//! Syntax analysis frontend for `.ql` source files.
//!
//! Exports source spans, lexical tokens, the single-pass `Lexer`, the surface
//! `Program` AST, and the recursive-descent `Parser`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends syntax::ast, syntax::lexer, syntax::parser, syntax::span, syntax::token

pub mod ast;
pub mod lexer;
pub mod parser;
pub mod span;
pub mod token;
