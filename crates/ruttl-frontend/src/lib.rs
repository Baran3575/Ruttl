pub mod ast;
pub mod diagnostics;
pub mod lexer;
pub mod parser;

use crate::ast::{Expr, Program};
use crate::diagnostics::Diagnostic;
use crate::lexer::Lexer;
use crate::parser::Parser;

/// Parses a complete Ruttl / Rust-compatible source file into an AST.
pub fn parse_source(source: &str) -> Result<Program, Diagnostic> {
    let tokens = Lexer::new(source).tokenize()?;
    let mut parser = Parser::new(tokens);
    parser.parse_program()
}

/// Parses a single Ruttl expression (useful for contract clauses and tests).
pub fn parse_expr(source: &str) -> Result<Expr, Diagnostic> {
    let tokens = Lexer::new(source).tokenize()?;
    let mut parser = Parser::new(tokens);
    parser.parse_single_expr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{ContractKind, Item};

    #[test]
    fn parses_contracts_and_for_loop() {
        let src = r#"
            #[requires(a.len() == b.len())]
            #[ensures(result >= 0)]
            #[total]
            pub fn sum_products(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let program = parse_source(src).expect("should parse valid Ruttl function");
        assert_eq!(program.items.len(), 1);
        let Item::Function(func) = &program.items[0];
        assert!(func.is_pub);
        assert_eq!(func.name, "sum_products");
        assert_eq!(func.contracts.len(), 3);
        assert!(matches!(func.contracts[0].kind, ContractKind::Requires(_)));
        assert!(matches!(func.contracts[1].kind, ContractKind::Ensures(_)));
        assert!(matches!(func.contracts[2].kind, ContractKind::Total));
        assert_eq!(func.params.len(), 2);
    }

    #[test]
    fn rejects_unterminated_comment() {
        let err = parse_source("/* unclosed comment").unwrap_err();
        assert!(err.message.contains("unterminated"));
    }

    #[test]
    fn skips_standard_rust_attributes() {
        let src = r#"
            #[inline]
            #[allow(unused_variables)]
            fn identity(x: i64) -> i64 {
                x
            }
        "#;
        let program = parse_source(src).expect("should ignore unknown Rust attributes");
        assert_eq!(program.items.len(), 1);
    }
}
