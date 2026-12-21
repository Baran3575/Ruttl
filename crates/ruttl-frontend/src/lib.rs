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
    use crate::ast::{ContractKind, ExprKind, Item};
    use crate::diagnostics::Span;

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

    #[test]
    fn span_line_col_handles_utf8_boundaries_and_char_columns() {
        // 2-byte ('é'), 3-byte ('€'), and 4-byte ('🦀') sequences.
        assert_eq!(Span::new(1, 2).line_col("é"), (1, 1));
        assert_eq!(Span::new(1, 2).line_col("€"), (1, 1));
        assert_eq!(Span::new(2, 3).line_col("€"), (1, 1));
        assert_eq!(Span::new(1, 2).line_col("🦀"), (1, 1));
        assert_eq!(Span::new(2, 3).line_col("🦀"), (1, 1));
        assert_eq!(Span::new(3, 4).line_col("🦀"), (1, 1));
        // Past-the-end byte offset clamps safely and counts characters, not bytes.
        assert_eq!(Span::new(99, 100).line_col("🦀"), (1, 2));
        assert_eq!(Span::new(10, 10).line_col(""), (1, 1));

        // Multi-line UTF-8 source: "café\n🦀x"
        // Byte layout: c(0) a(1) f(2) é(3..5) \n(5) 🦀(6..10) x(10)
        let src = "café\n🦀x";
        assert_eq!(Span::new(0, 1).line_col(src), (1, 1));
        assert_eq!(Span::new(3, 5).line_col(src), (1, 4));
        assert_eq!(Span::new(4, 5).line_col(src), (1, 4)); // mid 'é'
        assert_eq!(Span::new(5, 6).line_col(src), (1, 5)); // '\n'
        assert_eq!(Span::new(6, 10).line_col(src), (2, 1)); // '🦀'
        assert_eq!(Span::new(7, 8).line_col(src), (2, 1)); // mid '🦀'
        assert_eq!(Span::new(9, 10).line_col(src), (2, 1)); // mid '🦀'
        assert_eq!(Span::new(10, 11).line_col(src), (2, 2)); // 'x'
        assert_eq!(
            Span::new(src.len() + 5, src.len() + 5).line_col(src),
            (2, 3)
        );
    }

    #[test]
    fn lexes_multibyte_utf8_string_literals_and_escapes() {
        let src = r#""café 🦀""#;
        let expr = parse_expr(src).expect("should parse UTF-8 string literal");
        assert_eq!(expr.kind, ExprKind::StrLit("café 🦀".to_string()));
        assert_eq!(expr.span, Span::new(0, src.len()));

        let escaped_src = "\"\\é\\€\\🦀\\n\\t\\\\\"";
        let escaped = parse_expr(escaped_src).expect("should preserve escaped UTF-8 chars");
        assert_eq!(escaped.kind, ExprKind::StrLit("é€🦀\n\t\\".to_string()));

        let unterminated = "\"café 🦀";
        let err = parse_expr(unterminated).unwrap_err();
        assert!(err.message.contains("unterminated string literal"));
        assert_eq!(err.span, Span::new(0, unterminated.len()));
        assert!(err
            .format_with_source(unterminated)
            .starts_with("error[1:1]:"));

        let trailing_bs = "\"café 🦀\\";
        let err = parse_expr(trailing_bs).unwrap_err();
        assert!(err.message.contains("unterminated escape sequence"));
        assert_eq!(err.span, Span::new(0, trailing_bs.len()));
        assert!(err
            .format_with_source(trailing_bs)
            .starts_with("error[1:1]:"));
    }

    #[test]
    fn unexpected_non_ascii_character_emits_char_aligned_span() {
        let src = "🦀";
        let err = parse_source(src).unwrap_err();
        assert_eq!(err.message, "unexpected character '🦀'");
        assert_eq!(err.span, Span::new(0, 4));
        assert!(src.is_char_boundary(err.span.start));
        assert!(src.is_char_boundary(err.span.end));
        assert_eq!(
            err.format_with_source(src),
            "error[1:1]: unexpected character '🦀'"
        );

        let line_src = "\"café\" 🦀";
        let err = parse_source(line_src).unwrap_err();
        let crab_start = line_src.find('🦀').unwrap();
        assert_eq!(err.message, "unexpected character '🦀'");
        assert_eq!(
            err.span,
            Span::new(crab_start, crab_start + '🦀'.len_utf8())
        );
        assert_eq!(
            err.format_with_source(line_src),
            "error[1:8]: unexpected character '🦀'"
        );
    }
}
