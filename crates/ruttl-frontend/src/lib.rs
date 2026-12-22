pub mod ast;
pub mod diagnostics;
pub mod lexer;
pub mod parser;
mod scanner;

use crate::ast::{Expr, Program};
use crate::diagnostics::Diagnostic;
use crate::lexer::Lexer;
use crate::parser::Parser;

/// Parses a complete Ruttl / Rust-compatible source file into an AST.
pub fn parse_source(source: &str) -> Result<Program, Diagnostic> {
    scanner::parse_program_hybrid(source)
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
        let Item::Function(func) = &program.items[0] else {
            panic!("expected Function item");
        };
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

    #[test]
    fn rejects_deeply_nested_parentheses() {
        let depth = crate::parser::MAX_PARSE_DEPTH + 32;
        let src = format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        let err = parse_expr(&src).unwrap_err();
        assert!(
            err.message.contains("recursion depth"),
            "unexpected diagnostic: {}",
            err.message
        );
    }

    #[test]
    fn rejects_deeply_nested_unary_operators() {
        let depth = crate::parser::MAX_PARSE_DEPTH + 32;
        let neg_src = format!("{}1", "-".repeat(depth));
        let err = parse_expr(&neg_src).unwrap_err();
        assert!(err.message.contains("recursion depth"));

        let not_src = format!("{}true", "!".repeat(depth));
        let err = parse_expr(&not_src).unwrap_err();
        assert!(err.message.contains("recursion depth"));
    }

    #[test]
    fn rejects_deeply_nested_else_if_chains() {
        let depth = crate::parser::MAX_PARSE_DEPTH + 32;
        let mut src = String::from("fn chain(x: i64) -> i64 { if x == 0 { return 0; }");
        for i in 1..depth {
            src.push_str(&format!(" else if x == {i} {{ return {i}; }}"));
        }
        src.push_str(" else { return 1; } }");
        let err = parse_source(&src).unwrap_err();
        assert!(err.message.contains("recursion depth"));
    }

    #[test]
    fn rejects_deeply_nested_blocks_and_loops() {
        let depth = crate::parser::MAX_PARSE_DEPTH + 32;

        let mut while_src = String::from("fn loops() { ");
        for _ in 0..depth {
            while_src.push_str("while true { ");
        }
        for _ in 0..depth {
            while_src.push_str("} ");
        }
        while_src.push('}');
        let err = parse_source(&while_src).unwrap_err();
        assert!(err.message.contains("recursion depth"));

        let mut for_src = String::from("fn loops() { ");
        for _ in 0..depth {
            for_src.push_str("for i in 0..1 { ");
        }
        for _ in 0..depth {
            for_src.push_str("} ");
        }
        for_src.push('}');
        let err = parse_source(&for_src).unwrap_err();
        assert!(err.message.contains("recursion depth"));
    }

    #[test]
    fn rejects_deeply_nested_slice_types() {
        let depth = crate::parser::MAX_PARSE_DEPTH + 32;
        let src = format!(
            "fn deep(x: {}i64{}) {{}}",
            "&[".repeat(depth),
            "]".repeat(depth)
        );
        let err = parse_source(&src).unwrap_err();
        assert!(err.message.contains("recursion depth"));
    }

    #[test]
    fn sequential_items_do_not_accumulate_parse_depth() {
        let count = crate::parser::MAX_PARSE_DEPTH + 32;
        let mut src = String::new();
        for i in 0..count {
            src.push_str(&format!("fn f{i}(x: i64) -> i64 {{ (x + 1) }}\n"));
        }
        let program = parse_source(&src).expect("sequential functions should parse cleanly");
        assert_eq!(program.items.len(), count);
    }

    #[test]
    fn empty_token_stream_handled_cleanly() {
        let program = Parser::new(vec![])
            .parse_program()
            .expect("empty token stream should yield empty program");
        assert!(program.items.is_empty());

        let err = Parser::new(vec![]).parse_single_expr().unwrap_err();
        assert!(err.message.contains("expected expression"));
    }

    #[test]
    fn unterminated_token_stream_without_eof_terminates_cleanly() {
        use crate::lexer::{Token, TokenKind};

        // Valid expression tokens missing trailing Eof.
        let expr = Parser::new(vec![Token {
            kind: TokenKind::IntLit(42, None),
            span: Span::new(0, 2),
        }])
        .parse_single_expr()
        .expect("single literal without trailing Eof should parse cleanly");
        assert!(matches!(expr.kind, ExprKind::IntLit(42, None)));

        // Unterminated unknown attribute missing both ']' and trailing Eof.
        let err = Parser::new(vec![
            Token {
                kind: TokenKind::Hash,
                span: Span::new(0, 1),
            },
            Token {
                kind: TokenKind::LBracket,
                span: Span::new(1, 2),
            },
            Token {
                kind: TokenKind::Ident("unknown".to_string()),
                span: Span::new(2, 9),
            },
        ])
        .parse_program()
        .unwrap_err();
        assert!(err.message.contains("closing attribute"));
    }

    #[test]
    fn type_ref_to_rust_string_is_iterative_for_deep_slices() {
        use crate::ast::TypeRef;

        let simple = TypeRef::Slice {
            mutable: true,
            elem: Box::new(TypeRef::Slice {
                mutable: false,
                elem: Box::new(TypeRef::Named("i64".to_string())),
            }),
        };
        assert_eq!(simple.to_rust_string(), "&mut [&[i64]]");
        assert_eq!(TypeRef::Unit.to_rust_string(), "()");

        let depth = 20_000;
        let mut ty = TypeRef::Named("u8".to_string());
        for i in 0..depth {
            ty = TypeRef::Slice {
                mutable: i % 2 == 0,
                elem: Box::new(ty),
            };
        }
        let rendered = ty.to_rust_string();
        assert!(rendered.starts_with("&[") || rendered.starts_with("&mut ["));
        assert!(rendered.ends_with(&"]".repeat(depth)));
    }

    #[test]
    fn parses_passthrough_items_in_source_order() {
        use crate::ast::PassthroughKind;

        let src = r#"
            use std::collections::{HashMap, BTreeSet};

            #[derive(Debug, Clone)]
            pub struct Point {
                pub x: i64,
                pub y: i64,
            }

            pub struct Pair(pub i64, pub i64);
            pub struct Unit;

            pub enum Mode {
                Fast,
                Safe,
            }

            pub trait Scale {
                fn scale(&self, k: i64) -> i64;
            }

            impl Scale for Point {
                fn scale(&self, k: i64) -> i64 {
                    self.x * k + self.y * k
                }
            }

            type Coord = i64;
            const FACTOR: i64 = 3;
            static VERSION: i64 = 1;

            #[requires(a.len() == b.len())]
            #[total]
            pub fn dot(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;

        let program = parse_source(src).expect("should parse mixed Rust items and Ruttl kernel");
        assert_eq!(program.items.len(), 11);
        assert!(matches!(
            &program.items[0],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Use && pt.source.contains("BTreeSet")
        ));
        assert!(matches!(
            &program.items[1],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Struct && pt.source.contains("#[derive(Debug, Clone)]")
        ));
        assert!(matches!(
            &program.items[2],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Struct && pt.source.contains("Pair")
        ));
        assert!(matches!(
            &program.items[3],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Struct && pt.source.contains("Unit;")
        ));
        assert!(matches!(
            &program.items[4],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Enum
        ));
        assert!(matches!(
            &program.items[5],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Trait
        ));
        assert!(matches!(
            &program.items[6],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Impl
        ));
        assert!(matches!(
            &program.items[7],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::TypeAlias
        ));
        assert!(matches!(
            &program.items[8],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Const
        ));
        assert!(matches!(
            &program.items[9],
            Item::Passthrough(pt) if pt.kind == PassthroughKind::Static
        ));
        assert!(matches!(
            &program.items[10],
            Item::Function(f) if f.name == "dot" && f.contracts.len() == 2
        ));
    }

    #[test]
    fn parses_generic_where_ref_and_extern_c_functions() {
        use crate::ast::{TypeRef, Visibility};

        let src = r#"
            pub fn id<T>(x: T) -> T {
                x
            }

            pub(crate) fn pick<'a, T: Copy>(a: &'a T, b: &'a T) -> &'a T
            where
                T: Copy,
            {
                a
            }

            pub extern "C" fn c_add(a: i64, b: i64) -> i64 {
                a + b
            }

            pub fn wrap_vec(xs: Vec<Option<i64>>) -> Vec<Option<i64>> {
                xs
            }
        "#;

        let program = parse_source(src).expect("should parse generic and extern functions");
        assert_eq!(program.items.len(), 4);

        let Item::Function(id_fn) = &program.items[0] else {
            panic!("expected Function");
        };
        assert_eq!(id_fn.name, "id");
        assert_eq!(id_fn.generics, vec!["T".to_string()]);
        assert_eq!(id_fn.ret_ty, Some(TypeRef::Named("T".to_string())));

        let Item::Function(pick_fn) = &program.items[1] else {
            panic!("expected Function");
        };
        assert_eq!(
            pick_fn.visibility,
            Visibility::Restricted("crate".to_string())
        );
        assert_eq!(
            pick_fn.generics,
            vec!["'a".to_string(), "T: Copy".to_string()]
        );
        assert_eq!(pick_fn.where_clause, vec!["T: Copy".to_string()]);
        assert_eq!(pick_fn.params[0].ty.to_rust_string(), "&'a T");

        let Item::Function(c_add_fn) = &program.items[2] else {
            panic!("expected Function");
        };
        assert_eq!(c_add_fn.abi, Some(Some("C".to_string())));

        let Item::Function(wrap_fn) = &program.items[3] else {
            panic!("expected Function");
        };
        assert_eq!(wrap_fn.params[0].ty.to_rust_string(), "Vec<Option<i64>>");
    }

    #[test]
    fn rejects_contract_attributes_on_and_inside_passthrough_items() {
        let on_struct = r#"
            #[requires(x > 0)]
            pub struct Positive {
                pub x: i64,
            }
        "#;
        let err = parse_source(on_struct).unwrap_err();
        assert!(
            err.message.contains("contract attributes") && err.message.contains("passthrough"),
            "unexpected diagnostic: {}",
            err.message
        );

        let inside_impl = r#"
            impl Foo {
                #[total]
                pub fn bar(&self) -> i64 {
                    1
                }
            }
        "#;
        let err = parse_source(inside_impl).unwrap_err();
        assert!(
            err.message.contains("contract attributes") && err.message.contains("passthrough"),
            "unexpected diagnostic: {}",
            err.message
        );
    }

    #[test]
    fn reports_accurate_diagnostics_on_malformed_passthrough_items() {
        let unclosed_struct = "pub struct Broken {\n    x: i64,\n";
        let err = parse_source(unclosed_struct).unwrap_err();
        assert!(err.message.contains("unclosed '{'"), "got: {}", err.message);
        assert_eq!(err.span.line_col(unclosed_struct), (1, 19));

        let mismatched = "impl Foo {\n    fn a() { )\n}\n";
        let err = parse_source(mismatched).unwrap_err();
        assert!(
            err.message.contains("mismatched closing delimiter"),
            "got: {}",
            err.message
        );
        assert_eq!(err.span.line_col(mismatched), (2, 14));

        let unterminated_use = "use std::collections::HashMap\n";
        let err = parse_source(unterminated_use).unwrap_err();
        assert!(
            err.message.contains("unterminated use item"),
            "got: {}",
            err.message
        );
    }

    #[test]
    fn lexes_radix_integer_literals_and_hex_digits_before_suffix() {
        use crate::ast::IntSuffix;

        assert_eq!(
            parse_expr("0xFF").unwrap().kind,
            ExprKind::IntLit(0xFF, None)
        );
        assert_eq!(
            parse_expr("0x_DEAD_BEEF").unwrap().kind,
            ExprKind::IntLit(0xDEAD_BEEF, None)
        );
        // `f64` in `0x1f64` must be scanned as hex digits, not a float suffix.
        assert_eq!(
            parse_expr("0x1f64").unwrap().kind,
            ExprKind::IntLit(0x1f64, None)
        );
        assert_eq!(
            parse_expr("0xFFu8").unwrap().kind,
            ExprKind::IntLit(0xFF, Some(IntSuffix::U8))
        );
        assert_eq!(
            parse_expr("0xFF_i32").unwrap().kind,
            ExprKind::IntLit(0xFF, Some(IntSuffix::I32))
        );
        assert_eq!(
            parse_expr("0b1010").unwrap().kind,
            ExprKind::IntLit(0b1010, None)
        );
        assert_eq!(
            parse_expr("0b_1010_0101u16").unwrap().kind,
            ExprKind::IntLit(0b1010_0101, Some(IntSuffix::U16))
        );
        assert_eq!(
            parse_expr("0o77").unwrap().kind,
            ExprKind::IntLit(0o77, None)
        );
        assert_eq!(
            parse_expr("0o755_usize").unwrap().kind,
            ExprKind::IntLit(0o755, Some(IntSuffix::Usize))
        );
    }

    #[test]
    fn lexes_scientific_notation_and_suffixed_floats_and_ints() {
        use crate::ast::{FloatSuffix, IntSuffix, UnaryOp};

        assert_eq!(
            parse_expr("1e6").unwrap().kind,
            ExprKind::FloatLit(1e6, None)
        );
        assert_eq!(
            parse_expr("1.5e-3").unwrap().kind,
            ExprKind::FloatLit(1.5e-3, None)
        );
        assert_eq!(
            parse_expr("2.5E+2f32").unwrap().kind,
            ExprKind::FloatLit(2.5e2, Some(FloatSuffix::F32))
        );
        assert_eq!(
            parse_expr("1f64").unwrap().kind,
            ExprKind::FloatLit(1.0, Some(FloatSuffix::F64))
        );
        assert_eq!(
            parse_expr("42_f32").unwrap().kind,
            ExprKind::FloatLit(42.0, Some(FloatSuffix::F32))
        );
        assert_eq!(
            parse_expr("18446744073709551615u64").unwrap().kind,
            ExprKind::IntLit(u64::MAX as u128, Some(IntSuffix::U64))
        );
        assert_eq!(
            parse_expr("340282366920938463463374607431768211455u128")
                .unwrap()
                .kind,
            ExprKind::IntLit(u128::MAX, Some(IntSuffix::U128))
        );

        let neg_min = parse_expr("-9223372036854775808").unwrap();
        match neg_min.kind {
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr,
            } => {
                assert_eq!(
                    expr.kind,
                    ExprKind::IntLit(i64::MIN.unsigned_abs() as u128, None)
                );
            }
            other => panic!("expected unary neg of 9223372036854775808, got {other:?}"),
        }
    }

    #[test]
    fn preserves_ranges_and_method_calls_on_numeric_literals() {
        use crate::lexer::{Lexer, TokenKind};

        let range_tokens = Lexer::new("0..n").tokenize().unwrap();
        assert_eq!(range_tokens[0].kind, TokenKind::IntLit(0, None));
        assert_eq!(range_tokens[1].kind, TokenKind::DotDot);
        assert_eq!(range_tokens[2].kind, TokenKind::Ident("n".to_string()));

        let method_expr = parse_expr("1.abs()").unwrap();
        match method_expr.kind {
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                assert_eq!(receiver.kind, ExprKind::IntLit(1, None));
                assert_eq!(method, "abs");
                assert!(args.is_empty());
            }
            other => panic!("expected method call 1.abs(), got {other:?}"),
        }
    }

    #[test]
    fn rejects_malformed_numeric_literals_with_diagnostics() {
        for bad in [
            "0x",
            "0x_",
            "0x_u8",
            "0b",
            "0o",
            "0b102",
            "0o78",
            "0b10f64",
            "0o77f32",
            "1e",
            "1e+",
            "1e-",
            "1e_",
            "123foo",
            "1.5i32",
            "1e6u64",
            "0xFFbar",
            "340282366920938463463374607431768211456",
        ] {
            let err = parse_expr(bad).unwrap_err();
            assert!(
                !err.message.is_empty(),
                "expected non-empty diagnostic for malformed literal '{bad}'"
            );
        }
    }
}
