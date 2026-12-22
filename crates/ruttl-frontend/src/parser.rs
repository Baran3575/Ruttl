use crate::ast::*;
use crate::diagnostics::{Diagnostic, Span};
use crate::lexer::{Token, TokenKind};

pub const MAX_PARSE_DEPTH: usize = 128;

static EOF_TOKEN: Token = Token {
    kind: TokenKind::Eof,
    span: Span::new(0, 0),
};

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    pub fn new(mut tokens: Vec<Token>) -> Self {
        let needs_eof = !matches!(tokens.last(), Some(tok) if matches!(tok.kind, TokenKind::Eof));
        if needs_eof {
            let eof_span = tokens
                .last()
                .map(|tok| Span::new(tok.span.end, tok.span.end))
                .unwrap_or_default();
            tokens.push(Token {
                kind: TokenKind::Eof,
                span: eof_span,
            });
        }
        Self {
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<T, Diagnostic> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(Diagnostic::error(
                format!("maximum parser recursion depth ({MAX_PARSE_DEPTH}) exceeded"),
                self.peek_span(),
            ));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    pub fn parse_program(&mut self) -> Result<Program, Diagnostic> {
        let mut items = Vec::new();
        while !self.is_eof() {
            items.push(self.parse_item()?);
        }
        Ok(Program { items })
    }

    pub fn parse_single_expr(&mut self) -> Result<Expr, Diagnostic> {
        let expr = self.parse_expr(0)?;
        if !self.is_eof() {
            return Err(Diagnostic::error(
                "unexpected trailing tokens in expression",
                self.peek_span(),
            ));
        }
        Ok(expr)
    }

    pub(crate) fn parse_item(&mut self) -> Result<Item, Diagnostic> {
        let contracts = self.parse_attributes()?;
        let start = self.peek_span();
        let visibility = self.parse_visibility()?;
        let is_pub = visibility.is_public();
        let is_const = self.eat(&TokenKind::Const);
        let is_async = self.eat(&TokenKind::Async);
        let is_unsafe = self.eat(&TokenKind::Unsafe);
        let abi = if self.eat(&TokenKind::Extern) {
            if let TokenKind::StrLit(s) = &self.peek().kind {
                let abi_str = s.clone();
                self.advance();
                Some(Some(abi_str))
            } else {
                Some(None)
            }
        } else {
            None
        };
        self.expect(&TokenKind::Fn, "expected 'fn' item")?;
        let name = self.expect_ident("expected function name")?;
        let generics = if self.check(&TokenKind::Lt) {
            self.parse_generic_params()?
        } else {
            Vec::new()
        };
        self.expect(&TokenKind::LParen, "expected '(' after function name")?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.is_eof() {
            let p_start = self.peek_span();
            let mutable = self.eat(&TokenKind::Mut);
            let p_name = self.expect_ident("expected parameter name")?;
            self.expect(&TokenKind::Colon, "expected ':' after parameter name")?;
            let ty = self.parse_type()?;
            let p_end = self.prev_span();
            params.push(Param {
                name: p_name,
                mutable,
                ty,
                span: p_start.merge(p_end),
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "expected ')' after parameter list")?;
        let ret_ty = if self.eat(&TokenKind::Arrow) {
            Some(self.parse_type()?)
        } else {
            None
        };
        let where_clause = if self.eat(&TokenKind::Where) {
            self.parse_where_clause()?
        } else {
            Vec::new()
        };
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Item::Function(Box::new(Function {
            is_pub,
            visibility,
            is_const,
            is_async,
            is_unsafe,
            abi,
            name,
            generics,
            where_clause,
            contracts,
            params,
            ret_ty,
            body,
            span,
        })))
    }

    fn parse_visibility(&mut self) -> Result<Visibility, Diagnostic> {
        if !self.eat(&TokenKind::Pub) {
            return Ok(Visibility::Private);
        }
        if !self.eat(&TokenKind::LParen) {
            return Ok(Visibility::Public);
        }
        let open_span = self.prev_span();
        let mut parts = Vec::new();
        let mut depth = 1usize;
        while !self.is_eof() && depth > 0 {
            let tok = self.advance();
            match &tok.kind {
                TokenKind::LParen => {
                    depth += 1;
                    parts.push(token_to_rust_fragment(&tok.kind));
                }
                TokenKind::RParen => {
                    depth -= 1;
                    if depth > 0 {
                        parts.push(token_to_rust_fragment(&tok.kind));
                    }
                }
                _ => parts.push(token_to_rust_fragment(&tok.kind)),
            }
        }
        if depth != 0 {
            return Err(Diagnostic::error(
                "unclosed '(' in visibility modifier",
                open_span,
            ));
        }
        Ok(Visibility::Restricted(join_rust_fragments(&parts)))
    }

    fn parse_generic_params(&mut self) -> Result<Vec<String>, Diagnostic> {
        let open_span = self
            .expect(&TokenKind::Lt, "expected '<' to start generic parameters")?
            .span;
        let mut params = Vec::new();
        let mut current = Vec::new();
        let mut angle_depth = 1usize;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;

        while !self.is_eof() && angle_depth > 0 {
            if angle_depth + paren_depth + bracket_depth + brace_depth > MAX_PARSE_DEPTH {
                return Err(Diagnostic::error(
                    format!("maximum parser recursion depth ({MAX_PARSE_DEPTH}) exceeded"),
                    self.peek_span(),
                ));
            }
            let tok = self.advance();
            match &tok.kind {
                TokenKind::Lt => {
                    angle_depth += 1;
                    current.push("<".to_string());
                }
                TokenKind::Gt => {
                    angle_depth -= 1;
                    if angle_depth > 0 {
                        current.push(">".to_string());
                    }
                }
                TokenKind::LParen => {
                    paren_depth += 1;
                    current.push("(".to_string());
                }
                TokenKind::RParen => {
                    paren_depth = paren_depth.saturating_sub(1);
                    current.push(")".to_string());
                }
                TokenKind::LBracket => {
                    bracket_depth += 1;
                    current.push("[".to_string());
                }
                TokenKind::RBracket => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    current.push("]".to_string());
                }
                TokenKind::LBrace => {
                    brace_depth += 1;
                    current.push("{".to_string());
                }
                TokenKind::RBrace => {
                    brace_depth = brace_depth.saturating_sub(1);
                    current.push("}".to_string());
                }
                TokenKind::Comma
                    if angle_depth == 1
                        && paren_depth == 0
                        && bracket_depth == 0
                        && brace_depth == 0 =>
                {
                    let rendered = join_rust_fragments(&current);
                    if !rendered.is_empty() {
                        params.push(rendered);
                    }
                    current.clear();
                }
                _ => current.push(token_to_rust_fragment(&tok.kind)),
            }
        }

        if angle_depth != 0 {
            return Err(Diagnostic::error(
                "unterminated generic parameter list",
                open_span,
            ));
        }

        let rendered = join_rust_fragments(&current);
        if !rendered.is_empty() {
            params.push(rendered);
        }
        Ok(params)
    }

    fn parse_where_clause(&mut self) -> Result<Vec<String>, Diagnostic> {
        let where_span = self.prev_span();
        let mut predicates = Vec::new();
        let mut current = Vec::new();
        let mut angle_depth = 0usize;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;

        while !self.is_eof() {
            if self.check(&TokenKind::LBrace)
                && angle_depth == 0
                && paren_depth == 0
                && bracket_depth == 0
            {
                break;
            }
            if angle_depth + paren_depth + bracket_depth > MAX_PARSE_DEPTH {
                return Err(Diagnostic::error(
                    format!("maximum parser recursion depth ({MAX_PARSE_DEPTH}) exceeded"),
                    self.peek_span(),
                ));
            }
            let tok = self.advance();
            match &tok.kind {
                TokenKind::Lt => {
                    angle_depth += 1;
                    current.push("<".to_string());
                }
                TokenKind::Gt => {
                    angle_depth = angle_depth.saturating_sub(1);
                    current.push(">".to_string());
                }
                TokenKind::LParen => {
                    paren_depth += 1;
                    current.push("(".to_string());
                }
                TokenKind::RParen => {
                    paren_depth = paren_depth.saturating_sub(1);
                    current.push(")".to_string());
                }
                TokenKind::LBracket => {
                    bracket_depth += 1;
                    current.push("[".to_string());
                }
                TokenKind::RBracket => {
                    bracket_depth = bracket_depth.saturating_sub(1);
                    current.push("]".to_string());
                }
                TokenKind::Comma if angle_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                    let rendered = join_rust_fragments(&current);
                    if !rendered.is_empty() {
                        predicates.push(rendered);
                    }
                    current.clear();
                }
                _ => current.push(token_to_rust_fragment(&tok.kind)),
            }
        }

        if self.is_eof() {
            return Err(Diagnostic::error(
                "expected '{' after where clause",
                where_span,
            ));
        }
        let rendered = join_rust_fragments(&current);
        if !rendered.is_empty() {
            predicates.push(rendered);
        }
        Ok(predicates)
    }

    fn parse_attributes(&mut self) -> Result<Vec<Contract>, Diagnostic> {
        let mut contracts = Vec::new();
        while self.check(&TokenKind::Hash) {
            let start = self.advance().span;
            self.expect(&TokenKind::LBracket, "expected '[' after '#'")?;
            let attr_name = self.expect_ident("expected attribute name")?;
            let kind = match attr_name.as_str() {
                "requires" => {
                    self.expect(&TokenKind::LParen, "expected '(' in #[requires(...)]")?;
                    let expr = self.parse_expr(0)?;
                    self.expect(&TokenKind::RParen, "expected ')' in #[requires(...)]")?;
                    ContractKind::Requires(expr)
                }
                "ensures" => {
                    self.expect(&TokenKind::LParen, "expected '(' in #[ensures(...)]")?;
                    let expr = self.parse_expr(0)?;
                    self.expect(&TokenKind::RParen, "expected ')' in #[ensures(...)]")?;
                    ContractKind::Ensures(expr)
                }
                "total" => ContractKind::Total,
                _ => {
                    // Skip unknown standard Rust attributes gracefully (e.g. #[inline], #[allow(...)])
                    let mut depth = 0usize;
                    while !self.is_eof() {
                        if self.check(&TokenKind::RBracket) && depth == 0 {
                            break;
                        }
                        if self.check(&TokenKind::LParen) || self.check(&TokenKind::LBracket) {
                            depth += 1;
                        } else if self.check(&TokenKind::RParen) || self.check(&TokenKind::RBracket)
                        {
                            depth = depth.saturating_sub(1);
                        }
                        self.advance();
                    }
                    self.expect(&TokenKind::RBracket, "expected ']' closing attribute")?;
                    continue;
                }
            };
            let end = self
                .expect(&TokenKind::RBracket, "expected ']' closing attribute")?
                .span;
            contracts.push(Contract {
                kind,
                span: start.merge(end),
            });
        }
        Ok(contracts)
    }

    fn parse_type(&mut self) -> Result<TypeRef, Diagnostic> {
        self.with_depth(|this| {
            if this.eat(&TokenKind::Amp) {
                let lifetime = if let TokenKind::Lifetime(lt) = &this.peek().kind {
                    let s = lt.clone();
                    this.advance();
                    Some(s)
                } else {
                    None
                };
                let mutable = this.eat(&TokenKind::Mut);
                if this.eat(&TokenKind::LBracket) {
                    let elem = this.parse_type()?;
                    this.expect(&TokenKind::RBracket, "expected ']' in slice type")?;
                    if lifetime.is_none() {
                        return Ok(TypeRef::Slice {
                            mutable,
                            elem: Box::new(elem),
                        });
                    }
                    return Ok(TypeRef::Ref {
                        lifetime,
                        mutable,
                        inner: Box::new(TypeRef::BareSlice(Box::new(elem))),
                    });
                }
                let inner = this.parse_type()?;
                return Ok(TypeRef::Ref {
                    lifetime,
                    mutable,
                    inner: Box::new(inner),
                });
            }
            if this.eat(&TokenKind::LParen) {
                if this.eat(&TokenKind::RParen) {
                    return Ok(TypeRef::Unit);
                }
                let mut elems = Vec::new();
                while !this.check(&TokenKind::RParen) && !this.is_eof() {
                    elems.push(this.parse_type()?);
                    if !this.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                this.expect(&TokenKind::RParen, "expected ')' in tuple type")?;
                return Ok(TypeRef::Tuple(elems));
            }
            if let TokenKind::Lifetime(lt) = &this.peek().kind {
                let s = lt.clone();
                this.advance();
                return Ok(TypeRef::Named(s));
            }
            let mut name = this.expect_ident("expected type name")?;
            while this.eat(&TokenKind::ColonColon) {
                let seg = this.expect_ident("expected type path segment after '::'")?;
                name.push_str("::");
                name.push_str(&seg);
            }
            if this.eat(&TokenKind::Lt) {
                let mut args = Vec::new();
                while !this.check(&TokenKind::Gt) && !this.is_eof() {
                    args.push(this.parse_type()?);
                    if !this.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                this.expect(&TokenKind::Gt, "expected '>' after generic type arguments")?;
                return Ok(TypeRef::Generic { name, args });
            }
            Ok(TypeRef::Named(name))
        })
    }

    fn parse_block(&mut self) -> Result<Block, Diagnostic> {
        self.with_depth(|this| {
            let start = this
                .expect(&TokenKind::LBrace, "expected '{' to start block")?
                .span;
            let mut stmts = Vec::new();
            let mut tail = None;

            while !this.check(&TokenKind::RBrace) && !this.is_eof() {
                if this.check(&TokenKind::Let) {
                    stmts.push(this.parse_let_stmt()?);
                } else if this.check(&TokenKind::While) {
                    stmts.push(this.parse_while_stmt()?);
                } else if this.check(&TokenKind::For) {
                    stmts.push(this.parse_for_stmt()?);
                } else if this.check(&TokenKind::Return) {
                    stmts.push(this.parse_return_stmt()?);
                } else if this.check(&TokenKind::If) {
                    let if_stmt = this.parse_if_stmt()?;
                    stmts.push(if_stmt);
                } else {
                    let expr = this.parse_expr(0)?;
                    if let Some(op) = this.peek_assign_op() {
                        let assign_start = expr.span;
                        this.advance();
                        let value = this.parse_expr(0)?;
                        let semi = this
                            .expect(&TokenKind::Semi, "expected ';' after assignment")?
                            .span;
                        let target = match expr.kind {
                            ExprKind::Ident(name) => AssignTarget::Ident(name),
                            ExprKind::Index { base, index } => match base.kind {
                                ExprKind::Ident(name) => AssignTarget::Index {
                                    base: name,
                                    index: *index,
                                },
                                _ => {
                                    return Err(Diagnostic::error(
                                        "unsupported assignment target base",
                                        base.span,
                                    ));
                                }
                            },
                            _ => {
                                return Err(Diagnostic::error(
                                    "invalid assignment target",
                                    expr.span,
                                ));
                            }
                        };
                        stmts.push(Stmt::Assign {
                            target,
                            op,
                            value,
                            span: assign_start.merge(semi),
                        });
                    } else if this.eat(&TokenKind::Semi) {
                        let span = expr.span.merge(this.prev_span());
                        stmts.push(Stmt::Expr { expr, span });
                    } else if this.check(&TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                        break;
                    } else {
                        return Err(Diagnostic::error(
                            "expected ';' or '}' after expression",
                            this.peek_span(),
                        ));
                    }
                }
            }

            let end = this
                .expect(&TokenKind::RBrace, "expected '}' to close block")?
                .span;
            Ok(Block {
                stmts,
                tail,
                span: start.merge(end),
            })
        })
    }

    fn parse_let_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.advance().span;
        let mutable = self.eat(&TokenKind::Mut);
        let name = self.expect_ident("expected variable name after 'let'")?;
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "expected '=' in let binding")?;
        let init = self.parse_expr(0)?;
        let end = self
            .expect(&TokenKind::Semi, "expected ';' after let binding")?
            .span;
        Ok(Stmt::Let {
            name,
            mutable,
            ty,
            init,
            span: start.merge(end),
        })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        self.with_depth(|this| {
            let start = this.advance().span;
            let cond = this.parse_expr(0)?;
            let body = this.parse_block()?;
            let span = start.merge(body.span);
            Ok(Stmt::While { cond, body, span })
        })
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        self.with_depth(|this| {
            let start = this.advance().span;
            let var = this.expect_ident("expected loop variable after 'for'")?;
            this.expect(&TokenKind::In, "expected 'in' in for loop")?;
            let range_start = this.parse_expr(0)?;
            let inclusive = if this.eat(&TokenKind::DotDotEq) {
                true
            } else {
                this.expect(&TokenKind::DotDot, "expected '..' or '..=' in for range")?;
                false
            };
            let range_end = this.parse_expr(0)?;
            let body = this.parse_block()?;
            let span = start.merge(body.span);
            Ok(Stmt::For {
                var,
                start: range_start,
                end: range_end,
                inclusive,
                body,
                span,
            })
        })
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        self.with_depth(|this| {
            let start = this.advance().span;
            let cond = this.parse_expr(0)?;
            let then_block = this.parse_block()?;
            let mut end = then_block.span;
            let else_block = if this.eat(&TokenKind::Else) {
                if this.check(&TokenKind::If) {
                    let nested = this.parse_if_stmt()?;
                    let nested_span = match &nested {
                        Stmt::If { span, .. } => *span,
                        _ => this.prev_span(),
                    };
                    end = nested_span;
                    Some(Block {
                        stmts: vec![nested],
                        tail: None,
                        span: nested_span,
                    })
                } else {
                    let b = this.parse_block()?;
                    end = b.span;
                    Some(b)
                }
            } else {
                None
            };
            Ok(Stmt::If {
                cond,
                then_block,
                else_block,
                span: start.merge(end),
            })
        })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, Diagnostic> {
        let start = self.advance().span;
        let value = if self.check(&TokenKind::Semi) {
            None
        } else {
            Some(self.parse_expr(0)?)
        };
        let end = self
            .expect(&TokenKind::Semi, "expected ';' after return")?
            .span;
        Ok(Stmt::Return {
            value,
            span: start.merge(end),
        })
    }

    fn parse_expr(&mut self, min_prec: u8) -> Result<Expr, Diagnostic> {
        self.with_depth(|this| {
            let mut lhs = this.parse_unary()?;

            loop {
                if this.check(&TokenKind::As) && min_prec <= 12 {
                    this.advance();
                    let ty = this.parse_type()?;
                    let span = lhs.span.merge(this.prev_span());
                    lhs = Expr {
                        kind: ExprKind::Cast {
                            expr: Box::new(lhs),
                            ty,
                        },
                        span,
                    };
                    continue;
                }

                let Some((op, prec)) = this.peek_bin_op() else {
                    break;
                };
                if prec < min_prec {
                    break;
                }
                this.advance();
                let rhs = this.parse_expr(prec + 1)?;
                let span = lhs.span.merge(rhs.span);
                lhs = Expr {
                    kind: ExprKind::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    span,
                };
            }

            Ok(lhs)
        })
    }

    fn parse_unary(&mut self) -> Result<Expr, Diagnostic> {
        self.with_depth(|this| {
            if this.check(&TokenKind::Minus) {
                let start = this.advance().span;
                let expr = this.parse_unary()?;
                let span = start.merge(expr.span);
                return Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                    span,
                });
            }
            if this.check(&TokenKind::Bang) {
                let start = this.advance().span;
                let expr = this.parse_unary()?;
                let span = start.merge(expr.span);
                return Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    span,
                });
            }
            this.parse_postfix()
        })
    }

    fn parse_postfix(&mut self) -> Result<Expr, Diagnostic> {
        self.with_depth(|this| {
            let mut expr = this.parse_primary()?;
            loop {
                if this.eat(&TokenKind::LBracket) {
                    let index = this.parse_expr(0)?;
                    let end = this
                        .expect(&TokenKind::RBracket, "expected ']' after index expression")?
                        .span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::Index {
                            base: Box::new(expr),
                            index: Box::new(index),
                        },
                        span,
                    };
                } else if this.eat(&TokenKind::Dot) {
                    let method = this.expect_ident("expected method name after '.'")?;
                    this.expect(&TokenKind::LParen, "expected '(' after method name")?;
                    let mut args = Vec::new();
                    while !this.check(&TokenKind::RParen) && !this.is_eof() {
                        args.push(this.parse_expr(0)?);
                        if !this.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = this
                        .expect(&TokenKind::RParen, "expected ')' after method arguments")?
                        .span;
                    let span = expr.span.merge(end);
                    expr = Expr {
                        kind: ExprKind::MethodCall {
                            receiver: Box::new(expr),
                            method,
                            args,
                        },
                        span,
                    };
                } else {
                    break;
                }
            }
            Ok(expr)
        })
    }

    fn parse_primary(&mut self) -> Result<Expr, Diagnostic> {
        self.with_depth(|this| {
            let tok = this.peek().clone();
            match tok.kind {
                TokenKind::IntLit(v, suffix) => {
                    this.advance();
                    Ok(Expr {
                        kind: ExprKind::IntLit(v, suffix),
                        span: tok.span,
                    })
                }
                TokenKind::FloatLit(v, suffix) => {
                    this.advance();
                    Ok(Expr {
                        kind: ExprKind::FloatLit(v, suffix),
                        span: tok.span,
                    })
                }
                TokenKind::True => {
                    this.advance();
                    Ok(Expr {
                        kind: ExprKind::BoolLit(true),
                        span: tok.span,
                    })
                }
                TokenKind::False => {
                    this.advance();
                    Ok(Expr {
                        kind: ExprKind::BoolLit(false),
                        span: tok.span,
                    })
                }
                TokenKind::StrLit(s) => {
                    this.advance();
                    Ok(Expr {
                        kind: ExprKind::StrLit(s),
                        span: tok.span,
                    })
                }
                TokenKind::Ident(name) => {
                    this.advance();
                    let mut path = name;
                    let mut last_span = tok.span;
                    while this.eat(&TokenKind::ColonColon) {
                        let seg = this.expect_ident("expected path segment after '::'")?;
                        last_span = this.prev_span();
                        path.push_str("::");
                        path.push_str(&seg);
                    }
                    if this.eat(&TokenKind::LParen) {
                        let mut args = Vec::new();
                        while !this.check(&TokenKind::RParen) && !this.is_eof() {
                            args.push(this.parse_expr(0)?);
                            if !this.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        let end = this
                            .expect(&TokenKind::RParen, "expected ')' after call arguments")?
                            .span;
                        Ok(Expr {
                            kind: ExprKind::Call { callee: path, args },
                            span: tok.span.merge(end),
                        })
                    } else {
                        Ok(Expr {
                            kind: ExprKind::Ident(path),
                            span: tok.span.merge(last_span),
                        })
                    }
                }
                TokenKind::LParen => {
                    this.advance();
                    let expr = this.parse_expr(0)?;
                    this.expect(&TokenKind::RParen, "expected ')' after expression")?;
                    Ok(expr)
                }
                TokenKind::LBracket => {
                    let start = this.advance().span;
                    let mut elems = Vec::new();
                    while !this.check(&TokenKind::RBracket) && !this.is_eof() {
                        elems.push(this.parse_expr(0)?);
                        if !this.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    let end = this
                        .expect(&TokenKind::RBracket, "expected ']' after array literal")?
                        .span;
                    Ok(Expr {
                        kind: ExprKind::ArrayLit(elems),
                        span: start.merge(end),
                    })
                }
                TokenKind::If => {
                    let start = this.advance().span;
                    let cond = this.parse_expr(0)?;
                    let then_block = this.parse_block()?;
                    this.expect(&TokenKind::Else, "if-expression requires an 'else' branch")?;
                    let else_block = this.parse_block()?;
                    let span = start.merge(else_block.span);
                    Ok(Expr {
                        kind: ExprKind::If {
                            cond: Box::new(cond),
                            then_block,
                            else_block,
                        },
                        span,
                    })
                }
                _ => Err(Diagnostic::error(
                    format!("expected expression, found {:?}", tok.kind),
                    tok.span,
                )),
            }
        })
    }

    fn peek_bin_op(&self) -> Option<(BinOp, u8)> {
        match self.peek().kind {
            TokenKind::PipePipe => Some((BinOp::Or, 1)),
            TokenKind::AmpAmp => Some((BinOp::And, 2)),
            TokenKind::EqEq => Some((BinOp::Eq, 3)),
            TokenKind::BangEq => Some((BinOp::Ne, 3)),
            TokenKind::Lt => Some((BinOp::Lt, 4)),
            TokenKind::LtEq => Some((BinOp::Le, 4)),
            TokenKind::Gt => Some((BinOp::Gt, 4)),
            TokenKind::GtEq => Some((BinOp::Ge, 4)),
            TokenKind::Caret => Some((BinOp::BitXor, 5)),
            TokenKind::Plus => Some((BinOp::Add, 6)),
            TokenKind::Minus => Some((BinOp::Sub, 6)),
            TokenKind::Star => Some((BinOp::Mul, 7)),
            TokenKind::Slash => Some((BinOp::Div, 7)),
            TokenKind::Percent => Some((BinOp::Rem, 7)),
            _ => None,
        }
    }

    fn peek_assign_op(&self) -> Option<AssignOp> {
        match self.peek().kind {
            TokenKind::Eq => Some(AssignOp::Assign),
            TokenKind::PlusEq => Some(AssignOp::AddAssign),
            TokenKind::MinusEq => Some(AssignOp::SubAssign),
            TokenKind::StarEq => Some(AssignOp::MulAssign),
            TokenKind::SlashEq => Some(AssignOp::DivAssign),
            _ => None,
        }
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .or_else(|| self.tokens.last())
            .unwrap_or(&EOF_TOKEN)
    }

    fn peek_span(&self) -> Span {
        self.peek().span
    }

    fn prev_span(&self) -> Span {
        self.tokens
            .get(self.pos.saturating_sub(1))
            .or_else(|| self.tokens.last())
            .map(|tok| tok.span)
            .unwrap_or_default()
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.tokens.len() || matches!(self.peek().kind, TokenKind::Eof)
    }

    fn check(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(kind)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, msg: &str) -> Result<Token, Diagnostic> {
        if self.check(kind) {
            Ok(self.advance())
        } else {
            Err(Diagnostic::error(
                format!("{msg}, found {:?}", self.peek().kind),
                self.peek_span(),
            ))
        }
    }

    fn expect_ident(&mut self, msg: &str) -> Result<String, Diagnostic> {
        match &self.peek().kind {
            TokenKind::Ident(name) => {
                let s = name.clone();
                self.advance();
                Ok(s)
            }
            _ => Err(Diagnostic::error(
                format!("{msg}, found {:?}", self.peek().kind),
                self.peek_span(),
            )),
        }
    }
}

fn token_to_rust_fragment(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Fn => "fn".to_string(),
        TokenKind::Let => "let".to_string(),
        TokenKind::Mut => "mut".to_string(),
        TokenKind::If => "if".to_string(),
        TokenKind::Else => "else".to_string(),
        TokenKind::While => "while".to_string(),
        TokenKind::For => "for".to_string(),
        TokenKind::In => "in".to_string(),
        TokenKind::Return => "return".to_string(),
        TokenKind::Pub => "pub".to_string(),
        TokenKind::True => "true".to_string(),
        TokenKind::False => "false".to_string(),
        TokenKind::As => "as".to_string(),
        TokenKind::Const => "const".to_string(),
        TokenKind::Struct => "struct".to_string(),
        TokenKind::Enum => "enum".to_string(),
        TokenKind::Trait => "trait".to_string(),
        TokenKind::Impl => "impl".to_string(),
        TokenKind::Use => "use".to_string(),
        TokenKind::Mod => "mod".to_string(),
        TokenKind::Type => "type".to_string(),
        TokenKind::Static => "static".to_string(),
        TokenKind::Extern => "extern".to_string(),
        TokenKind::Unsafe => "unsafe".to_string(),
        TokenKind::Where => "where".to_string(),
        TokenKind::Async => "async".to_string(),
        TokenKind::Ident(s) | TokenKind::Lifetime(s) => s.clone(),
        TokenKind::IntLit(v, Some(s)) => format!("{v}{s}"),
        TokenKind::IntLit(v, None) => v.to_string(),
        TokenKind::FloatLit(v, Some(s)) => format!("{v}{s}"),
        TokenKind::FloatLit(v, None) => v.to_string(),
        TokenKind::StrLit(s) => format!("{s:?}"),
        TokenKind::LParen => "(".to_string(),
        TokenKind::RParen => ")".to_string(),
        TokenKind::LBrace => "{".to_string(),
        TokenKind::RBrace => "}".to_string(),
        TokenKind::LBracket => "[".to_string(),
        TokenKind::RBracket => "]".to_string(),
        TokenKind::Hash => "#".to_string(),
        TokenKind::Comma => ",".to_string(),
        TokenKind::Semi => ";".to_string(),
        TokenKind::Colon => ":".to_string(),
        TokenKind::ColonColon => "::".to_string(),
        TokenKind::Dot => ".".to_string(),
        TokenKind::DotDot => "..".to_string(),
        TokenKind::DotDotEq => "..=".to_string(),
        TokenKind::Arrow => "->".to_string(),
        TokenKind::Amp => "&".to_string(),
        TokenKind::AmpAmp => "&&".to_string(),
        TokenKind::Pipe => "|".to_string(),
        TokenKind::PipePipe => "||".to_string(),
        TokenKind::Bang => "!".to_string(),
        TokenKind::Eq => "=".to_string(),
        TokenKind::EqEq => "==".to_string(),
        TokenKind::BangEq => "!=".to_string(),
        TokenKind::Lt => "<".to_string(),
        TokenKind::LtEq => "<=".to_string(),
        TokenKind::Gt => ">".to_string(),
        TokenKind::GtEq => ">=".to_string(),
        TokenKind::Plus => "+".to_string(),
        TokenKind::PlusEq => "+=".to_string(),
        TokenKind::Minus => "-".to_string(),
        TokenKind::MinusEq => "-=".to_string(),
        TokenKind::Star => "*".to_string(),
        TokenKind::StarEq => "*=".to_string(),
        TokenKind::Slash => "/".to_string(),
        TokenKind::SlashEq => "/=".to_string(),
        TokenKind::Percent => "%".to_string(),
        TokenKind::Caret => "^".to_string(),
        TokenKind::Eof => String::new(),
    }
}

fn join_rust_fragments(parts: &[String]) -> String {
    let mut out = String::new();
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            let prev = parts[idx - 1].as_str();
            let cur = part.as_str();
            let no_space = matches!(
                cur,
                "," | ";" | ":" | "::" | "." | "(" | ")" | "[" | "]" | "<" | ">"
            ) || matches!(prev, "::" | "." | "(" | "[" | "<" | "&" | "!");
            if !no_space {
                out.push(' ');
            }
        }
        out.push_str(part);
    }
    out
}
