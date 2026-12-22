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

    fn parse_item(&mut self) -> Result<Item, Diagnostic> {
        let contracts = self.parse_attributes()?;
        let start = self.peek_span();
        let is_pub = self.eat(&TokenKind::Pub);
        self.expect(&TokenKind::Fn, "expected 'fn' item")?;
        let name = self.expect_ident("expected function name")?;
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
        let body = self.parse_block()?;
        let span = start.merge(body.span);
        Ok(Item::Function(Function {
            is_pub,
            name,
            contracts,
            params,
            ret_ty,
            body,
            span,
        }))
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
                let mutable = this.eat(&TokenKind::Mut);
                if this.eat(&TokenKind::LBracket) {
                    let elem = this.parse_type()?;
                    this.expect(&TokenKind::RBracket, "expected ']' in slice type")?;
                    return Ok(TypeRef::Slice {
                        mutable,
                        elem: Box::new(elem),
                    });
                }
                let inner = this.parse_type()?;
                return Ok(inner);
            }
            if this.eat(&TokenKind::LParen) {
                this.expect(&TokenKind::RParen, "expected ')' for unit type")?;
                return Ok(TypeRef::Unit);
            }
            let name = this.expect_ident("expected type name")?;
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
                            kind: ExprKind::Call { callee: name, args },
                            span: tok.span.merge(end),
                        })
                    } else {
                        Ok(Expr {
                            kind: ExprKind::Ident(name),
                            span: tok.span,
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
