use ruttl_frontend::ast::{
    AssignOp, AssignTarget, BinOp, Block, Expr, ExprKind, Function, Item, Program, Stmt, TypeRef,
};

use crate::ir::{
    LoopBound, MirFunction, MirItemOrder, MirLocal, MirParam, MirPassthroughItem, MirProgram,
    MirStmt, Operand, Rvalue,
};

pub struct Lowerer {
    next_temp: usize,
    next_check_id: usize,
    locals: Vec<MirLocal>,
}

impl Lowerer {
    pub fn new() -> Self {
        Self {
            next_temp: 0,
            next_check_id: 0,
            locals: Vec::new(),
        }
    }

    pub fn lower_program(program: &Program) -> MirProgram {
        let mut functions = Vec::new();
        let mut passthrough_items = Vec::new();
        let mut item_order = Vec::with_capacity(program.items.len());
        for item in &program.items {
            match item {
                Item::Function(func) => {
                    let mut lowerer = Self::new();
                    let idx = functions.len();
                    functions.push(lowerer.lower_function(func));
                    item_order.push(MirItemOrder::Function(idx));
                }
                Item::Passthrough(pt) => {
                    let idx = passthrough_items.len();
                    passthrough_items.push(MirPassthroughItem {
                        kind: pt.kind,
                        source: pt.source.clone(),
                    });
                    item_order.push(MirItemOrder::Passthrough(idx));
                }
            }
        }
        MirProgram {
            functions,
            passthrough_items,
            item_order,
        }
    }

    fn fresh_temp(&mut self) -> String {
        let name = format!("_t{}", self.next_temp);
        self.next_temp += 1;
        self.locals.push(MirLocal {
            name: name.clone(),
            mutable: false,
            ty: None,
        });
        name
    }

    fn next_bounds_id(&mut self) -> usize {
        let id = self.next_check_id;
        self.next_check_id += 1;
        id
    }

    fn lower_function(&mut self, func: &Function) -> MirFunction {
        let params = func
            .params
            .iter()
            .map(|p| MirParam {
                name: p.name.clone(),
                mutable: p.mutable,
                ty: p.ty.clone(),
            })
            .collect();

        let mut body = Vec::new();
        self.lower_block(&func.body, &mut body, true);

        MirFunction {
            is_pub: func.is_pub,
            visibility: func.visibility.clone(),
            is_const: func.is_const,
            is_async: func.is_async,
            is_unsafe: func.is_unsafe,
            abi: func.abi.clone(),
            name: func.name.clone(),
            generics: func.generics.clone(),
            where_clause: func.where_clause.clone(),
            params,
            ret_ty: func.ret_ty.clone().unwrap_or(TypeRef::Unit),
            contracts: func.contracts.clone(),
            locals: std::mem::take(&mut self.locals),
            body,
        }
    }

    fn lower_block(&mut self, block: &Block, out: &mut Vec<MirStmt>, is_fn_tail: bool) {
        for stmt in &block.stmts {
            self.lower_stmt(stmt, out);
        }
        if let Some(tail) = &block.tail {
            let op = self.lower_expr_to_operand(tail, out);
            if is_fn_tail {
                out.push(MirStmt::Return(Some(op)));
            }
        }
    }

    fn lower_stmt(&mut self, stmt: &Stmt, out: &mut Vec<MirStmt>) {
        match stmt {
            Stmt::Let {
                name,
                mutable,
                ty,
                init,
                ..
            } => {
                let rvalue = self.lower_expr_to_rvalue(init, out);
                self.locals.push(MirLocal {
                    name: name.clone(),
                    mutable: *mutable,
                    ty: ty.clone(),
                });
                out.push(MirStmt::Let {
                    name: name.clone(),
                    mutable: *mutable,
                    ty: ty.clone(),
                    rvalue,
                });
            }
            Stmt::Assign {
                target, op, value, ..
            } => match target {
                AssignTarget::Ident(dst) => {
                    let rvalue = match op {
                        AssignOp::Assign => self.lower_expr_to_rvalue(value, out),
                        AssignOp::AddAssign
                        | AssignOp::SubAssign
                        | AssignOp::MulAssign
                        | AssignOp::DivAssign => {
                            let rhs = self.lower_expr_to_operand(value, out);
                            let bin = match op {
                                AssignOp::AddAssign => BinOp::Add,
                                AssignOp::SubAssign => BinOp::Sub,
                                AssignOp::MulAssign => BinOp::Mul,
                                AssignOp::DivAssign => BinOp::Div,
                                AssignOp::Assign => unreachable!(),
                            };
                            Rvalue::Binary {
                                op: bin,
                                lhs: Operand::Var(dst.clone()),
                                rhs,
                            }
                        }
                    };
                    out.push(MirStmt::Assign {
                        dst: dst.clone(),
                        rvalue,
                    });
                }
                AssignTarget::Index { base, index } => {
                    let idx_op = self.lower_expr_to_operand(index, out);
                    let id = self.next_bounds_id();
                    out.push(MirStmt::BoundsCheck {
                        id,
                        slice: base.clone(),
                        index: idx_op.clone(),
                        eliminated: false,
                        proof: None,
                    });
                    let rhs = self.lower_expr_to_operand(value, out);
                    let final_val = match op {
                        AssignOp::Assign => rhs,
                        _ => {
                            let cur_tmp = self.fresh_temp();
                            out.push(MirStmt::Let {
                                name: cur_tmp.clone(),
                                mutable: false,
                                ty: None,
                                rvalue: Rvalue::IndexRead {
                                    slice: base.clone(),
                                    index: idx_op.clone(),
                                    checked: true,
                                },
                            });
                            let bin = match op {
                                AssignOp::AddAssign => BinOp::Add,
                                AssignOp::SubAssign => BinOp::Sub,
                                AssignOp::MulAssign => BinOp::Mul,
                                AssignOp::DivAssign => BinOp::Div,
                                AssignOp::Assign => unreachable!(),
                            };
                            let combined = self.fresh_temp();
                            out.push(MirStmt::Let {
                                name: combined.clone(),
                                mutable: false,
                                ty: None,
                                rvalue: Rvalue::Binary {
                                    op: bin,
                                    lhs: Operand::Var(cur_tmp),
                                    rhs,
                                },
                            });
                            Operand::Var(combined)
                        }
                    };
                    out.push(MirStmt::IndexWrite {
                        slice: base.clone(),
                        index: idx_op,
                        value: final_val,
                        checked: true,
                    });
                }
            },
            Stmt::For {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                let start_op = self.lower_expr_to_operand(start, out);
                let bound = match &end.kind {
                    ExprKind::MethodCall {
                        receiver,
                        method,
                        args,
                    } if method == "len" && args.is_empty() => {
                        if let ExprKind::Ident(slice_name) = &receiver.kind {
                            LoopBound::SliceLen(slice_name.clone())
                        } else {
                            LoopBound::Operand(self.lower_expr_to_operand(end, out))
                        }
                    }
                    _ => LoopBound::Operand(self.lower_expr_to_operand(end, out)),
                };
                let mut loop_body = Vec::new();
                self.lower_block(body, &mut loop_body, false);
                out.push(MirStmt::ForLoop {
                    var: var.clone(),
                    start: start_op,
                    end: bound,
                    inclusive: *inclusive,
                    body: loop_body,
                    simd_plan: None,
                });
            }
            Stmt::While { cond, body, .. } => {
                let cond_rv = self.lower_expr_to_rvalue(cond, out);
                let mut loop_body = Vec::new();
                self.lower_block(body, &mut loop_body, false);
                out.push(MirStmt::WhileLoop {
                    cond: cond_rv,
                    body: loop_body,
                });
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                let cond_rv = self.lower_expr_to_rvalue(cond, out);
                let mut then_body = Vec::new();
                self.lower_block(then_block, &mut then_body, false);
                let mut else_body = Vec::new();
                if let Some(eb) = else_block {
                    self.lower_block(eb, &mut else_body, false);
                }
                out.push(MirStmt::If {
                    cond: cond_rv,
                    then_body,
                    else_body,
                });
            }
            Stmt::Return { value, .. } => {
                let op = value.as_ref().map(|e| self.lower_expr_to_operand(e, out));
                out.push(MirStmt::Return(op));
            }
            Stmt::Expr { expr, .. } => {
                let _ = self.lower_expr_to_operand(expr, out);
            }
        }
    }

    fn lower_expr_to_rvalue(&mut self, expr: &Expr, out: &mut Vec<MirStmt>) -> Rvalue {
        match &expr.kind {
            ExprKind::IntLit(v, suffix) => Rvalue::Use(Operand::ConstInt(*v, *suffix)),
            ExprKind::FloatLit(v, suffix) => Rvalue::Use(Operand::ConstFloat(*v, *suffix)),
            ExprKind::BoolLit(b) => Rvalue::Use(Operand::ConstBool(*b)),
            ExprKind::Ident(name) => Rvalue::Use(Operand::Var(name.clone())),
            ExprKind::Unary { op, expr } => {
                let operand = self.lower_expr_to_operand(expr, out);
                Rvalue::Unary { op: *op, operand }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.lower_expr_to_operand(lhs, out);
                let r = self.lower_expr_to_operand(rhs, out);
                Rvalue::Binary {
                    op: *op,
                    lhs: l,
                    rhs: r,
                }
            }
            ExprKind::Index { base, index } => {
                let slice = match &base.kind {
                    ExprKind::Ident(s) => s.clone(),
                    _ => match self.lower_expr_to_operand(base, out) {
                        Operand::Var(v) => v,
                        _ => "_slice".to_string(),
                    },
                };
                let idx = self.lower_expr_to_operand(index, out);
                let id = self.next_bounds_id();
                out.push(MirStmt::BoundsCheck {
                    id,
                    slice: slice.clone(),
                    index: idx.clone(),
                    eliminated: false,
                    proof: None,
                });
                Rvalue::IndexRead {
                    slice,
                    index: idx,
                    checked: true,
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if method == "len" && args.is_empty() => {
                if let ExprKind::Ident(name) = &receiver.kind {
                    Rvalue::SliceLen(name.clone())
                } else {
                    let recv = self.lower_expr_to_operand(receiver, out);
                    Rvalue::Call {
                        callee: format!("{recv}.len"),
                        args: Vec::new(),
                    }
                }
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                let recv = self.lower_expr_to_operand(receiver, out);
                let lowered_args: Vec<Operand> = args
                    .iter()
                    .map(|a| self.lower_expr_to_operand(a, out))
                    .collect();
                Rvalue::Call {
                    callee: format!("{recv}.{method}"),
                    args: lowered_args,
                }
            }
            ExprKind::Call { callee, args } => {
                let lowered_args: Vec<Operand> = args
                    .iter()
                    .map(|a| self.lower_expr_to_operand(a, out))
                    .collect();
                Rvalue::Call {
                    callee: callee.clone(),
                    args: lowered_args,
                }
            }
            ExprKind::Cast { expr, ty } => {
                let operand = self.lower_expr_to_operand(expr, out);
                Rvalue::Cast {
                    operand,
                    ty: ty.clone(),
                }
            }
            ExprKind::StrLit(s) => Rvalue::Use(Operand::Var(format!("\"{s}\""))),
            ExprKind::ArrayLit(_) | ExprKind::If { .. } => {
                let tmp = self.fresh_temp();
                Rvalue::Use(Operand::Var(tmp))
            }
        }
    }

    fn lower_expr_to_operand(&mut self, expr: &Expr, out: &mut Vec<MirStmt>) -> Operand {
        match &expr.kind {
            ExprKind::IntLit(v, suffix) => Operand::ConstInt(*v, *suffix),
            ExprKind::FloatLit(v, suffix) => Operand::ConstFloat(*v, *suffix),
            ExprKind::BoolLit(b) => Operand::ConstBool(*b),
            ExprKind::Ident(name) => Operand::Var(name.clone()),
            _ => {
                let rv = self.lower_expr_to_rvalue(expr, out);
                let tmp = self.fresh_temp();
                out.push(MirStmt::Let {
                    name: tmp.clone(),
                    mutable: false,
                    ty: None,
                    rvalue: rv,
                });
                Operand::Var(tmp)
            }
        }
    }
}

impl Default for Lowerer {
    fn default() -> Self {
        Self::new()
    }
}
