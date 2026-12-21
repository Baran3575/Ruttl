use std::collections::{HashMap, HashSet};
use std::time::Instant;

use ruttl_frontend::ast::{BinOp, ContractKind, Expr, ExprKind, TypeRef, UnaryOp};
use ruttl_frontend::diagnostics::Span;
use ruttl_mir::{LoopBound, MirFunction, MirProgram, MirStmt, Operand, Rvalue};

use crate::domain::{expr_mentions_ident, ConstraintEnv, Interval};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationKind {
    PreconditionWellFormed,
    Precondition,
    BoundsSoundness,
    Postcondition,
    Totality,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationError {
    pub function: String,
    pub kind: VerificationKind,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionVerification {
    pub name: String,
    pub verified_unchecked_accesses: usize,
    pub checked_accesses: usize,
    pub postconditions_checked: usize,
    pub is_total: bool,
    pub errors: Vec<VerificationError>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    pub functions: Vec<FunctionVerification>,
    pub duration_us: u128,
}

impl VerificationReport {
    pub fn is_ok(&self) -> bool {
        self.functions.iter().all(|f| f.errors.is_empty())
    }

    pub fn total_errors(&self) -> usize {
        self.functions.iter().map(|f| f.errors.len()).sum()
    }

    pub fn total_verified_unchecked(&self) -> usize {
        self.functions
            .iter()
            .map(|f| f.verified_unchecked_accesses)
            .sum()
    }
}

struct CalleeContract<'a> {
    params: Vec<&'a str>,
    requires: Vec<&'a Expr>,
}

/// Statically verifies contracts, totality, and MIR optimization soundness.
pub fn verify_program(program: &MirProgram) -> VerificationReport {
    let start = Instant::now();
    let callees: HashMap<&str, CalleeContract<'_>> = program
        .functions
        .iter()
        .map(|f| {
            let params = f.params.iter().map(|p| p.name.as_str()).collect();
            let requires = f
                .contracts
                .iter()
                .filter_map(|c| match &c.kind {
                    ContractKind::Requires(expr) => Some(expr),
                    _ => None,
                })
                .collect();
            (f.name.as_str(), CalleeContract { params, requires })
        })
        .collect();
    let functions = program
        .functions
        .iter()
        .map(|func| verify_function(func, &callees))
        .collect();
    VerificationReport {
        functions,
        duration_us: start.elapsed().as_micros(),
    }
}

fn verify_function(
    func: &MirFunction,
    callees: &HashMap<&str, CalleeContract<'_>>,
) -> FunctionVerification {
    let mut env = ConstraintEnv::default();
    let mut errors = Vec::new();
    let mut is_total = false;
    let mut ensures_exprs = Vec::new();

    let param_names: HashSet<String> = func.params.iter().map(|p| p.name.clone()).collect();

    // Seed unsigned integer parameter domains (`usize`, `u8`, `u32`, `u64` >= 0).
    for param in &func.params {
        if let TypeRef::Named(ty) = &param.ty {
            if matches!(ty.as_str(), "usize" | "u8" | "u16" | "u32" | "u64" | "u128") {
                env.set_interval(param.name.clone(), Interval::at_least(0));
            }
        }
    }

    // Check contract well-formedness and seed preconditions.
    for contract in &func.contracts {
        match &contract.kind {
            ContractKind::Requires(expr) => {
                check_contract_idents(expr, &param_names, false, &func.name, &mut errors);
                env.assume_expr(expr);
            }
            ContractKind::Ensures(expr) => {
                check_contract_idents(expr, &param_names, true, &func.name, &mut errors);
                ensures_exprs.push(expr);
            }
            ContractKind::Total => {
                is_total = true;
            }
        }
    }

    let mut ctx = VerifyCtx {
        func_name: &func.name,
        is_total,
        callees,
        verified_unchecked_accesses: 0,
        checked_accesses: 0,
        return_intervals: Vec::new(),
        errors: &mut errors,
    };

    verify_stmts(&func.body, &mut env, &mut ctx);

    let verified_unchecked_accesses = ctx.verified_unchecked_accesses;
    let checked_accesses = ctx.checked_accesses;
    let return_intervals = ctx.return_intervals;

    // Verify postconditions against joined return interval.
    let joined_ret = return_intervals
        .into_iter()
        .reduce(Interval::join)
        .unwrap_or(Interval::TOP);

    let mut postconditions_checked = 0;
    for post in ensures_exprs {
        postconditions_checked += 1;
        if let Err(msg) = check_postcondition(post, joined_ret) {
            errors.push(VerificationError {
                function: func.name.clone(),
                kind: VerificationKind::Postcondition,
                message: msg,
            });
        }
    }

    FunctionVerification {
        name: func.name.clone(),
        verified_unchecked_accesses,
        checked_accesses,
        postconditions_checked,
        is_total,
        errors,
    }
}

struct VerifyCtx<'a> {
    func_name: &'a str,
    is_total: bool,
    callees: &'a HashMap<&'a str, CalleeContract<'a>>,
    verified_unchecked_accesses: usize,
    checked_accesses: usize,
    return_intervals: Vec<Interval>,
    errors: &'a mut Vec<VerificationError>,
}

fn verify_stmts(stmts: &[MirStmt], env: &mut ConstraintEnv, ctx: &mut VerifyCtx<'_>) {
    for stmt in stmts {
        match stmt {
            MirStmt::BoundsCheck {
                id,
                slice,
                index,
                eliminated,
                ..
            } => {
                if *eliminated && !is_operand_in_bounds(index, slice, env) {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::BoundsSoundness,
                        message: format!(
                            "unsound elimination of bounds_check #{id}: cannot prove 0 <= {index} < {slice}.len()"
                        ),
                    });
                }
            }
            MirStmt::Let { name, rvalue, .. } => {
                verify_rvalue_bounds(rvalue, env, ctx);
                let iv = eval_rvalue_interval(rvalue, env);
                let slice_alias = match rvalue {
                    Rvalue::SliceLen(slice) => Some(slice.clone()),
                    _ => None,
                };
                let bool_expr =
                    rvalue_to_bool_expr(rvalue, env).filter(|e| !expr_mentions_ident(e, name));
                env.invalidate_var(name);
                env.set_interval(name.clone(), iv);
                if let Some(slice) = slice_alias {
                    env.set_slice_len_var(name.clone(), slice);
                }
                if let Some(expr) = bool_expr {
                    env.set_bool_expr(name.clone(), expr);
                }
            }
            MirStmt::Assign { dst, rvalue } => {
                verify_rvalue_bounds(rvalue, env, ctx);
                let iv = eval_rvalue_interval(rvalue, env);
                let slice_alias = match rvalue {
                    Rvalue::SliceLen(slice) => Some(slice.clone()),
                    _ => None,
                };
                let bool_expr =
                    rvalue_to_bool_expr(rvalue, env).filter(|e| !expr_mentions_ident(e, dst));
                env.invalidate_var(dst);
                env.set_interval(dst.clone(), iv);
                if let Some(slice) = slice_alias {
                    env.set_slice_len_var(dst.clone(), slice);
                }
                if let Some(expr) = bool_expr {
                    env.set_bool_expr(dst.clone(), expr);
                }
            }
            MirStmt::IndexWrite {
                slice,
                index,
                checked,
                ..
            } => {
                if *checked {
                    ctx.checked_accesses += 1;
                } else if is_operand_in_bounds(index, slice, env) {
                    ctx.verified_unchecked_accesses += 1;
                } else {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::BoundsSoundness,
                        message: format!(
                            "unsound unchecked write to {slice}[{index}]: bounds not proven"
                        ),
                    });
                }
            }
            MirStmt::ForLoop {
                var,
                start,
                end,
                inclusive,
                body,
                ..
            } => {
                let mut inner_env = env.clone();
                if matches!(start, Operand::ConstInt(0)) && !*inclusive {
                    inner_env.set_interval(var.clone(), Interval::at_least(0));
                    if let LoopBound::SliceLen(slice_name) = end {
                        inner_env.assert_var_lt_slice_len(var, slice_name);
                    }
                }
                // Invalidate relational bounds and widen intervals for variables mutated inside the loop.
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, &mut mutated);
                for v in &mutated {
                    inner_env.invalidate_var(v);
                }
                verify_stmts(body, &mut inner_env, ctx);
                *env = env.join(&inner_env);
            }
            MirStmt::WhileLoop { cond, body } => {
                if ctx.is_total {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: "unbounded 'while' loop is not permitted in #[total] function"
                            .to_string(),
                    });
                }
                let mut inner_env = env.clone();
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, &mut mutated);
                for v in &mutated {
                    inner_env.invalidate_var(v);
                }
                verify_rvalue_bounds(cond, &inner_env, ctx);
                verify_stmts(body, &mut inner_env, ctx);
                *env = env.join(&inner_env);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                verify_rvalue_bounds(cond, env, ctx);
                let cond_expr = rvalue_to_bool_expr(cond, env);
                let mut then_env = env.clone();
                if let Some(expr) = &cond_expr {
                    then_env.assume_expr(expr);
                }
                verify_stmts(then_body, &mut then_env, ctx);
                let mut else_env = env.clone();
                if let Some(expr) = &cond_expr {
                    else_env.assume_negated_expr(expr);
                }
                verify_stmts(else_body, &mut else_env, ctx);
                let then_returns = stmts_always_return(then_body);
                let else_returns = stmts_always_return(else_body);
                if then_returns && !else_returns {
                    *env = else_env;
                } else if else_returns && !then_returns {
                    *env = then_env;
                } else {
                    *env = then_env.join(&else_env);
                }
            }
            MirStmt::Return(Some(op)) => {
                ctx.return_intervals.push(eval_operand_interval(op, env));
            }
            MirStmt::Return(None) => {}
        }
    }
}

fn verify_rvalue_bounds(rv: &Rvalue, env: &ConstraintEnv, ctx: &mut VerifyCtx<'_>) {
    match rv {
        Rvalue::IndexRead {
            slice,
            index,
            checked,
        } => {
            if *checked {
                ctx.checked_accesses += 1;
            } else if is_operand_in_bounds(index, slice, env) {
                ctx.verified_unchecked_accesses += 1;
            } else {
                ctx.errors.push(VerificationError {
                    function: ctx.func_name.to_string(),
                    kind: VerificationKind::BoundsSoundness,
                    message: format!(
                        "unsound unchecked read from {slice}[{index}]: bounds not proven"
                    ),
                });
            }
        }
        Rvalue::Call { callee, args } => {
            if let Some(sig) = ctx.callees.get(callee.as_str()) {
                if args.len() != sig.params.len() {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Precondition,
                        message: format!(
                            "call to `{callee}` passes {} argument(s), expected {}",
                            args.len(),
                            sig.params.len()
                        ),
                    });
                    return;
                }
                let subst: HashMap<&str, &Operand> =
                    sig.params.iter().copied().zip(args.iter()).collect();
                for req in &sig.requires {
                    let substituted = substitute_expr(req, &subst);
                    if !env.proves_expr(&substituted) {
                        ctx.errors.push(VerificationError {
                            function: ctx.func_name.to_string(),
                            kind: VerificationKind::Precondition,
                            message: format!(
                                "call to `{callee}` cannot prove precondition `{}`",
                                format_expr(req)
                            ),
                        });
                    }
                }
            }
        }
        _ => {}
    }
}

fn stmts_always_return(stmts: &[MirStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        MirStmt::Return(_) => true,
        MirStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_always_return(then_body) && stmts_always_return(else_body),
        _ => false,
    })
}

fn operand_to_expr(op: &Operand, env: &ConstraintEnv) -> Expr {
    let span = Span::default();
    match op {
        Operand::ConstInt(v) => Expr {
            kind: ExprKind::IntLit(*v),
            span,
        },
        Operand::ConstFloat(v) => Expr {
            kind: ExprKind::FloatLit(*v),
            span,
        },
        Operand::ConstBool(b) => Expr {
            kind: ExprKind::BoolLit(*b),
            span,
        },
        Operand::Var(name) => {
            if let Some(slice) = env.get_slice_len_var(name) {
                Expr {
                    kind: ExprKind::MethodCall {
                        receiver: Box::new(Expr {
                            kind: ExprKind::Ident(slice.to_string()),
                            span,
                        }),
                        method: "len".to_string(),
                        args: Vec::new(),
                    },
                    span,
                }
            } else if let Some(expr) = env.get_bool_expr(name) {
                expr.clone()
            } else {
                Expr {
                    kind: ExprKind::Ident(name.clone()),
                    span,
                }
            }
        }
    }
}

fn rvalue_to_bool_expr(rv: &Rvalue, env: &ConstraintEnv) -> Option<Expr> {
    let span = Span::default();
    match rv {
        Rvalue::Use(Operand::ConstBool(b)) => Some(Expr {
            kind: ExprKind::BoolLit(*b),
            span,
        }),
        Rvalue::Use(Operand::Var(name)) => env.get_bool_expr(name).cloned(),
        Rvalue::Unary {
            op: UnaryOp::Not,
            operand,
        } => Some(Expr {
            kind: ExprKind::Unary {
                op: UnaryOp::Not,
                expr: Box::new(operand_to_expr(operand, env)),
            },
            span,
        }),
        Rvalue::Binary { op, lhs, rhs }
            if matches!(
                op,
                BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::And
                    | BinOp::Or
            ) =>
        {
            Some(Expr {
                kind: ExprKind::Binary {
                    op: *op,
                    lhs: Box::new(operand_to_expr(lhs, env)),
                    rhs: Box::new(operand_to_expr(rhs, env)),
                },
                span,
            })
        }
        _ => None,
    }
}

fn substitute_expr(expr: &Expr, subst: &HashMap<&str, &Operand>) -> Expr {
    let span = expr.span;
    let kind = match &expr.kind {
        ExprKind::Ident(name) => match subst.get(name.as_str()) {
            Some(Operand::ConstInt(v)) => ExprKind::IntLit(*v),
            Some(Operand::ConstFloat(v)) => ExprKind::FloatLit(*v),
            Some(Operand::ConstBool(b)) => ExprKind::BoolLit(*b),
            Some(Operand::Var(arg_name)) => ExprKind::Ident(arg_name.clone()),
            None => ExprKind::Ident(name.clone()),
        },
        ExprKind::Unary { op, expr } => ExprKind::Unary {
            op: *op,
            expr: Box::new(substitute_expr(expr, subst)),
        },
        ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary {
            op: *op,
            lhs: Box::new(substitute_expr(lhs, subst)),
            rhs: Box::new(substitute_expr(rhs, subst)),
        },
        ExprKind::MethodCall {
            receiver,
            method,
            args,
        } => ExprKind::MethodCall {
            receiver: Box::new(substitute_expr(receiver, subst)),
            method: method.clone(),
            args: args.iter().map(|a| substitute_expr(a, subst)).collect(),
        },
        ExprKind::Index { base, index } => ExprKind::Index {
            base: Box::new(substitute_expr(base, subst)),
            index: Box::new(substitute_expr(index, subst)),
        },
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: callee.clone(),
            args: args.iter().map(|a| substitute_expr(a, subst)).collect(),
        },
        ExprKind::Cast { expr, ty } => ExprKind::Cast {
            expr: Box::new(substitute_expr(expr, subst)),
            ty: ty.clone(),
        },
        ExprKind::ArrayLit(elems) => {
            ExprKind::ArrayLit(elems.iter().map(|e| substitute_expr(e, subst)).collect())
        }
        other => other.clone(),
    };
    Expr { kind, span }
}

fn format_expr(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::IntLit(v) => v.to_string(),
        ExprKind::FloatLit(v) => v.to_string(),
        ExprKind::BoolLit(b) => b.to_string(),
        ExprKind::StrLit(s) => format!("{s:?}"),
        ExprKind::Ident(name) => name.clone(),
        ExprKind::Unary { op, expr } => {
            let sym = match op {
                UnaryOp::Neg => "-",
                UnaryOp::Not => "!",
            };
            format!("{sym}{}", format_expr(expr))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            format!("{} {} {}", format_expr(lhs), op.as_str(), format_expr(rhs))
        }
        ExprKind::MethodCall {
            receiver,
            method,
            args,
        } => {
            let rendered: Vec<String> = args.iter().map(format_expr).collect();
            format!(
                "{}.{method}({})",
                format_expr(receiver),
                rendered.join(", ")
            )
        }
        ExprKind::Index { base, index } => format!("{}[{}]", format_expr(base), format_expr(index)),
        ExprKind::Call { callee, args } => {
            let rendered: Vec<String> = args.iter().map(format_expr).collect();
            format!("{callee}({})", rendered.join(", "))
        }
        ExprKind::Cast { expr, ty } => {
            format!("({} as {})", format_expr(expr), ty.to_rust_string())
        }
        ExprKind::ArrayLit(elems) => {
            let rendered: Vec<String> = elems.iter().map(format_expr).collect();
            format!("[{}]", rendered.join(", "))
        }
        ExprKind::If { .. } => "if ...".to_string(),
    }
}

fn is_operand_in_bounds(index: &Operand, slice: &str, env: &ConstraintEnv) -> bool {
    match index {
        Operand::Var(v) => env.is_var_in_bounds(v, slice),
        Operand::ConstInt(k) => env.is_const_in_bounds(*k, slice),
        _ => false,
    }
}

fn eval_operand_interval(op: &Operand, env: &ConstraintEnv) -> Interval {
    match op {
        Operand::ConstInt(k) => Interval::exact(*k),
        Operand::Var(v) => env.get_interval(v),
        _ => Interval::TOP,
    }
}

fn eval_rvalue_interval(rv: &Rvalue, env: &ConstraintEnv) -> Interval {
    match rv {
        Rvalue::Use(op) => eval_operand_interval(op, env),
        Rvalue::Binary { op, lhs, rhs } => {
            let l = eval_operand_interval(lhs, env);
            let r = eval_operand_interval(rhs, env);
            match op {
                BinOp::Add => l.interval_add(r),
                BinOp::Sub => l.interval_sub(r),
                BinOp::Mul => l.interval_mul(r),
                _ => Interval::TOP,
            }
        }
        Rvalue::Unary {
            op: UnaryOp::Neg,
            operand,
        } => {
            let iv = eval_operand_interval(operand, env);
            Interval {
                lo: iv.hi.and_then(i64::checked_neg),
                hi: iv.lo.and_then(i64::checked_neg),
            }
        }
        Rvalue::SliceLen(_) => Interval::at_least(0),
        _ => Interval::TOP,
    }
}

fn collect_mutated_vars(stmts: &[MirStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            MirStmt::Assign { dst, .. } => {
                out.insert(dst.clone());
            }
            MirStmt::Let { name, .. } => {
                out.insert(name.clone());
            }
            MirStmt::ForLoop { var, body, .. } => {
                out.insert(var.clone());
                collect_mutated_vars(body, out);
            }
            MirStmt::WhileLoop { body, .. } => {
                collect_mutated_vars(body, out);
            }
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_mutated_vars(then_body, out);
                collect_mutated_vars(else_body, out);
            }
            _ => {}
        }
    }
}

fn check_postcondition(post: &Expr, ret_iv: Interval) -> Result<(), String> {
    if let ExprKind::Binary { op, lhs, rhs } = &post.kind {
        if let (ExprKind::Ident(name), ExprKind::IntLit(k)) = (&lhs.kind, &rhs.kind) {
            if name == "result" {
                let ok = match op {
                    BinOp::Ge => ret_iv.is_ge_const(*k),
                    BinOp::Gt => ret_iv.is_gt_const(*k),
                    BinOp::Le => ret_iv.is_le_const(*k),
                    BinOp::Lt => ret_iv.is_lt_const(*k),
                    BinOp::Eq => ret_iv.is_eq_const(*k),
                    _ => true,
                };
                if !ok {
                    return Err(format!(
                        "postcondition `result {} {k}` cannot be proven for return interval [{:?}, {:?}]",
                        op.as_str(),
                        ret_iv.lo,
                        ret_iv.hi
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_contract_idents(
    expr: &Expr,
    params: &HashSet<String>,
    allow_result: bool,
    func_name: &str,
    errors: &mut Vec<VerificationError>,
) {
    match &expr.kind {
        ExprKind::Ident(name) => {
            if !params.contains(name) && !(allow_result && name == "result") {
                errors.push(VerificationError {
                    function: func_name.to_string(),
                    kind: VerificationKind::PreconditionWellFormed,
                    message: format!("contract references unknown identifier '{name}'"),
                });
            }
        }
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
            check_contract_idents(expr, params, allow_result, func_name, errors);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            check_contract_idents(lhs, params, allow_result, func_name, errors);
            check_contract_idents(rhs, params, allow_result, func_name, errors);
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            check_contract_idents(receiver, params, allow_result, func_name, errors);
            for a in args {
                check_contract_idents(a, params, allow_result, func_name, errors);
            }
        }
        ExprKind::Index { base, index } => {
            check_contract_idents(base, params, allow_result, func_name, errors);
            check_contract_idents(index, params, allow_result, func_name, errors);
        }
        ExprKind::Call { args, .. } | ExprKind::ArrayLit(args) => {
            for a in args {
                check_contract_idents(a, params, allow_result, func_name, errors);
            }
        }
        _ => {}
    }
}
