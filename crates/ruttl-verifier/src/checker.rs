use std::collections::HashSet;
use std::time::Instant;

use ruttl_frontend::ast::{BinOp, ContractKind, Expr, ExprKind, TypeRef, UnaryOp};
use ruttl_mir::{LoopBound, MirFunction, MirProgram, MirStmt, Operand, Rvalue};

use crate::domain::{ConstraintEnv, Interval};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationKind {
    PreconditionWellFormed,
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

/// Statically verifies contracts, totality, and MIR optimization soundness.
pub fn verify_program(program: &MirProgram) -> VerificationReport {
    let start = Instant::now();
    let functions = program.functions.iter().map(verify_function).collect();
    VerificationReport {
        functions,
        duration_us: start.elapsed().as_micros(),
    }
}

fn verify_function(func: &MirFunction) -> FunctionVerification {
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
                env.invalidate_var(name);
                env.set_interval(name.clone(), iv);
            }
            MirStmt::Assign { dst, rvalue } => {
                verify_rvalue_bounds(rvalue, env, ctx);
                let iv = eval_rvalue_interval(rvalue, env);
                env.invalidate_var(dst);
                env.set_interval(dst.clone(), iv);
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
                let mut then_env = env.clone();
                verify_stmts(then_body, &mut then_env, ctx);
                let mut else_env = env.clone();
                verify_stmts(else_body, &mut else_env, ctx);
                *env = then_env.join(&else_env);
            }
            MirStmt::Return(Some(op)) => {
                ctx.return_intervals.push(eval_operand_interval(op, env));
            }
            MirStmt::Return(None) => {}
        }
    }
}

fn verify_rvalue_bounds(rv: &Rvalue, env: &ConstraintEnv, ctx: &mut VerifyCtx<'_>) {
    if let Rvalue::IndexRead {
        slice,
        index,
        checked,
    } = rv
    {
        if *checked {
            ctx.checked_accesses += 1;
        } else if is_operand_in_bounds(index, slice, env) {
            ctx.verified_unchecked_accesses += 1;
        } else {
            ctx.errors.push(VerificationError {
                function: ctx.func_name.to_string(),
                kind: VerificationKind::BoundsSoundness,
                message: format!("unsound unchecked read from {slice}[{index}]: bounds not proven"),
            });
        }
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
