use std::collections::{HashMap, HashSet};
use std::time::Instant;

use ruttl_frontend::ast::{BinOp, ContractKind, Expr, ExprKind, TypeRef, UnaryOp};
use ruttl_frontend::diagnostics::Span;
use ruttl_mir::{LoopBound, MirFunction, MirProgram, MirStmt, Operand, Rvalue};

use crate::domain::{expr_mentions_ident, int_lit_value, ConstraintEnv, IntType, Interval};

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
    is_total: bool,
    ret_int_ty: Option<IntType>,
    ret_is_float: bool,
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
            let is_total = f
                .contracts
                .iter()
                .any(|c| matches!(c.kind, ContractKind::Total));
            let ret_int_ty = IntType::from_type_ref(&f.ret_ty);
            let ret_is_float = is_float_type(&f.ret_ty);
            (
                f.name.as_str(),
                CalleeContract {
                    params,
                    requires,
                    is_total,
                    ret_int_ty,
                    ret_is_float,
                },
            )
        })
        .collect();
    let mut call_graph: HashMap<&str, HashSet<&str>> = HashMap::new();
    for f in &program.functions {
        let mut edges = HashSet::new();
        collect_callees_in_stmts(&f.body, &mut edges);
        call_graph.insert(f.name.as_str(), edges);
    }
    let functions = program
        .functions
        .iter()
        .map(|func| verify_function(func, &callees, &call_graph))
        .collect();
    VerificationReport {
        functions,
        duration_us: start.elapsed().as_micros(),
    }
}

fn verify_function(
    func: &MirFunction,
    callees: &HashMap<&str, CalleeContract<'_>>,
    call_graph: &HashMap<&str, HashSet<&str>>,
) -> FunctionVerification {
    let mut env = ConstraintEnv::default();
    let mut errors = Vec::new();
    let mut is_total = false;
    let mut ensures_exprs = Vec::new();
    let mut float_vars = HashSet::new();
    let mut float_slices = HashSet::new();

    let param_names: HashSet<String> = func.params.iter().map(|p| p.name.clone()).collect();

    // Seed integer parameter types/bounds, slice element types, and float variables.
    for param in &func.params {
        if let Some(int_ty) = IntType::from_type_ref(&param.ty) {
            env.set_var_type(param.name.clone(), int_ty);
            env.set_interval(param.name.clone(), int_ty.bounds());
        } else if is_float_type(&param.ty) {
            float_vars.insert(param.name.clone());
        } else if let TypeRef::Slice { elem, .. } = &param.ty {
            if let Some(elem_int_ty) = IntType::from_type_ref(elem) {
                env.set_slice_elem_type(param.name.clone(), elem_int_ty);
            } else if is_float_type(elem) {
                float_slices.insert(param.name.clone());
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

    if is_total {
        check_totality_recursion(&func.name, call_graph, &mut errors);
    }

    let mut ctx = VerifyCtx {
        func_name: &func.name,
        is_total,
        callees,
        float_vars,
        float_slices,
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
    float_vars: HashSet<String>,
    float_slices: HashSet<String>,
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
                } else if ctx.is_total && !*eliminated {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: format!(
                            "uneliminated bounds_check #{id} on `{slice}[{index}]` may panic in #[total] function"
                        ),
                    });
                }
            }
            MirStmt::Let {
                name, ty, rvalue, ..
            } => {
                let target_ty = ty
                    .as_ref()
                    .and_then(IntType::from_type_ref)
                    .or_else(|| infer_rvalue_int_type(rvalue, env, ctx));
                let is_float =
                    ty.as_ref().is_some_and(is_float_type) || is_float_rvalue(rvalue, ctx);
                verify_rvalue_bounds(rvalue, target_ty, is_float, env, ctx);
                let mut iv = eval_rvalue_interval(rvalue, target_ty, env);
                let slice_len_offset = derive_slice_len_offset(rvalue, env);
                let (tightened_lo, affine_upper_offsets) = derive_affine_bounds(rvalue, env);
                if let Some(lo) = tightened_lo {
                    iv = Interval {
                        lo: Some(iv.lo.map_or(lo, |cur| cur.max(lo))),
                        hi: iv.hi,
                    };
                }
                let bool_expr =
                    rvalue_to_bool_expr(rvalue, env).filter(|e| !expr_mentions_ident(e, name));
                env.invalidate_var(name);
                if is_float {
                    ctx.float_vars.insert(name.clone());
                } else {
                    ctx.float_vars.remove(name);
                }
                if let Some(int_ty) = target_ty {
                    env.set_var_type(name.clone(), int_ty);
                }
                env.set_interval(name.clone(), iv);
                if let Some((slice, offset)) = slice_len_offset {
                    env.set_slice_len_offset(name.clone(), slice, offset);
                }
                for (slice, hi_offset) in affine_upper_offsets {
                    env.assert_var_lt_slice_len_offset(name, &slice, hi_offset);
                }
                if let Some(expr) = bool_expr {
                    env.set_bool_expr(name.clone(), expr);
                }
            }
            MirStmt::Assign { dst, rvalue } => {
                let target_ty = env
                    .get_var_type(dst)
                    .or_else(|| infer_rvalue_int_type(rvalue, env, ctx));
                let is_float = ctx.float_vars.contains(dst) || is_float_rvalue(rvalue, ctx);
                verify_rvalue_bounds(rvalue, target_ty, is_float, env, ctx);
                let mut iv = eval_rvalue_interval(rvalue, target_ty, env);
                let slice_len_offset = derive_slice_len_offset(rvalue, env);
                let (tightened_lo, affine_upper_offsets) = derive_affine_bounds(rvalue, env);
                if let Some(lo) = tightened_lo {
                    iv = Interval {
                        lo: Some(iv.lo.map_or(lo, |cur| cur.max(lo))),
                        hi: iv.hi,
                    };
                }
                let bool_expr =
                    rvalue_to_bool_expr(rvalue, env).filter(|e| !expr_mentions_ident(e, dst));
                env.invalidate_var(dst);
                if is_float {
                    ctx.float_vars.insert(dst.clone());
                }
                if let Some(int_ty) = target_ty {
                    env.set_var_type(dst.clone(), int_ty);
                }
                env.set_interval(dst.clone(), iv);
                if let Some((slice, offset)) = slice_len_offset {
                    env.set_slice_len_offset(dst.clone(), slice, offset);
                }
                for (slice, hi_offset) in affine_upper_offsets {
                    env.assert_var_lt_slice_len_offset(dst, &slice, hi_offset);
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
                    if ctx.is_total {
                        ctx.errors.push(VerificationError {
                            function: ctx.func_name.to_string(),
                            kind: VerificationKind::Totality,
                            message: format!(
                                "checked write to `{slice}[{index}]` may panic in #[total] function"
                            ),
                        });
                    }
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
                inner_env.invalidate_var(var);
                if let Operand::ConstInt(lo, _) = start {
                    if let Ok(lo) = i128::try_from(*lo) {
                        let resolved_end = match end {
                            LoopBound::SliceLen(slice_name) => Some((slice_name.clone(), 0i64)),
                            LoopBound::Operand(Operand::Var(end_var)) => env
                                .get_slice_len_offset(end_var)
                                .map(|(s, o)| (s.to_string(), o)),
                            _ => None,
                        };
                        if let Some((slice_name, end_offset)) = resolved_end {
                            inner_env.set_var_type(var.clone(), IntType::Usize);
                            inner_env.set_interval(
                                var.clone(),
                                Interval {
                                    lo: Some(lo),
                                    hi: IntType::Usize.bounds().hi,
                                },
                            );
                            let hi_offset = if *inclusive {
                                0i64.checked_sub(end_offset).and_then(|v| v.checked_sub(1))
                            } else {
                                0i64.checked_sub(end_offset)
                            };
                            if let Some(hi_offset) = hi_offset {
                                inner_env.assert_var_lt_slice_len_offset(
                                    var,
                                    &slice_name,
                                    hi_offset,
                                );
                            }
                        } else if lo == 0 && !*inclusive {
                            inner_env.set_var_type(var.clone(), IntType::Usize);
                            inner_env.set_interval(var.clone(), IntType::Usize.bounds());
                        } else {
                            inner_env.set_interval(var.clone(), Interval::at_least(lo));
                        }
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
                let cond_ty = infer_rvalue_int_type(cond, &inner_env, ctx);
                let cond_float = is_float_rvalue(cond, ctx);
                verify_rvalue_bounds(cond, cond_ty, cond_float, &inner_env, ctx);
                verify_stmts(body, &mut inner_env, ctx);
                *env = env.join(&inner_env);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_ty = infer_rvalue_int_type(cond, env, ctx);
                let cond_float = is_float_rvalue(cond, ctx);
                verify_rvalue_bounds(cond, cond_ty, cond_float, env, ctx);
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

fn verify_rvalue_bounds(
    rv: &Rvalue,
    target_ty: Option<IntType>,
    is_float: bool,
    env: &ConstraintEnv,
    ctx: &mut VerifyCtx<'_>,
) {
    match rv {
        Rvalue::IndexRead {
            slice,
            index,
            checked,
        } => {
            if *checked {
                ctx.checked_accesses += 1;
                if ctx.is_total {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: format!(
                            "checked read from `{slice}[{index}]` may panic in #[total] function"
                        ),
                    });
                }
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
                if ctx.is_total && !sig.is_total {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: format!(
                            "#[total] function `{}` cannot call non-total function `{callee}`",
                            ctx.func_name
                        ),
                    });
                }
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
            } else if ctx.is_total {
                ctx.errors.push(VerificationError {
                    function: ctx.func_name.to_string(),
                    kind: VerificationKind::Totality,
                    message: format!(
                        "#[total] function `{}` cannot call unverified external function `{callee}`",
                        ctx.func_name
                    ),
                });
            }
        }
        Rvalue::Binary { op, lhs, rhs } if ctx.is_total && !is_float => match op {
            BinOp::Div | BinOp::Rem => {
                if !is_operand_non_zero(rhs, env) {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: format!(
                            "division/remainder by potentially zero divisor `{rhs}` is not permitted in #[total] function"
                        ),
                    });
                }
                let may_div_overflow = match target_ty {
                    Some(t) if t.is_signed() => {
                        let l = eval_operand_interval(lhs, env);
                        let r = eval_operand_interval(rhs, env);
                        t.bounds().lo.is_some_and(|min| l.contains_value(min))
                            && r.contains_value(-1)
                    }
                    None => true,
                    Some(_) => false,
                };
                if may_div_overflow {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: format!(
                            "signed division/remainder `{lhs} {} {rhs}` may overflow MIN / -1 in #[total] function",
                            op.as_str()
                        ),
                    });
                }
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                let l = eval_operand_interval(lhs, env);
                let r = eval_operand_interval(rhs, env);
                let (_, may_overflow) = match op {
                    BinOp::Add => l.checked_add_for_type(r, target_ty),
                    BinOp::Sub => l.checked_sub_for_type(r, target_ty),
                    BinOp::Mul => l.checked_mul_for_type(r, target_ty),
                    _ => unreachable!(),
                };
                if may_overflow {
                    ctx.errors.push(VerificationError {
                        function: ctx.func_name.to_string(),
                        kind: VerificationKind::Totality,
                        message: format!(
                            "unguarded integer overflow in `{lhs} {} {rhs}` is not permitted in #[total] function",
                            op.as_str()
                        ),
                    });
                }
            }
            _ => {}
        },
        Rvalue::Unary {
            op: UnaryOp::Neg,
            operand,
        } if ctx.is_total && !is_float => {
            let iv = eval_operand_interval(operand, env);
            let (_, may_overflow) = iv.checked_neg_for_type(target_ty);
            if may_overflow {
                ctx.errors.push(VerificationError {
                    function: ctx.func_name.to_string(),
                    kind: VerificationKind::Totality,
                    message: format!(
                        "unguarded integer negation overflow in `-{operand}` is not permitted in #[total] function"
                    ),
                });
            }
        }
        _ => {}
    }
}

fn collect_callees_in_stmts<'a>(stmts: &'a [MirStmt], out: &mut HashSet<&'a str>) {
    for stmt in stmts {
        match stmt {
            MirStmt::Let { rvalue, .. } | MirStmt::Assign { rvalue, .. } => {
                if let Rvalue::Call { callee, .. } = rvalue {
                    out.insert(callee.as_str());
                }
            }
            MirStmt::ForLoop { body, .. } => {
                collect_callees_in_stmts(body, out);
            }
            MirStmt::WhileLoop { cond, body } => {
                if let Rvalue::Call { callee, .. } = cond {
                    out.insert(callee.as_str());
                }
                collect_callees_in_stmts(body, out);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if let Rvalue::Call { callee, .. } = cond {
                    out.insert(callee.as_str());
                }
                collect_callees_in_stmts(then_body, out);
                collect_callees_in_stmts(else_body, out);
            }
            _ => {}
        }
    }
}

fn check_totality_recursion(
    func_name: &str,
    call_graph: &HashMap<&str, HashSet<&str>>,
    errors: &mut Vec<VerificationError>,
) {
    let Some(direct) = call_graph.get(func_name) else {
        return;
    };
    if direct.contains(func_name) {
        errors.push(VerificationError {
            function: func_name.to_string(),
            kind: VerificationKind::Totality,
            message: format!(
                "direct recursion in #[total] function `{func_name}` is not permitted"
            ),
        });
        return;
    }

    let mut visited: HashSet<&str> = HashSet::new();
    let mut stack: Vec<&str> = direct.iter().copied().collect();
    while let Some(node) = stack.pop() {
        if node == func_name {
            errors.push(VerificationError {
                function: func_name.to_string(),
                kind: VerificationKind::Totality,
                message: format!(
                    "mutual recursion involving #[total] function `{func_name}` is not permitted"
                ),
            });
            return;
        }
        if visited.insert(node) {
            if let Some(nexts) = call_graph.get(node) {
                for &next in nexts {
                    stack.push(next);
                }
            }
        }
    }
}

fn is_float_type(ty: &TypeRef) -> bool {
    matches!(ty, TypeRef::Named(name) if matches!(name.as_str(), "f32" | "f64"))
}

fn is_float_operand(op: &Operand, ctx: &VerifyCtx<'_>) -> bool {
    match op {
        Operand::ConstFloat(_, _) => true,
        Operand::Var(name) => ctx.float_vars.contains(name),
        _ => false,
    }
}

fn is_float_rvalue(rv: &Rvalue, ctx: &VerifyCtx<'_>) -> bool {
    match rv {
        Rvalue::Use(op) | Rvalue::Unary { operand: op, .. } => is_float_operand(op, ctx),
        Rvalue::Binary { lhs, rhs, .. } => is_float_operand(lhs, ctx) || is_float_operand(rhs, ctx),
        Rvalue::IndexRead { slice, .. } => ctx.float_slices.contains(slice),
        Rvalue::Cast { ty, .. } => is_float_type(ty),
        Rvalue::Call { callee, .. } => ctx
            .callees
            .get(callee.as_str())
            .is_some_and(|sig| sig.ret_is_float),
        Rvalue::SliceLen(_) => false,
    }
}

fn infer_operand_int_type(op: &Operand, env: &ConstraintEnv) -> Option<IntType> {
    match op {
        Operand::Var(v) => env.get_var_type(v),
        Operand::ConstInt(_, Some(suffix)) => Some(IntType::from_suffix(*suffix)),
        _ => None,
    }
}

fn infer_rvalue_int_type(rv: &Rvalue, env: &ConstraintEnv, ctx: &VerifyCtx<'_>) -> Option<IntType> {
    match rv {
        Rvalue::Use(op) => infer_operand_int_type(op, env),
        Rvalue::Unary {
            op: UnaryOp::Neg,
            operand,
        } => infer_operand_int_type(operand, env)
            .or_else(|| matches!(operand, Operand::ConstInt(_, None)).then_some(IntType::I64)),
        Rvalue::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem | BinOp::BitXor,
            lhs,
            rhs,
        } => infer_operand_int_type(lhs, env)
            .or_else(|| infer_operand_int_type(rhs, env))
            .or_else(|| {
                (matches!(lhs, Operand::ConstInt(_, None))
                    && matches!(rhs, Operand::ConstInt(_, None)))
                .then_some(IntType::I64)
            }),
        Rvalue::IndexRead { slice, .. } => env.get_slice_elem_type(slice),
        Rvalue::SliceLen(_) => Some(IntType::Usize),
        Rvalue::Cast { ty, .. } => IntType::from_type_ref(ty),
        Rvalue::Call { callee, .. } => ctx
            .callees
            .get(callee.as_str())
            .and_then(|sig| sig.ret_int_ty),
        _ => None,
    }
}

fn is_operand_non_zero(op: &Operand, env: &ConstraintEnv) -> bool {
    match op {
        Operand::ConstInt(k, _) => *k != 0,
        Operand::Var(v) => env.is_var_non_zero(v),
        _ => false,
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
        Operand::ConstInt(v, suffix) => Expr {
            kind: ExprKind::IntLit(*v, *suffix),
            span,
        },
        Operand::ConstFloat(v, suffix) => Expr {
            kind: ExprKind::FloatLit(*v, *suffix),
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
            Some(Operand::ConstInt(v, suffix)) => ExprKind::IntLit(*v, *suffix),
            Some(Operand::ConstFloat(v, suffix)) => ExprKind::FloatLit(*v, *suffix),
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
        ExprKind::IntLit(v, suffix) => match suffix {
            Some(s) => format!("{v}{s}"),
            None => v.to_string(),
        },
        ExprKind::FloatLit(v, suffix) => match suffix {
            Some(s) => format!("{v}{s}"),
            None => v.to_string(),
        },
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
        Operand::ConstInt(k, _) => env.is_const_in_bounds(*k, slice),
        _ => false,
    }
}

fn derive_slice_len_offset(rvalue: &Rvalue, env: &ConstraintEnv) -> Option<(String, i64)> {
    match rvalue {
        Rvalue::SliceLen(slice) => Some((slice.clone(), 0)),
        Rvalue::Use(Operand::Var(src)) => env
            .get_slice_len_offset(src)
            .map(|(slice, off)| (slice.to_string(), off)),
        Rvalue::Binary {
            op: BinOp::Add,
            lhs: Operand::Var(src),
            rhs: Operand::ConstInt(c, _),
        }
        | Rvalue::Binary {
            op: BinOp::Add,
            lhs: Operand::ConstInt(c, _),
            rhs: Operand::Var(src),
        } => {
            let (slice, off) = env.get_slice_len_offset(src)?;
            let c = i64::try_from(*c).ok()?;
            let new_off = off.checked_add(c)?;
            Some((slice.to_string(), new_off))
        }
        Rvalue::Binary {
            op: BinOp::Sub,
            lhs: Operand::Var(src),
            rhs: Operand::ConstInt(c, _),
        } => {
            let (slice, off) = env.get_slice_len_offset(src)?;
            let c = i64::try_from(*c).ok()?;
            let new_off = off.checked_sub(c)?;
            Some((slice.to_string(), new_off))
        }
        _ => None,
    }
}

fn derive_affine_bounds(
    rvalue: &Rvalue,
    env: &ConstraintEnv,
) -> (Option<i128>, Vec<(String, i64)>) {
    match rvalue {
        Rvalue::Use(Operand::Var(src)) => {
            let offsets = env.get_var_lt_slice_len_offsets(src).into_iter().collect();
            (None, offsets)
        }
        Rvalue::Binary {
            op: BinOp::Add,
            lhs: Operand::Var(src),
            rhs: Operand::ConstInt(c, _),
        }
        | Rvalue::Binary {
            op: BinOp::Add,
            lhs: Operand::ConstInt(c, _),
            rhs: Operand::Var(src),
        } => {
            let Ok(c) = i64::try_from(*c) else {
                return (None, Vec::new());
            };
            let src_offsets = env.get_var_lt_slice_len_offsets(src);
            if src_offsets.is_empty() {
                return (None, Vec::new());
            }
            let src_lo = env.get_interval(src).lo.and_then(|l| i64::try_from(l).ok());
            let new_lo = src_lo.and_then(|lo| lo.checked_add(c));
            let mut out = Vec::new();
            let mut has_non_neg_hi = false;
            for (slice, hi_offset) in src_offsets {
                let Some(new_hi) = hi_offset.checked_sub(c) else {
                    continue;
                };
                let safe = if c == 0 {
                    true
                } else if c > 0 {
                    src_lo.is_some_and(|lo| lo >= 0) && new_hi >= 0
                } else {
                    new_lo.is_some_and(|l| l >= 0)
                };
                if safe {
                    if new_hi >= 0 {
                        has_non_neg_hi = true;
                    }
                    out.push((slice, new_hi));
                }
            }
            let tightened_lo = if has_non_neg_hi {
                new_lo.filter(|&l| l >= 0).map(i128::from)
            } else {
                None
            };
            (tightened_lo, out)
        }
        Rvalue::Binary {
            op: BinOp::Sub,
            lhs: Operand::Var(src),
            rhs: Operand::ConstInt(c, _),
        } => {
            let Ok(c) = i64::try_from(*c) else {
                return (None, Vec::new());
            };
            let src_offsets = env.get_var_lt_slice_len_offsets(src);
            if src_offsets.is_empty() {
                return (None, Vec::new());
            }
            let src_lo = env.get_interval(src).lo.and_then(|l| i64::try_from(l).ok());
            let new_lo = src_lo.and_then(|lo| lo.checked_sub(c));
            let mut out = Vec::new();
            let mut has_non_neg_hi = false;
            for (slice, hi_offset) in src_offsets {
                let Some(new_hi) = hi_offset.checked_add(c) else {
                    continue;
                };
                let safe = if c == 0 {
                    true
                } else if c > 0 {
                    new_lo.is_some_and(|l| l >= 0)
                } else {
                    src_lo.is_some_and(|lo| lo >= 0) && new_hi >= 0
                };
                if safe {
                    if new_hi >= 0 {
                        has_non_neg_hi = true;
                    }
                    out.push((slice, new_hi));
                }
            }
            let tightened_lo = if has_non_neg_hi {
                new_lo.filter(|&l| l >= 0).map(i128::from)
            } else {
                None
            };
            (tightened_lo, out)
        }
        _ => (None, Vec::new()),
    }
}

fn eval_operand_interval(op: &Operand, env: &ConstraintEnv) -> Interval {
    match op {
        Operand::ConstInt(k, _) => {
            i128::try_from(*k).map_or(Interval::at_least(i128::MAX), Interval::exact)
        }
        Operand::Var(v) => env.get_interval(v),
        _ => Interval::TOP,
    }
}

fn eval_rvalue_interval(rv: &Rvalue, target_ty: Option<IntType>, env: &ConstraintEnv) -> Interval {
    match rv {
        Rvalue::Use(op) => eval_operand_interval(op, env),
        Rvalue::Binary { op, lhs, rhs } => {
            let l = eval_operand_interval(lhs, env);
            let r = eval_operand_interval(rhs, env);
            match op {
                BinOp::Add => l.interval_add(r, target_ty),
                BinOp::Sub => l.interval_sub(r, target_ty),
                BinOp::Mul => l.interval_mul(r, target_ty),
                _ => target_ty.map_or(Interval::TOP, IntType::bounds),
            }
        }
        Rvalue::Unary {
            op: UnaryOp::Neg,
            operand,
        } => {
            let iv = eval_operand_interval(operand, env);
            iv.interval_neg(target_ty)
        }
        Rvalue::SliceLen(slice) => Interval {
            lo: Some(env.min_len(slice)),
            hi: IntType::Usize.bounds().hi,
        },
        Rvalue::Cast { operand, ty } => {
            let iv = eval_operand_interval(operand, env);
            match IntType::from_type_ref(ty) {
                Some(int_ty) if int_ty.contains_interval(iv) => iv,
                Some(int_ty) => int_ty.bounds(),
                None => Interval::TOP,
            }
        }
        _ => target_ty.map_or(Interval::TOP, IntType::bounds),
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
        if let (ExprKind::Ident(name), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
            if name == "result" {
                let ok = match op {
                    BinOp::Ge => ret_iv.is_ge_const(k),
                    BinOp::Gt => ret_iv.is_gt_const(k),
                    BinOp::Le => ret_iv.is_le_const(k),
                    BinOp::Lt => ret_iv.is_lt_const(k),
                    BinOp::Eq => ret_iv.is_eq_const(k),
                    BinOp::Ne => ret_iv.is_ne_const(k),
                    _ => {
                        return Err(format!(
                            "unsupported postcondition operator `{}` in `{}`",
                            op.as_str(),
                            format_expr(post)
                        ));
                    }
                };
                if !ok {
                    return Err(format!(
                        "postcondition `result {} {k}` cannot be proven for return interval [{:?}, {:?}]",
                        op.as_str(),
                        ret_iv.lo,
                        ret_iv.hi
                    ));
                }
                return Ok(());
            }
        }
    }
    Err(format!(
        "unsupported postcondition `{}`: verifier only proves `result <cmp> <int_const>`",
        format_expr(post)
    ))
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
