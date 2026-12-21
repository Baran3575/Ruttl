use std::collections::{HashMap, HashSet};

use ruttl_frontend::ast::{BinOp, Expr, ExprKind, UnaryOp};

/// Closed integer interval `[lo, hi]` with `None` representing +/- infinity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub lo: Option<i64>,
    pub hi: Option<i64>,
}

impl Interval {
    pub const TOP: Self = Self { lo: None, hi: None };

    pub const fn exact(v: i64) -> Self {
        Self {
            lo: Some(v),
            hi: Some(v),
        }
    }

    pub const fn at_least(lo: i64) -> Self {
        Self {
            lo: Some(lo),
            hi: None,
        }
    }

    pub fn join(self, other: Self) -> Self {
        let lo = match (self.lo, other.lo) {
            (Some(a), Some(b)) => Some(a.min(b)),
            _ => None,
        };
        let hi = match (self.hi, other.hi) {
            (Some(a), Some(b)) => Some(a.max(b)),
            _ => None,
        };
        Self { lo, hi }
    }

    pub fn interval_add(self, other: Self) -> Self {
        let lo = self.lo.zip(other.lo).and_then(|(a, b)| a.checked_add(b));
        let hi = self.hi.zip(other.hi).and_then(|(a, b)| a.checked_add(b));
        Self { lo, hi }
    }

    pub fn interval_sub(self, other: Self) -> Self {
        let lo = self.lo.zip(other.hi).and_then(|(a, b)| a.checked_sub(b));
        let hi = self.hi.zip(other.lo).and_then(|(a, b)| a.checked_sub(b));
        Self { lo, hi }
    }

    pub fn interval_mul(self, other: Self) -> Self {
        match (self.lo, self.hi, other.lo, other.hi) {
            (Some(a1), Some(a2), Some(b1), Some(b2)) => {
                let candidates = [
                    a1.checked_mul(b1),
                    a1.checked_mul(b2),
                    a2.checked_mul(b1),
                    a2.checked_mul(b2),
                ];
                if candidates.iter().all(Option::is_some) {
                    let vals: Vec<i64> = candidates.into_iter().flatten().collect();
                    return Self {
                        lo: vals.iter().copied().min(),
                        hi: vals.iter().copied().max(),
                    };
                }
                Self::TOP
            }
            (Some(a1), _, Some(b1), _) if a1 >= 0 && b1 >= 0 => Self::at_least(0),
            _ => Self::TOP,
        }
    }

    pub fn is_ge_const(self, k: i64) -> bool {
        self.lo.is_some_and(|lo| lo >= k)
    }

    pub fn is_gt_const(self, k: i64) -> bool {
        self.lo.is_some_and(|lo| lo > k)
    }

    pub fn is_le_const(self, k: i64) -> bool {
        self.hi.is_some_and(|hi| hi <= k)
    }

    pub fn is_lt_const(self, k: i64) -> bool {
        self.hi.is_some_and(|hi| hi < k)
    }

    pub fn is_eq_const(self, k: i64) -> bool {
        self.lo == Some(k) && self.hi == Some(k)
    }
}

/// Relational + interval constraint environment used by the static verifier.
#[derive(Debug, Clone, Default)]
pub struct ConstraintEnv {
    pub intervals: HashMap<String, Interval>,
    /// Slices proven to have equal length.
    pub equal_lens: HashMap<String, HashSet<String>>,
    /// Variables proven to satisfy `var < slice.len()`.
    pub lt_slice_len: HashMap<String, HashSet<String>>,
    /// Proven minimum length of a slice (`slice.len() >= k`).
    pub min_slice_len: HashMap<String, i64>,
    /// Local/temporary variables known to equal `slice.len()`.
    pub slice_len_vars: HashMap<String, String>,
    /// Local/temporary boolean variables bound to pure condition expressions.
    pub bool_exprs: HashMap<String, Expr>,
}

impl ConstraintEnv {
    pub fn set_interval(&mut self, var: impl Into<String>, iv: Interval) {
        self.intervals.insert(var.into(), iv);
    }

    pub fn get_interval(&self, var: &str) -> Interval {
        self.intervals.get(var).copied().unwrap_or(Interval::TOP)
    }

    pub fn set_slice_len_var(&mut self, var: impl Into<String>, slice: impl Into<String>) {
        self.slice_len_vars.insert(var.into(), slice.into());
    }

    pub fn get_slice_len_var(&self, var: &str) -> Option<&str> {
        self.slice_len_vars.get(var).map(String::as_str)
    }

    pub fn set_bool_expr(&mut self, var: impl Into<String>, expr: Expr) {
        self.bool_exprs.insert(var.into(), expr);
    }

    pub fn get_bool_expr(&self, var: &str) -> Option<&Expr> {
        self.bool_exprs.get(var)
    }

    /// Invalidates all relational slice-bounds and interval knowledge for `var`.
    pub fn invalidate_var(&mut self, var: &str) {
        self.lt_slice_len.remove(var);
        self.intervals.remove(var);
        self.slice_len_vars.remove(var);
        self.bool_exprs.remove(var);
        self.bool_exprs
            .retain(|_, expr| !expr_mentions_ident(expr, var));
    }

    /// Computes the conservative lattice join of two constraint environments across control-flow merges.
    pub fn join(&self, other: &Self) -> Self {
        let mut intervals = HashMap::new();
        for (var, iv_a) in &self.intervals {
            if let Some(iv_b) = other.intervals.get(var) {
                let joined = iv_a.join(*iv_b);
                if joined != Interval::TOP {
                    intervals.insert(var.clone(), joined);
                }
            }
        }

        let mut equal_lens = HashMap::new();
        for (slice, group_a) in &self.equal_lens {
            if let Some(group_b) = other.equal_lens.get(slice) {
                let inter: HashSet<String> = group_a.intersection(group_b).cloned().collect();
                if inter.len() > 1 {
                    equal_lens.insert(slice.clone(), inter);
                }
            }
        }

        let mut lt_slice_len = HashMap::new();
        for (var, slices_a) in &self.lt_slice_len {
            if let Some(slices_b) = other.lt_slice_len.get(var) {
                let inter: HashSet<String> = slices_a.intersection(slices_b).cloned().collect();
                if !inter.is_empty() {
                    lt_slice_len.insert(var.clone(), inter);
                }
            }
        }

        let mut min_slice_len = HashMap::new();
        for (slice, &len_a) in &self.min_slice_len {
            if let Some(&len_b) = other.min_slice_len.get(slice) {
                min_slice_len.insert(slice.clone(), len_a.min(len_b));
            }
        }

        let mut slice_len_vars = HashMap::new();
        for (var, slice_a) in &self.slice_len_vars {
            if other.slice_len_vars.get(var) == Some(slice_a) {
                slice_len_vars.insert(var.clone(), slice_a.clone());
            }
        }

        let mut bool_exprs = HashMap::new();
        for (var, expr_a) in &self.bool_exprs {
            if other.bool_exprs.get(var) == Some(expr_a) {
                bool_exprs.insert(var.clone(), expr_a.clone());
            }
        }

        Self {
            intervals,
            equal_lens,
            lt_slice_len,
            min_slice_len,
            slice_len_vars,
            bool_exprs,
        }
    }

    pub fn add_equal_len(&mut self, a: &str, b: &str) {
        let mut group = HashSet::new();
        group.insert(a.to_string());
        group.insert(b.to_string());
        if let Some(ex) = self.equal_lens.get(a) {
            group.extend(ex.iter().cloned());
        }
        if let Some(ex) = self.equal_lens.get(b) {
            group.extend(ex.iter().cloned());
        }
        for s in &group {
            self.equal_lens.insert(s.clone(), group.clone());
        }
    }

    pub fn are_equal_len(&self, a: &str, b: &str) -> bool {
        a == b
            || self
                .equal_lens
                .get(a)
                .is_some_and(|group| group.contains(b))
    }

    pub fn min_len(&self, slice: &str) -> i64 {
        let mut min_v = self.min_slice_len.get(slice).copied().unwrap_or(0).max(0);
        if let Some(group) = self.equal_lens.get(slice) {
            for eq_slice in group {
                if let Some(&v) = self.min_slice_len.get(eq_slice) {
                    min_v = min_v.max(v);
                }
            }
        }
        min_v
    }

    pub fn assert_var_lt_slice_len(&mut self, var: &str, slice: &str) {
        let mut targets = HashSet::new();
        targets.insert(slice.to_string());
        if let Some(eqs) = self.equal_lens.get(slice) {
            targets.extend(eqs.iter().cloned());
        }
        self.lt_slice_len
            .entry(var.to_string())
            .or_default()
            .extend(targets);
    }

    pub fn is_var_lt_slice_len(&self, var: &str, slice: &str) -> bool {
        let Some(set) = self.lt_slice_len.get(var) else {
            return false;
        };
        if set.contains(slice) {
            return true;
        }
        self.equal_lens
            .get(slice)
            .is_some_and(|group| group.iter().any(|s| set.contains(s)))
    }

    pub fn assume_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => {
                self.assume_negated_expr(inner);
            }
            ExprKind::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => {
                self.assume_expr(lhs);
                self.assume_expr(rhs);
            }
            ExprKind::Binary {
                op: BinOp::Eq,
                lhs,
                rhs,
            } => {
                if let (Some(a), Some(b)) = (slice_len_target(lhs), slice_len_target(rhs)) {
                    self.add_equal_len(&a, &b);
                } else if let (Some(slice), Some(k)) = (slice_len_target(lhs), int_lit_value(rhs)) {
                    let e = self.min_slice_len.entry(slice).or_insert(0);
                    *e = (*e).max(k);
                } else if let (Some(k), Some(slice)) = (int_lit_value(lhs), slice_len_target(rhs)) {
                    let e = self.min_slice_len.entry(slice).or_insert(0);
                    *e = (*e).max(k);
                } else if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
                    self.set_interval(v.clone(), Interval::exact(k));
                } else if let (Some(k), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    self.set_interval(v.clone(), Interval::exact(k));
                }
            }
            ExprKind::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
            } => {
                if let (ExprKind::Ident(v), Some(slice)) = (&lhs.kind, slice_len_target(rhs)) {
                    self.assert_var_lt_slice_len(v, &slice);
                } else if let (Some(k), Some(slice)) = (int_lit_value(lhs), slice_len_target(rhs)) {
                    let e = self.min_slice_len.entry(slice).or_insert(0);
                    *e = (*e).max(k.saturating_add(1));
                } else if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
                    let cur = self.get_interval(v);
                    let hi = k.saturating_sub(1);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: cur.lo,
                            hi: Some(cur.hi.map_or(hi, |h| h.min(hi))),
                        },
                    );
                } else if let (Some(k), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    let cur = self.get_interval(v);
                    let lo = k.saturating_add(1);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: Some(cur.lo.map_or(lo, |l| l.max(lo))),
                            hi: cur.hi,
                        },
                    );
                }
            }
            ExprKind::Binary {
                op: BinOp::Le,
                lhs,
                rhs,
            } => {
                if let (Some(k), Some(slice)) = (int_lit_value(lhs), slice_len_target(rhs)) {
                    let e = self.min_slice_len.entry(slice).or_insert(0);
                    *e = (*e).max(k);
                } else if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
                    let cur = self.get_interval(v);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: cur.lo,
                            hi: Some(cur.hi.map_or(k, |h| h.min(k))),
                        },
                    );
                } else if let (Some(k), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    let cur = self.get_interval(v);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: Some(cur.lo.map_or(k, |l| l.max(k))),
                            hi: cur.hi,
                        },
                    );
                }
            }
            ExprKind::Binary {
                op: BinOp::Ge,
                lhs,
                rhs,
            } => {
                if let (Some(slice), Some(k)) = (slice_len_target(lhs), int_lit_value(rhs)) {
                    let e = self.min_slice_len.entry(slice).or_insert(0);
                    *e = (*e).max(k);
                } else if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
                    let cur = self.get_interval(v);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: Some(cur.lo.map_or(k, |l| l.max(k))),
                            hi: cur.hi,
                        },
                    );
                } else if let (Some(k), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    let cur = self.get_interval(v);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: cur.lo,
                            hi: Some(cur.hi.map_or(k, |h| h.min(k))),
                        },
                    );
                }
            }
            ExprKind::Binary {
                op: BinOp::Gt,
                lhs,
                rhs,
            } => {
                if let (Some(slice), ExprKind::Ident(v)) = (slice_len_target(lhs), &rhs.kind) {
                    self.assert_var_lt_slice_len(v, &slice);
                } else if let (Some(slice), Some(k)) = (slice_len_target(lhs), int_lit_value(rhs)) {
                    let e = self.min_slice_len.entry(slice).or_insert(0);
                    *e = (*e).max(k.saturating_add(1));
                } else if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
                    let cur = self.get_interval(v);
                    let lo = k.saturating_add(1);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: Some(cur.lo.map_or(lo, |l| l.max(lo))),
                            hi: cur.hi,
                        },
                    );
                } else if let (Some(k), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    let cur = self.get_interval(v);
                    let hi = k.saturating_sub(1);
                    self.set_interval(
                        v.clone(),
                        Interval {
                            lo: cur.lo,
                            hi: Some(cur.hi.map_or(hi, |h| h.min(hi))),
                        },
                    );
                }
            }
            _ => {}
        }
    }

    pub fn assume_negated_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => {
                self.assume_expr(inner);
            }
            ExprKind::Binary {
                op: BinOp::Or,
                lhs,
                rhs,
            } => {
                self.assume_negated_expr(lhs);
                self.assume_negated_expr(rhs);
            }
            ExprKind::Binary { op, lhs, rhs } => {
                if let Some(neg_op) = negate_comparison(*op) {
                    let negated = Expr {
                        kind: ExprKind::Binary {
                            op: neg_op,
                            lhs: lhs.clone(),
                            rhs: rhs.clone(),
                        },
                        span: expr.span,
                    };
                    self.assume_expr(&negated);
                }
            }
            _ => {}
        }
    }

    pub fn eval_expr_interval(&self, expr: &Expr) -> Interval {
        match &expr.kind {
            ExprKind::IntLit(k) => Interval::exact(*k),
            ExprKind::Ident(v) => {
                if let Some(slice) = self.slice_len_vars.get(v) {
                    Interval::at_least(self.min_len(slice))
                } else {
                    self.get_interval(v)
                }
            }
            ExprKind::MethodCall { .. } => {
                if let Some(slice) = slice_len_target(expr) {
                    Interval::at_least(self.min_len(&slice))
                } else {
                    Interval::TOP
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => {
                let iv = self.eval_expr_interval(inner);
                Interval {
                    lo: iv.hi.and_then(i64::checked_neg),
                    hi: iv.lo.and_then(i64::checked_neg),
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_expr_interval(lhs);
                let r = self.eval_expr_interval(rhs);
                match op {
                    BinOp::Add => l.interval_add(r),
                    BinOp::Sub => l.interval_sub(r),
                    BinOp::Mul => l.interval_mul(r),
                    _ => Interval::TOP,
                }
            }
            _ => Interval::TOP,
        }
    }

    /// Returns `true` iff `expr` is statically proven to hold under this environment.
    pub fn proves_expr(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::BoolLit(b) => *b,
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => match &inner.kind {
                ExprKind::BoolLit(b) => !*b,
                ExprKind::Unary {
                    op: UnaryOp::Not,
                    expr: inner2,
                } => self.proves_expr(inner2),
                ExprKind::Binary { op, lhs, rhs } => {
                    if let Some(neg_op) = negate_comparison(*op) {
                        let negated = Expr {
                            kind: ExprKind::Binary {
                                op: neg_op,
                                lhs: lhs.clone(),
                                rhs: rhs.clone(),
                            },
                            span: expr.span,
                        };
                        self.proves_expr(&negated)
                    } else {
                        false
                    }
                }
                _ => false,
            },
            ExprKind::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => self.proves_expr(lhs) && self.proves_expr(rhs),
            ExprKind::Binary {
                op: BinOp::Or,
                lhs,
                rhs,
            } => self.proves_expr(lhs) || self.proves_expr(rhs),
            ExprKind::Binary {
                op: BinOp::Eq,
                lhs,
                rhs,
            } => {
                if let (Some(a), Some(b)) = (slice_len_target(lhs), slice_len_target(rhs)) {
                    if self.are_equal_len(&a, &b) {
                        return true;
                    }
                }
                if let (ExprKind::Ident(a), ExprKind::Ident(b)) = (&lhs.kind, &rhs.kind) {
                    if a == b {
                        return true;
                    }
                }
                let l = self.eval_expr_interval(lhs);
                let r = self.eval_expr_interval(rhs);
                l.lo.is_some() && l.lo == l.hi && l == r
            }
            ExprKind::Binary {
                op: BinOp::Ne,
                lhs,
                rhs,
            } => {
                let l = self.eval_expr_interval(lhs);
                let r = self.eval_expr_interval(rhs);
                l.hi.zip(r.lo).is_some_and(|(a, b)| a < b)
                    || r.hi.zip(l.lo).is_some_and(|(a, b)| a < b)
            }
            ExprKind::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
            } => self.proves_lt(lhs, rhs),
            ExprKind::Binary {
                op: BinOp::Le,
                lhs,
                rhs,
            } => self.proves_le(lhs, rhs),
            ExprKind::Binary {
                op: BinOp::Gt,
                lhs,
                rhs,
            } => self.proves_lt(rhs, lhs),
            ExprKind::Binary {
                op: BinOp::Ge,
                lhs,
                rhs,
            } => self.proves_le(rhs, lhs),
            _ => false,
        }
    }

    fn proves_lt(&self, lhs: &Expr, rhs: &Expr) -> bool {
        if let (ExprKind::Ident(v), Some(slice)) = (&lhs.kind, slice_len_target(rhs)) {
            if self.is_var_lt_slice_len(v, &slice) {
                return true;
            }
        }
        let l = self.eval_expr_interval(lhs);
        let r = self.eval_expr_interval(rhs);
        l.hi.zip(r.lo).is_some_and(|(a, b)| a < b)
    }

    fn proves_le(&self, lhs: &Expr, rhs: &Expr) -> bool {
        if let (Some(a), Some(b)) = (slice_len_target(lhs), slice_len_target(rhs)) {
            if self.are_equal_len(&a, &b) {
                return true;
            }
        }
        if let (ExprKind::Ident(v), Some(slice)) = (&lhs.kind, slice_len_target(rhs)) {
            if self.is_var_lt_slice_len(v, &slice) {
                return true;
            }
        }
        if let (ExprKind::Ident(a), ExprKind::Ident(b)) = (&lhs.kind, &rhs.kind) {
            if a == b {
                return true;
            }
        }
        let l = self.eval_expr_interval(lhs);
        let r = self.eval_expr_interval(rhs);
        l.hi.zip(r.lo).is_some_and(|(a, b)| a <= b)
    }

    pub fn is_var_in_bounds(&self, var: &str, slice: &str) -> bool {
        let non_neg = self.get_interval(var).lo.is_some_and(|lo| lo >= 0);
        non_neg && self.is_var_lt_slice_len(var, slice)
    }

    pub fn is_const_in_bounds(&self, idx: i64, slice: &str) -> bool {
        idx >= 0 && idx < self.min_len(slice)
    }
}

fn negate_comparison(op: BinOp) -> Option<BinOp> {
    match op {
        BinOp::Lt => Some(BinOp::Ge),
        BinOp::Le => Some(BinOp::Gt),
        BinOp::Gt => Some(BinOp::Le),
        BinOp::Ge => Some(BinOp::Lt),
        BinOp::Eq => Some(BinOp::Ne),
        BinOp::Ne => Some(BinOp::Eq),
        _ => None,
    }
}

pub fn expr_mentions_ident(expr: &Expr, target: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(name) => name == target,
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => {
            expr_mentions_ident(expr, target)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_ident(lhs, target) || expr_mentions_ident(rhs, target)
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_mentions_ident(receiver, target)
                || args.iter().any(|a| expr_mentions_ident(a, target))
        }
        ExprKind::Index { base, index } => {
            expr_mentions_ident(base, target) || expr_mentions_ident(index, target)
        }
        ExprKind::Call { args, .. } | ExprKind::ArrayLit(args) => {
            args.iter().any(|a| expr_mentions_ident(a, target))
        }
        _ => false,
    }
}

pub fn slice_len_target(expr: &Expr) -> Option<String> {
    if let ExprKind::MethodCall {
        receiver,
        method,
        args,
    } = &expr.kind
    {
        if method == "len" && args.is_empty() {
            if let ExprKind::Ident(name) = &receiver.kind {
                return Some(name.clone());
            }
        }
    }
    None
}

fn int_lit_value(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::IntLit(k) => Some(*k),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => int_lit_value(expr).and_then(i64::checked_neg),
        _ => None,
    }
}
