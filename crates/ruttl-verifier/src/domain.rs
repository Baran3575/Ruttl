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
}

impl ConstraintEnv {
    pub fn set_interval(&mut self, var: impl Into<String>, iv: Interval) {
        self.intervals.insert(var.into(), iv);
    }

    pub fn get_interval(&self, var: &str) -> Interval {
        self.intervals.get(var).copied().unwrap_or(Interval::TOP)
    }

    /// Invalidates all relational slice-bounds and interval knowledge for `var`.
    pub fn invalidate_var(&mut self, var: &str) {
        self.lt_slice_len.remove(var);
        self.intervals.remove(var);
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

        Self {
            intervals,
            equal_lens,
            lt_slice_len,
            min_slice_len,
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

    pub fn assume_expr(&mut self, expr: &Expr) {
        match &expr.kind {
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
                } else if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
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
                if let (ExprKind::Ident(v), Some(k)) = (&lhs.kind, int_lit_value(rhs)) {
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
                }
            }
            ExprKind::Binary {
                op: BinOp::Gt,
                lhs,
                rhs,
            } => {
                if let (Some(slice), Some(k)) = (slice_len_target(lhs), int_lit_value(rhs)) {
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
                }
            }
            _ => {}
        }
    }

    pub fn is_var_in_bounds(&self, var: &str, slice: &str) -> bool {
        let non_neg = self.get_interval(var).lo.is_some_and(|lo| lo >= 0);
        let lt_len = self
            .lt_slice_len
            .get(var)
            .is_some_and(|set| set.contains(slice));
        non_neg && lt_len
    }

    pub fn is_const_in_bounds(&self, idx: i64, slice: &str) -> bool {
        idx >= 0
            && self
                .min_slice_len
                .get(slice)
                .is_some_and(|&min_len| idx < min_len)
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
