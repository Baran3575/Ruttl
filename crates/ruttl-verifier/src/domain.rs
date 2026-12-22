use std::collections::{HashMap, HashSet};

use ruttl_frontend::ast::{BinOp, Expr, ExprKind, IntSuffix, TypeRef, UnaryOp};

/// Fixed-width integer type tracked by the static verifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntType {
    I8,
    I16,
    I32,
    I64,
    I128,
    Isize,
    U8,
    U16,
    U32,
    U64,
    U128,
    Usize,
}

impl IntType {
    pub fn from_type_ref(ty: &TypeRef) -> Option<Self> {
        let TypeRef::Named(name) = ty else {
            return None;
        };
        match name.as_str() {
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "i64" => Some(Self::I64),
            "i128" => Some(Self::I128),
            "isize" => Some(Self::Isize),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" => Some(Self::U32),
            "u64" => Some(Self::U64),
            "u128" => Some(Self::U128),
            "usize" => Some(Self::Usize),
            _ => None,
        }
    }

    pub const fn from_suffix(suffix: IntSuffix) -> Self {
        match suffix {
            IntSuffix::I8 => Self::I8,
            IntSuffix::I16 => Self::I16,
            IntSuffix::I32 => Self::I32,
            IntSuffix::I64 => Self::I64,
            IntSuffix::I128 => Self::I128,
            IntSuffix::Isize => Self::Isize,
            IntSuffix::U8 => Self::U8,
            IntSuffix::U16 => Self::U16,
            IntSuffix::U32 => Self::U32,
            IntSuffix::U64 => Self::U64,
            IntSuffix::U128 => Self::U128,
            IntSuffix::Usize => Self::Usize,
        }
    }

    pub const fn is_unsigned(self) -> bool {
        matches!(
            self,
            Self::U8 | Self::U16 | Self::U32 | Self::U64 | Self::U128 | Self::Usize
        )
    }

    pub const fn is_signed(self) -> bool {
        !self.is_unsigned()
    }

    /// Full representable interval for this integer type.
    /// `u128::MAX` exceeds `i128::MAX`, so `U128` uses `hi: None`.
    pub const fn bounds(self) -> Interval {
        match self {
            Self::I8 => Interval {
                lo: Some(i8::MIN as i128),
                hi: Some(i8::MAX as i128),
            },
            Self::I16 => Interval {
                lo: Some(i16::MIN as i128),
                hi: Some(i16::MAX as i128),
            },
            Self::I32 => Interval {
                lo: Some(i32::MIN as i128),
                hi: Some(i32::MAX as i128),
            },
            Self::I64 => Interval {
                lo: Some(i64::MIN as i128),
                hi: Some(i64::MAX as i128),
            },
            Self::I128 => Interval {
                lo: Some(i128::MIN),
                hi: Some(i128::MAX),
            },
            Self::Isize => Interval {
                lo: Some(isize::MIN as i128),
                hi: Some(isize::MAX as i128),
            },
            Self::U8 => Interval {
                lo: Some(0),
                hi: Some(u8::MAX as i128),
            },
            Self::U16 => Interval {
                lo: Some(0),
                hi: Some(u16::MAX as i128),
            },
            Self::U32 => Interval {
                lo: Some(0),
                hi: Some(u32::MAX as i128),
            },
            Self::U64 => Interval {
                lo: Some(0),
                hi: Some(u64::MAX as i128),
            },
            Self::Usize => Interval {
                lo: Some(0),
                hi: Some(usize::MAX as i128),
            },
            Self::U128 => Interval {
                lo: Some(0),
                hi: None,
            },
        }
    }

    /// Returns `true` iff every value in `iv` is statically known to fit in `self`.
    pub fn contains_interval(self, iv: Interval) -> bool {
        let (Some(lo), Some(hi)) = (iv.lo, iv.hi) else {
            return false;
        };
        let bounds = self.bounds();
        let lo_ok = bounds.lo.is_none_or(|min| lo >= min);
        let hi_ok = bounds.hi.is_none_or(|max| hi <= max);
        lo_ok && hi_ok
    }
}

/// Closed integer interval `[lo, hi]` backed by `i128`, with `None` representing +/- infinity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub lo: Option<i128>,
    pub hi: Option<i128>,
}

impl Interval {
    pub const TOP: Self = Self { lo: None, hi: None };

    pub const fn exact(v: i128) -> Self {
        Self {
            lo: Some(v),
            hi: Some(v),
        }
    }

    pub const fn at_least(lo: i128) -> Self {
        Self {
            lo: Some(lo),
            hi: None,
        }
    }

    pub const fn for_int_type(ty: IntType) -> Self {
        ty.bounds()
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

    pub fn intersect(self, other: Self) -> Self {
        let lo = match (self.lo, other.lo) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let hi = match (self.hi, other.hi) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Self { lo, hi }
    }

    fn widen_on_overflow(raw: Self, ty: Option<IntType>) -> (Self, bool) {
        match ty {
            Some(int_ty) => {
                if int_ty.contains_interval(raw) {
                    (raw, false)
                } else {
                    (int_ty.bounds(), true)
                }
            }
            None => (Self::TOP, true),
        }
    }

    pub fn checked_add_for_type(self, other: Self, ty: Option<IntType>) -> (Self, bool) {
        let raw = Self {
            lo: self.lo.zip(other.lo).and_then(|(a, b)| a.checked_add(b)),
            hi: self.hi.zip(other.hi).and_then(|(a, b)| a.checked_add(b)),
        };
        Self::widen_on_overflow(raw, ty)
    }

    pub fn checked_sub_for_type(self, other: Self, ty: Option<IntType>) -> (Self, bool) {
        let raw = Self {
            lo: self.lo.zip(other.hi).and_then(|(a, b)| a.checked_sub(b)),
            hi: self.hi.zip(other.lo).and_then(|(a, b)| a.checked_sub(b)),
        };
        Self::widen_on_overflow(raw, ty)
    }

    pub fn checked_mul_for_type(self, other: Self, ty: Option<IntType>) -> (Self, bool) {
        if self.is_eq_const(0) || other.is_eq_const(0) {
            return (Self::exact(0), false);
        }
        let raw = match (self.lo, self.hi, other.lo, other.hi) {
            (Some(a1), Some(a2), Some(b1), Some(b2)) => {
                let candidates = [
                    a1.checked_mul(b1),
                    a1.checked_mul(b2),
                    a2.checked_mul(b1),
                    a2.checked_mul(b2),
                ];
                if candidates.iter().all(Option::is_some) {
                    let vals: Vec<i128> = candidates.into_iter().flatten().collect();
                    Self {
                        lo: vals.iter().copied().min(),
                        hi: vals.iter().copied().max(),
                    }
                } else {
                    Self::TOP
                }
            }
            _ => Self::TOP,
        };
        Self::widen_on_overflow(raw, ty)
    }

    pub fn checked_neg_for_type(self, ty: Option<IntType>) -> (Self, bool) {
        let raw = Self {
            lo: self.hi.and_then(i128::checked_neg),
            hi: self.lo.and_then(i128::checked_neg),
        };
        Self::widen_on_overflow(raw, ty)
    }

    pub fn interval_add(self, other: Self, ty: Option<IntType>) -> Self {
        self.checked_add_for_type(other, ty).0
    }

    pub fn interval_sub(self, other: Self, ty: Option<IntType>) -> Self {
        self.checked_sub_for_type(other, ty).0
    }

    pub fn interval_mul(self, other: Self, ty: Option<IntType>) -> Self {
        self.checked_mul_for_type(other, ty).0
    }

    pub fn interval_neg(self, ty: Option<IntType>) -> Self {
        self.checked_neg_for_type(ty).0
    }

    pub fn is_ge_const(self, k: i128) -> bool {
        self.lo.is_some_and(|lo| lo >= k)
    }

    pub fn is_gt_const(self, k: i128) -> bool {
        self.lo.is_some_and(|lo| lo > k)
    }

    pub fn is_le_const(self, k: i128) -> bool {
        self.hi.is_some_and(|hi| hi <= k)
    }

    pub fn is_lt_const(self, k: i128) -> bool {
        self.hi.is_some_and(|hi| hi < k)
    }

    pub fn is_eq_const(self, k: i128) -> bool {
        self.lo == Some(k) && self.hi == Some(k)
    }

    pub fn is_ne_const(self, k: i128) -> bool {
        self.is_lt_const(k) || self.is_gt_const(k)
    }

    pub fn excludes_zero(self) -> bool {
        self.is_ne_const(0)
    }

    pub fn contains_value(self, k: i128) -> bool {
        self.lo.is_none_or(|lo| lo <= k) && self.hi.is_none_or(|hi| hi >= k)
    }
}

/// Relational + interval constraint environment used by the static verifier.
#[derive(Debug, Clone, Default)]
pub struct ConstraintEnv {
    pub intervals: HashMap<String, Interval>,
    /// Integer width and signedness tracked per variable.
    pub var_types: HashMap<String, IntType>,
    /// Integer element type tracked per slice parameter.
    pub slice_elem_types: HashMap<String, IntType>,
    /// Variables statically proven to be non-zero (`var != 0`).
    pub non_zero_vars: HashSet<String>,
    /// Slices proven to have equal length.
    pub equal_lens: HashMap<String, HashSet<String>>,
    /// Variables proven to satisfy `var < slice.len()`.
    pub lt_slice_len: HashMap<String, HashSet<String>>,
    /// Variables proven to satisfy `var + hi_offset < slice.len()`.
    /// Maps `var -> (slice -> hi_offset)`. Larger `hi_offset` is a tighter upper bound.
    pub lt_slice_len_offsets: HashMap<String, HashMap<String, i64>>,
    /// Proven minimum length of a slice (`slice.len() >= k`).
    pub min_slice_len: HashMap<String, i128>,
    /// Local/temporary variables known to equal `slice.len()`.
    pub slice_len_vars: HashMap<String, String>,
    /// Local/temporary variables known to equal `slice.len() + offset`.
    pub slice_len_offsets: HashMap<String, (String, i64)>,
    /// Local/temporary boolean variables bound to pure condition expressions.
    pub bool_exprs: HashMap<String, Expr>,
}

impl ConstraintEnv {
    pub fn set_var_type(&mut self, var: impl Into<String>, ty: IntType) {
        self.var_types.insert(var.into(), ty);
    }

    pub fn get_var_type(&self, var: &str) -> Option<IntType> {
        self.var_types.get(var).copied()
    }

    pub fn is_var_unsigned(&self, var: &str) -> bool {
        self.var_types.get(var).is_some_and(|ty| ty.is_unsigned())
    }

    pub fn set_slice_elem_type(&mut self, slice: impl Into<String>, ty: IntType) {
        self.slice_elem_types.insert(slice.into(), ty);
    }

    pub fn get_slice_elem_type(&self, slice: &str) -> Option<IntType> {
        self.slice_elem_types.get(slice).copied()
    }

    pub fn is_var_non_zero(&self, var: &str) -> bool {
        self.non_zero_vars.contains(var) || self.get_interval(var).excludes_zero()
    }

    pub fn set_interval(&mut self, var: impl Into<String>, iv: Interval) {
        let var = var.into();
        let bounded = if let Some(ty) = self.var_types.get(&var).copied() {
            iv.intersect(ty.bounds())
        } else {
            iv
        };
        if bounded.excludes_zero() {
            self.non_zero_vars.insert(var.clone());
        }
        self.intervals.insert(var, bounded);
    }

    pub fn get_interval(&self, var: &str) -> Interval {
        self.intervals.get(var).copied().unwrap_or_else(|| {
            self.var_types
                .get(var)
                .copied()
                .map_or(Interval::TOP, IntType::bounds)
        })
    }

    pub fn set_slice_len_var(&mut self, var: impl Into<String>, slice: impl Into<String>) {
        self.set_slice_len_offset(var, slice, 0);
    }

    pub fn set_slice_len_offset(
        &mut self,
        var: impl Into<String>,
        slice: impl Into<String>,
        offset: i64,
    ) {
        let var = var.into();
        let slice = slice.into();
        if offset == 0 {
            self.slice_len_vars.insert(var.clone(), slice.clone());
        } else {
            self.slice_len_vars.remove(&var);
        }
        self.slice_len_offsets.insert(var, (slice, offset));
    }

    pub fn get_slice_len_var(&self, var: &str) -> Option<&str> {
        self.slice_len_vars.get(var).map(String::as_str)
    }

    pub fn get_slice_len_offset(&self, var: &str) -> Option<(&str, i64)> {
        if let Some((slice, offset)) = self.slice_len_offsets.get(var) {
            return Some((slice.as_str(), *offset));
        }
        self.slice_len_vars
            .get(var)
            .map(|slice| (slice.as_str(), 0))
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
        self.lt_slice_len_offsets.remove(var);
        self.intervals.remove(var);
        self.non_zero_vars.remove(var);
        self.slice_len_vars.remove(var);
        self.slice_len_offsets.remove(var);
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

        let mut var_types = HashMap::new();
        for (var, ty_a) in &self.var_types {
            if other.var_types.get(var) == Some(ty_a) {
                var_types.insert(var.clone(), *ty_a);
            }
        }

        let mut slice_elem_types = HashMap::new();
        for (slice, ty_a) in &self.slice_elem_types {
            if other.slice_elem_types.get(slice) == Some(ty_a) {
                slice_elem_types.insert(slice.clone(), *ty_a);
            }
        }

        let non_zero_vars: HashSet<String> = self
            .non_zero_vars
            .intersection(&other.non_zero_vars)
            .cloned()
            .collect();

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

        let mut lt_slice_len_offsets = HashMap::new();
        for (var, slices_a) in &self.lt_slice_len_offsets {
            if let Some(slices_b) = other.lt_slice_len_offsets.get(var) {
                let mut merged = HashMap::new();
                for (slice, &off_a) in slices_a {
                    if let Some(&off_b) = slices_b.get(slice) {
                        merged.insert(slice.clone(), off_a.min(off_b));
                    }
                }
                if !merged.is_empty() {
                    lt_slice_len_offsets.insert(var.clone(), merged);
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

        let mut slice_len_offsets = HashMap::new();
        for (var, val_a) in &self.slice_len_offsets {
            if other.slice_len_offsets.get(var) == Some(val_a) {
                slice_len_offsets.insert(var.clone(), val_a.clone());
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
            var_types,
            slice_elem_types,
            non_zero_vars,
            equal_lens,
            lt_slice_len,
            lt_slice_len_offsets,
            min_slice_len,
            slice_len_vars,
            slice_len_offsets,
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

    pub fn min_len(&self, slice: &str) -> i128 {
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
        self.assert_var_lt_slice_len_offset(var, slice, 0);
    }

    pub fn assert_var_lt_slice_len_offset(&mut self, var: &str, slice: &str, hi_offset: i64) {
        let mut targets = HashSet::new();
        targets.insert(slice.to_string());
        if let Some(eqs) = self.equal_lens.get(slice) {
            targets.extend(eqs.iter().cloned());
        }
        let entry = self
            .lt_slice_len_offsets
            .entry(var.to_string())
            .or_default();
        for target in &targets {
            entry
                .entry(target.clone())
                .and_modify(|cur| *cur = (*cur).max(hi_offset))
                .or_insert(hi_offset);
        }
        if hi_offset >= 0 {
            self.lt_slice_len
                .entry(var.to_string())
                .or_default()
                .extend(targets);
        }
    }

    pub fn var_lt_slice_len_offset(&self, var: &str, slice: &str) -> Option<i64> {
        let mut best: Option<i64> = None;
        if let Some(offsets) = self.lt_slice_len_offsets.get(var) {
            if let Some(&off) = offsets.get(slice) {
                best = Some(off);
            }
            if let Some(group) = self.equal_lens.get(slice) {
                for s in group {
                    if let Some(&off) = offsets.get(s) {
                        best = Some(best.map_or(off, |cur| cur.max(off)));
                    }
                }
            }
        }
        if let Some(set) = self.lt_slice_len.get(var) {
            let legacy_hit = set.contains(slice)
                || self
                    .equal_lens
                    .get(slice)
                    .is_some_and(|group| group.iter().any(|s| set.contains(s)));
            if legacy_hit {
                best = Some(best.map_or(0, |cur| cur.max(0)));
            }
        }
        best
    }

    pub fn get_var_lt_slice_len_offsets(&self, var: &str) -> HashMap<String, i64> {
        let mut out = self
            .lt_slice_len_offsets
            .get(var)
            .cloned()
            .unwrap_or_default();
        if let Some(set) = self.lt_slice_len.get(var) {
            for slice in set {
                out.entry(slice.clone())
                    .and_modify(|cur| *cur = (*cur).max(0))
                    .or_insert(0);
            }
        }
        out
    }

    pub fn is_var_lt_slice_len(&self, var: &str, slice: &str) -> bool {
        self.var_lt_slice_len_offset(var, slice)
            .is_some_and(|off| off >= 0)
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
                op: BinOp::Ne,
                lhs,
                rhs,
            } => {
                if let (ExprKind::Ident(v), Some(0)) = (&lhs.kind, int_lit_value(rhs)) {
                    self.assume_var_non_zero(v);
                } else if let (Some(0), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    self.assume_var_non_zero(v);
                }
            }
            ExprKind::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
            } => {
                if let (ExprKind::Ident(v), Some(slice)) = (&lhs.kind, slice_len_target(rhs)) {
                    self.assert_var_lt_slice_len(v, &slice);
                    self.maybe_assume_non_negative_on_len_check(v);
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
                    self.maybe_assume_non_negative_on_len_check(v);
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

    fn maybe_assume_non_negative_on_len_check(&mut self, var: &str) {
        let cur = self.get_interval(var);
        if self.is_var_unsigned(var) || cur.lo.is_some_and(|lo| lo >= 0) {
            self.set_interval(
                var.to_string(),
                Interval {
                    lo: Some(cur.lo.map_or(0, |l| l.max(0))),
                    hi: cur.hi,
                },
            );
        }
    }

    fn assume_var_non_zero(&mut self, var: &str) {
        self.non_zero_vars.insert(var.to_string());
        let cur = self.get_interval(var);
        if cur.lo == Some(0) {
            self.set_interval(
                var.to_string(),
                Interval {
                    lo: Some(1),
                    hi: cur.hi,
                },
            );
        } else if cur.hi == Some(0) {
            self.set_interval(
                var.to_string(),
                Interval {
                    lo: cur.lo,
                    hi: Some(-1),
                },
            );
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

    pub fn infer_expr_int_type(&self, expr: &Expr) -> Option<IntType> {
        match &expr.kind {
            ExprKind::IntLit(_, suffix) => Some(suffix.map_or(IntType::I64, IntType::from_suffix)),
            ExprKind::Ident(v) => {
                if self.slice_len_vars.contains_key(v) {
                    Some(IntType::Usize)
                } else {
                    self.get_var_type(v)
                }
            }
            ExprKind::MethodCall { .. } => {
                if slice_len_target(expr).is_some() {
                    Some(IntType::Usize)
                } else {
                    None
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.infer_expr_int_type(inner),
            ExprKind::Binary { lhs, rhs, .. } => self
                .infer_expr_int_type(lhs)
                .or_else(|| self.infer_expr_int_type(rhs)),
            ExprKind::Cast { ty, .. } => IntType::from_type_ref(ty),
            _ => None,
        }
    }

    pub fn eval_expr_interval(&self, expr: &Expr) -> Interval {
        match &expr.kind {
            ExprKind::IntLit(k, _) => {
                i128::try_from(*k).map_or(Interval::at_least(i128::MAX), Interval::exact)
            }
            ExprKind::Ident(v) => {
                if let Some(slice) = self.slice_len_vars.get(v) {
                    Interval {
                        lo: Some(self.min_len(slice)),
                        hi: IntType::Usize.bounds().hi,
                    }
                } else {
                    self.get_interval(v)
                }
            }
            ExprKind::MethodCall { .. } => {
                if let Some(slice) = slice_len_target(expr) {
                    Interval {
                        lo: Some(self.min_len(&slice)),
                        hi: IntType::Usize.bounds().hi,
                    }
                } else {
                    Interval::TOP
                }
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => {
                let iv = self.eval_expr_interval(inner);
                iv.interval_neg(self.infer_expr_int_type(inner))
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.eval_expr_interval(lhs);
                let r = self.eval_expr_interval(rhs);
                let ty = self.infer_expr_int_type(expr);
                match op {
                    BinOp::Add => l.interval_add(r, ty),
                    BinOp::Sub => l.interval_sub(r, ty),
                    BinOp::Mul => l.interval_mul(r, ty),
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
                if let (ExprKind::Ident(v), Some(0)) = (&lhs.kind, int_lit_value(rhs)) {
                    if self.is_var_non_zero(v) {
                        return true;
                    }
                } else if let (Some(0), ExprKind::Ident(v)) = (int_lit_value(lhs), &rhs.kind) {
                    if self.is_var_non_zero(v) {
                        return true;
                    }
                }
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

    pub fn is_const_in_bounds(&self, idx: u128, slice: &str) -> bool {
        i128::try_from(idx).is_ok_and(|idx| idx < self.min_len(slice))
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

pub fn int_lit_value(expr: &Expr) -> Option<i128> {
    match &expr.kind {
        ExprKind::IntLit(k, _) => i128::try_from(*k).ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => {
            if let ExprKind::IntLit(k, _) = &expr.kind {
                if *k == i128::MIN.unsigned_abs() {
                    return Some(i128::MIN);
                }
            }
            int_lit_value(expr).and_then(i128::checked_neg)
        }
        _ => None,
    }
}
