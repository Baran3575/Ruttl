use std::collections::{HashMap, HashSet};
use std::time::Instant;

use ruttl_frontend::ast::{BinOp, Contract, ContractKind, Expr, ExprKind, TypeRef, UnaryOp};

use crate::ir::{
    LoopBound, MirFunction, MirParam, MirProgram, MirStmt, Operand, Rvalue, SimdKind, SimdPlan,
};

#[derive(Debug, Clone, Copy)]
pub struct OptConfig {
    pub opt_level: u8,
    pub enable_bce: bool,
    pub enable_algebraic: bool,
    pub enable_simd: bool,
    pub enable_dce: bool,
}

impl OptConfig {
    pub fn for_level(opt_level: u8) -> Self {
        Self {
            opt_level,
            enable_bce: opt_level >= 1,
            enable_algebraic: opt_level >= 1,
            enable_simd: opt_level >= 2,
            enable_dce: opt_level >= 1,
        }
    }
}

impl Default for OptConfig {
    fn default() -> Self {
        Self::for_level(3)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OptStats {
    pub bounds_checks_total: usize,
    pub bounds_checks_eliminated: usize,
    pub constants_folded: usize,
    pub algebraic_simplifications: usize,
    pub loops_vectorized: usize,
    pub dead_stmts_removed: usize,
    pub duration_us: u128,
}

/// Runs the Ruttl MIR optimization pipeline over a program and returns telemetry.
pub fn optimize_program(program: &mut MirProgram, config: OptConfig) -> OptStats {
    let start = Instant::now();
    let mut stats = OptStats::default();

    for func in &mut program.functions {
        if config.enable_algebraic {
            simplify_stmts(&mut func.body, &mut stats);
        }
        if config.enable_bce {
            let mut env = BoundsEnv::from_contracts(&func.params, &func.contracts);
            eliminate_bounds_checks(&mut func.body, &mut env, &mut stats);
        } else {
            count_bounds_checks(&func.body, &mut stats);
        }
        if config.enable_simd {
            plan_simd_loops(&mut func.body, &mut stats);
        }
        if config.enable_dce {
            eliminate_dead_code(func, &mut stats);
        }
    }

    stats.duration_us = start.elapsed().as_micros();
    stats
}

fn count_bounds_checks(stmts: &[MirStmt], stats: &mut OptStats) {
    for stmt in stmts {
        match stmt {
            MirStmt::BoundsCheck { .. } => stats.bounds_checks_total += 1,
            MirStmt::ForLoop { body, .. } | MirStmt::WhileLoop { body, .. } => {
                count_bounds_checks(body, stats);
            }
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                count_bounds_checks(then_body, stats);
                count_bounds_checks(else_body, stats);
            }
            _ => {}
        }
    }
}

fn simplify_stmts(stmts: &mut [MirStmt], stats: &mut OptStats) {
    for stmt in stmts {
        match stmt {
            MirStmt::Let { rvalue, .. } | MirStmt::Assign { rvalue, .. } => {
                simplify_rvalue(rvalue, stats);
            }
            MirStmt::ForLoop { body, .. } => {
                simplify_stmts(body, stats);
            }
            MirStmt::WhileLoop { cond, body } => {
                simplify_rvalue(cond, stats);
                simplify_stmts(body, stats);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                simplify_rvalue(cond, stats);
                simplify_stmts(then_body, stats);
                simplify_stmts(else_body, stats);
            }
            _ => {}
        }
    }
}

fn simplify_rvalue(rv: &mut Rvalue, stats: &mut OptStats) {
    let replacement = match rv {
        Rvalue::Binary { op, lhs, rhs } => match (op, lhs, rhs) {
            // Constant folding on unsuffixed integers (checked in i64 to avoid dropping suffixes or overflowing i64)
            (BinOp::Add, Operand::ConstInt(a, None), Operand::ConstInt(b, None)) => {
                i64::try_from(*a)
                    .ok()
                    .zip(i64::try_from(*b).ok())
                    .and_then(|(a, b)| a.checked_add(b))
                    .and_then(|v| u128::try_from(v).ok())
                    .map(|v| {
                        stats.constants_folded += 1;
                        Rvalue::Use(Operand::ConstInt(v, None))
                    })
            }
            (BinOp::Sub, Operand::ConstInt(a, None), Operand::ConstInt(b, None)) => {
                i64::try_from(*a)
                    .ok()
                    .zip(i64::try_from(*b).ok())
                    .and_then(|(a, b)| a.checked_sub(b))
                    .and_then(|v| u128::try_from(v).ok())
                    .map(|v| {
                        stats.constants_folded += 1;
                        Rvalue::Use(Operand::ConstInt(v, None))
                    })
            }
            (BinOp::Mul, Operand::ConstInt(a, None), Operand::ConstInt(b, None)) => {
                i64::try_from(*a)
                    .ok()
                    .zip(i64::try_from(*b).ok())
                    .and_then(|(a, b)| a.checked_mul(b))
                    .and_then(|v| u128::try_from(v).ok())
                    .map(|v| {
                        stats.constants_folded += 1;
                        Rvalue::Use(Operand::ConstInt(v, None))
                    })
            }
            (BinOp::Div, Operand::ConstInt(a, None), Operand::ConstInt(b, None)) => {
                i64::try_from(*a)
                    .ok()
                    .zip(i64::try_from(*b).ok())
                    .and_then(|(a, b)| a.checked_div(b))
                    .and_then(|v| u128::try_from(v).ok())
                    .map(|v| {
                        stats.constants_folded += 1;
                        Rvalue::Use(Operand::ConstInt(v, None))
                    })
            }
            // Algebraic identities (preserve typed literal suffixes)
            (BinOp::Add, x, Operand::ConstInt(0, None))
            | (BinOp::Add, Operand::ConstInt(0, None), x) => {
                stats.algebraic_simplifications += 1;
                Some(Rvalue::Use(x.clone()))
            }
            (BinOp::Sub, x, Operand::ConstInt(0, None)) => {
                stats.algebraic_simplifications += 1;
                Some(Rvalue::Use(x.clone()))
            }
            (BinOp::Mul, x, Operand::ConstInt(1, None))
            | (BinOp::Mul, Operand::ConstInt(1, None), x) => {
                stats.algebraic_simplifications += 1;
                Some(Rvalue::Use(x.clone()))
            }
            (BinOp::Mul, other, Operand::ConstInt(0, None))
            | (BinOp::Mul, Operand::ConstInt(0, None), other)
                if !matches!(
                    other,
                    Operand::ConstInt(_, Some(_)) | Operand::ConstFloat(_, _)
                ) =>
            {
                stats.algebraic_simplifications += 1;
                Some(Rvalue::Use(Operand::ConstInt(0, None)))
            }
            (BinOp::Sub, Operand::Var(a), Operand::Var(b)) if a == b => {
                stats.algebraic_simplifications += 1;
                Some(Rvalue::Use(Operand::ConstInt(0, None)))
            }
            _ => None,
        },
        _ => None,
    };

    if let Some(new_rv) = replacement {
        *rv = new_rv;
    }
}

/// Relational bounds knowledge extracted from contracts, local aliases, and loop headers.
#[derive(Debug, Clone, Default)]
struct BoundsEnv {
    /// Slices known to have equal lengths: slice -> set of equal-length slices
    equal_lens: HashMap<String, HashSet<String>>,
    /// Proven constant lower bounds: var -> lo meaning `var >= lo`
    lower_bounds: HashMap<String, i64>,
    /// Variables proven to satisfy `var + hi_offset < slice.len()`:
    /// var -> (slice -> hi_offset). Larger `hi_offset` is a tighter upper bound.
    lt_slice_len_offsets: HashMap<String, HashMap<String, i64>>,
    /// Constant lower bounds on slice lengths: slice -> known minimum length
    min_slice_len: HashMap<String, i64>,
    /// Local variables known to equal `slice.len() + offset`: var -> (slice, offset)
    slice_len_offsets: HashMap<String, (String, i64)>,
}

impl BoundsEnv {
    fn from_contracts(params: &[MirParam], contracts: &[Contract]) -> Self {
        let mut env = Self::default();
        for param in params {
            if is_unsigned_int_type(&param.ty) {
                env.set_lower_bound(&param.name, 0);
            }
        }
        for c in contracts {
            if let ContractKind::Requires(expr) = &c.kind {
                env.absorb_predicate(expr);
            }
        }
        env
    }

    fn absorb_predicate(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Binary {
                op: BinOp::And,
                lhs,
                rhs,
            } => {
                self.absorb_predicate(lhs);
                self.absorb_predicate(rhs);
            }
            ExprKind::Binary {
                op: BinOp::Eq,
                lhs,
                rhs,
            } => {
                if let (Some(a), Some(b)) = (extract_slice_len(lhs), extract_slice_len(rhs)) {
                    self.add_equal_len(&a, &b);
                } else if let (ExprKind::Ident(var), Some(k)) = (&lhs.kind, extract_int_lit(rhs)) {
                    self.set_lower_bound(var, k);
                } else if let (Some(k), ExprKind::Ident(var)) = (extract_int_lit(lhs), &rhs.kind) {
                    self.set_lower_bound(var, k);
                }
            }
            ExprKind::Binary {
                op: BinOp::Lt,
                lhs,
                rhs,
            } => {
                if let (ExprKind::Ident(var), Some(slice)) = (&lhs.kind, extract_slice_len(rhs)) {
                    self.mark_lt_slice_len_offset(var, &slice, 0);
                } else if let (Some(k), ExprKind::Ident(var)) = (extract_int_lit(lhs), &rhs.kind) {
                    if let Some(lo) = k.checked_add(1) {
                        self.set_lower_bound(var, lo);
                    }
                }
            }
            ExprKind::Binary {
                op: BinOp::Le,
                lhs,
                rhs,
            } => {
                if let (Some(k), ExprKind::Ident(var)) = (extract_int_lit(lhs), &rhs.kind) {
                    self.set_lower_bound(var, k);
                }
            }
            ExprKind::Binary {
                op: BinOp::Ge,
                lhs,
                rhs,
            } => {
                if let (Some(slice), Some(k)) = (extract_slice_len(lhs), extract_int_lit(rhs)) {
                    let entry = self.min_slice_len.entry(slice).or_insert(0);
                    *entry = (*entry).max(k);
                } else if let (ExprKind::Ident(var), Some(k)) = (&lhs.kind, extract_int_lit(rhs)) {
                    self.set_lower_bound(var, k);
                }
            }
            ExprKind::Binary {
                op: BinOp::Gt,
                lhs,
                rhs,
            } => {
                if let (Some(slice), Some(k)) = (extract_slice_len(lhs), extract_int_lit(rhs)) {
                    let entry = self.min_slice_len.entry(slice).or_insert(0);
                    *entry = (*entry).max(k.saturating_add(1));
                } else if let (ExprKind::Ident(var), Some(k)) = (&lhs.kind, extract_int_lit(rhs)) {
                    if let Some(lo) = k.checked_add(1) {
                        self.set_lower_bound(var, lo);
                    }
                }
            }
            _ => {}
        }
    }

    fn set_lower_bound(&mut self, var: &str, lo: i64) {
        self.lower_bounds
            .entry(var.to_string())
            .and_modify(|cur| *cur = (*cur).max(lo))
            .or_insert(lo);
    }

    fn add_equal_len(&mut self, a: &str, b: &str) {
        let mut group: HashSet<String> = HashSet::new();
        group.insert(a.to_string());
        group.insert(b.to_string());
        if let Some(existing) = self.equal_lens.get(a) {
            group.extend(existing.iter().cloned());
        }
        if let Some(existing) = self.equal_lens.get(b) {
            group.extend(existing.iter().cloned());
        }
        for s in &group {
            self.equal_lens.insert(s.clone(), group.clone());
        }
    }

    fn min_len(&self, slice: &str) -> i64 {
        let mut min_v = self.min_slice_len.get(slice).copied().unwrap_or(0).max(0);
        if let Some(eqs) = self.equal_lens.get(slice) {
            for eq_s in eqs {
                if let Some(&v) = self.min_slice_len.get(eq_s) {
                    min_v = min_v.max(v);
                }
            }
        }
        min_v
    }

    fn mark_lt_slice_len_offset(&mut self, var: &str, slice: &str, hi_offset: i64) {
        let mut targets = HashSet::new();
        targets.insert(slice.to_string());
        if let Some(eqs) = self.equal_lens.get(slice) {
            targets.extend(eqs.iter().cloned());
        }
        let entry = self
            .lt_slice_len_offsets
            .entry(var.to_string())
            .or_default();
        for target in targets {
            entry
                .entry(target)
                .and_modify(|cur| *cur = (*cur).max(hi_offset))
                .or_insert(hi_offset);
        }
    }

    fn get_slice_len_offset(&self, var: &str) -> Option<(&str, i64)> {
        self.slice_len_offsets
            .get(var)
            .map(|(slice, off)| (slice.as_str(), *off))
    }

    fn derive_slice_len_offset(&self, rvalue: &Rvalue) -> Option<(String, i64)> {
        match rvalue {
            Rvalue::SliceLen(slice) => Some((slice.clone(), 0)),
            Rvalue::Use(Operand::Var(src)) => self.slice_len_offsets.get(src).cloned(),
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
                let (slice, off) = self.slice_len_offsets.get(src)?;
                let c = i64::try_from(*c).ok()?;
                let new_off = off.checked_add(c)?;
                Some((slice.clone(), new_off))
            }
            Rvalue::Binary {
                op: BinOp::Sub,
                lhs: Operand::Var(src),
                rhs: Operand::ConstInt(c, _),
            } => {
                let (slice, off) = self.slice_len_offsets.get(src)?;
                let c = i64::try_from(*c).ok()?;
                let new_off = off.checked_sub(c)?;
                Some((slice.clone(), new_off))
            }
            _ => None,
        }
    }

    fn derive_lower_bound(&self, rvalue: &Rvalue) -> Option<i64> {
        match rvalue {
            Rvalue::Use(Operand::ConstInt(k, _)) => i64::try_from(*k).ok(),
            Rvalue::Use(Operand::Var(src)) => self.lower_bounds.get(src).copied(),
            Rvalue::SliceLen(slice) => Some(self.min_len(slice)),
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
                let lo = *self.lower_bounds.get(src)?;
                let c = i64::try_from(*c).ok()?;
                lo.checked_add(c)
            }
            Rvalue::Binary {
                op: BinOp::Sub,
                lhs: Operand::Var(src),
                rhs: Operand::ConstInt(c, _),
            } => {
                let lo = *self.lower_bounds.get(src)?;
                let c = i64::try_from(*c).ok()?;
                lo.checked_sub(c)
            }
            _ => None,
        }
    }

    fn derive_lt_slice_len_offsets(&self, rvalue: &Rvalue) -> Vec<(String, i64)> {
        match rvalue {
            Rvalue::Use(Operand::Var(src)) => self
                .lt_slice_len_offsets
                .get(src)
                .map(|m| m.iter().map(|(s, &off)| (s.clone(), off)).collect())
                .unwrap_or_default(),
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
                    return Vec::new();
                };
                let Some(src_offsets) = self.lt_slice_len_offsets.get(src) else {
                    return Vec::new();
                };
                let src_lo = self.lower_bounds.get(src).copied();
                let mut out = Vec::new();
                for (slice, &hi_offset) in src_offsets {
                    let Some(new_hi) = hi_offset.checked_sub(c) else {
                        continue;
                    };
                    let safe = if c == 0 {
                        true
                    } else if c > 0 {
                        src_lo.is_some_and(|lo| lo >= 0) && new_hi >= 0
                    } else {
                        src_lo
                            .and_then(|lo| lo.checked_add(c))
                            .is_some_and(|l| l >= 0)
                    };
                    if safe {
                        out.push((slice.clone(), new_hi));
                    }
                }
                out
            }
            Rvalue::Binary {
                op: BinOp::Sub,
                lhs: Operand::Var(src),
                rhs: Operand::ConstInt(c, _),
            } => {
                let Ok(c) = i64::try_from(*c) else {
                    return Vec::new();
                };
                let Some(src_offsets) = self.lt_slice_len_offsets.get(src) else {
                    return Vec::new();
                };
                let src_lo = self.lower_bounds.get(src).copied();
                let mut out = Vec::new();
                for (slice, &hi_offset) in src_offsets {
                    let Some(new_hi) = hi_offset.checked_add(c) else {
                        continue;
                    };
                    let safe = if c == 0 {
                        true
                    } else if c > 0 {
                        src_lo
                            .and_then(|lo| lo.checked_sub(c))
                            .is_some_and(|l| l >= 0)
                    } else {
                        src_lo.is_some_and(|lo| lo >= 0) && new_hi >= 0
                    };
                    if safe {
                        out.push((slice.clone(), new_hi));
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    fn apply_rvalue_binding(&mut self, target: &str, rvalue: &Rvalue) {
        let derived_slice_len = self.derive_slice_len_offset(rvalue);
        let derived_lower = self.derive_lower_bound(rvalue);
        let derived_upper_offsets = self.derive_lt_slice_len_offsets(rvalue);

        self.invalidate_var(target);

        if let Some((slice, offset)) = derived_slice_len {
            self.slice_len_offsets
                .insert(target.to_string(), (slice, offset));
        }
        if let Some(lo) = derived_lower {
            self.set_lower_bound(target, lo);
        }
        for (slice, hi_offset) in derived_upper_offsets {
            self.mark_lt_slice_len_offset(target, &slice, hi_offset);
        }
    }

    fn invalidate_var(&mut self, var: &str) {
        self.lower_bounds.remove(var);
        self.lt_slice_len_offsets.remove(var);
        self.slice_len_offsets.remove(var);
    }

    fn join(&self, other: &Self) -> Self {
        let mut equal_lens = HashMap::new();
        for (slice, group_a) in &self.equal_lens {
            if let Some(group_b) = other.equal_lens.get(slice) {
                let inter: HashSet<String> = group_a.intersection(group_b).cloned().collect();
                if inter.len() > 1 {
                    equal_lens.insert(slice.clone(), inter);
                }
            }
        }

        let mut lower_bounds = HashMap::new();
        for (var, &lo_a) in &self.lower_bounds {
            if let Some(&lo_b) = other.lower_bounds.get(var) {
                lower_bounds.insert(var.clone(), lo_a.min(lo_b));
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

        let mut slice_len_offsets = HashMap::new();
        for (var, val_a) in &self.slice_len_offsets {
            if other.slice_len_offsets.get(var) == Some(val_a) {
                slice_len_offsets.insert(var.clone(), val_a.clone());
            }
        }

        Self {
            equal_lens,
            lower_bounds,
            lt_slice_len_offsets,
            min_slice_len,
            slice_len_offsets,
        }
    }

    fn max_lt_slice_len_offset(&self, var: &str, slice: &str) -> Option<i64> {
        let offsets = self.lt_slice_len_offsets.get(var)?;
        let mut best = offsets.get(slice).copied();
        if let Some(eqs) = self.equal_lens.get(slice) {
            for eq_s in eqs {
                if let Some(&off) = offsets.get(eq_s) {
                    best = Some(best.map_or(off, |cur| cur.max(off)));
                }
            }
        }
        best
    }

    fn prove_in_bounds(&self, slice: &str, index: &Operand) -> Option<String> {
        match index {
            Operand::Var(var) => {
                if !self.lower_bounds.get(var).is_some_and(|&lo| lo >= 0) {
                    return None;
                }
                if let Some(hi_offset) = self.max_lt_slice_len_offset(var, slice) {
                    if hi_offset >= 0 {
                        if hi_offset == 0 {
                            return Some(format!("0 <= {var} < {slice}.len()"));
                        }
                        return Some(format!("0 <= {var} && {var} + {hi_offset} < {slice}.len()"));
                    }
                }
                None
            }
            Operand::ConstInt(k, _) => {
                if let Ok(k_i64) = i64::try_from(*k) {
                    let min_len = self.min_len(slice);
                    if k_i64 < min_len {
                        return Some(format!("const {k} < {min_len} <= {slice}.len()"));
                    }
                }
                None
            }
            _ => None,
        }
    }
}

fn is_unsigned_int_type(ty: &TypeRef) -> bool {
    matches!(
        ty,
        TypeRef::Named(name)
            if matches!(name.as_str(), "usize" | "u8" | "u16" | "u32" | "u64" | "u128")
    )
}

fn extract_int_lit(expr: &Expr) -> Option<i64> {
    match &expr.kind {
        ExprKind::IntLit(k, _) => i64::try_from(*k).ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => {
            if let ExprKind::IntLit(k, _) = &expr.kind {
                if *k == i64::MIN.unsigned_abs() as u128 {
                    return Some(i64::MIN);
                }
            }
            extract_int_lit(expr).and_then(i64::checked_neg)
        }
        _ => None,
    }
}

fn extract_slice_len(expr: &Expr) -> Option<String> {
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

fn eliminate_bounds_checks(stmts: &mut [MirStmt], env: &mut BoundsEnv, stats: &mut OptStats) {
    let mut last_eliminated: Option<(String, Operand)> = None;

    for stmt in stmts.iter_mut() {
        match stmt {
            MirStmt::BoundsCheck {
                slice,
                index,
                eliminated,
                proof,
                ..
            } => {
                stats.bounds_checks_total += 1;
                if let Some(p) = env.prove_in_bounds(slice, index) {
                    *eliminated = true;
                    *proof = Some(p);
                    stats.bounds_checks_eliminated += 1;
                    last_eliminated = Some((slice.clone(), index.clone()));
                } else {
                    last_eliminated = None;
                }
            }
            MirStmt::Let { name, rvalue, .. } => {
                if let Rvalue::IndexRead {
                    slice,
                    index,
                    checked,
                } = rvalue
                {
                    if env.prove_in_bounds(slice, index).is_some()
                        || last_eliminated
                            .as_ref()
                            .is_some_and(|(s, i)| s == slice && i == index)
                    {
                        *checked = false;
                    }
                }
                env.apply_rvalue_binding(name, rvalue);
                last_eliminated = None;
            }
            MirStmt::Assign { dst, rvalue } => {
                if let Rvalue::IndexRead {
                    slice,
                    index,
                    checked,
                } = rvalue
                {
                    if env.prove_in_bounds(slice, index).is_some()
                        || last_eliminated
                            .as_ref()
                            .is_some_and(|(s, i)| s == slice && i == index)
                    {
                        *checked = false;
                    }
                }
                env.apply_rvalue_binding(dst, rvalue);
                last_eliminated = None;
            }
            MirStmt::IndexWrite {
                slice,
                index,
                checked,
                ..
            } => {
                if env.prove_in_bounds(slice, index).is_some() {
                    *checked = false;
                }
                last_eliminated = None;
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
                    if let Ok(lo) = i64::try_from(*lo) {
                        inner_env.set_lower_bound(var, lo);
                        let resolved_end = match end {
                            LoopBound::SliceLen(slice_name) => Some((slice_name.clone(), 0i64)),
                            LoopBound::Operand(Operand::Var(end_var)) => env
                                .get_slice_len_offset(end_var)
                                .map(|(s, o)| (s.to_string(), o)),
                            _ => None,
                        };
                        if let Some((slice_name, end_offset)) = resolved_end {
                            let hi_offset = if *inclusive {
                                0i64.checked_sub(end_offset).and_then(|v| v.checked_sub(1))
                            } else {
                                0i64.checked_sub(end_offset)
                            };
                            if let Some(hi_offset) = hi_offset {
                                inner_env.mark_lt_slice_len_offset(var, &slice_name, hi_offset);
                            }
                        }
                    }
                }
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, &mut mutated);
                for v in &mutated {
                    inner_env.invalidate_var(v);
                }
                eliminate_bounds_checks(body, &mut inner_env, stats);
                *env = env.join(&inner_env);
                last_eliminated = None;
            }
            MirStmt::WhileLoop { body, .. } => {
                let mut inner_env = env.clone();
                let mut mutated = HashSet::new();
                collect_mutated_vars(body, &mut mutated);
                for v in &mutated {
                    inner_env.invalidate_var(v);
                }
                eliminate_bounds_checks(body, &mut inner_env, stats);
                *env = env.join(&inner_env);
                last_eliminated = None;
            }
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                let mut then_env = env.clone();
                eliminate_bounds_checks(then_body, &mut then_env, stats);
                let mut else_env = env.clone();
                eliminate_bounds_checks(else_body, &mut else_env, stats);
                *env = then_env.join(&else_env);
                last_eliminated = None;
            }
            MirStmt::Return(_) => {
                last_eliminated = None;
            }
        }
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

fn plan_simd_loops(stmts: &mut [MirStmt], stats: &mut OptStats) {
    for stmt in stmts.iter_mut() {
        match stmt {
            MirStmt::ForLoop {
                var,
                start,
                end,
                inclusive,
                body,
                simd_plan,
            } => {
                plan_simd_loops(body, stats);
                if matches!(start, Operand::ConstInt(0, _))
                    && !*inclusive
                    && matches!(end, LoopBound::SliceLen(_))
                {
                    if let Some(plan) = analyze_loop_for_simd(var, body) {
                        *simd_plan = Some(plan);
                        stats.loops_vectorized += 1;
                    }
                }
            }
            MirStmt::WhileLoop { body, .. } => plan_simd_loops(body, stats),
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                plan_simd_loops(then_body, stats);
                plan_simd_loops(else_body, stats);
            }
            _ => {}
        }
    }
}

fn analyze_loop_for_simd(loop_var: &str, body: &[MirStmt]) -> Option<SimdPlan> {
    let mut slices = Vec::new();
    let mut has_unchecked_read = false;
    let mut has_checked_access = false;
    let mut has_mul = false;
    let mut has_add = false;
    let mut has_xor = false;
    let mut has_write = false;

    for stmt in body {
        match stmt {
            MirStmt::BoundsCheck { eliminated, .. } => {
                if !eliminated {
                    has_checked_access = true;
                }
            }
            MirStmt::Let { rvalue, .. } | MirStmt::Assign { rvalue, .. } => match rvalue {
                Rvalue::IndexRead {
                    slice,
                    index,
                    checked,
                } => {
                    if *checked {
                        has_checked_access = true;
                    } else if matches!(index, Operand::Var(v) if v == loop_var) {
                        has_unchecked_read = true;
                        if !slices.contains(slice) {
                            slices.push(slice.clone());
                        }
                    }
                }
                Rvalue::Binary { op, .. } => match op {
                    BinOp::Mul => has_mul = true,
                    BinOp::Add => has_add = true,
                    BinOp::BitXor => has_xor = true,
                    _ => {}
                },
                _ => {}
            },
            MirStmt::IndexWrite { checked, slice, .. } => {
                if *checked {
                    has_checked_access = true;
                } else {
                    has_write = true;
                    if !slices.contains(slice) {
                        slices.push(slice.clone());
                    }
                }
            }
            _ => {}
        }
    }

    if has_checked_access || !has_unchecked_read {
        return None;
    }

    let kind = if has_write {
        SimdKind::ElementwiseMap
    } else if has_mul && has_add && slices.len() >= 2 {
        SimdKind::DotProduct
    } else if has_xor {
        SimdKind::XorFold
    } else if has_add {
        SimdKind::SumReduction
    } else {
        return None;
    };

    Some(SimdPlan {
        kind,
        vector_width: 4,
        slices,
    })
}

fn eliminate_dead_code(func: &mut MirFunction, stats: &mut OptStats) {
    // Collect all referenced variable names across the function body.
    let mut used = HashSet::new();
    collect_used_vars(&func.body, &mut used);
    prune_dead_stmts(&mut func.body, &used, stats);
}

fn collect_used_vars(stmts: &[MirStmt], used: &mut HashSet<String>) {
    for stmt in stmts {
        match stmt {
            MirStmt::Let { rvalue, .. } | MirStmt::Assign { rvalue, .. } => {
                collect_rvalue_vars(rvalue, used);
            }
            MirStmt::BoundsCheck {
                index, eliminated, ..
            } => {
                if !eliminated {
                    collect_operand_var(index, used);
                }
            }
            MirStmt::IndexWrite { index, value, .. } => {
                collect_operand_var(index, used);
                collect_operand_var(value, used);
            }
            MirStmt::ForLoop {
                start, end, body, ..
            } => {
                collect_operand_var(start, used);
                if let LoopBound::Operand(op) = end {
                    collect_operand_var(op, used);
                }
                collect_used_vars(body, used);
            }
            MirStmt::WhileLoop { cond, body } => {
                collect_rvalue_vars(cond, used);
                collect_used_vars(body, used);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_rvalue_vars(cond, used);
                collect_used_vars(then_body, used);
                collect_used_vars(else_body, used);
            }
            MirStmt::Return(Some(op)) => collect_operand_var(op, used),
            MirStmt::Return(None) => {}
        }
    }
}

fn collect_rvalue_vars(rv: &Rvalue, used: &mut HashSet<String>) {
    match rv {
        Rvalue::Use(op) | Rvalue::Unary { operand: op, .. } | Rvalue::Cast { operand: op, .. } => {
            collect_operand_var(op, used);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_var(lhs, used);
            collect_operand_var(rhs, used);
        }
        Rvalue::IndexRead { index, .. } => collect_operand_var(index, used),
        Rvalue::Call { args, .. } => {
            for a in args {
                collect_operand_var(a, used);
            }
        }
        Rvalue::SliceLen(_) => {}
    }
}

fn collect_operand_var(op: &Operand, used: &mut HashSet<String>) {
    if let Operand::Var(v) = op {
        used.insert(v.clone());
    }
}

fn prune_dead_stmts(stmts: &mut Vec<MirStmt>, used: &HashSet<String>, stats: &mut OptStats) {
    let before = stmts.len();
    stmts.retain(|stmt| match stmt {
        MirStmt::Let { name, rvalue, .. } => {
            // Keep if referenced or potentially side-effecting (call)
            used.contains(name) || matches!(rvalue, Rvalue::Call { .. })
        }
        _ => true,
    });
    stats.dead_stmts_removed += before - stmts.len();

    for stmt in stmts.iter_mut() {
        match stmt {
            MirStmt::ForLoop { body, .. } | MirStmt::WhileLoop { body, .. } => {
                prune_dead_stmts(body, used, stats);
            }
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                prune_dead_stmts(then_body, used, stats);
                prune_dead_stmts(else_body, used, stats);
            }
            _ => {}
        }
    }
}
