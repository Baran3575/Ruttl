use std::fmt;

use ruttl_frontend::ast::{
    BinOp, Contract, FloatSuffix, IntSuffix, PassthroughKind, TypeRef, UnaryOp, Visibility,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirItemOrder {
    Function(usize),
    Passthrough(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirPassthroughItem {
    pub kind: PassthroughKind,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct MirProgram {
    pub functions: Vec<MirFunction>,
    pub passthrough_items: Vec<MirPassthroughItem>,
    pub item_order: Vec<MirItemOrder>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirFunction {
    pub is_pub: bool,
    pub visibility: Visibility,
    pub is_const: bool,
    pub is_async: bool,
    pub is_unsafe: bool,
    pub abi: Option<Option<String>>,
    pub name: String,
    pub generics: Vec<String>,
    pub where_clause: Vec<String>,
    pub params: Vec<MirParam>,
    pub ret_ty: TypeRef,
    pub contracts: Vec<Contract>,
    pub locals: Vec<MirLocal>,
    pub body: Vec<MirStmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirParam {
    pub name: String,
    pub mutable: bool,
    pub ty: TypeRef,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirLocal {
    pub name: String,
    pub mutable: bool,
    pub ty: Option<TypeRef>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    ConstInt(u128, Option<IntSuffix>),
    ConstFloat(f64, Option<FloatSuffix>),
    ConstBool(bool),
    Var(String),
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::ConstInt(v, suffix) => match suffix {
                Some(s) => write!(f, "{v}{s}"),
                None => write!(f, "{v}"),
            },
            Operand::ConstFloat(v, suffix) => {
                if v.is_finite() && v.fract() == 0.0 {
                    write!(f, "{v:.1}")?;
                } else {
                    write!(f, "{v}")?;
                }
                if let Some(s) = suffix {
                    write!(f, "{s}")?;
                }
                Ok(())
            }
            Operand::ConstBool(b) => write!(f, "{b}"),
            Operand::Var(v) => write!(f, "{v}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Rvalue {
    Use(Operand),
    Binary {
        op: BinOp,
        lhs: Operand,
        rhs: Operand,
    },
    Unary {
        op: UnaryOp,
        operand: Operand,
    },
    IndexRead {
        slice: String,
        index: Operand,
        checked: bool,
    },
    SliceLen(String),
    Call {
        callee: String,
        args: Vec<Operand>,
    },
    Cast {
        operand: Operand,
        ty: TypeRef,
    },
}

impl fmt::Display for Rvalue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Rvalue::Use(op) => write!(f, "{op}"),
            Rvalue::Binary { op, lhs, rhs } => write!(f, "{lhs} {} {rhs}", op.as_str()),
            Rvalue::Unary { op, operand } => {
                let sym = match op {
                    UnaryOp::Neg => "-",
                    UnaryOp::Not => "!",
                };
                write!(f, "{sym}{operand}")
            }
            Rvalue::IndexRead {
                slice,
                index,
                checked,
            } => {
                let tag = if *checked { "checked" } else { "unchecked" };
                write!(f, "{slice}[{index}] /*{tag}*/")
            }
            Rvalue::SliceLen(slice) => write!(f, "{slice}.len()"),
            Rvalue::Call { callee, args } => {
                let rendered: Vec<String> = args.iter().map(ToString::to_string).collect();
                write!(f, "{callee}({})", rendered.join(", "))
            }
            Rvalue::Cast { operand, ty } => write!(f, "({operand} as {})", ty.to_rust_string()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimdKind {
    DotProduct,
    SumReduction,
    XorFold,
    ElementwiseMap,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimdPlan {
    pub kind: SimdKind,
    pub vector_width: usize,
    pub slices: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MirStmt {
    Let {
        name: String,
        mutable: bool,
        ty: Option<TypeRef>,
        rvalue: Rvalue,
    },
    Assign {
        dst: String,
        rvalue: Rvalue,
    },
    BoundsCheck {
        id: usize,
        slice: String,
        index: Operand,
        eliminated: bool,
        proof: Option<String>,
    },
    IndexWrite {
        slice: String,
        index: Operand,
        value: Operand,
        checked: bool,
    },
    ForLoop {
        var: String,
        start: Operand,
        end: LoopBound,
        inclusive: bool,
        body: Vec<MirStmt>,
        simd_plan: Option<SimdPlan>,
    },
    WhileLoop {
        cond: Rvalue,
        body: Vec<MirStmt>,
    },
    If {
        cond: Rvalue,
        then_body: Vec<MirStmt>,
        else_body: Vec<MirStmt>,
    },
    Return(Option<Operand>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum LoopBound {
    Operand(Operand),
    SliceLen(String),
}

impl fmt::Display for LoopBound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoopBound::Operand(op) => write!(f, "{op}"),
            LoopBound::SliceLen(s) => write!(f, "{s}.len()"),
        }
    }
}

impl MirProgram {
    pub fn dump(&self) -> String {
        let mut out = String::new();
        if self.item_order.is_empty() {
            for func in &self.functions {
                out.push_str(&func.dump());
                out.push('\n');
            }
            for item in &self.passthrough_items {
                out.push_str(&format!(
                    "// [passthrough {:?}]\n{}\n\n",
                    item.kind, item.source
                ));
            }
        } else {
            for entry in &self.item_order {
                match *entry {
                    MirItemOrder::Function(idx) => {
                        if let Some(func) = self.functions.get(idx) {
                            out.push_str(&func.dump());
                            out.push('\n');
                        }
                    }
                    MirItemOrder::Passthrough(idx) => {
                        if let Some(item) = self.passthrough_items.get(idx) {
                            out.push_str(&format!(
                                "// [passthrough {:?}]\n{}\n\n",
                                item.kind, item.source
                            ));
                        }
                    }
                }
            }
        }
        out
    }
}

impl MirFunction {
    pub fn rust_signature_prefix(&self) -> String {
        let mut out = String::new();
        let vis = if self.visibility == Visibility::Private && self.is_pub {
            "pub ".to_string()
        } else {
            self.visibility.to_rust_prefix()
        };
        out.push_str(&vis);
        if self.is_const {
            out.push_str("const ");
        }
        if self.is_async {
            out.push_str("async ");
        }
        if self.is_unsafe {
            out.push_str("unsafe ");
        }
        if let Some(abi) = &self.abi {
            out.push_str("extern ");
            if let Some(abi_str) = abi {
                out.push_str(&format!("{abi_str:?} "));
            }
        }
        out
    }

    pub fn rust_generics_suffix(&self) -> String {
        if self.generics.is_empty() {
            String::new()
        } else {
            format!("<{}>", self.generics.join(", "))
        }
    }

    pub fn rust_where_suffix(&self) -> String {
        if self.where_clause.is_empty() {
            String::new()
        } else {
            format!(" where {}", self.where_clause.join(", "))
        }
    }

    pub fn dump(&self) -> String {
        let mut out = String::new();
        let prefix = self.rust_signature_prefix();
        let generics = self.rust_generics_suffix();
        let where_clause = self.rust_where_suffix();
        let params: Vec<String> = self
            .params
            .iter()
            .map(|p| {
                let m = if p.mutable { "mut " } else { "" };
                format!("{m}{}: {}", p.name, p.ty.to_rust_string())
            })
            .collect();
        out.push_str(&format!(
            "{prefix}fn {}{generics}({}) -> {}{where_clause} {{\n",
            self.name,
            params.join(", "),
            self.ret_ty.to_rust_string()
        ));
        dump_stmts(&self.body, 1, &mut out);
        out.push_str("}\n");
        out
    }
}

fn dump_stmts(stmts: &[MirStmt], indent: usize, out: &mut String) {
    let pad = "  ".repeat(indent);
    for stmt in stmts {
        match stmt {
            MirStmt::Let {
                name,
                mutable,
                ty,
                rvalue,
            } => {
                let m = if *mutable { "mut " } else { "" };
                let ty_s = ty
                    .as_ref()
                    .map(|t| format!(": {}", t.to_rust_string()))
                    .unwrap_or_default();
                out.push_str(&format!("{pad}let {m}{name}{ty_s} = {rvalue};\n"));
            }
            MirStmt::Assign { dst, rvalue } => {
                out.push_str(&format!("{pad}{dst} = {rvalue};\n"));
            }
            MirStmt::BoundsCheck {
                id,
                slice,
                index,
                eliminated,
                proof,
            } => {
                if *eliminated {
                    let p = proof.as_deref().unwrap_or("proven");
                    out.push_str(&format!(
                        "{pad}// [BCE #{id} ELIMINATED] bounds_check({index} < {slice}.len()) -- {p}\n"
                    ));
                } else {
                    out.push_str(&format!(
                        "{pad}bounds_check #{id}({index} < {slice}.len());\n"
                    ));
                }
            }
            MirStmt::IndexWrite {
                slice,
                index,
                value,
                checked,
            } => {
                let tag = if *checked { "checked" } else { "unchecked" };
                out.push_str(&format!("{pad}{slice}[{index}] /*{tag}*/ = {value};\n"));
            }
            MirStmt::ForLoop {
                var,
                start,
                end,
                inclusive,
                body,
                simd_plan,
            } => {
                if let Some(plan) = simd_plan {
                    out.push_str(&format!(
                        "{pad}// [SIMD {:?} width={} slices={:?}]\n",
                        plan.kind, plan.vector_width, plan.slices
                    ));
                }
                let dots = if *inclusive { "..=" } else { ".." };
                out.push_str(&format!("{pad}for {var} in {start}{dots}{end} {{\n"));
                dump_stmts(body, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            MirStmt::WhileLoop { cond, body } => {
                out.push_str(&format!("{pad}while {cond} {{\n"));
                dump_stmts(body, indent + 1, out);
                out.push_str(&format!("{pad}}}\n"));
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push_str(&format!("{pad}if {cond} {{\n"));
                dump_stmts(then_body, indent + 1, out);
                if !else_body.is_empty() {
                    out.push_str(&format!("{pad}}} else {{\n"));
                    dump_stmts(else_body, indent + 1, out);
                }
                out.push_str(&format!("{pad}}}\n"));
            }
            MirStmt::Return(Some(op)) => {
                out.push_str(&format!("{pad}return {op};\n"));
            }
            MirStmt::Return(None) => {
                out.push_str(&format!("{pad}return;\n"));
            }
        }
    }
}
