use std::fmt;

use crate::diagnostics::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntSuffix {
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

impl IntSuffix {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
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

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::I128 => "i128",
            Self::Isize => "isize",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::U128 => "u128",
            Self::Usize => "usize",
        }
    }
}

impl fmt::Display for IntSuffix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatSuffix {
    F32,
    F64,
}

impl FloatSuffix {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
}

impl fmt::Display for FloatSuffix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Function(Box<Function>),
    Passthrough(PassthroughItem),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassthroughKind {
    Struct,
    Enum,
    Trait,
    Impl,
    Use,
    Mod,
    TypeAlias,
    Static,
    Const,
    ExternBlock,
    ExternCrate,
    InnerAttr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassthroughItem {
    pub kind: PassthroughKind,
    pub source: String,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Visibility {
    #[default]
    Private,
    Public,
    Restricted(String),
}

impl Visibility {
    pub fn is_public(&self) -> bool {
        !matches!(self, Visibility::Private)
    }

    pub fn to_rust_prefix(&self) -> String {
        match self {
            Visibility::Private => String::new(),
            Visibility::Public => "pub ".to_string(),
            Visibility::Restricted(scope) => format!("pub({scope}) "),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub is_pub: bool,
    pub visibility: Visibility,
    pub is_const: bool,
    pub is_async: bool,
    pub is_unsafe: bool,
    /// Optional `extern` ABI modifier: `None` = Rust ABI, `Some(None)` = `extern fn`,
    /// `Some(Some("C"))` = `extern "C" fn`.
    pub abi: Option<Option<String>>,
    pub name: String,
    pub generics: Vec<String>,
    pub where_clause: Vec<String>,
    pub contracts: Vec<Contract>,
    pub params: Vec<Param>,
    pub ret_ty: Option<TypeRef>,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ContractKind {
    /// Precondition: `#[requires(expr)]`
    Requires(Expr),
    /// Postcondition: `#[ensures(expr)]`
    Ensures(Expr),
    /// Termination / panic-freedom marker: `#[total]`
    Total,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Contract {
    pub kind: ContractKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: String,
    pub mutable: bool,
    pub ty: TypeRef,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeRef {
    Named(String),
    Generic {
        name: String,
        args: Vec<TypeRef>,
    },
    Ref {
        lifetime: Option<String>,
        mutable: bool,
        inner: Box<TypeRef>,
    },
    Slice {
        mutable: bool,
        elem: Box<TypeRef>,
    },
    BareSlice(Box<TypeRef>),
    Tuple(Vec<TypeRef>),
    Unit,
}

impl TypeRef {
    pub fn to_rust_string(&self) -> String {
        enum Task<'a> {
            Type(&'a TypeRef),
            Text(&'a str),
        }

        let mut out = String::new();
        let mut stack = vec![Task::Type(self)];
        while let Some(task) = stack.pop() {
            match task {
                Task::Text(s) => out.push_str(s),
                Task::Type(ty) => match ty {
                    TypeRef::Named(name) => out.push_str(name),
                    TypeRef::Unit => out.push_str("()"),
                    TypeRef::Slice { mutable, elem } => {
                        if *mutable {
                            out.push_str("&mut [");
                        } else {
                            out.push_str("&[");
                        }
                        stack.push(Task::Text("]"));
                        stack.push(Task::Type(elem));
                    }
                    TypeRef::BareSlice(elem) => {
                        out.push('[');
                        stack.push(Task::Text("]"));
                        stack.push(Task::Type(elem));
                    }
                    TypeRef::Ref {
                        lifetime,
                        mutable,
                        inner,
                    } => {
                        out.push('&');
                        if let Some(lt) = lifetime {
                            out.push_str(lt);
                            out.push(' ');
                        }
                        if *mutable {
                            out.push_str("mut ");
                        }
                        stack.push(Task::Type(inner));
                    }
                    TypeRef::Generic { name, args } => {
                        out.push_str(name);
                        if !args.is_empty() {
                            out.push('<');
                            stack.push(Task::Text(">"));
                            for (idx, arg) in args.iter().enumerate().rev() {
                                stack.push(Task::Type(arg));
                                if idx > 0 {
                                    stack.push(Task::Text(", "));
                                }
                            }
                        }
                    }
                    TypeRef::Tuple(elems) => {
                        out.push('(');
                        stack.push(Task::Text(")"));
                        if elems.len() == 1 {
                            stack.push(Task::Text(","));
                        }
                        for (idx, elem) in elems.iter().enumerate().rev() {
                            stack.push(Task::Type(elem));
                            if idx > 0 {
                                stack.push(Task::Text(", "));
                            }
                        }
                    }
                },
            }
        }
        out
    }

    pub fn is_slice(&self) -> bool {
        matches!(self, TypeRef::Slice { .. })
    }
}

impl Drop for TypeRef {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        let push_children = |ty: &mut TypeRef, stack: &mut Vec<TypeRef>| match ty {
            TypeRef::Slice { elem, .. }
            | TypeRef::BareSlice(elem)
            | TypeRef::Ref { inner: elem, .. } => {
                stack.push(std::mem::replace(elem.as_mut(), TypeRef::Unit));
            }
            TypeRef::Generic { args, .. } | TypeRef::Tuple(args) => {
                stack.append(args);
            }
            TypeRef::Named(_) | TypeRef::Unit => {}
        };
        push_children(self, &mut stack);
        while let Some(mut node) = stack.pop() {
            push_children(&mut node, &mut stack);
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Let {
        name: String,
        mutable: bool,
        ty: Option<TypeRef>,
        init: Expr,
        span: Span,
    },
    Assign {
        target: AssignTarget,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
    While {
        cond: Expr,
        body: Block,
        span: Span,
    },
    For {
        var: String,
        start: Expr,
        end: Expr,
        inclusive: bool,
        body: Block,
        span: Span,
    },
    If {
        cond: Expr,
        then_block: Block,
        else_block: Option<Block>,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
    Expr {
        expr: Expr,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum AssignTarget {
    Ident(String),
    Index { base: String, index: Expr },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    IntLit(u128, Option<IntSuffix>),
    FloatLit(f64, Option<FloatSuffix>),
    BoolLit(bool),
    StrLit(String),
    Ident(String),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        ty: TypeRef,
    },
    ArrayLit(Vec<Expr>),
    If {
        cond: Box<Expr>,
        then_block: Block,
        else_block: Block,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitXor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Rem => "%",
            BinOp::BitXor => "^",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "&&",
            BinOp::Or => "||",
        }
    }
}
