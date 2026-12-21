use crate::diagnostics::Span;

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Function(Function),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub is_pub: bool,
    pub name: String,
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
    Slice { mutable: bool, elem: Box<TypeRef> },
    Unit,
}

impl TypeRef {
    pub fn to_rust_string(&self) -> String {
        let mut slices = Vec::new();
        let mut current = self;
        while let TypeRef::Slice { mutable, elem } = current {
            slices.push(*mutable);
            current = elem;
        }
        let base = match current {
            TypeRef::Named(name) => name.as_str(),
            TypeRef::Unit => "()",
            TypeRef::Slice { .. } => unreachable!(),
        };
        let mut out = String::with_capacity(base.len() + slices.len() * 6);
        for &mutable in &slices {
            if mutable {
                out.push_str("&mut [");
            } else {
                out.push_str("&[");
            }
        }
        out.push_str(base);
        for _ in 0..slices.len() {
            out.push(']');
        }
        out
    }

    pub fn is_slice(&self) -> bool {
        matches!(self, TypeRef::Slice { .. })
    }
}

impl Drop for TypeRef {
    fn drop(&mut self) {
        let mut current = match self {
            TypeRef::Slice { elem, .. } => Some(std::mem::replace(elem.as_mut(), TypeRef::Unit)),
            _ => None,
        };
        while let Some(mut node) = current {
            current = match &mut node {
                TypeRef::Slice { elem, .. } => {
                    Some(std::mem::replace(elem.as_mut(), TypeRef::Unit))
                }
                _ => None,
            };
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
    IntLit(i64),
    FloatLit(f64),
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
