use crate::ast::{FloatSuffix, IntSuffix};
use crate::diagnostics::{Diagnostic, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    Fn,
    Let,
    Mut,
    If,
    Else,
    While,
    For,
    In,
    Return,
    Pub,
    True,
    False,
    As,
    Const,
    Struct,
    Enum,
    Trait,
    Impl,
    Use,
    Mod,
    Type,
    Static,
    Extern,
    Unsafe,
    Where,
    Async,
    // Literals & Identifiers
    Ident(String),
    Lifetime(String),
    IntLit(u128, Option<IntSuffix>),
    FloatLit(f64, Option<FloatSuffix>),
    StrLit(String),
    // Delimiters
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    // Punctuation & Operators
    Hash,
    Comma,
    Semi,
    Colon,
    ColonColon,
    Dot,
    DotDot,
    DotDotEq,
    Arrow,
    Amp,
    AmpAmp,
    Pipe,
    PipePipe,
    Bang,
    Eq,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Plus,
    PlusEq,
    Minus,
    MinusEq,
    Star,
    StarEq,
    Slash,
    SlashEq,
    Percent,
    Caret,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    base_offset: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self::new_with_offset(src, 0)
    }

    pub fn new_with_offset(src: &'a str, base_offset: usize) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            base_offset,
        }
    }

    fn make_span(&self, start: usize, end: usize) -> Span {
        Span::new(self.base_offset + start, self.base_offset + end)
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, Diagnostic> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace_and_comments()?;
            let start = self.pos;
            let Some(b) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span: self.make_span(start, start),
                });
                break;
            };

            let kind = match b {
                b'(' => {
                    self.pos += 1;
                    TokenKind::LParen
                }
                b')' => {
                    self.pos += 1;
                    TokenKind::RParen
                }
                b'{' => {
                    self.pos += 1;
                    TokenKind::LBrace
                }
                b'}' => {
                    self.pos += 1;
                    TokenKind::RBrace
                }
                b'[' => {
                    self.pos += 1;
                    TokenKind::LBracket
                }
                b']' => {
                    self.pos += 1;
                    TokenKind::RBracket
                }
                b'#' => {
                    self.pos += 1;
                    TokenKind::Hash
                }
                b',' => {
                    self.pos += 1;
                    TokenKind::Comma
                }
                b';' => {
                    self.pos += 1;
                    TokenKind::Semi
                }
                b'%' => {
                    self.pos += 1;
                    TokenKind::Percent
                }
                b'^' => {
                    self.pos += 1;
                    TokenKind::Caret
                }
                b':' => {
                    self.pos += 1;
                    if self.peek() == Some(b':') {
                        self.pos += 1;
                        TokenKind::ColonColon
                    } else {
                        TokenKind::Colon
                    }
                }
                b'.' => {
                    self.pos += 1;
                    if self.peek() == Some(b'.') {
                        self.pos += 1;
                        if self.peek() == Some(b'=') {
                            self.pos += 1;
                            TokenKind::DotDotEq
                        } else {
                            TokenKind::DotDot
                        }
                    } else {
                        TokenKind::Dot
                    }
                }
                b'&' => {
                    self.pos += 1;
                    if self.peek() == Some(b'&') {
                        self.pos += 1;
                        TokenKind::AmpAmp
                    } else {
                        TokenKind::Amp
                    }
                }
                b'|' => {
                    self.pos += 1;
                    if self.peek() == Some(b'|') {
                        self.pos += 1;
                        TokenKind::PipePipe
                    } else {
                        TokenKind::Pipe
                    }
                }
                b'!' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::BangEq
                    } else {
                        TokenKind::Bang
                    }
                }
                b'=' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::EqEq
                    } else {
                        TokenKind::Eq
                    }
                }
                b'<' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::LtEq
                    } else {
                        TokenKind::Lt
                    }
                }
                b'>' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::GtEq
                    } else {
                        TokenKind::Gt
                    }
                }
                b'+' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::PlusEq
                    } else {
                        TokenKind::Plus
                    }
                }
                b'-' => {
                    self.pos += 1;
                    if self.peek() == Some(b'>') {
                        self.pos += 1;
                        TokenKind::Arrow
                    } else if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::MinusEq
                    } else {
                        TokenKind::Minus
                    }
                }
                b'*' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::StarEq
                    } else {
                        TokenKind::Star
                    }
                }
                b'/' => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::SlashEq
                    } else {
                        TokenKind::Slash
                    }
                }
                b'"' => self.lex_string()?,
                b'\'' => self.lex_lifetime()?,
                b'0'..=b'9' => self.lex_number()?,
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => self.lex_ident_or_keyword(),
                other => {
                    let ch = self.src[self.pos..].chars().next().unwrap_or(other as char);
                    return Err(Diagnostic::error(
                        format!("unexpected character '{ch}'"),
                        self.make_span(start, start + ch.len_utf8()),
                    ));
                }
            };

            tokens.push(Token {
                kind,
                span: self.make_span(start, self.pos),
            });
        }
        Ok(tokens)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    fn next_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), Diagnostic> {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.pos += 1;
                } else {
                    break;
                }
            }

            if self.peek() == Some(b'/') && self.peek_next() == Some(b'/') {
                self.pos += 2;
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }

            if self.peek() == Some(b'/') && self.peek_next() == Some(b'*') {
                let start = self.pos;
                self.pos += 2;
                let mut depth = 1usize;
                while depth > 0 {
                    match (self.peek(), self.peek_next()) {
                        (Some(b'/'), Some(b'*')) => {
                            self.pos += 2;
                            depth += 1;
                        }
                        (Some(b'*'), Some(b'/')) => {
                            self.pos += 2;
                            depth -= 1;
                        }
                        (Some(_), _) => self.pos += 1,
                        (None, _) => {
                            return Err(Diagnostic::error(
                                "unterminated block comment",
                                self.make_span(start, self.pos),
                            ));
                        }
                    }
                }
                continue;
            }

            break;
        }
        Ok(())
    }

    fn lex_string(&mut self) -> Result<TokenKind, Diagnostic> {
        let start = self.pos;
        self.pos += 1; // opening quote
        let mut out = String::new();
        while let Some(ch) = self.next_char() {
            match ch {
                '"' => return Ok(TokenKind::StrLit(out)),
                '\\' => {
                    let Some(esc) = self.next_char() else {
                        return Err(Diagnostic::error(
                            "unterminated escape sequence in string literal",
                            self.make_span(start, self.pos),
                        ));
                    };
                    match esc {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '\\' => out.push('\\'),
                        '"' => out.push('"'),
                        other => out.push(other),
                    }
                }
                other => out.push(other),
            }
        }
        Err(Diagnostic::error(
            "unterminated string literal",
            self.make_span(start, self.pos),
        ))
    }

    fn lex_lifetime(&mut self) -> Result<TokenKind, Diagnostic> {
        let start = self.pos;
        if let Some(next) = self.peek_next() {
            if next.is_ascii_alphabetic() || next == b'_' {
                let mut end = self.pos + 2;
                while let Some(&b) = self.bytes.get(end) {
                    if b.is_ascii_alphanumeric() || b == b'_' {
                        end += 1;
                    } else {
                        break;
                    }
                }
                // Make sure this is a lifetime (e.g. `'a`, `'static`, `'_`) and not a char literal `'a'`.
                if self.bytes.get(end) != Some(&b'\'') {
                    self.pos = end;
                    return Ok(TokenKind::Lifetime(self.src[start..end].to_string()));
                }
            }
        }
        Err(Diagnostic::error(
            "unexpected character '''",
            self.make_span(start, start + 1),
        ))
    }

    fn lex_number(&mut self) -> Result<TokenKind, Diagnostic> {
        let start = self.pos;

        // Check for radix prefix: 0x (hex), 0b (binary), 0o (octal)
        if self.peek() == Some(b'0') {
            let radix_info = match self.peek_next() {
                Some(b'x') => Some((16u32, "hexadecimal")),
                Some(b'b') => Some((2u32, "binary")),
                Some(b'o') => Some((8u32, "octal")),
                _ => None,
            };

            if let Some((radix, radix_name)) = radix_info {
                self.pos += 2; // consume 0x / 0b / 0o
                let digits_start = self.pos;
                let mut has_digit = false;

                while let Some(b) = self.peek() {
                    if b == b'_' {
                        self.pos += 1;
                    } else if radix == 16 && b.is_ascii_hexdigit() {
                        has_digit = true;
                        self.pos += 1;
                    } else if radix != 16 && b.is_ascii_digit() {
                        let valid = match radix {
                            2 => matches!(b, b'0' | b'1'),
                            8 => matches!(b, b'0'..=b'7'),
                            _ => unreachable!(),
                        };
                        if !valid {
                            let ch = b as char;
                            return Err(Diagnostic::error(
                                format!("invalid digit '{ch}' in {radix_name} literal"),
                                self.make_span(start, self.pos + 1),
                            ));
                        }
                        has_digit = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }

                let digits_end = self.pos;

                // Optional integer suffix (e.g., u8, i64, usize)
                while let Some(b) = self.peek() {
                    if b.is_ascii_alphanumeric() || b == b'_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }

                if !has_digit {
                    return Err(Diagnostic::error(
                        format!("no valid digits found in {radix_name} literal"),
                        self.make_span(start, self.pos),
                    ));
                }

                let suffix_str = &self.src[digits_end..self.pos];
                let suffix = if suffix_str.is_empty() {
                    None
                } else if let Some(s) = IntSuffix::parse(suffix_str) {
                    Some(s)
                } else {
                    return Err(Diagnostic::error(
                        format!("invalid suffix '{suffix_str}' for {radix_name} integer literal"),
                        self.make_span(start, self.pos),
                    ));
                };

                let cleaned: String = self.src[digits_start..digits_end]
                    .chars()
                    .filter(|&c| c != '_')
                    .collect();

                let val = u128::from_str_radix(&cleaned, radix).map_err(|_| {
                    Diagnostic::error(
                        format!(
                            "integer literal '{}' overflows u128",
                            &self.src[start..self.pos]
                        ),
                        self.make_span(start, self.pos),
                    )
                })?;

                return Ok(TokenKind::IntLit(val, suffix));
            }
        }

        // Base-10 integer or float literal
        let mut is_float = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }

        // Optional fractional part: keep `0..n` and `1.abs()` untouched
        if self.peek() == Some(b'.') {
            match self.peek_next() {
                Some(n) if n.is_ascii_digit() => {
                    is_float = true;
                    self.pos += 1; // consume '.'
                    while let Some(b) = self.peek() {
                        if b.is_ascii_digit() || b == b'_' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                Some(b'.') => {}
                Some(n) if n.is_ascii_alphabetic() || n == b'_' => {}
                _ => {
                    // Trailing decimal point float literal (e.g., `1.`)
                    is_float = true;
                    self.pos += 1;
                }
            }
        }

        // Optional scientific exponent: `e`/`E` with optional `+`/`-` and at least one digit
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut has_exp_digits = false;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    has_exp_digits = true;
                    self.pos += 1;
                } else if b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !has_exp_digits {
                return Err(Diagnostic::error(
                    format!(
                        "expected at least one digit in exponent of '{}'",
                        &self.src[start..self.pos]
                    ),
                    self.make_span(start, self.pos),
                ));
            }
        }

        // Optional type suffix like i64, usize, f32, f64
        let num_end = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }

        let suffix_str = &self.src[num_end..self.pos];
        let cleaned: String = self.src[start..num_end]
            .chars()
            .filter(|&c| c != '_')
            .collect();

        if is_float {
            let suffix = if suffix_str.is_empty() {
                None
            } else if let Some(fs) = FloatSuffix::parse(suffix_str) {
                Some(fs)
            } else {
                return Err(Diagnostic::error(
                    format!("invalid suffix '{suffix_str}' for float literal"),
                    self.make_span(start, self.pos),
                ));
            };

            let val = cleaned.parse::<f64>().map_err(|_| {
                Diagnostic::error(
                    format!("invalid float literal '{cleaned}'"),
                    self.make_span(start, self.pos),
                )
            })?;
            Ok(TokenKind::FloatLit(val, suffix))
        } else if let Some(fs) = FloatSuffix::parse(suffix_str) {
            // Integer-shaped decimal literal with f32/f64 suffix (e.g., `1f64`)
            let val = cleaned.parse::<f64>().map_err(|_| {
                Diagnostic::error(
                    format!("invalid float literal '{cleaned}'"),
                    self.make_span(start, self.pos),
                )
            })?;
            Ok(TokenKind::FloatLit(val, Some(fs)))
        } else {
            let suffix = if suffix_str.is_empty() {
                None
            } else if let Some(is) = IntSuffix::parse(suffix_str) {
                Some(is)
            } else {
                return Err(Diagnostic::error(
                    format!("invalid suffix '{suffix_str}' for integer literal"),
                    self.make_span(start, self.pos),
                ));
            };

            let val = cleaned.parse::<u128>().map_err(|_| {
                Diagnostic::error(
                    format!(
                        "integer literal '{}' overflows u128",
                        &self.src[start..self.pos]
                    ),
                    self.make_span(start, self.pos),
                )
            })?;
            Ok(TokenKind::IntLit(val, suffix))
        }
    }

    fn lex_ident_or_keyword(&mut self) -> TokenKind {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let text = &self.src[start..self.pos];
        match text {
            "fn" => TokenKind::Fn,
            "let" => TokenKind::Let,
            "mut" => TokenKind::Mut,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "return" => TokenKind::Return,
            "pub" => TokenKind::Pub,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "as" => TokenKind::As,
            "const" => TokenKind::Const,
            "struct" => TokenKind::Struct,
            "enum" => TokenKind::Enum,
            "trait" => TokenKind::Trait,
            "impl" => TokenKind::Impl,
            "use" => TokenKind::Use,
            "mod" => TokenKind::Mod,
            "type" => TokenKind::Type,
            "static" => TokenKind::Static,
            "extern" => TokenKind::Extern,
            "unsafe" => TokenKind::Unsafe,
            "where" => TokenKind::Where,
            "async" => TokenKind::Async,
            _ => TokenKind::Ident(text.to_string()),
        }
    }
}
