use crate::ast::{Item, PassthroughItem, PassthroughKind, Program};
use crate::diagnostics::{Diagnostic, Span};
use crate::lexer::Lexer;
use crate::parser::Parser;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemTermination {
    /// Item terminates at a top-level `;` (e.g. `use`, `type`, `static`, `const`, `extern crate`).
    SemiOnly,
    /// Item terminates at the closing `}` of a top-level `{ ... }` block (e.g. `enum`, `trait`, `impl`, `extern { ... }`).
    BraceOnly,
    /// Item terminates at either a top-level `;` or the closing `}` of a top-level `{ ... }` block (e.g. `struct`, `mod`).
    BraceOrSemi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopLevelKind {
    Function,
    Passthrough(PassthroughKind, ItemTermination),
    Unknown,
}

/// Hybrid source-level scanner that partitions a Rust/Ruttl source file into
/// top-level items, delegating `fn` items to `Lexer` + `Parser` and capturing
/// non-contract Rust items (`struct`, `enum`, `trait`, `impl`, `use`, `mod`,
/// `type`, `static`, `const`, `extern`, `unsafe`, `#![...]`) verbatim via
/// iterative balanced delimiter scanning.
pub(crate) fn parse_program_hybrid(source: &str) -> Result<Program, Diagnostic> {
    let mut scanner = SourceScanner::new(source);
    scanner.parse_program()
}

struct SourceScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SourceScanner<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn parse_program(&mut self) -> Result<Program, Diagnostic> {
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            if self.pos >= self.bytes.len() {
                break;
            }

            let item_start = self.pos;

            // Handle top-level inner attributes (`#![...]`) as passthrough items.
            if self.peek() == Some(b'#') && self.is_inner_attr_at(self.pos) {
                let end = self.scan_attribute(self.pos)?;
                items.push(Item::Passthrough(PassthroughItem {
                    kind: PassthroughKind::InnerAttr,
                    source: self.src[item_start..end].to_string(),
                    span: Span::new(item_start, end),
                }));
                self.pos = end;
                continue;
            }

            // Scan any leading outer attributes (`#[...]`) and track Ruttl contract attributes.
            let mut first_contract_span: Option<Span> = None;
            let mut scan_pos = self.pos;
            while scan_pos < self.bytes.len() {
                scan_pos = self.skip_ws_and_comments_from(scan_pos)?;
                if self.bytes.get(scan_pos) == Some(&b'#') && !self.is_inner_attr_at(scan_pos) {
                    if first_contract_span.is_none() {
                        if let Some(cspan) = self.detect_contract_attr_at(scan_pos) {
                            first_contract_span = Some(cspan);
                        }
                    }
                    scan_pos = self.scan_attribute(scan_pos)?;
                } else {
                    break;
                }
            }

            let after_attrs = self.skip_ws_and_comments_from(scan_pos)?;
            if after_attrs >= self.bytes.len() {
                // Dangling attribute(s) with no item following; delegate to Lexer + Parser for consistent diagnostic.
                let tokens =
                    Lexer::new_with_offset(&self.src[item_start..], item_start).tokenize()?;
                let mut parser = Parser::new(tokens);
                items.push(parser.parse_item()?);
                break;
            }

            let kind = self.classify_item(after_attrs)?;
            match kind {
                TopLevelKind::Function => {
                    let item_end = self.scan_fn_item_end(after_attrs)?;
                    let slice = &self.src[item_start..item_end];
                    let tokens = Lexer::new_with_offset(slice, item_start).tokenize()?;
                    let mut parser = Parser::new(tokens);
                    let item = parser.parse_item()?;
                    items.push(item);
                    self.pos = item_end;
                }
                TopLevelKind::Passthrough(pt_kind, term) => {
                    if let Some(contract_span) = first_contract_span {
                        return Err(Diagnostic::error(
                            "contract attributes (#[requires], #[ensures], #[total]) are not supported on passthrough items",
                            contract_span,
                        ));
                    }
                    let item_end = self.scan_passthrough_item_end(after_attrs, pt_kind, term)?;
                    items.push(Item::Passthrough(PassthroughItem {
                        kind: pt_kind,
                        source: self.src[item_start..item_end].to_string(),
                        span: Span::new(item_start, item_end),
                    }));
                    self.pos = item_end;
                }
                TopLevelKind::Unknown => {
                    // Fall back to Lexer + Parser so unrecognized tokens produce exact existing diagnostics.
                    let tokens =
                        Lexer::new_with_offset(&self.src[item_start..], item_start).tokenize()?;
                    let mut parser = Parser::new(tokens);
                    items.push(parser.parse_item()?);
                    break;
                }
            }
        }
        Ok(Program { items })
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), Diagnostic> {
        self.pos = self.skip_ws_and_comments_from(self.pos)?;
        Ok(())
    }

    fn skip_ws_and_comments_from(&self, mut i: usize) -> Result<usize, Diagnostic> {
        let len = self.bytes.len();
        loop {
            while i < len && self.bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i + 1 < len && self.bytes[i] == b'/' && self.bytes[i + 1] == b'/' {
                i += 2;
                while i < len && self.bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if i + 1 < len && self.bytes[i] == b'/' && self.bytes[i + 1] == b'*' {
                i = self.scan_block_comment(i)?;
                continue;
            }
            break;
        }
        Ok(i)
    }

    fn scan_block_comment(&self, start: usize) -> Result<usize, Diagnostic> {
        let len = self.bytes.len();
        let mut i = start + 2;
        let mut depth = 1usize;
        while i < len && depth > 0 {
            if self.bytes[i] == b'/' && i + 1 < len && self.bytes[i + 1] == b'*' {
                depth += 1;
                i += 2;
            } else if self.bytes[i] == b'*' && i + 1 < len && self.bytes[i + 1] == b'/' {
                depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        if depth != 0 {
            return Err(Diagnostic::error(
                "unterminated block comment",
                Span::new(start, i),
            ));
        }
        Ok(i)
    }

    fn scan_quoted_string(&self, start: usize) -> Result<usize, Diagnostic> {
        let len = self.bytes.len();
        let mut i = start + 1;
        while i < len {
            match self.bytes[i] {
                b'\\' => {
                    if i + 1 >= len {
                        return Err(Diagnostic::error(
                            "unterminated escape sequence in string literal",
                            Span::new(start, len),
                        ));
                    }
                    // Advance past backslash and the following UTF-8 char safely.
                    let ch = self.src[i + 1..].chars().next().unwrap_or('\0');
                    i += 1 + ch.len_utf8();
                }
                b'"' => return Ok(i + 1),
                _ => {
                    let ch = self.src[i..].chars().next().unwrap_or('\0');
                    i += ch.len_utf8();
                }
            }
        }
        Err(Diagnostic::error(
            "unterminated string literal",
            Span::new(start, len),
        ))
    }

    fn try_scan_raw_string(&self, start: usize) -> Result<Option<usize>, Diagnostic> {
        let len = self.bytes.len();
        if start > 0 && is_ident_continue(self.bytes[start - 1]) {
            return Ok(None);
        }
        let mut i = start;
        if self.bytes[i] == b'b' || self.bytes[i] == b'c' {
            if i + 1 < len && self.bytes[i + 1] == b'r' {
                i += 2;
            } else {
                return Ok(None);
            }
        } else if self.bytes[i] == b'r' {
            i += 1;
        } else {
            return Ok(None);
        }

        let mut hashes = 0usize;
        while i < len && self.bytes[i] == b'#' {
            hashes += 1;
            i += 1;
        }
        if i >= len || self.bytes[i] != b'"' {
            return Ok(None);
        }
        i += 1; // opening quote

        while i < len {
            if self.bytes[i] == b'"' {
                let mut matched = 0usize;
                while matched < hashes
                    && i + 1 + matched < len
                    && self.bytes[i + 1 + matched] == b'#'
                {
                    matched += 1;
                }
                if matched == hashes {
                    return Ok(Some(i + 1 + hashes));
                }
            }
            i += 1;
        }
        Err(Diagnostic::error(
            "unterminated raw string literal",
            Span::new(start, len),
        ))
    }

    fn try_scan_char_literal(&self, start: usize) -> Option<usize> {
        let len = self.bytes.len();
        let mut i = start + 1;
        if i >= len {
            return None;
        }
        if self.bytes[i] == b'\\' {
            i += 1;
            if i >= len {
                return None;
            }
            match self.bytes[i] {
                b'u' => {
                    i += 1;
                    if i < len && self.bytes[i] == b'{' {
                        while i < len && self.bytes[i] != b'}' {
                            i += 1;
                        }
                        if i < len && self.bytes[i] == b'}' {
                            i += 1;
                        }
                    }
                }
                b'x' => {
                    i = (i + 3).min(len);
                }
                _ => {
                    let ch = self.src[i..].chars().next()?;
                    i += ch.len_utf8();
                }
            }
            if i < len && self.bytes[i] == b'\'' {
                return Some(i + 1);
            }
            return None;
        }
        let ch = self.src[i..].chars().next()?;
        if ch == '\'' || ch == '\n' || ch == '\r' {
            return None;
        }
        let after = i + ch.len_utf8();
        if after < len && self.bytes[after] == b'\'' {
            return Some(after + 1);
        }
        None
    }

    fn is_inner_attr_at(&self, hash_pos: usize) -> bool {
        let Ok(next) = self.skip_ws_and_comments_from(hash_pos + 1) else {
            return false;
        };
        if self.bytes.get(next) != Some(&b'!') {
            return false;
        }
        let Ok(after_bang) = self.skip_ws_and_comments_from(next + 1) else {
            return false;
        };
        self.bytes.get(after_bang) == Some(&b'[')
    }

    /// Checks whether an outer attribute at `hash_pos` is a Ruttl contract attribute
    /// (`#[requires(...)]`, `#[ensures(...)]`, or `#[total]`), returning its span if so.
    fn detect_contract_attr_at(&self, hash_pos: usize) -> Option<Span> {
        let i = self.skip_ws_and_comments_from(hash_pos + 1).ok()?;
        if self.bytes.get(i) != Some(&b'[') {
            return None;
        }
        let ident_start = self.skip_ws_and_comments_from(i + 1).ok()?;
        let (ident, ident_end) = self.peek_ident_at(ident_start)?;
        if matches!(ident, "requires" | "ensures" | "total") {
            Some(Span::new(hash_pos, ident_end))
        } else {
            None
        }
    }

    /// Scans a single attribute (`#[...]` or `#![...]`) starting at `#`.
    fn scan_attribute(&self, start: usize) -> Result<usize, Diagnostic> {
        let mut i = self.skip_ws_and_comments_from(start + 1)?;
        if self.bytes.get(i) == Some(&b'!') {
            i = self.skip_ws_and_comments_from(i + 1)?;
        }
        if self.bytes.get(i) != Some(&b'[') {
            return Err(Diagnostic::error(
                "expected '[' after '#'",
                Span::new(i, (i + 1).min(self.bytes.len())),
            ));
        }
        let bracket_start = i;
        i += 1;
        let mut stack: Vec<(u8, usize)> = vec![(b'[', bracket_start)];
        while i < self.bytes.len() && !stack.is_empty() {
            let b = self.bytes[i];
            if b == b'/' && i + 1 < self.bytes.len() && self.bytes[i + 1] == b'/' {
                i += 2;
                while i < self.bytes.len() && self.bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < self.bytes.len() && self.bytes[i + 1] == b'*' {
                i = self.scan_block_comment(i)?;
                continue;
            }
            if let Some(end) = self.try_scan_raw_string(i)? {
                i = end;
                continue;
            }
            if b == b'"' {
                i = self.scan_quoted_string(i)?;
                continue;
            }
            if b == b'\'' {
                if let Some(end) = self.try_scan_char_literal(i) {
                    i = end;
                    continue;
                }
                i += 1;
                continue;
            }
            match b {
                b'(' | b'[' | b'{' => stack.push((b, i)),
                b')' | b']' | b'}' => {
                    let expected = matching_open(b);
                    match stack.pop() {
                        Some((open, _)) if open == expected => {}
                        _ => {
                            return Err(Diagnostic::error(
                                format!("mismatched closing delimiter '{}'", b as char),
                                Span::new(i, i + 1),
                            ));
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if let Some((open, open_pos)) = stack.last().copied() {
            return Err(Diagnostic::error(
                format!("unclosed '{}' in attribute", open as char),
                Span::new(open_pos, open_pos + 1),
            ));
        }
        Ok(i)
    }

    fn peek_ident_at(&self, start: usize) -> Option<(&'a str, usize)> {
        let b = *self.bytes.get(start)?;
        if !is_ident_start(b) {
            return None;
        }
        let mut end = start + 1;
        while end < self.bytes.len() && is_ident_continue(self.bytes[end]) {
            end += 1;
        }
        Some((&self.src[start..end], end))
    }

    /// Classifies the top-level item starting at `pos` (after leading attributes).
    fn classify_item(&self, mut pos: usize) -> Result<TopLevelKind, Diagnostic> {
        pos = self.skip_ws_and_comments_from(pos)?;

        // Optional visibility: `pub` or `pub(...)`
        if let Some(("pub", after_pub)) = self.peek_ident_at(pos) {
            pos = self.skip_ws_and_comments_from(after_pub)?;
            if self.bytes.get(pos) == Some(&b'(') {
                pos = self.scan_balanced_parens(pos)?;
                pos = self.skip_ws_and_comments_from(pos)?;
            }
        }

        // Check item keyword / qualifiers
        let Some((kw, after_kw)) = self.peek_ident_at(pos) else {
            return Ok(TopLevelKind::Unknown);
        };

        match kw {
            "fn" => Ok(TopLevelKind::Function),
            "struct" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Struct,
                ItemTermination::BraceOrSemi,
            )),
            "enum" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Enum,
                ItemTermination::BraceOnly,
            )),
            "trait" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Trait,
                ItemTermination::BraceOnly,
            )),
            "impl" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Impl,
                ItemTermination::BraceOnly,
            )),
            "use" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Use,
                ItemTermination::SemiOnly,
            )),
            "mod" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Mod,
                ItemTermination::BraceOrSemi,
            )),
            "type" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::TypeAlias,
                ItemTermination::SemiOnly,
            )),
            "static" => Ok(TopLevelKind::Passthrough(
                PassthroughKind::Static,
                ItemTermination::SemiOnly,
            )),
            "const" => {
                let next_pos = self.skip_ws_and_comments_from(after_kw)?;
                match self.peek_ident_at(next_pos) {
                    Some(("fn" | "unsafe" | "extern", _)) => Ok(TopLevelKind::Function),
                    _ => Ok(TopLevelKind::Passthrough(
                        PassthroughKind::Const,
                        ItemTermination::SemiOnly,
                    )),
                }
            }
            "async" => {
                let next_pos = self.skip_ws_and_comments_from(after_kw)?;
                match self.peek_ident_at(next_pos) {
                    Some(("fn" | "unsafe" | "extern", _)) => Ok(TopLevelKind::Function),
                    _ => Ok(TopLevelKind::Unknown),
                }
            }
            "unsafe" => {
                let next_pos = self.skip_ws_and_comments_from(after_kw)?;
                match self.peek_ident_at(next_pos) {
                    Some(("fn", _)) => Ok(TopLevelKind::Function),
                    Some(("trait", _)) => Ok(TopLevelKind::Passthrough(
                        PassthroughKind::Trait,
                        ItemTermination::BraceOnly,
                    )),
                    Some(("impl", _)) => Ok(TopLevelKind::Passthrough(
                        PassthroughKind::Impl,
                        ItemTermination::BraceOnly,
                    )),
                    Some(("extern", after_ext)) => self.classify_after_extern(after_ext),
                    _ => Ok(TopLevelKind::Unknown),
                }
            }
            "extern" => self.classify_after_extern(after_kw),
            _ => Ok(TopLevelKind::Unknown),
        }
    }

    fn classify_after_extern(&self, after_extern: usize) -> Result<TopLevelKind, Diagnostic> {
        let mut next_pos = self.skip_ws_and_comments_from(after_extern)?;
        // `extern crate foo;`
        if let Some(("crate", _)) = self.peek_ident_at(next_pos) {
            return Ok(TopLevelKind::Passthrough(
                PassthroughKind::ExternCrate,
                ItemTermination::SemiOnly,
            ));
        }
        // Optional ABI string literal: `extern "C" ...`
        if self.bytes.get(next_pos) == Some(&b'"') {
            next_pos = self.scan_quoted_string(next_pos)?;
            next_pos = self.skip_ws_and_comments_from(next_pos)?;
        }
        if let Some(("fn", _)) = self.peek_ident_at(next_pos) {
            return Ok(TopLevelKind::Function);
        }
        if self.bytes.get(next_pos) == Some(&b'{') {
            return Ok(TopLevelKind::Passthrough(
                PassthroughKind::ExternBlock,
                ItemTermination::BraceOnly,
            ));
        }
        // Unrecognized/malformed after `extern`: treat as extern block so balanced scanner or parser reports a clear error.
        Ok(TopLevelKind::Passthrough(
            PassthroughKind::ExternBlock,
            ItemTermination::BraceOrSemi,
        ))
    }

    fn scan_balanced_parens(&self, start: usize) -> Result<usize, Diagnostic> {
        let mut i = start + 1;
        let mut stack: Vec<(u8, usize)> = vec![(b'(', start)];
        while i < self.bytes.len() && !stack.is_empty() {
            let b = self.bytes[i];
            if b == b'/' && i + 1 < self.bytes.len() && self.bytes[i + 1] == b'/' {
                i += 2;
                while i < self.bytes.len() && self.bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < self.bytes.len() && self.bytes[i + 1] == b'*' {
                i = self.scan_block_comment(i)?;
                continue;
            }
            if let Some(end) = self.try_scan_raw_string(i)? {
                i = end;
                continue;
            }
            if b == b'"' {
                i = self.scan_quoted_string(i)?;
                continue;
            }
            match b {
                b'(' | b'[' | b'{' => stack.push((b, i)),
                b')' | b']' | b'}' => {
                    let expected = matching_open(b);
                    match stack.pop() {
                        Some((open, _)) if open == expected => {}
                        _ => {
                            return Err(Diagnostic::error(
                                format!("mismatched closing delimiter '{}'", b as char),
                                Span::new(i, i + 1),
                            ));
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if let Some((open, open_pos)) = stack.last().copied() {
            return Err(Diagnostic::error(
                format!("unclosed '{}' in visibility modifier", open as char),
                Span::new(open_pos, open_pos + 1),
            ));
        }
        Ok(i)
    }

    /// Locates the end of a `fn` item so `Lexer` + `Parser` only lex this single function.
    /// If the function is malformed/unclosed, returns `self.bytes.len()` so `Parser` emits
    /// its normal syntax diagnostic.
    fn scan_fn_item_end(&self, start: usize) -> Result<usize, Diagnostic> {
        let len = self.bytes.len();
        let mut i = start;
        let mut stack: Vec<(u8, usize)> = Vec::new();
        let mut entered_body_brace = false;

        while i < len {
            let b = self.bytes[i];
            if b == b'/' && i + 1 < len && self.bytes[i + 1] == b'/' {
                i += 2;
                while i < len && self.bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < len && self.bytes[i + 1] == b'*' {
                i = self.scan_block_comment(i)?;
                continue;
            }
            if let Some(end) = self.try_scan_raw_string(i)? {
                i = end;
                continue;
            }
            if b == b'"' {
                i = self.scan_quoted_string(i)?;
                continue;
            }
            if b == b'\'' {
                if let Some(end) = self.try_scan_char_literal(i) {
                    i = end;
                    continue;
                }
                i += 1;
                continue;
            }

            match b {
                b'{' => {
                    if stack.is_empty() {
                        entered_body_brace = true;
                    }
                    stack.push((b'{', i));
                }
                b'(' | b'[' => stack.push((b, i)),
                b'}' | b')' | b']' => {
                    let expected = matching_open(b);
                    if stack.last().is_some_and(|&(open, _)| open == expected) {
                        stack.pop();
                        if stack.is_empty() && b == b'}' && entered_body_brace {
                            return Ok(i + 1);
                        }
                    } else {
                        // Let Parser produce the exact syntax error for malformed fn items.
                        return Ok(len);
                    }
                }
                b';' if stack.is_empty() && !entered_body_brace => {
                    // Malformed prototype like `fn foo();` — stop here and let Parser report error.
                    return Ok(i + 1);
                }
                _ => {}
            }
            i += 1;
        }
        Ok(len)
    }

    /// Scans a passthrough Rust item to its balanced end, rejecting any embedded Ruttl
    /// contract attributes (`#[requires]`, `#[ensures]`, `#[total]`) and reporting clear
    /// diagnostics on unclosed or mismatched delimiters.
    fn scan_passthrough_item_end(
        &self,
        start: usize,
        kind: PassthroughKind,
        term: ItemTermination,
    ) -> Result<usize, Diagnostic> {
        let len = self.bytes.len();
        let mut i = start;
        let mut stack: Vec<(u8, usize)> = Vec::new();
        let mut saw_top_brace = false;

        while i < len {
            let b = self.bytes[i];
            if b == b'/' && i + 1 < len && self.bytes[i + 1] == b'/' {
                i += 2;
                while i < len && self.bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < len && self.bytes[i + 1] == b'*' {
                i = self.scan_block_comment(i)?;
                continue;
            }
            if let Some(end) = self.try_scan_raw_string(i)? {
                i = end;
                continue;
            }
            if b == b'"' {
                i = self.scan_quoted_string(i)?;
                continue;
            }
            if b == b'\'' {
                if let Some(end) = self.try_scan_char_literal(i) {
                    i = end;
                    continue;
                }
                i += 1;
                continue;
            }
            if b == b'#' {
                if let Some(cspan) = self.detect_contract_attr_at(i) {
                    return Err(Diagnostic::error(
                        "contract attributes (#[requires], #[ensures], #[total]) are not supported inside passthrough items",
                        cspan,
                    ));
                }
                i += 1;
                continue;
            }

            match b {
                b'{' => {
                    if stack.is_empty() {
                        saw_top_brace = true;
                    }
                    stack.push((b'{', i));
                }
                b'(' | b'[' => stack.push((b, i)),
                b'}' | b')' | b']' => {
                    let expected = matching_open(b);
                    match stack.pop() {
                        Some((open, _)) if open == expected => {
                            if stack.is_empty()
                                && b == b'}'
                                && saw_top_brace
                                && matches!(
                                    term,
                                    ItemTermination::BraceOnly | ItemTermination::BraceOrSemi
                                )
                            {
                                return Ok(i + 1);
                            }
                        }
                        _ => {
                            return Err(Diagnostic::error(
                                format!(
                                    "mismatched closing delimiter '{}' in {} item",
                                    b as char,
                                    passthrough_kind_name(kind)
                                ),
                                Span::new(i, i + 1),
                            ));
                        }
                    }
                }
                b';' if stack.is_empty() => match term {
                    ItemTermination::SemiOnly | ItemTermination::BraceOrSemi => {
                        return Ok(i + 1);
                    }
                    ItemTermination::BraceOnly => {
                        return Err(Diagnostic::error(
                            format!(
                                "expected '{{' in {} item, found ';'",
                                passthrough_kind_name(kind)
                            ),
                            Span::new(i, i + 1),
                        ));
                    }
                },
                _ => {}
            }
            i += 1;
        }

        if let Some((open, open_pos)) = stack.last().copied() {
            return Err(Diagnostic::error(
                format!(
                    "unclosed '{}' in {} item",
                    open as char,
                    passthrough_kind_name(kind)
                ),
                Span::new(open_pos, open_pos + 1),
            ));
        }

        let expected_end = match term {
            ItemTermination::SemiOnly => "';'",
            ItemTermination::BraceOnly => "'{ ... }'",
            ItemTermination::BraceOrSemi => "';' or '{ ... }'",
        };
        Err(Diagnostic::error(
            format!(
                "unterminated {} item: expected {expected_end}",
                passthrough_kind_name(kind)
            ),
            Span::new(start, len),
        ))
    }
}

fn matching_open(close: u8) -> u8 {
    match close {
        b')' => b'(',
        b']' => b'[',
        b'}' => b'{',
        _ => 0,
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn passthrough_kind_name(kind: PassthroughKind) -> &'static str {
    match kind {
        PassthroughKind::Struct => "struct",
        PassthroughKind::Enum => "enum",
        PassthroughKind::Trait => "trait",
        PassthroughKind::Impl => "impl",
        PassthroughKind::Use => "use",
        PassthroughKind::Mod => "mod",
        PassthroughKind::TypeAlias => "type",
        PassthroughKind::Static => "static",
        PassthroughKind::Const => "const",
        PassthroughKind::ExternBlock => "extern",
        PassthroughKind::ExternCrate => "extern crate",
        PassthroughKind::InnerAttr => "inner attribute",
    }
}
