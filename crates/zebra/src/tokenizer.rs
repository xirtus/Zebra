// SPDX-License-Identifier: GPL-3.0-only
//! The two tokenizers GGUF models carry: SentencePiece-style (`llama`: scored merges,
//! byte fallback) and byte-level BPE (`gpt2`: ranked merges, used by Llama 3 and Qwen).
//! Control and user-defined tokens written literally in the text (`<|im_start|>`) are
//! matched first and become their own ids.

use crate::gguf::Gguf;
use crate::{Error, Result};
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Spm,
    Bpe,
}

/// How BPE splits text into words before merging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pre {
    Gpt2,
    /// Llama 3: digits in runs of up to three.
    Llama3,
    /// Qwen 2: every digit alone.
    Qwen2,
}

pub struct Tokenizer<'a> {
    pub kind: Kind,
    pub tokens: Vec<&'a str>,
    scores: Vec<f32>,
    ids: BTreeMap<&'a str, u32>,
    merges: BTreeMap<(&'a str, &'a str), u32>,
    specials: Vec<(&'a str, u32)>,
    control: Vec<bool>,
    byte_ids: [Option<u32>; 256],
    pre: Pre,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    /// Ids that end a turn besides `eos` (`<|eot_id|>`, `<|im_end|>`).
    pub stops: Vec<u32>,
    pub add_bos: bool,
    add_space_prefix: bool,
}

/// GPT-2's byte-to-character table: printable bytes stand for themselves, the rest
/// map to U+0100 onwards.
fn byte_char(b: u8) -> char {
    let printable = |b: u8| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    if printable(b) {
        return b as char;
    }
    let mut n = 0u32;
    for x in 0..b {
        if !printable(x) {
            n += 1;
        }
    }
    char::from_u32(256 + n).unwrap()
}

fn char_byte(c: char) -> Option<u8> {
    let u = c as u32;
    if u < 256 {
        let b = u as u8;
        if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
            return Some(b);
        }
        return None;
    }
    let mut n = 0u32;
    for x in 0..=255u8 {
        if !((33..=126).contains(&x) || (161..=172).contains(&x) || x >= 174) {
            if 256 + n == u {
                return Some(x);
            }
            n += 1;
        }
    }
    None
}

impl<'a> Tokenizer<'a> {
    pub fn from_gguf(g: &Gguf<'a>) -> Result<Tokenizer<'a>> {
        let key = |k: &str| g.get(k);
        let model = key("tokenizer.ggml.model").and_then(|v| v.as_str()).ok_or_else(|| Error::Key("tokenizer.ggml.model".into()))?;
        let kind = match model {
            "llama" => Kind::Spm,
            "gpt2" => Kind::Bpe,
            other => return Err(Error::Key(alloc::format!("tokenizer.ggml.model = {other} (not supported yet)"))),
        };
        let tokens: Vec<&str> = key("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::Key("tokenizer.ggml.tokens".into()))?
            .strings()
            .collect();
        let scores: Vec<f32> = key("tokenizer.ggml.scores").and_then(|v| v.as_array()).map(|a| a.f32s().collect()).unwrap_or_default();
        let types: Vec<u64> = key("tokenizer.ggml.token_type").and_then(|v| v.as_array()).map(|a| a.u64s().collect()).unwrap_or_default();
        let mut ids = BTreeMap::new();
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(*t).or_insert(i as u32);
        }
        let mut merges = BTreeMap::new();
        if let Some(a) = key("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            for (rank, m) in a.strings().enumerate() {
                if let Some(sp) = m.find(' ') {
                    merges.insert((&m[..sp], &m[sp + 1..]), rank as u32);
                }
            }
        }
        let mut specials = Vec::new();
        let mut control = alloc::vec![false; tokens.len()];
        for (i, &ty) in types.iter().enumerate() {
            // 3 = control, 4 = user defined.
            if (ty == 3 || ty == 4) && !tokens[i].is_empty() {
                specials.push((tokens[i], i as u32));
            }
            if ty == 3 {
                control[i] = true;
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mut byte_ids = [None; 256];
        for b in 0..256usize {
            let name = alloc::format!("<0x{b:02X}>");
            byte_ids[b] = ids.get(name.as_str()).copied();
        }
        let pre = match key("tokenizer.ggml.pre").and_then(|v| v.as_str()) {
            Some("llama-bpe") | Some("llama3") | Some("smaug-bpe") => Pre::Llama3,
            Some("qwen2") | Some("deepseek-llm") => Pre::Qwen2,
            _ => Pre::Gpt2,
        };
        let id = |k: &str| key(k).and_then(|v| v.as_u64()).map(|v| v as u32);
        let mut stops = Vec::new();
        for name in ["<|eot_id|>", "<|im_end|>", "<|end|>", "<|endoftext|>", "<end_of_turn>"] {
            if let Some(&i) = ids.get(name) {
                stops.push(i);
            }
        }
        if let Some(e) = id("tokenizer.ggml.eos_token_id") {
            stops.push(e);
        }
        Ok(Tokenizer {
            kind,
            scores,
            ids,
            merges,
            specials,
            control,
            byte_ids,
            pre,
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            stops,
            // Llama 3 files often leave the key out, but the model is trained with BOS.
            add_bos: key("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()).unwrap_or(kind == Kind::Spm || pre == Pre::Llama3),
            add_space_prefix: key("tokenizer.ggml.add_space_prefix").and_then(|v| v.as_bool()).unwrap_or(kind == Kind::Spm),
            tokens,
        })
    }

    pub fn vocab(&self) -> usize {
        self.tokens.len()
    }

    /// Control and user-defined tokens (`<|im_start|>`, `<tool_call>`, `<think>`):
    /// tokens that stand for markup, not for text written out.
    pub fn is_special(&self, id: u32) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false) || self.specials.iter().any(|&(_, i)| i == id)
    }

    pub fn is_stop(&self, id: u32) -> bool {
        self.stops.contains(&id)
    }

    /// All token ids that end generation (EOS and chat turn terminators).
    pub fn stop_ids(&self) -> &[u32] {
        &self.stops
    }

    /// Text to ids. `bos` adds the begin-of-sequence token when the model wants one.
    pub fn encode(&self, text: &str, bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if bos && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        let mut rest = text;
        let mut first = true;
        while !rest.is_empty() {
            // The earliest special token, longest first at the same place.
            let mut hit: Option<(usize, &str, u32)> = None;
            for &(s, id) in &self.specials {
                if let Some(at) = rest.find(s) {
                    if hit.is_none_or(|(h, hs, _)| at < h || (at == h && s.len() > hs.len())) {
                        hit = Some((at, s, id));
                    }
                }
            }
            let (plain, tail) = match hit {
                Some((at, s, id)) => (&rest[..at], Some((s, id))),
                None => (rest, None),
            };
            if !plain.is_empty() {
                match self.kind {
                    Kind::Spm => self.spm(plain, first, &mut out),
                    Kind::Bpe => self.bpe(plain, &mut out),
                }
            }
            first = false;
            match tail {
                Some((s, id)) => {
                    out.push(id);
                    rest = &rest[plain.len() + s.len()..];
                }
                None => break,
            }
        }
        out
    }

    fn spm(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        let mut s = String::with_capacity(text.len() + 3);
        if first && self.add_space_prefix {
            s.push('\u{2581}');
        }
        for ch in text.chars() {
            s.push(if ch == ' ' { '\u{2581}' } else { ch });
        }
        // Symbols as byte ranges of `s`, merged greedily by best score.
        let mut sym: Vec<(usize, usize)> = s.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
        loop {
            let mut best: Option<(usize, f32)> = None;
            for i in 0..sym.len().saturating_sub(1) {
                let piece = &s[sym[i].0..sym[i + 1].1];
                if let Some(&id) = self.ids.get(piece) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if best.is_none_or(|(_, b)| sc > b) {
                        best = Some((i, sc));
                    }
                }
            }
            match best {
                Some((i, _)) => {
                    sym[i].1 = sym[i + 1].1;
                    sym.remove(i + 1);
                }
                None => break,
            }
        }
        for (a, b) in sym {
            let piece = &s[a..b];
            match self.ids.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for byte in piece.bytes() {
                        out.push(self.byte_ids[byte as usize].unwrap_or(0));
                    }
                }
            }
        }
    }

    fn bpe(&self, text: &str, out: &mut Vec<u32>) {
        for word in pre_split(text, self.pre) {
            let mapped: String = word.bytes().map(byte_char).collect();
            if let Some(&id) = self.ids.get(mapped.as_str()) {
                out.push(id);
                continue;
            }
            let mut sym: Vec<(usize, usize)> = mapped.char_indices().map(|(i, c)| (i, i + c.len_utf8())).collect();
            loop {
                let mut best: Option<(usize, u32)> = None;
                for i in 0..sym.len().saturating_sub(1) {
                    let pair = (&mapped[sym[i].0..sym[i].1], &mapped[sym[i + 1].0..sym[i + 1].1]);
                    if let Some(&r) = self.merges.get(&pair) {
                        if best.is_none_or(|(_, b)| r < b) {
                            best = Some((i, r));
                        }
                    }
                }
                match best {
                    Some((i, _)) => {
                        sym[i].1 = sym[i + 1].1;
                        sym.remove(i + 1);
                    }
                    None => break,
                }
            }
            for (a, b) in sym {
                if let Some(&id) = self.ids.get(&mapped[a..b]) {
                    out.push(id);
                }
            }
        }
    }

    /// The bytes one token stands for (may be part of a UTF-8 character).
    pub fn piece(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        if self.control.get(id as usize).copied().unwrap_or(false) {
            return Vec::new();
        }
        match self.kind {
            Kind::Spm => {
                if t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                        return alloc::vec![b];
                    }
                }
                t.replace('\u{2581}', " ").into_bytes()
            }
            Kind::Bpe => t.chars().filter_map(char_byte).collect(),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            b.extend(self.piece(i));
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// The GPT-2, Llama 3 and Qwen 2 pre-tokenizer regexes, matched by hand (alternatives
/// tried in the regex's order, each as greedy as the regex is):
///
/// GPT-2:   `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
/// Llama 3: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// Qwen 2:  as Llama 3 with `\p{N}` (one digit at a time).
fn pre_split(text: &str, pre: Pre) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let cl = |i: usize| cs.get(i).map(|x| class(x.1));
    let is_nl = |i: usize| cs.get(i).is_some_and(|x| x.1 == '\r' || x.1 == '\n');
    let run = |mut j: usize, k: Class| {
        while cl(j) == Some(k) {
            j += 1;
        }
        j
    };
    let modern = pre != Pre::Gpt2;
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let end = 'm: {
            // Contractions.
            if cs[i].1 == '\'' {
                let low = |k: usize| cs.get(k).map(|x| if modern { x.1.to_ascii_lowercase() } else { x.1 });
                if matches!((low(i + 1), low(i + 2)), (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l'))) {
                    break 'm i + 3;
                }
                if matches!(low(i + 1), Some('s' | 't' | 'm' | 'd')) {
                    break 'm i + 2;
                }
            }
            if modern {
                // [^\r\n\p{L}\p{N}]?\p{L}+
                if cl(i) == Some(Class::Letter) {
                    break 'm run(i, Class::Letter);
                }
                if !is_nl(i) && cl(i) != Some(Class::Digit) && cl(i + 1) == Some(Class::Letter) {
                    break 'm run(i + 1, Class::Letter);
                }
                // \p{N}{1,3} or \p{N}
                if cl(i) == Some(Class::Digit) {
                    let max = if pre == Pre::Qwen2 { 1 } else { 3 };
                    let mut j = i;
                    while cl(j) == Some(Class::Digit) && j - i < max {
                        j += 1;
                    }
                    break 'm j;
                }
                //  ?[^\s\p{L}\p{N}]+[\r\n]*
                let p = if cs[i].1 == ' ' && cl(i + 1) == Some(Class::Other) { i + 1 } else { i };
                if cl(p) == Some(Class::Other) {
                    let mut j = run(p, Class::Other);
                    while is_nl(j) {
                        j += 1;
                    }
                    break 'm j;
                }
            } else {
                let p = if cs[i].1 == ' ' { i + 1 } else { i };
                match cl(p) {
                    Some(k @ (Class::Letter | Class::Digit | Class::Other)) if p == i || cl(p).is_some() => break 'm run(p, k),
                    _ => {}
                }
            }
            // Whitespace from here on.
            let ws = run(i, Class::Space);
            if modern {
                // \s*[\r\n]+ : up to the last newline in the run.
                if let Some(last) = (i..ws).rev().find(|&k| is_nl(k)) {
                    break 'm last + 1;
                }
            }
            // \s+(?!\S), else \s+
            if ws == n || ws - i == 1 { ws } else { ws - 1 }
        };
        let end = end.max(i + 1);
        out.push(&text[at(i)..at(end)]);
        i = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_map_round_trips() {
        for b in 0..=255u8 {
            assert_eq!(char_byte(byte_char(b)), Some(b));
        }
        assert_eq!(byte_char(b' '), '\u{120}');
    }
    #[test]
    fn splits_like_gpt2() {
        assert_eq!(pre_split("Hello world's 12345  ok!!", Pre::Gpt2), ["Hello", " world", "'s", " 12345", " ", " ok", "!!"]);
        assert_eq!(pre_split("abc 12345", Pre::Llama3), ["abc", " ", "123", "45"]);
        assert_eq!(pre_split("x 12", Pre::Qwen2), ["x", " ", "1", "2"]);
        // Llama 3: punctuation keeps its trailing newlines; whitespace runs end at the last newline.
        assert_eq!(pre_split("Hi!\n\nok", Pre::Llama3), ["Hi", "!\n\n", "ok"]);
        assert_eq!(pre_split("a  \n  b", Pre::Llama3), ["a", "  \n", " ", " b"]);
        assert_eq!(pre_split("(hello) DON'T", Pre::Llama3), ["(hello", ")", " DON", "'T"]);
        assert_eq!(pre_split("end   ", Pre::Gpt2), ["end", "   "]);
    }
}
