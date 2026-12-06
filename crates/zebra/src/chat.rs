// SPDX-License-Identifier: GPL-3.0-only
//! Chat prompts and tool calls for the model families Zebra runs.
//!
//! GGUF files carry a Jinja chat template. Rather than embed a template engine, Zebra
//! recognises the family from the template text and renders it natively (the same
//! choice llama.cpp makes for its built-in templates). Tool use follows each family's
//! own convention: Hermes-style `<tool_call>` tags for ChatML (Qwen 2.5 / 3), JSON
//! `{"name", "parameters"}` for Llama 3.x.

use crate::json::Json;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Llama3,
    ChatMl,
    Mistral,
    Gemma,
}

impl Family {
    pub fn detect(template: Option<&str>, arch: &str) -> Family {
        let t = template.unwrap_or("");
        if t.contains("<|start_header_id|>") {
            Family::Llama3
        } else if t.contains("<|im_start|>") {
            Family::ChatMl
        } else if t.contains("<start_of_turn>") {
            Family::Gemma
        } else if t.contains("[INST]") {
            Family::Mistral
        } else if arch.starts_with("qwen") {
            Family::ChatMl
        } else {
            Family::ChatMl
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The arguments object as JSON text (as the OpenAI API carries it).
    pub arguments: String,
}

#[derive(Clone, Debug, Default)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        Message { role: role.into(), content: content.into(), ..Default::default() }
    }

    /// From an OpenAI chat message object.
    pub fn from_json(m: &Json) -> Message {
        let content = match m.get("content") {
            Some(Json::Str(s)) => s.clone(),
            // Content parts: keep the text ones.
            Some(Json::Arr(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(|t| t.str())).collect::<Vec<_>>().join(""),
            _ => String::new(),
        };
        let tool_calls = m
            .get("tool_calls")
            .and_then(|t| t.arr())
            .map(|a| {
                a.iter()
                    .map(|c| {
                        let f = c.get("function");
                        ToolCall {
                            id: c.get("id").and_then(|v| v.str()).unwrap_or("").into(),
                            name: f.and_then(|f| f.get("name")).and_then(|v| v.str()).unwrap_or("").into(),
                            arguments: match f.and_then(|f| f.get("arguments")) {
                                Some(Json::Str(s)) => s.clone(),
                                Some(v) => v.to_string(),
                                None => "{}".into(),
                            },
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        Message {
            role: m.get("role").and_then(|v| v.str()).unwrap_or("user").into(),
            content,
            tool_calls,
            tool_call_id: m.get("tool_call_id").and_then(|v| v.str()).map(String::from),
            name: m.get("name").and_then(|v| v.str()).map(String::from),
        }
    }
}

fn tool_lines(tools: &[Json]) -> String {
    let mut s = String::new();
    for t in tools {
        // OpenAI wraps each tool as {"type":"function","function":{...}}.
        let f = t.get("function").unwrap_or(t);
        s.push_str(&f.to_string());
        s.push('\n');
    }
    s
}

fn call_json(c: &ToolCall, args_key: &str) -> String {
    let args = Json::parse(&c.arguments).unwrap_or(Json::Obj(Vec::new()));
    Json::Obj(alloc::vec![("name".into(), Json::s(&c.name)), (args_key.into(), args)]).to_string()
}

/// The prompt text for `msgs` (without BOS: the tokenizer adds it), ending with the
/// assistant's turn opened when `generate` is set.
/// Appended after the assistant header to answer without thinking: what the Qwen3
/// chat template writes when `enable_thinking` is false.
pub const NO_THINK: &str = "<think>\n\n</think>\n\n";

pub fn render(f: Family, msgs: &[Message], tools: &[Json], generate: bool) -> String {
    let mut out = String::new();
    let mut system: String = msgs.iter().filter(|m| m.role == "system").map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n\n");
    let rest = msgs.iter().filter(|m| m.role != "system");
    match f {
        Family::ChatMl => {
            if !tools.is_empty() {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                system.push_str(&tool_lines(tools));
                system.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
            }
            if !system.is_empty() {
                out.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
            }
            let mut in_tool = false;
            for m in rest {
                if m.role == "tool" {
                    if !in_tool {
                        out.push_str("<|im_start|>user");
                    }
                    out.push_str(&format!("\n<tool_response>\n{}\n</tool_response>", m.content));
                    in_tool = true;
                    continue;
                }
                if in_tool {
                    out.push_str("<|im_end|>\n");
                    in_tool = false;
                }
                out.push_str(&format!("<|im_start|>{}\n{}", m.role, m.content));
                for c in &m.tool_calls {
                    if !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str(&format!("<tool_call>\n{}\n</tool_call>", call_json(c, "arguments")));
                }
                out.push_str("<|im_end|>\n");
            }
            if in_tool {
                out.push_str("<|im_end|>\n");
            }
            if generate {
                out.push_str("<|im_start|>assistant\n");
            }
        }
        Family::Llama3 => {
            if !tools.is_empty() {
                if !system.is_empty() {
                    system.push_str("\n\n");
                }
                system.push_str("You have access to the following functions. To call a function, respond only with JSON of the form {\"name\": function name, \"parameters\": dictionary of argument name and its value}. Do not use variables.\n\n");
                system.push_str(&tool_lines(tools));
            }
            let head = |role: &str| format!("<|start_header_id|>{role}<|end_header_id|>\n\n");
            if !system.is_empty() {
                out.push_str(&head("system"));
                out.push_str(&system);
                out.push_str("<|eot_id|>");
            }
            for m in rest {
                let role = if m.role == "tool" { "ipython" } else { m.role.as_str() };
                out.push_str(&head(role));
                out.push_str(&m.content);
                for c in &m.tool_calls {
                    out.push_str(&call_json(c, "parameters"));
                }
                out.push_str("<|eot_id|>");
            }
            if generate {
                out.push_str(&head("assistant"));
            }
        }
        Family::Mistral | Family::Gemma => {
            let mut first_user = true;
            for m in rest {
                let mut content = m.content.clone();
                if m.role == "user" && first_user && !system.is_empty() {
                    content = format!("{system}\n\n{content}");
                }
                if m.role == "user" || m.role == "tool" {
                    first_user = false;
                }
                match (f, m.role.as_str()) {
                    (Family::Mistral, "assistant") => out.push_str(&format!("{content}</s>")),
                    (Family::Mistral, _) => out.push_str(&format!("[INST] {content} [/INST]")),
                    (_, "assistant") => out.push_str(&format!("<start_of_turn>model\n{content}<end_of_turn>\n")),
                    _ => out.push_str(&format!("<start_of_turn>user\n{content}<end_of_turn>\n")),
                }
            }
            if generate && f == Family::Gemma {
                out.push_str("<start_of_turn>model\n");
            }
        }
    }
    out
}

/// What the model said: visible text, its thinking (`<think>`), and tool calls.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
}

fn to_call(v: &Json, n: usize) -> Option<ToolCall> {
    let name = v.get("name")?.str()?;
    let args = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(Json::Obj(Vec::new()));
    let arguments = match args {
        Json::Str(s) => s,
        other => other.to_string(),
    };
    Some(ToolCall { id: format!("call_{n}"), name: name.into(), arguments })
}

/// Splits generated text into content, reasoning and tool calls. `tools` says whether
/// the request offered tools (bare JSON only counts as a call then).
pub fn parse_reply(text: &str, tools: bool) -> Reply {
    let mut r = Reply::default();
    let mut t = text;
    if let Some(start) = t.find("<think>") {
        // The close after the open (a stray `</think>` before it is text).
        if let Some(end) = t[start..].find("</think>").map(|e| start + e) {
            r.reasoning = t[start + 7..end].trim().into();
            r.content.push_str(&t[..start]);
            t = &t[end + 8..];
        }
    }
    let mut rest = String::new();
    let mut s = t;
    while let Some(a) = s.find("<tool_call>") {
        rest.push_str(&s[..a]);
        let after = &s[a + 11..];
        let (body, next) = match after.find("</tool_call>") {
            Some(b) => (&after[..b], &after[b + 12..]),
            None => (after, ""),
        };
        match Json::parse(body.trim()).ok().and_then(|v| to_call(&v, r.tool_calls.len())) {
            Some(c) => r.tool_calls.push(c),
            None => rest.push_str(&s[a..s.len() - next.len()]),
        }
        s = next;
    }
    rest.push_str(s);
    if tools && r.tool_calls.is_empty() {
        let trimmed = rest.trim();
        if trimmed.starts_with('{') {
            // Llama 3 style: one JSON object, or several separated by ';' or newlines.
            let mut left = trimmed;
            let mut calls = Vec::new();
            while let Ok((v, used)) = Json::parse_prefix(left) {
                match to_call(&v, calls.len()) {
                    Some(c) => calls.push(c),
                    None => break,
                }
                left = left[used..].trim_start_matches(|c: char| c.is_whitespace() || c == ';');
                if left.is_empty() {
                    break;
                }
            }
            if !calls.is_empty() && left.is_empty() {
                r.tool_calls = calls;
                rest.clear();
            }
        }
    }
    r.content.push_str(&rest);
    r.content = r.content.trim().into();
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_with_tools_and_results() {
        let tools = [Json::parse(r#"{"type":"function","function":{"name":"time","parameters":{}}}"#).unwrap()];
        let mut call = Message::new("assistant", "");
        call.tool_calls.push(ToolCall { id: "c0".into(), name: "time".into(), arguments: "{}".into() });
        let msgs = [Message::new("system", "Be brief."), Message::new("user", "Time?"), call, Message::new("tool", "09:30")];
        let p = render(Family::ChatMl, &msgs, &tools, true);
        assert!(p.starts_with("<|im_start|>system\nBe brief.\n\n# Tools"));
        assert!(p.contains("<tools>\n{\"name\":\"time\",\"parameters\":{}}\n</tools>"));
        assert!(p.contains("<|im_start|>assistant\n<tool_call>\n{\"name\":\"time\",\"arguments\":{}}\n</tool_call><|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>user\n<tool_response>\n09:30\n</tool_response><|im_end|>\n<|im_start|>assistant\n"));
    }

    #[test]
    fn llama3_prompt() {
        let p = render(Family::Llama3, &[Message::new("user", "Hi")], &[], true);
        assert_eq!(p, "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    }

    #[test]
    fn parses_calls_and_thinking() {
        let r = parse_reply("<think>need time</think>\n<tool_call>\n{\"name\": \"time\", \"arguments\": {\"tz\": \"CST\"}}\n</tool_call>", true);
        assert_eq!(r.reasoning, "need time");
        assert_eq!(r.content, "");
        assert_eq!(r.tool_calls[0].name, "time");
        assert_eq!(r.tool_calls[0].arguments, "{\"tz\":\"CST\"}");
        let r = parse_reply("{\"name\": \"time\", \"parameters\": {}}", true);
        assert_eq!(r.tool_calls.len(), 1);
        let r = parse_reply("{\"name\": \"time\"}", false);
        assert!(r.tool_calls.is_empty());
        let r = parse_reply("Sure, it's {\"x\":1}", true);
        assert_eq!(r.content, "Sure, it's {\"x\":1}");
        // A stray close before the open does not break the reading.
        let r = parse_reply("a</think>b<think>c</think>d", false);
        assert_eq!((r.reasoning.as_str(), r.content.as_str()), ("c", "a</think>bd"));
    }
}
