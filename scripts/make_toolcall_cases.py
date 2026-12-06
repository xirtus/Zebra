#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Writes crates/zebra-cli/tests/data/toolcalls.json: 200 chat requests with tools (and
some with response_format json_schema) for the constrained-decoding test. Every reply
the server gives to them must parse, and every tool call's arguments must be valid for
its tool's schema. Deterministic: run it again and the file is the same.

  python3 scripts/make_toolcall_cases.py
"""
import json
import os
import random

OUT = os.path.join(os.path.dirname(__file__), "..", "crates", "zebra-cli", "tests", "data", "toolcalls.json")

S = lambda **kw: dict(type="string", **kw)
TOOLS = [
    ("get_weather", "Current weather in a city.",
     {"type": "object", "properties": {"city": S(), "unit": {"enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}),
    ("search", "Search the web.",
     {"type": "object", "properties": {"query": S(minLength=1), "max_results": {"type": "integer", "minimum": 0}}, "required": ["query"]}),
    ("create_event", "Add a calendar event.",
     {"type": "object", "properties": {"title": S(maxLength=40), "start": S(), "attendees": {"type": "array", "items": S(), "maxItems": 3},
                                        "all_day": {"type": "boolean"}}, "required": ["title", "start", "all_day"], "additionalProperties": False}),
    ("set_volume", "Set the volume.", {"type": "object", "properties": {"level": {"type": "integer", "minimum": 0}}, "required": ["level"]}),
    ("calc", "Evaluate an expression.", {"type": "object", "properties": {"expr": S(minLength=1, maxLength=30)}, "required": ["expr"]}),
    ("send_email", "Send an email.",
     {"type": "object", "properties": {"to": {"type": "array", "items": S(minLength=3), "minItems": 1, "maxItems": 2}, "subject": S(maxLength=20),
                                        "body": S(), "cc": {"type": "array", "items": S()}}, "required": ["to", "subject", "body"]}),
    ("add_todo", "Add a to-do item.",
     {"type": "object", "properties": {"item": {"type": "object", "properties": {"text": S(), "priority": {"enum": [1, 2, 3]},
                                                                               "tags": {"type": "array", "items": S(maxLength=8)}},
                                               "required": ["text", "priority"]}}, "required": ["item"]}),
    ("make_tree", "Build a labelled tree.",
     {"$defs": {"node": {"type": "object", "properties": {"label": S(maxLength=6), "children": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 2}},
                         "required": ["label"]}},
      "type": "object", "properties": {"root": {"$ref": "#/$defs/node"}}, "required": ["root"]}),
    ("set_value", "Set a value of any simple type.",
     {"type": "object", "properties": {"key": S(), "value": {"type": ["string", "number", "boolean", "null"]}}, "required": ["key", "value"]}),
    ("draw", "Draw a shape.",
     {"type": "object", "properties": {"shape": {"oneOf": [
         {"type": "object", "properties": {"kind": {"const": "circle"}, "radius": {"type": "number", "minimum": 0}}, "required": ["kind", "radius"]},
         {"type": "object", "properties": {"kind": {"const": "rect"}, "w": {"type": "number"}, "h": {"type": "number"}}, "required": ["kind", "w", "h"]}]},
         "version": {"const": 2}}, "required": ["shape", "version"]}),
    ("ping", "Check the connection.", None),
    ("tally", "Count things by name.", {"type": "object", "additionalProperties": {"type": "integer"}}),
]
ASKS = [
    "What's the weather in Paris?", "Search for rust json schema", "Book lunch with Ann tomorrow at noon", "Turn it up to 7",
    "What is 12*7?", "Email bob@example.com that I'm late", "Remind me to buy milk", "Make a tree of three nodes",
    "Set color to blue", "Draw a circle of radius 2", "Are you there?", "Count apples and pears", "hello", "Do whatever is useful.",
]


def tool(i):
    name, desc, params = TOOLS[i]
    f = {"name": name, "description": desc}
    if params is not None:
        f["parameters"] = params
    return {"type": "function", "function": f}


def main():
    r = random.Random(5)
    cases = []
    for n in range(200):
        k = 1 + r.randrange(4)
        idx = sorted(r.sample(range(len(TOOLS)), k))
        kind = "required" if n % 20 < 12 else "named" if n % 20 < 16 else "schema" if n % 20 < 19 else "auto"
        req = {"messages": [{"role": "user", "content": r.choice(ASKS)}], "tools": [tool(i) for i in idx]}
        if kind == "required":
            req["tool_choice"] = "required"
        elif kind == "named":
            req["tool_choice"] = {"type": "function", "function": {"name": TOOLS[r.choice(idx)][0]}}
        elif kind == "schema":
            i = r.choice([i for i in idx if TOOLS[i][2] is not None] or [0])
            del req["tools"]
            req["response_format"] = {"type": "json_schema", "json_schema": {"name": TOOLS[i][0], "schema": TOOLS[i][2]}}
        req["temperature"] = r.choice([0, 0.7, 1.0, 1.5])
        req["seed"] = r.randrange(1 << 30)
        req["max_tokens"] = r.choice([96, 160, 256])
        req["draft"] = r.choice([0, 8])
        if r.random() < 0.3:
            req["stream"] = True
        cases.append(req)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        # One request per line.
        f.write("[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n]\n")
    print(OUT, len(cases), "cases")


if __name__ == "__main__":
    main()
