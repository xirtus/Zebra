#!/usr/bin/env python3
"""Draws the README's charts into assets/charts/ as SVG, one light and one dark file each.

Every number here is copied from a measured table: README.md "Measured",
docs/perf/MAC_M5_2026_12.md, docs/macq/z2b-moe-tiled, docs/organs, and the long-prompt
rounds of pull request 38 (docs/macq/z1-prefill-r7 on its branch). Ranges are plotted at
their midpoint. Change a number here only together with the table it comes from.

    python3 scripts/make_charts.py        # standard library only
"""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets" / "charts"

THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", grid="#d8dee4", zebra="#257de0", other="#f47230", before="#8c959f", surface="#ffffff"),
    "dark": dict(text="#e6edf3", muted="#9198a1", grid="#3d444d", zebra="#338ced", other="#e76624", before="#6e7681", surface="#0d1117"),
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"


def mid(a, b=None):
    return a if b is None else (a + b) / 2


class Svg:
    def __init__(self, w, h, t, title, desc):
        self.t = t
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" font-family="{FONT}">',
            f"<title>{title}</title><desc>{desc}</desc>",
        ]

    def text(self, x, y, s, size=13, fill=None, anchor="start", weight=400):
        fill = fill or self.t["text"]
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def line(self, x1, y1, x2, y2, stroke=None, width=1):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke or self.t["grid"]}" stroke-width="{width}"/>')

    def hbar(self, x0, x1, y, h, fill):
        """A horizontal bar from baseline x0 to x1: square at the baseline, 4px rounded at the data end."""
        r = min(4, abs(x1 - x0))
        if x1 >= x0:
            d = f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z"
        else:
            d = f"M{x0:.1f},{y:.1f} H{x1 + r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 + r:.1f},{y + h:.1f} H{x0:.1f} Z"
        self.parts.append(f'<path d="{d}" fill="{fill}"/>')

    def raw(self, s):
        self.parts.append(s)

    def legend(self, x, y, items):
        for label, color in items:
            self.raw(f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="2" fill="{color}"/>')
            self.text(x + 18, y, label, 12, self.t["muted"])
            x += 30 + 7 * len(label)

    def save(self, name, mode):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{name}-{mode}.svg").write_text("\n".join(self.parts + ["</svg>"]) + "\n")


# --- 1. Zebra relative to the other engine -------------------------------------------------

SCORECARD = [
    ("Against MLX on an Apple M5 GPU, same 4-bit weights (Llama 3.2 3B)", [
        # label, Zebra, other, unit
        ("Reading a 55-token chat turn", mid(935, 1014), mid(299, 412), "tok/s"),
        ("Reading a 143-token prompt", mid(1146, 1179), mid(729, 794), "tok/s"),
        ("One chat through the server", 60, mid(50, 51), "tok/s"),
        ("Reading a 286-token prompt", mid(1211, 1251), mid(1028, 1059), "tok/s"),
        ("Plain generation", mid(58.9, 60.0), mid(60.7, 61.7), "tok/s"),
        ("Two chats at once", mid(103, 106), 113, "tok/s"),
        ("Reading a 600-token prompt", mid(1345, 1512), mid(1421, 1787), "tok/s"),
        ("Reading a 3,400-token prompt *", 1740, 1964, "tok/s"),
        ("Reading a 12,000-token prompt *", 1305, 1552, "tok/s"),
        ("Four chats at once", mid(137, 150), mid(188, 189), "tok/s"),
        ("Generation after 12,000 tokens *", 22.3, 37.4, "tok/s"),
    ]),
    ("Against llama.cpp on the CPU, same Q4_K_M file", [
        ("Reading a prompt, Apple M5 (SME2)", mid(166, 170), mid(88, 131), "tok/s"),
        ("Reading a prompt, x86 AVX-512", mid(262, 268), mid(212, 231), "tok/s"),
        ("Generation, Apple M5", mid(30, 33), mid(31, 35), "tok/s"),
    ]),
]


def scorecard(mode):
    t = THEMES[mode]
    W, label_w, right_w = 860, 268, 150
    x_lo, x_hi = label_w + 12, W - right_w - 12
    lo, hi = 0.5, 3.2  # log scale: equal distances are equal ratios

    def X(r):
        return x_lo + (math.log(r) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (x_hi - x_lo)

    row_h, bar_h = 30, 16
    n = sum(len(rows) for _, rows in SCORECARD)
    H = 96 + n * row_h + len(SCORECARD) * 40 + 44
    s = Svg(W, H, t, "Zebra's speed relative to MLX and llama.cpp",
            "Bars start at 1x (same speed). Blue bars to the right: Zebra is faster. Orange bars to the left: Zebra is slower.")
    s.text(0, 20, "Zebra's speed relative to the other engine", 16, weight=600)
    s.text(0, 40, "1× is the same speed. Each row is one measured comparison on the same machine (ranges at their midpoint).", 12, t["muted"])
    s.legend(0, 64, [("Zebra faster", t["zebra"]), ("Zebra slower", t["other"])])
    ticks = (0.5, 0.75, 1, 1.5, 2, 3)
    # Lay the rows out first so the grid can be drawn underneath the bars.
    y = 84
    layout = []
    for heading, rows in SCORECARD:
        y += 26
        layout.append(("heading", y, heading))
        y += 14
        y0 = y
        for row in rows:
            layout.append(("row", y, row))
            y += row_h
        for tick in ticks:
            s.line(X(tick), y0, X(tick), y, t["grid"], 1)
    for kind, ry, item in layout:
        if kind == "heading":
            s.text(0, ry, item, 12.5, weight=600)
            continue
        label, z, o, unit = item
        r = z / o
        cy = ry + row_h / 2
        s.text(label_w, cy + 4, label, 12.5, anchor="end")
        s.hbar(X(1), X(r), cy - bar_h / 2, bar_h, t["zebra"] if r >= 1 else t["other"])
        lab = f"{r:.1f}×" if r >= 1.095 else f"{r:.2f}×"
        if r >= 1:
            s.text(X(r) + 6, cy + 4, lab, 12.5, weight=600)
        else:
            s.text(X(r) - 6, cy + 4, lab, 12.5, anchor="end", weight=600)
        fmt = (lambda v: f"{v:,.0f}") if max(z, o) >= 100 else (lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        s.text(W, cy + 4, f"{fmt(z)} vs {fmt(o)} {unit}", 11.5, t["muted"], anchor="end")
        s.line(X(1), ry + 2, X(1), ry + row_h - 2, t["text"], 1)  # the 1x baseline
    for tick in ticks:
        s.text(X(tick), y + 16, f"{tick:g}×", 11.5, t["muted"], anchor="middle")
    s.text(0, y + 40, "* Long prompts: measured on the work branch of pull request 38, which is narrowing this gap. Not yet merged.", 11.5, t["muted"])
    s.save("scorecard", mode)


# --- 2. Prompt reading by prompt length ------------------------------------------------------

LENGTHS = [  # prompt tokens, Zebra (lo, hi), MLX (lo, hi)
    (55, (935, 1014), (299, 412)),
    (143, (1146, 1179), (729, 794)),
    (286, (1211, 1251), (1028, 1059)),
    (600, (1345, 1512), (1421, 1787)),
    (3438, (1740, 1740), (1964, 1964)),
    (11979, (1305, 1305), (1552, 1552)),
]


def prompt_length(mode):
    t = THEMES[mode]
    W, H = 860, 400
    x0, x1, y0, y1 = 56, W - 150, 84, H - 64
    s = Svg(W, H, t, "Prompt reading speed by prompt length, Zebra and MLX",
            "Zebra reads short prompts faster than MLX; MLX reads prompts longer than about 400 tokens faster.")
    s.text(0, 20, "Reading the prompt: Zebra leads on chat-sized prompts, MLX on long ones", 16, weight=600)
    s.text(0, 40, "Tokens per second by prompt length. Apple M5 GPU, Llama 3.2 3B, the same MLX 4-bit weights in both engines.", 12, t["muted"])
    s.legend(0, 64, [("Zebra", t["zebra"]), ("MLX (mlx-lm 0.32.2)", t["other"])])

    def X(n):
        return x0 + (math.log(n) - math.log(40)) / (math.log(16000) - math.log(40)) * (x1 - x0)

    def Y(v):
        return y1 - v / 2000 * (y1 - y0)

    for v in (0, 500, 1000, 1500, 2000):
        s.line(x0, Y(v), x1, Y(v))
        s.text(x0 - 8, Y(v) + 4, f"{v:,}", 11.5, t["muted"], anchor="end")
    for n, _, _ in LENGTHS:
        s.text(X(n), y1 + 18, f"{n:,}", 11.5, t["muted"], anchor="middle")
    s.text((x0 + x1) / 2, y1 + 38, "prompt length in tokens (log scale)", 11.5, t["muted"], anchor="middle")
    for idx, color, name in ((2, t["other"], "MLX"), (1, t["zebra"], "Zebra")):
        pts = [(X(row[0]), Y(mid(*row[idx]))) for row in LENGTHS]
        s.raw(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for row, (x, y) in zip(LENGTHS, pts):
            lo, hi = row[idx]
            if hi > lo:  # the measured range
                s.line(x, Y(lo), x, Y(hi), color, 2)
            s.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="{t["surface"]}" stroke-width="2"/>')
        x, y = pts[-1]
        s.text(x + 12, y + 4, f"{name}  {mid(*LENGTHS[-1][idx]):,.0f}", 12.5, weight=600)
    # the first point carries the headline numbers
    s.text(X(55) + 10, Y(mid(935, 1014)) + 16, "975", 12.5, weight=600)
    s.text(X(55) + 10, Y(mid(299, 412)) + 4, "356", 12.5, weight=600)
    s.text(0, H - 4, "Vertical strokes are the measured range over three rounds. The two longest prompts are from pull request 38's work branch (not yet merged).", 11.5, t["muted"])
    s.save("prompt-length", mode)


# --- 3. What Zebra's own kernels changed ----------------------------------------------------

OWN = [
    ("Mixture-of-experts prompts", "Granite 3.1 1B-A400M, Apple M5 GPU", "one token at a time", 838, "tokens grouped by expert", 3969),
    ("Apple SME2 matrix unit", "Llama 3.2 3B prompt, Apple M5 CPU", "NEON only", 49, "SME2", mid(166, 170)),
    ("Speculative decoding", "generation on text that repeats, x86 CPU", "off", 39, "on", mid(92, 95)),
]


def own_kernels(mode):
    t = THEMES[mode]
    W, H = 860, 250
    s = Svg(W, H, t, "What Zebra's own kernels changed", "Before and after for three Zebra techniques, in tokens per second.")
    s.text(0, 20, "What Zebra's own kernels changed", 16, weight=600)
    s.text(0, 40, "Tokens per second before and after, same model and machine. Each panel has its own scale.", 12, t["muted"])
    s.legend(0, 64, [("Before", t["before"]), ("After", t["zebra"])])
    pw, gap = (W - 2 * 28) / 3, 28
    for i, (title, sub, a_name, a, b_name, b) in enumerate(OWN):
        px = i * (pw + gap)
        s.text(px, 98, title, 13.5, weight=600)
        s.text(px, 115, sub, 11.5, t["muted"])
        scale = (pw - 70) / b
        for j, (name, v, color) in enumerate(((a_name, a, t["before"]), (b_name, b, t["zebra"]))):
            y = 134 + j * 44
            s.text(px, y + 2, name, 11.5, t["muted"])
            s.hbar(px, px + v * scale, y + 8, 18, color)
            s.text(px + v * scale + 6, y + 22, f"{v:,.0f}", 12.5, weight=600)
        s.text(px, 234, f"{b / a:.1f}× faster", 13, weight=600)
    s.save("own-kernels", mode)


# --- 4. EGM organ ---------------------------------------------------------------------------

ORGAN = [("1 hidden field", 36.7, 100.0), ("2 hidden fields", 21.7, 100.0), ("3 hidden fields", 13.3, 100.0)]


def organ(mode):
    t = THEMES[mode]
    W, H = 860, 268
    label_w = 120
    x0, x1 = label_w + 12, W - 60
    s = Svg(W, H, t, "Struct layout answers with and without an EGM organ",
            "Llama 3.2 3B alone gives a layout-consistent answer 13 to 37 percent of the time; with the organ mounted, 100 percent.")
    s.text(0, 20, "A small solver mounted in the engine: 13 to 37% right becomes 100%", 16, weight=600)
    s.text(0, 40, "Share of answers that reproduce a C struct's real layout (16 to 32 byte structs, 60 tasks per row). Llama 3.2 3B, Apple M5.", 12, t["muted"])
    s.legend(0, 64, [("Llama 3.2 3B alone", t["before"]), ("Llama 3.2 3B + struct-layout organ", t["zebra"])])
    for v in (0, 25, 50, 75, 100):
        x = x0 + v / 100 * (x1 - x0)
        s.line(x, 82, x, 232, t["text"] if v == 0 else t["grid"])
        s.text(x, 250, f"{v}%", 11.5, t["muted"], anchor="middle")
    for i, (label, alone, with_organ) in enumerate(ORGAN):
        y = 90 + i * 48
        s.text(label_w, y + 24, label, 12.5, anchor="end")
        for j, (v, color) in enumerate(((alone, t["before"]), (with_organ, t["zebra"]))):
            by = y + j * 18  # 16px bars, 2px gap between the pair
            s.hbar(x0, x0 + v / 100 * (x1 - x0), by, 16, color)
            s.text(x0 + v / 100 * (x1 - x0) + 6, by + 12.5, f"{v:.0f}%", 12.5, weight=600)
    s.save("organ", mode)


if __name__ == "__main__":
    for m in THEMES:
        scorecard(m)
        prompt_length(m)
        own_kernels(m)
        organ(m)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
