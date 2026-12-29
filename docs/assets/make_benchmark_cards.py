"""Draws the README benchmark cards (SVG, light and dark) and renders 2x PNG fallbacks.

    pip install cairosvg
    python docs/assets/make_benchmark_cards.py

Numbers are copied from docs/BENCHMARKS.md; change them there first.
"""
import re
from pathlib import Path

HERE = Path(__file__).parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
AMBER, INDIGO = "#F59F00", "#4263EB"

THEMES = {
    "light": dict(bg="#FFFFFF", border="#D0D7DE", ink="#1F2328", muted="#59636E",
                  grid="#EAEEF2", other="#AFB8C1", other_text="#1F2328", wordmark="logo-wordmark.svg"),
    "dark": dict(bg="#0D1117", border="#30363D", ink="#F0F6FC", muted="#9198A1",
                 grid="#21262D", other="#59636E", other_text="#F0F6FC", wordmark="logo-wordmark-dark.svg"),
}


def wordmark(t, x, y, h):
    src = (HERE / t["wordmark"]).read_text()
    inner = re.search(r"<title>Quiver</title>(.*)</svg>\s*$", src, re.S).group(1)
    inner = re.sub(r"<!--.*?-->", "", inner, flags=re.S)
    w = h * 283 / 128
    return (f'<svg x="{x}" y="{y}" width="{w:.1f}" height="{h}" viewBox="20 0 283 128" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink">{inner.replace(" href=", " xlink:href=")}</svg>')


def card(t, W, H, kicker, title, subtitle, body, foot, aria):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{aria}">
<title>{aria}</title>
<style>text {{ font-family: {FONT}; }}</style>
<defs><clipPath id="card"><rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16"/></clipPath></defs>
<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="{t['bg']}"/>
<rect x="0" y="0" width="{W}" height="9" fill="{AMBER}" clip-path="url(#card)"/>
<rect x="1" y="1" width="{W-2}" height="{H-2}" rx="16" fill="none" stroke="{t['border']}" stroke-width="2"/>
{wordmark(t, 44, 34, 46)}
<text x="{W-48}" y="66" text-anchor="end" font-size="18" font-weight="600" letter-spacing="1.5" fill="{t['muted']}">{kicker}</text>
<text x="48" y="140" font-size="33" font-weight="700" fill="{t['ink']}">{title}</text>
<text x="48" y="178" font-size="20" fill="{t['muted']}">{subtitle}</text>
{body}
<line x1="48" y1="{H-62}" x2="{W-48}" y2="{H-62}" stroke="{t['grid']}" stroke-width="2"/>
<text x="48" y="{H-30}" font-size="16" fill="{t['muted']}">{foot}</text>
</svg>
"""


def agent_card(t):
    W, H = 1200, 580
    rows = [("All tools in the prompt", 40354, 82, False),
            ("Plain search gateway", 20719, 86, False),
            ("Quiver", 12173, 86, True)]
    x0, maxw, y = 330, 500, 252
    parts = [f'<text x="{x0}" y="{y-14}" font-size="17" font-weight="600" fill="{t["muted"]}">Input tokens per task</text>',
             f'<text x="{W-48}" y="{y-14}" text-anchor="end" font-size="17" font-weight="600" fill="{t["muted"]}">Tasks solved</text>']
    for i, (label, tok, ok, q) in enumerate(rows):
        cy = y + i * 82
        w = maxw * tok / 40354
        parts.append(f'<text x="{x0-24}" y="{cy+34}" text-anchor="end" font-size="22" '
                     f'font-weight="{700 if q else 500}" fill="{t["ink"]}">{label}</text>')
        parts.append(f'<rect x="{x0}" y="{cy}" width="{w:.1f}" height="50" rx="8" '
                     f'fill="{AMBER if q else t["other"]}"/>')
        tx = x0 + w + 20
        parts.append(f'<text x="{tx:.1f}" y="{cy+36}" font-size="30" font-weight="700" '
                     f'fill="{t["ink"]}">{tok:,}</text>')
        parts.append(f'<text x="{W-48}" y="{cy+36}" text-anchor="end" font-size="30" '
                     f'font-weight="{700 if q else 500}" fill="{t["ink"]}">{ok}%</text>')
    return card(
        t, W, H, "AGENT BENCHMARK",
        "3.3× fewer input tokens, same success rate",
        "Average across 28 unseen multi-step tasks. Fewer tokens is better.",
        "\n".join(parts),
        "Model: DeepSeek V4 Flash · 28-task blind set, fake MCP servers · Quiver v0.3.1 · measured 2026-12-29",
        "Agent benchmark, 28 tasks, DeepSeek V4 Flash. Average input tokens per task: Quiver 12,173 "
        "(86% solved), plain search gateway 20,719 (86% solved), all tools in the prompt 40,354 (82% solved).")


def search_card(t):
    W, H = 1200, 640
    data = [("Requests 1–200", {"top 5": (35.0, 34.0), "top 10": (48.0, 45.0)}),
            ("Requests 201–400", {"top 5": (28.0, 27.0), "top 10": (39.5, 37.0)})]
    base, plot_h, scale = 470, 230, 230 / 50  # 0..50%
    parts = []
    # legend
    parts.append(f'<rect x="{1200-330}" y="212" width="20" height="20" rx="4" fill="{AMBER}"/>'
                 f'<text x="{1200-302}" y="229" font-size="19" fill="{t["ink"]}">Quiver</text>'
                 f'<rect x="{1200-210}" y="212" width="20" height="20" rx="4" fill="{t["other"]}"/>'
                 f'<text x="{1200-182}" y="229" font-size="19" fill="{t["ink"]}">Plain BM25</text>')
    for g in (0, 25, 50):
        yy = base - g * scale
        parts.append(f'<line x1="70" y1="{yy}" x2="1152" y2="{yy}" stroke="{t["grid"]}" stroke-width="{2 if g == 0 else 1.5}"/>')
        parts.append(f'<text x="62" y="{yy+6}" text-anchor="end" font-size="16" fill="{t["muted"]}">{g}%</text>')
    bw, gap = 74, 10
    for si, (slice_name, groups) in enumerate(data):
        sx = 130 + si * 540
        parts.append(f'<text x="{sx + 215}" y="{base+68}" text-anchor="middle" font-size="21" '
                     f'font-weight="700" fill="{t["ink"]}">{slice_name}</text>')
        for gi, (k, (q, b)) in enumerate(groups.items()):
            gx = sx + gi * 270
            for j, (v, isq) in enumerate(((q, True), (b, False))):
                bx = gx + j * (bw + gap)
                h = v * scale
                parts.append(f'<rect x="{bx}" y="{base-h:.1f}" width="{bw}" height="{h:.1f}" rx="6" '
                             f'fill="{AMBER if isq else t["other"]}"/>')
                parts.append(f'<text x="{bx+bw/2}" y="{base-h-10:.1f}" text-anchor="middle" font-size="22" '
                             f'font-weight="{700 if isq else 500}" fill="{t["ink"]}">{v:g}%</text>')
            parts.append(f'<text x="{gx + bw + gap/2}" y="{base+30}" text-anchor="middle" font-size="18" '
                         f'fill="{t["muted"]}">{k}</text>')
    return card(
        t, W, H, "OUTSIDE SEARCH BENCHMARK",
        "About even with keyword search at 5 tools, ahead at 10",
        "ToolRet ToolBench, 13,862 tools, never used for tuning. Share of requests with",
        "\n".join(parts) +
        f'<text x="48" y="204" font-size="20" fill="{t["muted"]}">every needed tool in the top 5 or top 10 results. Higher is better.</text>',
        "Dataset: ToolRet ToolBench, 2 × 200 requests · keyword mode, no embedding model · Quiver v0.4.0 · measured 2026-12-29",
        "Outside search benchmark, ToolRet ToolBench, keyword mode. Every needed tool in the top 5 / top 10: "
        "requests 1-200 Quiver 35.0% / 48.0%, plain BM25 34.0% / 45.0%; requests 201-400 Quiver 28.0% / 39.5%, "
        "plain BM25 27.0% / 37.0%.")


if __name__ == "__main__":
    import cairosvg
    for name, fn in (("benchmark-agent", agent_card), ("benchmark-search", search_card)):
        for theme, t in THEMES.items():
            svg = fn(t)
            p = HERE / f"{name}-{theme}.svg"
            p.write_text(svg)
            cairosvg.svg2png(bytestring=svg.encode(), write_to=str(p.with_suffix(".png")), scale=2)
            print(p.name, "+ png")
