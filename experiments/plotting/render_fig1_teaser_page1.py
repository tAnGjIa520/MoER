#!/usr/bin/env python3
"""Render ultra-compact single-column Page-1 Teaser Figure for MoER ("Routers Route Routers"):
  - Size: 500 x 278 px (1.80:1 slim golden single-column ratio -> ~1.8 in tall at columnwidth!)
  - TOP (Horizontal): Minimal frozen Qwen3.6-35B-A3B (official Qwen logo) — dim `...` other layers,
    glowing Internal MoE Router (`mlp.gate`, ONLY TAP), flanking prior-method contrast pills
  - MIDDLE: Slim extracted sparse gate signal pill p_t^(l), H_t^(l)
  - BOTTOM (Horizontal): External LLM Router [MoER] -> 1->4 Bézier routing fan ->
    4 slim official-logo External LLM rows (GPT-4, Claude ★ m*, Llama, GLM)
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper/figures"
ICON_DIR = FIG_DIR / "icons"
LOGO_DIR = ICON_DIR / "logos"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def b64_img(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def b64_svg_colored(path: Path, color: str | None = None) -> str:
    txt = path.read_text(encoding="utf-8")
    if color is not None:
        txt = txt.replace('fill="currentColor"', f'fill="{color}"')
    return "data:image/svg+xml;base64," + base64.b64encode(txt.encode("utf-8")).decode("ascii")


def build_mini_simplex_svg() -> str:
    """Compact glowing sparse expert distribution bars inside mlp.gate."""
    W, H = 82, 18
    hs = [2, 11, 3, 2, 14, 2, 8, 2, 3, 2]
    bars = []
    for i, h in enumerate(hs):
        x = 2 + i * 7.8
        col = "#0F766E" if h >= 8 else "#CBD5E1"
        bars.append(f'<rect x="{x:.1f}" y="{16.2 - h}" width="5.4" height="{h}" rx="1.0" fill="{col}"/>')
    return f"""
    <svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <line x1="1" y1="16.8" x2="{W-1}" y2="16.8" stroke="#99F6E4" stroke-width="0.9"/>
      {''.join(bars)}
    </svg>
    """


def build_horiz_fan_svg() -> str:
    """Compact horizontal 1->4 Bézier routing fan matching 4 x 20px rows + 3.5px gap (total H=90.5px)."""
    W, H = 64, 90
    # Row centers: 10.0, 33.5, 56.5, 80.0
    ys = [10.0, 33.5, 56.5, 80.0]
    paths = []
    for idx, yd in enumerate(ys):
        if idx == 1:
            continue
        paths.append(
            f'<path d="M 4 45 C 27 45, 31 {yd:.1f}, 58 {yd:.1f}" '
            f'stroke="#94A3B8" stroke-width="1.3" fill="none" marker-end="url(#arrSlateSm)"/>'
        )
    paths.append(
        f'<path d="M 4 45 C 27 45, 31 33.5, 57 33.5" '
        f'stroke="#1D4E89" stroke-width="2.4" fill="none" marker-end="url(#arrNavyMd)"/>'
    )
    return f"""
    <svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block; flex-shrink:0;">
      <defs>
        <marker id="arrSlateSm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#94A3B8"/>
        </marker>
        <marker id="arrNavyMd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.6" markerHeight="5.6" orient="auto">
          <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1D4E89"/>
        </marker>
      </defs>
      {''.join(paths)}
      <circle cx="4" cy="45" r="3.1" fill="#1D4E89" stroke="#FFFFFF" stroke-width="1.0"/>
    </svg>
    """


def main():
    ic_gate = b64_img(ICON_DIR / "icon_moe_gate.png", "image/png")
    logo_qwen = b64_svg_colored(LOGO_DIR / "qwen-color.svg")
    logo_openai = b64_svg_colored(LOGO_DIR / "openai.svg", "#0F172A")
    logo_claude = b64_svg_colored(LOGO_DIR / "claude-color.svg")
    logo_meta = b64_svg_colored(LOGO_DIR / "meta-color.svg")
    logo_zhipu = b64_svg_colored(LOGO_DIR / "zhipu-color.svg")

    mini_simplex = build_mini_simplex_svg()
    horiz_fan = build_horiz_fan_svg()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{
    size: 500px 282px;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    width: 500px;
    height: 282px;
    background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    color: #0F172A;
    overflow: hidden;
    position: relative;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .math {{
    font-family: "Times New Roman", "STIXGeneral", Georgia, serif;
    font-style: italic;
  }}
  .mono {{
    font-family: "SF Mono", "Menlo", "Consolas", monospace;
  }}
  .supsub {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: -0.05em;
    line-height: 0.94;
    font-size: 0.72em;
    margin-left: 1px;
    text-align: left;
  }}

  #overlay {{
    position: absolute;
    inset: 0;
    width: 500px;
    height: 282px;
    pointer-events: none;
    z-index: 25;
  }}

  .frame {{
    width: 500px;
    height: 282px;
    padding: 1px 1px;
    display: flex;
    flex-direction: column;
  }}
  .outer-card {{
    flex: 1;
    border: 1.5px solid transparent;
    background:
      linear-gradient(180deg, #F0FDFA 0%, #F8FAFC 48%, #EFF6FF 100%) padding-box,
      linear-gradient(180deg, #0F766E 0%, #1D4E89 100%) border-box;
    border-radius: 11px;
    padding: 7px 9px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
  }}

  /* TOP SECTION: Ultra-Slim Horizontal Frozen Qwen3.6-35B-A3B */
  .qwen-horiz {{
    background: #F1F5F9;
    border: 1.3px dashed #94A3B8;
    border-radius: 9px;
    padding: 6px 9px 6.5px 9px;
    display: flex;
    flex-direction: column;
    gap: 5.5px;
  }}
  .qwen-top-bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .qwen-title {{
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 11.2px;
    font-weight: 820;
    color: #334155;
  }}
  .qwen-pill {{
    background: #E2E8F0;
    color: #475569;
    font-size: 8.2px;
    font-weight: 750;
    padding: 1.5px 7px;
    border-radius: 99px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}

  .pipe-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 9px;
  }}
  .inp-node {{
    width: 78px;
    height: 50px;
    background: #FFFFFF;
    border: 1.1px solid #94A3B8;
    border-radius: 7px;
    padding: 3px 4px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    flex-shrink: 0;
  }}
  .dim-dots {{
    flex: 1;
    height: 50px;
    background: #E6ECF2;
    border: 1.0px solid #CBD5E1;
    border-radius: 7px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 1px;
  }}
  .dots-glyph {{
    font-size: 16px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #94A3B8;
    line-height: 1;
  }}
  .dots-sub {{
    font-size: 8.0px;
    font-weight: 650;
    color: #94A3B8;
  }}

  .gate-hl {{
    width: 196px;
    height: 50px;
    background: linear-gradient(135deg, #FFFFFF 0%, #CCFBF1 100%);
    border: 2.0px solid #0F766E;
    border-radius: 8px;
    padding: 4px 7px 3.5px 7px;
    box-shadow: 0 0 0 2.5px rgba(15, 118, 110, 0.14), 0 3px 8px rgba(15, 118, 110, 0.20);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    flex-shrink: 0;
  }}
  .gate-hl-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
  }}
  .gate-title {{
    font-size: 9.0px;
    font-weight: 850;
    color: #0F766E;
    line-height: 1.05;
    white-space: nowrap;
  }}
  .read-tag {{
    background: #0F766E;
    color: #FFFFFF;
    font-size: 7.2px;
    font-weight: 800;
    padding: 1.5px 5px;
    border-radius: 4px;
    white-space: nowrap;
  }}

  .contrast-strip {{
    display: grid;
    grid-template-columns: 1fr 22px 1fr;
    align-items: center;
  }}
  .no-prior-pill {{
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
    font-size: 8.2px;
    font-weight: 720;
    padding: 1.8px 7px;
    border-radius: 99px;
    white-space: nowrap;
    text-align: center;
  }}

  /* MIDDLE CONDUIT ZONE: Ultra-Slim */
  .conduit-zone {{
    height: 36px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
  }}
  .sig-badge {{
    background: #FFFBEB;
    border: 1.2px solid #D97706;
    border-radius: 99px;
    padding: 2.5px 12px;
    font-size: 9.0px;
    color: #0F172A;
    box-shadow: 0 1px 4px rgba(217, 119, 6, 0.10);
    z-index: 30;
  }}

  /* BOTTOM SECTION: Ultra-Slim Horizontal External Router -> 4-Way Fan -> Official-Logo Pool */
  .ext-horiz {{
    background: #FFFFFF;
    border: 1.2px solid #BFD3EA;
    border-radius: 9px;
    padding: 6px 9px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .moer-left {{
    width: 132px;
    background: linear-gradient(145deg, #163C6E 0%, #1D4E89 58%, #2560A6 100%);
    color: #FFFFFF;
    border-radius: 8.5px;
    padding: 7px 8px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 2.5px;
    box-shadow: 0 2px 7px rgba(29, 78, 137, 0.22);
    flex-shrink: 0;
  }}
  .pool-stack {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 3.5px;
  }}
  .llm-row {{
    height: 20px;
    background: #F8FAFC;
    border: 1.0px solid #CBD5E1;
    border-radius: 5.5px;
    padding: 0 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .llm-row-sel {{
    background: linear-gradient(90deg, #EFF6FF 0%, #DBEAFE 100%);
    border: 1.5px solid #1D4E89;
    box-shadow: 0 0 0 1.8px rgba(29, 78, 137, 0.14);
  }}
  .llm-left {{
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .logo-svg {{
    width: 13px;
    height: 13px;
    display: block;
    flex-shrink: 0;
  }}
  .llm-name {{
    font-size: 9.2px;
    font-weight: 780;
    color: #1E293B;
  }}
  .llm-org {{
    font-size: 7.9px;
    color: #64748B;
    font-weight: 550;
  }}
  .sel-pill {{
    background: #1D4E89;
    color: #FFFFFF;
    font-size: 7.5px;
    font-weight: 800;
    padding: 1.2px 6px;
    border-radius: 99px;
    white-space: nowrap;
  }}
</style>
</head>
<body>

<!-- Exact Vector Arrows Overlay -->
<svg id="overlay" viewBox="0 0 500 282" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arrGray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#94A3B8"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.8" markerHeight="5.8" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/>
    </marker>
    <marker id="arrTealSm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F766E"/>
    </marker>
    <linearGradient id="vGlow1" gradientUnits="userSpaceOnUse" x1="250" y1="88" x2="250" y2="128">
      <stop offset="0%" stop-color="#0F766E"/>
      <stop offset="100%" stop-color="#D97706"/>
    </linearGradient>
  </defs>

  <!-- Subtle Horizontal Flow Arrows inside Frozen Qwen3.6 (y=60) -->
  <path d="M 103 60 L 111 60" stroke="#94A3B8" stroke-width="1.4" fill="none" marker-end="url(#arrGray)"/>
  <path d="M 176 60 L 184 60" stroke="#94A3B8" stroke-width="1.4" fill="none" marker-end="url(#arrGray)"/>
  <path d="M 384 60 L 392 60" stroke="#94A3B8" stroke-width="1.4" fill="none" marker-end="url(#arrGray)"/>

  <!-- HERO EXTRACTION ARROW PART 1: Straight down from bottom of glowing mlp.gate (x=250, y=85) -> Gate Signal pill (y=124) -->
  <path d="M 250 85 L 250 124" stroke="url(#vGlow1)" stroke-width="2.6" fill="none" marker-end="url(#arrAmber)"/>
  <circle cx="250" cy="85" r="3.4" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.2"/>

  <!-- HERO EXTRACTION ARROW PART 2: Smooth conduit from Gate Signal pill (x=250, y=148) -> External LLM Router [MoER] (x=90, y=181) -->
  <path d="M 250 148 L 250 155 Q 250 161, 244 161 L 96 161 Q 90 161, 90 167 L 90 181" stroke="#D97706" stroke-width="2.5" fill="none" marker-end="url(#arrAmber)"/>

  <!-- STEP 2 FEEDBACK LOOP: Returned external answer y_m1 -> 0-decode verification prefill in Frozen MoE -->
  <path d="M 476 213 L 486 213 Q 491 213, 491 207 L 491 124 Q 491 118, 485 118 L 414 118 Q 408 118, 408 115 L 408 114" stroke="#0F766E" stroke-width="1.8" stroke-dasharray="3.5 2.2" fill="none" marker-end="url(#arrTealSm)"/>
  <rect x="399" y="130" width="88" height="27" rx="5" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.05"/>
  <text x="443" y="142" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="820" fill="#0F766E" text-anchor="middle">Step 2: y<tspan dy="1.6" font-size="6.2">m1</tspan><tspan dy="-1.6"> back</tspan></text>
  <text x="443" y="153" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.6" font-weight="750" fill="#134E4A" text-anchor="middle">(0-dec. verify)</text>
</svg>

<div class="frame">
  <div class="outer-card">

    <!-- TOP: ULTRA-SLIM HORIZONTAL FROZEN QWEN3.6-35B-A3B -->
    <div class="qwen-horiz">
      <div class="qwen-top-bar">
        <div class="qwen-title">
          <img src="{logo_qwen}" style="width:14px;height:14px;display:block;" alt="Qwen"/>
          <span>Frozen MoE Backbone: Qwen3-30B-A3B <span style="font-weight:500;font-size:9.0px;color:#64748B;">(3B active; Step 1/2)</span></span>
        </div>
        <span class="qwen-pill">Frozen MoE</span>
      </div>

      <div class="pipe-row">
        <div class="inp-node">
          <div style="font-size:7.6px;font-weight:800;color:#B45309;text-transform:uppercase;">Step 1 Input</div>
          <div style="font-size:9.3px;font-weight:750;color:#1E293B;margin-top:1px;">Prompt <span class="math">x</span></div>
          <div style="font-size:7.1px;font-weight:650;color:#64748B;">(+ short draft)</div>
        </div>

        <div class="dim-dots">
          <div class="dots-glyph">&#x22EF;</div>
          <div class="dots-sub">other layers</div>
        </div>

        <div class="gate-hl">
          <div class="gate-hl-row">
            <div class="gate-title">MoE Router <span class="mono" style="font-size:8.0px;color:#115E59;">(mlp.gate)</span></div>
            <span class="read-tag">&#x2713; ONLY TAP</span>
          </div>
          <div class="gate-hl-row">
            <img src="{ic_gate}" style="height:22px;width:auto;display:block;flex-shrink:0;" alt="MoE Gate"/>
            {mini_simplex}
          </div>
        </div>

        <div class="dim-dots">
          <div class="dots-glyph">&#x22EF;</div>
          <div class="dots-sub">other layers</div>
        </div>
      </div>

      <div class="contrast-strip">
        <span class="no-prior-pill">&#x2717; No Embeddings / Dense States</span>
        <span></span>
        <span class="no-prior-pill">&#x2717; No Judge Decoding (0-Dec. Verify)</span>
      </div>
    </div>

    <!-- MIDDLE: EXTRACTED GATE SIGNAL PILL -->
    <div class="conduit-zone">
      <div class="sig-badge">
        <span style="font-weight:800;color:#B45309;">Routing Signal:</span>
        <span class="math" style="font-weight:700;">p</span><span class="supsub"><span>(&#x2113;)</span><span class="math">t</span></span> &#x2208; &#x0394;<sup>E&#x2212;1</sup>,
        <span class="math" style="font-weight:700;">H</span>(<span class="math">p</span>)
        <span style="color:#64748B;font-size:8.3px;">(8×–22× narrower than dense)</span>
      </div>
    </div>

    <!-- BOTTOM: ULTRA-SLIM HORIZONTAL EXTERNAL ROUTER -> 4-WAY FAN -> OFFICIAL LOGOS POOL -->
    <div class="ext-horiz">
      <div class="moer-left">
        <div style="font-size:7.6px;text-transform:uppercase;letter-spacing:0.04em;opacity:0.88;font-weight:700;">1. Select &#x2192; 2. Verify</div>
        <div style="font-size:14.0px;font-weight:850;background:rgba(255,255,255,0.16);padding:1.5px 11px;border-radius:6px;"><span style="font-variant:small-caps;">MoER</span></div>
        <div style="font-size:7.5px;opacity:0.90;">Stop or escalate (<span class="math">m</span><sub>2</sub>* &#x2192; <span class="math">m</span><sub>3</sub>*)</div>
      </div>

      {horiz_fan}

      <div class="pool-stack">
        <div class="llm-row">
          <div class="llm-left">
            <img src="{logo_openai}" class="logo-svg" alt="OpenAI"/>
            <span class="llm-name">GPT-4</span>
          </div>
          <span class="llm-org">OpenAI</span>
        </div>

        <div class="llm-row llm-row-sel">
          <div class="llm-left">
            <img src="{logo_claude}" class="logo-svg" alt="Claude"/>
            <span class="llm-name" style="color:#1D4E89;">Claude</span>
          </div>
          <span class="sel-pill">&#x2605; Call <span class="math">m</span><sub>1</sub></span>
        </div>

        <div class="llm-row">
          <div class="llm-left">
            <img src="{logo_meta}" class="logo-svg" alt="Meta"/>
            <span class="llm-name">Llama</span>
          </div>
          <span class="llm-org">Meta</span>
        </div>

        <div class="llm-row">
          <div class="llm-left">
            <img src="{logo_zhipu}" class="logo-svg" alt="GLM"/>
            <span class="llm-name">GLM</span>
          </div>
          <span class="llm-org">Zhipu AI</span>
        </div>
      </div>
    </div>

  </div>
</div>
</body>
</html>
"""

    html_path = FIG_DIR / "fig1_teaser_page1.html"
    pdf_path = FIG_DIR / "fig1_teaser_page1.pdf"
    png_prefix = FIG_DIR / "fig1_teaser_page1"
    html_path.write_text(html, encoding="utf-8")

    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(png_prefix)],
        check=True,
    )
    print(f"Rendered ultra-compact 500x282 Page-1 Teaser PDF: {pdf_path}")


if __name__ == "__main__":
    main()
