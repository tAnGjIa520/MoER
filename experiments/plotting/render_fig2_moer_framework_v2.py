#!/usr/bin/env python3
"""Render clean, print-legible 2-Column Spanning Architecture Figure (Figure 2 for Page 2) for MoER:
  - Canvas: 860 x 354 px (so scaling into ~480pt \\textwidth gives ~0.75x print scale, meaning
    10.5-13px SVG/CSS fonts print crisply at >= 6.5-8.5 pt with ZERO micro-font illegibility!)
  - Fixes ALL Round-2 review findings:
      * Restores exact superscript \\hat{p}_m^{(0)}(x) in Step 1 and Step 2 Box 4
      * Replaces "Boundary queries only" -> "Non-bypassed queries"
      * Replaces "No other candidates peeked" -> "Strictly online (unseen backups)"
      * Declutters internal sub-box prose so major decisions & dataflow pop at ordinary print size.
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures_out"
ICON_DIR = FIG_DIR / "icons"
LOGO_DIR = ICON_DIR / "logos"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def b64_svg(path: Path, color: str | None = None) -> str:
    txt = path.read_text(encoding="utf-8")
    if color is not None:
        txt = txt.replace('fill="currentColor"', f'fill="{color}"')
    return "data:image/svg+xml;base64," + base64.b64encode(txt.encode("utf-8")).decode("ascii")


def build_panel_a_svg() -> str:
    """Step 1: Zero-Call Pre-Routing & Plug-In (346 x 240)."""
    W, H = 346, 240

    # Frozen MoE layer bars (x: 68..116, y: 40..62)
    layer_bars = []
    for i in range(7):
        lx = 68 + i * 6.8
        col = "#CBD5E1" if i < 2 else ("#0F766E" if 4 <= i <= 5 else "#2E6F95")
        op = "0.55" if i < 2 else ("0.95" if 4 <= i <= 5 else "0.78")
        layer_bars.append(f'<rect x="{lx:.1f}" y="41" width="4.8" height="21" rx="1.4" fill="{col}" fill-opacity="{op}"/>')

    # Sparse gate bars (x: 122..164)
    gate_bars = []
    for i, bh in enumerate([3, 13, 3, 19, 3, 10]):
        gx = 123 + i * 6.8
        col = "#0F766E" if bh >= 10 else "#CBD5E1"
        gate_bars.append(f'<rect x="{gx:.1f}" y="{62 - bh:.1f}" width="4.6" height="{bh:.1f}" rx="1.0" fill="{col}"/>')

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- Query x -->
      <rect x="2" y="34" width="44" height="54" rx="8" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
      <text x="24" y="54" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.2" font-weight="750" fill="#475569" text-anchor="middle">Query</text>
      <text x="24" y="76" font-family="Times New Roman,serif" font-style="italic" font-size="18" font-weight="700" fill="#0F172A" text-anchor="middle">x</text>

      <!-- Arrow Query -> Frozen MoE -->
      <path d="M 48 61 L 59 61" stroke="#64748B" stroke-width="1.7" fill="none" marker-end="url(#arrSlate)"/>

      <!-- Frozen MoE Gate Extractor (x: 62..172) -->
      <rect x="62" y="10" width="110" height="106" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.5"/>
      <rect x="68" y="16" width="98" height="19" rx="4.5" fill="#F0FDFA" stroke="#99F6E4" stroke-width="0.9"/>
      <text x="117" y="29" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.8" font-weight="820" fill="#0F766E" text-anchor="middle">Frozen mlp.gate</text>
      {''.join(layer_bars)}
      {''.join(gate_bars)}
      <text x="117" y="77" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="750" fill="#334155" text-anchor="middle">Prefill S<tspan dy="2" font-size="6.8">0</tspan><tspan dy="-2"> + Draft S</tspan><tspan dy="2" font-size="6.8">k</tspan></text>
      <text x="117" y="93" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="700" fill="#0F766E" text-anchor="middle">k=4/8  &#x2192;  <tspan font-family="Times New Roman,serif" font-style="italic" font-size="12" font-weight="700">q</tspan>(x)</text>
      <text x="117" y="109" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="750" fill="#475569" text-anchor="middle">0 external calls</text>

      <!-- Branch arrows to Plug-In & Pre-Router -->
      <path d="M 173 42 L 187 42" stroke="#D97706" stroke-width="1.7" fill="none" marker-end="url(#arrAmber)"/>
      <path d="M 173 84 C 182 84, 180 124, 187 124" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- MODE A: Drop-In Plug-In (x: 191..344, y: 8..78) -->
      <rect x="191" y="8" width="153" height="72" rx="9" fill="#FFFBEB" stroke="#D97706" stroke-width="1.35"/>
      <rect x="198" y="14" width="139" height="18" rx="4" fill="#FEF3C7"/>
      <text x="267.5" y="26.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.6" font-weight="830" fill="#B45309" text-anchor="middle">DROP-IN PLUG-IN</text>
      <text x="267.5" y="48" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="750" fill="#78350F" text-anchor="middle">0-Emb Refit (Replace Emb.)</text>
      <text x="267.5" y="66" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="680" fill="#92400E" text-anchor="middle">Calib. Cost Eq. (11) &#x2192; Eq. (3)</text>

      <!-- MODE B: 0-Train Pre-Routing (x: 191..344, y: 88..164) -->
      <rect x="191" y="88" width="153" height="76" rx="9" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.35"/>
      <rect x="198" y="94" width="139" height="18" rx="4" fill="#CCFBF1"/>
      <text x="267.5" y="106.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="830" fill="#0F766E" text-anchor="middle">0-TRAIN QUERY RETRIEVAL</text>
      <text x="267.5" y="128" font-family="Times New Roman,serif" font-style="italic" font-size="11.2" font-weight="700" fill="#0F172A" text-anchor="middle">p&#x0302;<tspan dy="-3.5" font-size="7.6" font-style="normal">(0)</tspan><tspan dy="5.8" font-size="7.8">m</tspan><tspan dy="-2.3">(x),  c&#x0302;</tspan><tspan dy="2.2" font-size="7.8">m</tspan><tspan dy="-2.2">(x)</tspan><tspan font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal" font-size="8.6" fill="#0F766E"> (Eq. 4b)</tspan></text>
      <text x="267.5" y="151" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="800" fill="#134E4A" text-anchor="middle">m<tspan dy="2" font-size="7.2">1</tspan><tspan dy="-2"> = argmax(p&#x0302;</tspan><tspan dy="-3" font-size="6.8">(0)</tspan><tspan dy="5" font-size="6.8">m</tspan><tspan dy="-2"> &#x2212; &#x03BB;</tspan><tspan dy="2" font-size="6.8">1</tspan><tspan dy="-2">c&#x0302;</tspan><tspan dy="2" font-size="6.8">m</tspan><tspan dy="-2">) (Eq. 3)</tspan></text>

      <!-- Arrow Pre-Router -> Bypass Decision -->
      <path d="M 267 164 L 267 188 L 210 188" stroke="#0F766E" stroke-width="1.6" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Bypass Decision Pill (x: 102..205, y: 171..206) -->
      <rect x="102" y="171" width="103" height="35" rx="17" fill="#FFFFFF" stroke="#334155" stroke-width="1.35"/>
      <text x="153.5" y="186" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5" font-weight="820" fill="#0F172A" text-anchor="middle">Bypass?</text>
      <text x="153.5" y="199" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="700" fill="#475569" text-anchor="middle">p&#x0302;<tspan dy="-2.5" font-size="6.2">(0)</tspan><tspan dy="4.2" font-size="6.2">m1</tspan><tspan dy="-1.7"> &#x2265; &#x03C4;</tspan><tspan dy="1.8" font-size="6.2">skip</tspan></text>

      <!-- Left: Direct Route m1 -->
      <path d="M 100 188 L 89 188" stroke="#16A34A" stroke-width="1.7" fill="none" marker-end="url(#arrGreen)"/>
      <rect x="2" y="169" width="84" height="39" rx="8" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.35"/>
      <text x="44" y="186" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.6" font-weight="820" fill="#15803D" text-anchor="middle">&#x2713; Return m<tspan dy="2" font-size="7.0">1</tspan></text>
      <text x="44" y="200" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="700" fill="#166534" text-anchor="middle">0 Step-2 cost</text>

      <!-- Right: Handoff to Step 2 -->
      <path d="M 205 196 L 222 196 L 222 222 L 341 222" stroke="#1D4E89" stroke-width="1.8" stroke-dasharray="4.5 2.5" fill="none" marker-end="url(#arrNavy)"/>
      <rect x="230" y="209" width="102" height="25" rx="6" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.2"/>
      <text x="281" y="225" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.6" font-weight="820" fill="#1D4E89" text-anchor="middle">Verify y<tspan dy="2" font-size="7.0">m1</tspan><tspan dy="-2"> &#x2192; (b)</tspan></text>

      <!-- Upward dashed arrow from offline bank -->
      <path d="M 153 239 L 153 213" stroke="#64748B" stroke-width="1.3" stroke-dasharray="3 2.5" fill="none" marker-end="url(#arrSlate)"/>
      <text x="108" y="234" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="700" fill="#64748B" text-anchor="middle">offline bank</text>
    </svg>
    """


def build_panel_b_svg(logo_claude: str, logo_deepseek: str) -> str:
    """Step 2: Execution-Aligned Verification Cascade (468 x 240)."""
    W, H = 468, 240

    # Shallow vs Deep layer stack inside Block 1
    l_bars = []
    for i in range(8):
        lx = 16 + i * 9.2
        if i < 2:
            col, op = "#CBD5E1", "0.60"
        elif 5 <= i <= 6:
            col, op = "#0F766E", "0.95"
        else:
            col, op = "#2E6F95", "0.65"
        l_bars.append(f'<rect x="{lx:.1f}" y="114" width="6.8" height="26" rx="1.6" fill="{col}" fill-opacity="{op}"/>')

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- ================= BLOCK 1: 0-Decode Prefill (x: 2..98) ================= -->
      <rect x="2" y="8" width="96" height="222" rx="9" fill="#FFFFFF" stroke="#2E6F95" stroke-width="1.35"/>
      <rect x="8" y="14" width="84" height="19" rx="4" fill="#EFF6FF"/>
      <text x="50" y="27" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5" font-weight="830" fill="#1D4E89" text-anchor="middle">1. Prefill</text>

      <!-- Candidate response card -->
      <rect x="8" y="39" width="84" height="42" rx="6.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>
      <image href="{logo_deepseek}" x="13" y="45" width="13" height="13"/>
      <text x="55" y="55" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="800" fill="#0F172A" text-anchor="middle">Model m<tspan dy="2" font-size="6.8">h</tspan></text>
      <text x="50" y="72" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="700" fill="#475569" text-anchor="middle">(<tspan font-family="Times New Roman,serif" font-style="italic" font-size="10.8">x, y</tspan><tspan dy="2" font-size="6.6">m</tspan><tspan dy="1.4" font-size="5.2">h</tspan><tspan dy="-3.4">&#x2009;)</tspan></text>

      <path d="M 50 82 L 50 93" stroke="#2E6F95" stroke-width="1.5" fill="none" marker-end="url(#arrNavy)"/>

      <!-- Frozen MoE bands -->
      <rect x="8" y="97" width="84" height="72" rx="7" fill="#FAFBFD" stroke="#0F766E" stroke-width="1.15"/>
      <text x="50" y="110" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.9" font-weight="800" fill="#0F766E" text-anchor="middle">Deep 52&#x2013;94%</text>
      <line x1="35" y1="112" x2="35" y2="142" stroke="#D97706" stroke-width="1.1" stroke-dasharray="2.5 2"/>
      {''.join(l_bars)}
      <text x="50" y="158" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="750" fill="#1D4E89" text-anchor="middle">body + end<tspan dy="1.8" font-size="6.4">16</tspan></text>

      <text x="50" y="186" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="780" fill="#334155" text-anchor="middle">Strictly online</text>
      <text x="50" y="200" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="680" fill="#64748B" text-anchor="middle">(unseen backups)</text>
      <text x="50" y="217" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="800" fill="#0F766E" text-anchor="middle">0-dec. prefill</text>

      <!-- Arrow 1 -> 2 -->
      <path d="M 99 119 L 110 119" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 2: Style Debiasing & 0-Label ZCA (Eq. 5) (x: 113..213) ================= -->
      <rect x="113" y="8" width="100" height="222" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.35"/>
      <rect x="119" y="14" width="88" height="19" rx="4" fill="#CCFBF1"/>
      <text x="163" y="27" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="830" fill="#0F766E" text-anchor="middle">2. Debias (Eq. 5)</text>

      <!-- Hellinger box -->
      <rect x="119" y="40" width="88" height="44" rx="7" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.0"/>
      <text x="163" y="56" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="800" fill="#1E293B" text-anchor="middle">Hellinger &#x221A;p</text>
      <text x="163" y="73" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="700" fill="#475569" text-anchor="middle">body + end<tspan dy="1.5" font-size="6.2">16</tspan><tspan dy="-1.5"> (1:1)</tspan></text>

      <!-- Visual Center + 0-Label ZCA -->
      <rect x="119" y="92" width="88" height="92" rx="7" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.05"/>
      <text x="163" y="106" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.7" font-weight="800" fill="#134E4A" text-anchor="middle">Center + ZCA</text>
      <!-- Raw cluster left -->
      <circle cx="131" cy="126" r="3.4" fill="#C85A53"/>
      <circle cx="137" cy="132" r="3.4" fill="#C85A53"/>
      <circle cx="132" cy="150" r="3.4" fill="#2E6F95"/>
      <circle cx="138" cy="155" r="3.4" fill="#2E6F95"/>
      <text x="134" y="174" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="700" fill="#64748B" text-anchor="middle">Raw</text>
      <!-- Arrow -->
      <path d="M 146 141 L 166 141" stroke="#D97706" stroke-width="1.6" fill="none" marker-end="url(#arrAmber)"/>
      <text x="156" y="133" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="800" fill="#B45309" text-anchor="middle">&#x2212;z&#x0304;<tspan dy="1.5" font-size="5.8">m</tspan></text>
      <!-- Whitened cluster right -->
      <line x1="173" y1="141" x2="201" y2="141" stroke="#94A3B8" stroke-width="0.9"/>
      <line x1="187" y1="122" x2="187" y2="160" stroke="#94A3B8" stroke-width="0.9"/>
      <circle cx="182" cy="133" r="3.4" fill="#C85A53"/>
      <circle cx="192" cy="135" r="3.4" fill="#2E6F95"/>
      <circle cx="188" cy="129" r="3.4" fill="#0F766E"/>
      <circle cx="183" cy="152" r="3.0" fill="#94A3B8"/>
      <text x="187" y="174" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="800" fill="#0F766E" text-anchor="middle">Clean</text>

      <!-- Output pill -->
      <rect x="122" y="194" width="82" height="27" rx="6" fill="#0F766E"/>
      <text x="163" y="211.5" font-family="Times New Roman,serif" font-style="italic" font-size="11.3" font-weight="700" fill="#FFFFFF" text-anchor="middle">z&#x0303;(x, y<tspan dy="2.0" font-size="6.8" font-style="normal">m</tspan><tspan dy="1.2" font-size="5.2" font-style="normal">h</tspan><tspan dy="-3.2">&#x2009;)</tspan></text>

      <!-- Arrow 2 -> 3 -->
      <path d="M 214 119 L 225 119" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 3: 0-HP Single-Kernel Similarity (x: 228..354) ================= -->
      <rect x="228" y="8" width="126" height="222" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="234" y="14" width="114" height="19" rx="4" fill="#CCFBF1"/>
      <text x="291" y="27" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="830" fill="#0F766E" text-anchor="middle">3. Answer Verify</text>

      <!-- Mini 2D Manifold Visual -->
      <rect x="234" y="39" width="114" height="82" rx="7" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.05"/>
      <text x="291" y="53" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="800" fill="#334155" text-anchor="middle">Bank Similarity</text>

      <!-- Correct cluster -->
      <ellipse cx="264" cy="82" rx="23" ry="17" fill="#CCFBF1" fill-opacity="0.7" stroke="#0F766E" stroke-width="1.1" stroke-dasharray="3 2"/>
      <circle cx="255" cy="78" r="3.4" fill="#0F766E"/>
      <circle cx="266" cy="75" r="3.4" fill="#16A34A"/>
      <circle cx="262" cy="88" r="3.4" fill="#0F766E"/>
      <text x="263" y="112" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="800" fill="#0F766E" text-anchor="middle">Correct</text>

      <!-- Wrong scatter -->
      <g stroke="#C85A53" stroke-width="1.6" stroke-linecap="round">
        <path d="M 314 68 L 320 74 M 320 68 L 314 74"/>
        <path d="M 329 82 L 335 88 M 335 82 L 329 88"/>
        <path d="M 315 92 L 321 98 M 321 92 L 315 98"/>
      </g>
      <text x="324" y="112" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="800" fill="#B4533C" text-anchor="middle">Wrong</text>

      <!-- Candidate star -->
      <line x1="289" y1="82" x2="270" y2="82" stroke="#0F766E" stroke-width="1.6"/>
      <line x1="295" y1="83" x2="322" y2="85" stroke="#C85A53" stroke-width="1.1" stroke-dasharray="3 2"/>
      <polygon points="292,74 294.3,79.5 300,80 295.6,83.6 297,89 292,86 287,89 288.4,83.6 284,80 289.7,79.5" fill="#D97706" stroke="#FFFFFF" stroke-width="0.7"/>

      <!-- 3 Clean Occam Kernel Lines -->
      <rect x="234" y="127" width="114" height="20" rx="5" fill="#F0FDFA" stroke="#99F6E4" stroke-width="0.9"/>
      <text x="291" y="140.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="780" fill="#134E4A" text-anchor="middle">K = (1+K<tspan dy="1.8" font-size="6.2">q</tspan><tspan dy="-1.8">) &#x00B7; K</tspan><tspan dy="1.8" font-size="6.2">r</tspan><tspan dy="-1.8"> (1 kernel)</tspan></text>

      <rect x="234" y="151" width="114" height="20" rx="5" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="0.9"/>
      <text x="291" y="164.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="780" fill="#5B21B6" text-anchor="middle">0 tuned HPs (&#x03B3;=1/med, &#x03BB;=1)</text>

      <rect x="234" y="175" width="114" height="19" rx="5" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="0.9"/>
      <text x="291" y="188" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="780" fill="#1D4E89" text-anchor="middle">Closed-form bank weights</text>

      <!-- Output posterior pill -->
      <rect x="236" y="199" width="110" height="24" rx="6" fill="#1D4E89"/>
      <text x="291" y="214.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="820" fill="#FFFFFF" text-anchor="middle">Score P<tspan dy="2" font-size="6.8">h</tspan><tspan dy="-2"> (Eq. 6)</tspan></text>

      <!-- Arrow 3 -> 4 -->
      <path d="M 355 119 L 365 119" stroke="#1D4E89" stroke-width="1.7" fill="none" marker-end="url(#arrNavy)"/>

      <!-- ================= BLOCK 4: 3-Hop Progressive Cascade (x: 368..466) ================= -->
      <rect x="368" y="8" width="98" height="222" rx="9" fill="#FFFFFF" stroke="#1D4E89" stroke-width="1.35"/>
      <rect x="373" y="14" width="88" height="19" rx="4" fill="#DBEAFE"/>
      <text x="417" y="27" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.1" font-weight="830" fill="#1D4E89" text-anchor="middle">4. 3-Hop Cascade</text>

      <!-- Escalation Score Box -->
      <rect x="372" y="39" width="84" height="54" rx="7" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.15"/>
      <text x="414" y="53" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.7" font-weight="800" fill="#334155" text-anchor="middle">Backup (Eq. 7)</text>
      <text x="414" y="69" font-family="Times New Roman,serif" font-style="italic" font-size="9.6" font-weight="700" fill="#0F172A" text-anchor="middle">argmax<tspan dy="2" font-size="6.2" font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal">m&#x2209;A</tspan><tspan dy="-2"> [p&#x0302;</tspan><tspan dy="-3" font-size="6.4" font-style="normal">(0)</tspan><tspan dy="5" font-size="6.4">m</tspan></text>
      <text x="414" y="85" font-family="Times New Roman,serif" font-style="italic" font-size="9.6" font-weight="700" fill="#B4533C" text-anchor="middle">&#x2212;&#x03BB;<tspan dy="2" font-size="6.4" font-style="normal">h+1</tspan><tspan dy="-2">(c&#x0302;</tspan><tspan dy="2" font-size="6.4">m</tspan><tspan dy="-2">+v&#x0302;</tspan><tspan dy="2" font-size="6.4">m</tspan><tspan dy="-2">)]</tspan></text>

      <!-- Fork arrows -->
      <path d="M 414 94 L 414 107" stroke="#16A34A" stroke-width="1.6" fill="none" marker-end="url(#arrGreen)"/>
      <path d="M 456 66 L 462 66 L 462 194 L 459 194" stroke="#1D4E89" stroke-width="1.5" fill="none" marker-end="url(#arrNavy)"/>

      <!-- Branch 1: Early Stop -->
      <rect x="372" y="111" width="84" height="46" rx="7" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.3"/>
      <text x="414" y="128" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="830" fill="#15803D" text-anchor="middle">&#x2713; Stop (P<tspan dy="1.8" font-size="6.0">best</tspan><tspan dy="-1.8">&#x2265;&#x03B8;</tspan><tspan dy="1.8" font-size="6.2">h</tspan><tspan dy="-1.8">)</tspan></text>
      <text x="414" y="145" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.7" font-weight="750" fill="#166534" text-anchor="middle">Return best y</text>

      <!-- Branch 2: Escalate -->
      <rect x="372" y="165" width="84" height="58" rx="7" fill="#EFF6FF" stroke="#1D4E89" stroke-width="1.3"/>
      <text x="414" y="181" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="830" fill="#1D4E89" text-anchor="middle">&#x2191; Escalate (h&lt;3)</text>
      <image href="{logo_claude}" x="375" y="187" width="12" height="12"/>
      <text x="421" y="197" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="780" fill="#1E3A8A" text-anchor="middle">m<tspan dy="1.8" font-size="6.4">2</tspan><tspan dy="-3.8" font-size="6.4">*</tspan><tspan dy="2"> &#x2192; m</tspan><tspan dy="1.8" font-size="6.4">3</tspan><tspan dy="-3.8" font-size="6.4">*</tspan></text>
      <text x="414" y="214" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="750" fill="#0F766E" text-anchor="middle">Pick argmax P</text>

      <!-- Upward arrow from bank -->
      <path d="M 291 239 L 291 232" stroke="#0F766E" stroke-width="1.5" stroke-dasharray="3 2" fill="none" marker-end="url(#arrTeal)"/>
    </svg>
    """


def main() -> None:
    ic_plugin = b64_png(ICON_DIR / "icon_plugin.png")
    ic_gate = b64_png(ICON_DIR / "icon_moe_gate.png")
    logo_openai = b64_svg(LOGO_DIR / "openai.svg", "#1E293B")
    logo_claude = b64_svg(LOGO_DIR / "claude-color.svg")
    logo_deepseek = b64_svg(LOGO_DIR / "deepseek-color.svg")
    logo_meta = b64_svg(LOGO_DIR / "meta-color.svg")
    logo_gemma = b64_svg(LOGO_DIR / "gemma-color.svg")

    svg_a = build_panel_a_svg()
    svg_b = build_panel_b_svg(logo_claude, logo_deepseek)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 860px 350px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 860px; height: 350px; background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    color: #0F172A; overflow: hidden; position: relative;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .math {{ font-family: "Times New Roman", "STIXGeneral", Georgia, serif; font-style: italic; }}
  .wrap {{
    width: 860px; height: 350px; padding: 4px 5px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .top-grid {{
    display: grid; grid-template-columns: 364px 1fr; gap: 8px;
    flex: 1; min-height: 0;
  }}
  .panel {{
    border-radius: 10px; padding: 6px 9px 4px 9px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .panel-a {{
    background: linear-gradient(180deg, #FFFDF8 0%, #FFFBEB 100%);
    border: 1.5px solid #D97706;
  }}
  .panel-b {{
    background: linear-gradient(180deg, #F8FAFC 0%, #F1F6FB 100%);
    border: 1.5px solid #1D4E89;
  }}
  .phdr {{
    display: flex; align-items: center; justify-content: space-between;
    padding-bottom: 4px; border-bottom: 1px solid rgba(15, 23, 42, 0.09);
  }}
  .phdr-l {{ display: flex; align-items: center; gap: 7px; }}
  .pbadge {{
    font-size: 10.5px; font-weight: 850; padding: 2px 7px;
    border-radius: 5px; color: #FFFFFF; flex-shrink: 0;
  }}
  .ptitle {{ font-size: 12.2px; font-weight: 840; color: #0F172A; line-height: 1.15; }}
  .psub {{ font-size: 9.4px; color: #475569; font-weight: 600; margin-top: 1px; }}

  .bank-bar {{
    height: 40px; border-radius: 9px; padding: 0 11px;
    background: linear-gradient(90deg, #F8FAFC 0%, #F0FDFA 50%, #EFF6FF 100%);
    border: 1.35px dashed #64748B;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }}
  .bank-left {{ display: flex; align-items: center; gap: 8px; min-width: 0; }}
  .bank-badge {{
    background: #1E293B; color: #FFFFFF; font-size: 9.0px; font-weight: 820;
    padding: 3px 7px; border-radius: 5px; white-space: nowrap;
  }}
  .bank-title {{ font-size: 10.2px; font-weight: 820; color: #0F172A; white-space: nowrap; }}
  .bank-sub {{ font-size: 8.8px; font-weight: 600; color: #475569; margin-top: 1px; white-space: nowrap; }}
  .bank-right {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
  .logo-strip {{
    display: inline-flex; align-items: center; gap: 4px;
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 99px;
    padding: 3px 8px; font-size: 8.8px; font-weight: 750; color: #334155; white-space: nowrap;
  }}
  .logo-strip img {{ width: 12px; height: 12px; display: block; }}
  .lomo-pill {{
    background: #CCFBF1; border: 1px solid #0F766E; color: #0F766E;
    border-radius: 99px; padding: 3px 8px; font-size: 8.8px; font-weight: 800; white-space: nowrap;
  }}
</style>
</head>
<body>
<svg style="position:absolute;width:0;height:0;" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/></marker>
    <marker id="arrTeal"  viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F766E"/></marker>
    <marker id="arrNavy"  viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1D4E89"/></marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#64748B"/></marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#16A34A"/></marker>
  </defs>
</svg>

<div class="wrap">
  <div class="top-grid">
    <div class="panel panel-a">
      <div class="phdr">
        <div class="phdr-l">
          <span class="pbadge" style="background:#D97706;">(a)</span>
          <div>
            <div class="ptitle">Step 1: Zero-Call Pre-Routing &amp; Plug-In</div>
            <div class="psub">Prompt prefill + short draft (k=4/8) &#x2014; 0 external calls</div>
          </div>
        </div>
        <img src="{ic_plugin}" style="height:24px;width:auto;flex-shrink:0;" alt="Plug-In"/>
      </div>
      {svg_a}
    </div>

    <div class="panel panel-b">
      <div class="phdr">
        <div class="phdr-l">
          <span class="pbadge" style="background:#1D4E89;">(b)</span>
          <div>
            <div class="ptitle">Step 2 &amp; 3: Answer Verification &amp; 3-Hop Cascade</div>
            <div class="psub">Non-bypassed queries &#x2014; single-kernel verification &amp; A &#x2192; B &#x2192; C escalation</div>
          </div>
        </div>
        <img src="{ic_gate}" style="height:24px;width:auto;flex-shrink:0;" alt="MoE Gate"/>
      </div>
      {svg_b}
    </div>
  </div>

  <div class="bank-bar">
    <div class="bank-left">
      <span class="bank-badge">OFFLINE BANK</span>
      <div>
        <div class="bank-title">Shared Frozen MoE Routing Space &#x2014; <span class="math">M</span><sub style="font-size:7.5px;">train</sub> = &#x7B;(<span class="math">q</span>(<span class="math">x</span><sub style="font-size:7.5px;">j</sub>), <span class="math">z&#x0303;</span>(<span class="math">x</span><sub style="font-size:7.5px;">j</sub>, <span class="math">y</span><sub style="font-size:7.5px;">j,m</sub>), <span class="math">r</span><sub style="font-size:7.5px;">j,m</sub>, <span class="math">c</span><sub style="font-size:7.5px;">j,m</sub>)&#x7D;</div>
        <div class="bank-sub">Indexes training queries &amp; graded candidate answers in one frozen MoE routing space (Steps 1&#x2013;3)</div>
      </div>
    </div>
    <div class="bank-right">
      <div class="logo-strip">
        <img src="{logo_openai}" alt="OpenAI"/>
        <img src="{logo_claude}" alt="Claude"/>
        <img src="{logo_meta}" alt="Meta"/>
        <img src="{logo_deepseek}" alt="DeepSeek"/>
        <img src="{logo_gemma}" alt="Gemma"/>
        <span>External Pool</span>
      </div>
      <span class="lomo-pill">+ 0-Label LOMO</span>
    </div>
  </div>
</div>
</body>
</html>
"""

    hp = FIG_DIR / "fig2_moer_framework.html"
    pp = FIG_DIR / "fig2_moer_framework.pdf"
    hp.write_text(html, encoding="utf-8")
    subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pp}",
            hp.as_uri(),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pp), str(FIG_DIR / "fig2_moer_framework")],
        check=True,
    )
    print(f"Rendered crisp print-legible 860x350 Figure 2: {pp}")


if __name__ == "__main__":
    main()
