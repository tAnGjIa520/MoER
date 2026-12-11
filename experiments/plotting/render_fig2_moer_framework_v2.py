#!/usr/bin/env python3
"""Render clean, minimalist, visual-first Architecture Figure (Figure 2 for Page 2) for MoER:
  - Canvas: 860 x 312 px (generous whitespace, larger print-legible fonts, ~60% less text)
  - 100% aligned with Section 4.2, Algorithm 1, and unified manuscript notation.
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


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def b64_svg(path: Path, color: str | None = None) -> str:
    txt = path.read_text(encoding="utf-8")
    if color is not None:
        txt = txt.replace('fill="currentColor"', f'fill="{color}"')
    return "data:image/svg+xml;base64," + base64.b64encode(txt.encode("utf-8")).decode("ascii")


def build_panel_a_svg() -> str:
    """Step 1: Query Retrieval & Dispatch (314 x 216)."""
    W, H = 314, 216

    # Frozen MoE layer bars (x: 62..111, y: 37..61)
    layer_bars = []
    for i in range(7):
        lx = 62 + i * 7.0
        col = "#CBD5E1" if i < 2 else ("#0F766E" if 4 <= i <= 5 else "#2E6F95")
        op = "0.55" if i < 2 else ("0.95" if 4 <= i <= 5 else "0.78")
        layer_bars.append(
            f'<rect x="{lx:.1f}" y="38" width="5.0" height="23" rx="1.5" fill="{col}" fill-opacity="{op}"/>'
        )

    # Sparse gate bars (x: 117..160)
    gate_bars = []
    for i, bh in enumerate([4, 14, 4, 21, 4, 11]):
        gx = 118 + i * 7.0
        col = "#0F766E" if bh >= 11 else "#CBD5E1"
        gate_bars.append(
            f'<rect x="{gx:.1f}" y="{61 - bh:.1f}" width="4.8" height="{bh:.1f}" rx="1.2" fill="{col}"/>'
        )

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- Query x -->
      <rect x="2" y="25" width="42" height="56" rx="8" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.35"/>
      <text x="23" y="45" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.2" font-weight="750" fill="#475569" text-anchor="middle">Query</text>
      <text x="23" y="69" font-family="Times New Roman,serif" font-style="italic" font-size="19.5" font-weight="700" fill="#0F172A" text-anchor="middle">x</text>

      <!-- Arrow Query -> Frozen MoE -->
      <path d="M 45 53 L 53 53" stroke="#64748B" stroke-width="1.7" fill="none" marker-end="url(#arrSlate)"/>

      <!-- Frozen mlp.gate (x: 56..170, y: 10..98) -->
      <rect x="56" y="10" width="114" height="88" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="63" y="16" width="100" height="18" rx="4.5" fill="#F0FDFA" stroke="#99F6E4" stroke-width="0.9"/>
      <text x="113" y="28.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.8" font-weight="830" fill="#0F766E" text-anchor="middle">Frozen mlp.gate</text>
      {''.join(layer_bars)}
      {''.join(gate_bars)}
      <text x="113" y="83" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.8" font-weight="780" fill="#1E293B" text-anchor="middle">S<tspan dy="2" font-size="7.2">0</tspan><tspan dy="-2"> + S</tspan><tspan dy="2" font-size="7.2">k</tspan><tspan dy="-2"> &#x2192; </tspan><tspan font-family="Times New Roman,serif" font-style="italic" font-size="12.2" font-weight="700" fill="#0F766E">q</tspan><tspan fill="#0F766E">(x)</tspan></text>

      <!-- Arrow Frozen MoE -> Query Retrieval -->
      <path d="M 113 99 L 113 111" stroke="#0F766E" stroke-width="1.75" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Query Retrieval (x: 6..178, y: 114..201) -->
      <rect x="6" y="114" width="172" height="87" rx="9" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="13" y="121" width="158" height="19" rx="4.5" fill="#CCFBF1"/>
      <text x="92" y="134" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.6" font-weight="830" fill="#0F766E" text-anchor="middle">0-Train Retrieval (Eq. 4b)</text>
      <text x="92" y="158" font-family="Times New Roman,serif" font-style="italic" font-size="11.6" font-weight="700" fill="#0F172A" text-anchor="middle">p&#x0302;<tspan dy="-3.5" font-size="7.6" font-style="normal">(0)</tspan><tspan dy="5.6" font-size="7.8">m</tspan><tspan dy="-2.1">, c&#x0302;</tspan><tspan dy="2.1" font-size="7.8">m</tspan><tspan dy="-2.1" font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal" font-size="10.0" fill="#134E4A">  &#x2192;  m</tspan><tspan dy="2.1" font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal" font-size="7.4" fill="#134E4A">1</tspan><tspan dy="-2.1" font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal" font-size="8.6" fill="#0F766E"> (Eq. 3)</tspan></text>
      <rect x="30" y="169" width="124" height="24" rx="6" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.1"/>
      <text x="92" y="185" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.8" font-weight="800" fill="#0F172A" text-anchor="middle">Call m<tspan dy="2" font-size="7.2">1</tspan><tspan dy="-2"> &#x2192; </tspan><tspan font-family="Times New Roman,serif" font-style="italic" font-size="11.6" font-weight="700">y</tspan><tspan dy="2.0" font-size="7.0">m</tspan><tspan dy="1.2" font-size="5.4">1</tspan></text>

      <!-- Upward dashed arrow directly from Offline Bank -->
      <path d="M 92 215 L 92 204" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="3 2" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Connector: Retrieval -> Skip pill -->
      <path d="M 179 152 L 188 152 L 188 106 L 195 106" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Skip condition pill (x: 198..306, y: 88..124) -->
      <rect x="198" y="88" width="108" height="36" rx="18" fill="#FFFFFF" stroke="#334155" stroke-width="1.4"/>
      <text x="252" y="110" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.8" font-weight="820" fill="#0F172A" text-anchor="middle">p&#x0302;<tspan dy="-3.2" font-size="6.8">(0)</tspan><tspan dy="5.0" font-size="6.8">m1</tspan><tspan dy="-1.8"> &#x2265; &#x03C4;</tspan><tspan dy="2.0" font-size="6.8">skip</tspan><tspan dy="-2.0"> ?</tspan></text>

      <!-- UP Branch: Yes -> Return y_m1 -->
      <path d="M 252 87 L 252 57" stroke="#16A34A" stroke-width="1.75" fill="none" marker-end="url(#arrGreen)"/>
      <text x="269" y="75" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="800" fill="#15803D" text-anchor="middle">Yes</text>
      <rect x="198" y="16" width="108" height="38" rx="8" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.4"/>
      <text x="252" y="39" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.4" font-weight="830" fill="#15803D" text-anchor="middle">&#x2713; Return <tspan font-family="Times New Roman,serif" font-style="italic" font-size="12.2" font-weight="700">y</tspan><tspan dy="2.0" font-size="7.0">m</tspan><tspan dy="1.2" font-size="5.4">1</tspan></text>

      <!-- DOWN Branch: No -> Verify y_m1 -->
      <path d="M 252 125 L 252 156" stroke="#1D4E89" stroke-width="1.75" stroke-dasharray="4 2.2" fill="none" marker-end="url(#arrNavy)"/>
      <text x="268" y="144" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="800" fill="#1D4E89" text-anchor="middle">No</text>
      <rect x="198" y="159" width="96" height="38" rx="8" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.35"/>
      <text x="246" y="182" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.2" font-weight="830" fill="#1D4E89" text-anchor="middle">Verify <tspan font-family="Times New Roman,serif" font-style="italic" font-size="12.0" font-weight="700">y</tspan><tspan dy="2.0" font-size="7.0">m</tspan><tspan dy="1.2" font-size="5.4">1</tspan></text>

      <!-- Clean exit arrow to Panel (b) -->
      <path d="M 295 178 L 312 178" stroke="#1D4E89" stroke-width="1.85" fill="none" marker-end="url(#arrNavy)"/>
    </svg>
    """


def build_panel_b_svg(logo_claude: str, logo_deepseek: str) -> str:
    """Steps 2 & 3: Decode-Free Verification & 3-Hop Cascade (500 x 216)."""
    W, H = 500, 216

    # Shallow vs Deep layer stack inside Block 1
    l_bars = []
    for i in range(8):
        lx = 16 + i * 9.5
        if i < 2:
            col, op = "#CBD5E1", "0.60"
        elif 5 <= i <= 6:
            col, op = "#0F766E", "0.95"
        else:
            col, op = "#2E6F95", "0.65"
        l_bars.append(
            f'<rect x="{lx:.1f}" y="114" width="7.0" height="28" rx="1.8" fill="{col}" fill-opacity="{op}"/>'
        )

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- ================= TOP FEEDBACK LOOP ================= -->
      <path d="M 488 168 L 496 168 L 496 10 L 53 10 L 53 20" stroke="#1D4E89" stroke-width="1.55" stroke-dasharray="4 2.2" fill="none" marker-end="url(#arrNavy)"/>
      <rect x="208" y="2" width="132" height="16" rx="8" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="0.9"/>
      <text x="274" y="13" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="800" fill="#1D4E89" text-anchor="middle">&#x21BA; Verify backup (T &#x2264; 3)</text>

      <!-- ================= BLOCK 1: Prefill (x: 2..104, y: 23..203) ================= -->
      <rect x="2" y="23" width="102" height="180" rx="9" fill="#FFFFFF" stroke="#2E6F95" stroke-width="1.4"/>
      <rect x="8" y="29" width="90" height="19" rx="4.5" fill="#EFF6FF"/>
      <text x="53" y="42" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.6" font-weight="830" fill="#1D4E89" text-anchor="middle">1. Prefill</text>

      <!-- Candidate response card -->
      <rect x="8" y="55" width="90" height="30" rx="6.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>
      <image href="{logo_deepseek}" x="15" y="63" width="14" height="14"/>
      <text x="61" y="74" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.2" font-weight="750" fill="#0F172A" text-anchor="middle">(<tspan font-family="Times New Roman,serif" font-style="italic" font-size="12.0" font-weight="700">x, y</tspan><tspan dy="2.0" font-size="7.0">m</tspan><tspan dy="1.3" font-size="5.4">h</tspan><tspan dy="-3.3">&#x2009;)</tspan></text>

      <path d="M 53 86 L 53 95" stroke="#2E6F95" stroke-width="1.55" fill="none" marker-end="url(#arrNavy)"/>

      <!-- Frozen MoE deep bands -->
      <rect x="8" y="98" width="90" height="72" rx="7" fill="#FAFBFD" stroke="#0F766E" stroke-width="1.2"/>
      <text x="53" y="110.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="820" fill="#0F766E" text-anchor="middle">Deep layers</text>
      <line x1="35" y1="112" x2="35" y2="144" stroke="#D97706" stroke-width="1.15" stroke-dasharray="2.5 2"/>
      {''.join(l_bars)}
      <text x="53" y="159.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="760" fill="#1D4E89" text-anchor="middle">body + ending</text>

      <text x="53" y="190" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="820" fill="#0F766E" text-anchor="middle">0-decode pass</text>

      <!-- Arrow 1 -> 2 -->
      <path d="M 105 113 L 116 113" stroke="#0F766E" stroke-width="1.75" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 2: Debias (Eq. 5) (x: 119..225, y: 23..203) ================= -->
      <rect x="119" y="23" width="106" height="180" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.4"/>
      <rect x="125" y="29" width="94" height="19" rx="4.5" fill="#CCFBF1"/>
      <text x="172" y="42" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5" font-weight="830" fill="#0F766E" text-anchor="middle">2. Debias (Eq. 5)</text>

      <!-- Big, airy Center + ZCA scatter graphic -->
      <rect x="125" y="55" width="94" height="106" rx="7" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.1"/>
      <text x="172" y="70" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="820" fill="#134E4A" text-anchor="middle">Center + ZCA</text>
      <!-- Raw cluster left -->
      <circle cx="137" cy="94" r="3.8" fill="#C85A53"/>
      <circle cx="144" cy="101" r="3.8" fill="#C85A53"/>
      <circle cx="138" cy="123" r="3.8" fill="#2E6F95"/>
      <circle cx="145" cy="129" r="3.8" fill="#2E6F95"/>
      <text x="141" y="150" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="750" fill="#64748B" text-anchor="middle">Raw</text>
      <!-- Arrow -->
      <path d="M 154 111 L 175 111" stroke="#D97706" stroke-width="1.7" fill="none" marker-end="url(#arrAmber)"/>
      <text x="164" y="102" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="820" fill="#B45309" text-anchor="middle">&#x2212;z&#x0304;<tspan dy="1.6" font-size="6.2">m</tspan></text>
      <!-- Whitened cluster right -->
      <line x1="181" y1="111" x2="213" y2="111" stroke="#94A3B8" stroke-width="0.95"/>
      <line x1="197" y1="90" x2="197" y2="132" stroke="#94A3B8" stroke-width="0.95"/>
      <circle cx="191" cy="101" r="3.8" fill="#C85A53"/>
      <circle cx="202" cy="104" r="3.8" fill="#2E6F95"/>
      <circle cx="198" cy="97" r="3.8" fill="#0F766E"/>
      <circle cx="192" cy="123" r="3.3" fill="#94A3B8"/>
      <text x="197" y="150" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="820" fill="#0F766E" text-anchor="middle">Clean</text>

      <!-- Output pill -->
      <rect x="128" y="169" width="88" height="26" rx="6" fill="#0F766E"/>
      <text x="172" y="186" font-family="Times New Roman,serif" font-style="italic" font-size="11.8" font-weight="700" fill="#FFFFFF" text-anchor="middle">z&#x0303;(x, y<tspan dy="2.0" font-size="7.0" font-style="normal">m</tspan><tspan dy="1.3" font-size="5.4" font-style="normal">h</tspan><tspan dy="-3.3">&#x2009;)</tspan></text>

      <!-- Arrow 2 -> 3 -->
      <path d="M 226 113 L 237 113" stroke="#0F766E" stroke-width="1.75" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 3: Verify (Eq. 6) (x: 240..368, y: 23..203) ================= -->
      <rect x="240" y="23" width="128" height="180" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="246" y="29" width="116" height="19" rx="4.5" fill="#CCFBF1"/>
      <text x="304" y="42" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5" font-weight="830" fill="#0F766E" text-anchor="middle">3. Answer Verify</text>

      <!-- Bigger 2D Manifold Visual -->
      <rect x="246" y="55" width="116" height="80" rx="7" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.1"/>
      <text x="304" y="69" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="820" fill="#334155" text-anchor="middle">Bank Similarity</text>

      <!-- Correct cluster -->
      <ellipse cx="277" cy="96" rx="23" ry="16" fill="#CCFBF1" fill-opacity="0.72" stroke="#0F766E" stroke-width="1.15" stroke-dasharray="3 2"/>
      <circle cx="268" cy="92" r="3.6" fill="#0F766E"/>
      <circle cx="279" cy="89" r="3.6" fill="#16A34A"/>
      <circle cx="275" cy="102" r="3.6" fill="#0F766E"/>
      <text x="276" y="126" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="820" fill="#0F766E" text-anchor="middle">Correct</text>

      <!-- Wrong scatter -->
      <g stroke="#C85A53" stroke-width="1.7" stroke-linecap="round">
        <path d="M 326 82 L 332 88 M 332 82 L 326 88"/>
        <path d="M 341 96 L 347 102 M 347 96 L 341 102"/>
        <path d="M 328 106 L 334 112 M 334 106 L 328 112"/>
      </g>
      <text x="336" y="126" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="820" fill="#B4533C" text-anchor="middle">Wrong</text>

      <!-- Candidate star -->
      <line x1="302" y1="96" x2="283" y2="96" stroke="#0F766E" stroke-width="1.7"/>
      <line x1="308" y1="97" x2="334" y2="99" stroke="#C85A53" stroke-width="1.15" stroke-dasharray="3 2"/>
      <polygon points="305,87.5 307.4,93.2 313.5,93.8 308.8,97.6 310.2,103.5 305,100.2 299.8,103.5 301.2,97.6 296.5,93.8 302.6,93.2" fill="#D97706" stroke="#FFFFFF" stroke-width="0.75"/>

      <!-- Single concise kernel pill -->
      <rect x="248" y="142" width="112" height="21" rx="5.5" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="0.95"/>
      <text x="304" y="156" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="800" fill="#5B21B6" text-anchor="middle">0-HP Kernel (Eq. 6)</text>

      <!-- Output posterior pill -->
      <rect x="248" y="169" width="112" height="26" rx="6" fill="#1D4E89"/>
      <text x="304" y="186" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.0" font-weight="830" fill="#FFFFFF" text-anchor="middle">Score <tspan font-family="Times New Roman,serif" font-style="italic" font-size="11.6">P</tspan><tspan dy="2.0" font-size="7.0">m</tspan><tspan dy="1.3" font-size="5.4">h</tspan></text>

      <!-- Upward dashed arrow directly from Offline Bank -->
      <path d="M 304 215 L 304 205" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="3 2" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Arrow 3 -> 4 (into Stop? decision) -->
      <path d="M 369 85 L 380 85" stroke="#1D4E89" stroke-width="1.75" fill="none" marker-end="url(#arrNavy)"/>

      <!-- ================= BLOCK 4: 3-Hop Cascade (x: 383..491, y: 23..203) ================= -->
      <rect x="383" y="23" width="108" height="180" rx="9" fill="#FFFFFF" stroke="#1D4E89" stroke-width="1.4"/>
      <rect x="388" y="29" width="98" height="19" rx="4.5" fill="#DBEAFE"/>
      <text x="437" y="42" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="830" fill="#1D4E89" text-anchor="middle">4. 3-Hop Cascade</text>

      <!-- TOP: Stop Decision FIRST -->
      <rect x="388" y="55" width="98" height="62" rx="7" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.35"/>
      <text x="437" y="73" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="820" fill="#0F172A" text-anchor="middle">max<tspan dy="1.8" font-size="6.4">m&#x2208;A</tspan><tspan dy="-1.8"> P</tspan><tspan dy="1.8" font-size="6.6">m</tspan><tspan dy="-1.8"> &#x2265; &#x03B8;</tspan><tspan dy="1.8" font-size="6.6">h</tspan><tspan dy="-1.8"> ?</tspan></text>
      <rect x="394" y="88" width="86" height="22" rx="5" fill="#16A34A"/>
      <text x="437" y="102.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="830" fill="#FFFFFF" text-anchor="middle">&#x2713; Return best y</text>

      <!-- Downward arrow: No -> Backup -->
      <path d="M 437 118 L 437 136" stroke="#1D4E89" stroke-width="1.7" fill="none" marker-end="url(#arrNavy)"/>
      <text x="454" y="130" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="800" fill="#1D4E89" text-anchor="middle">No</text>

      <!-- BOTTOM: Escalate & Select Backup (Eq. 7) -->
      <rect x="388" y="139" width="98" height="56" rx="7" fill="#EFF6FF" stroke="#1D4E89" stroke-width="1.35"/>
      <text x="437" y="158" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="830" fill="#1D4E89" text-anchor="middle">&#x2191; Backup (Eq. 7)</text>
      <image href="{logo_claude}" x="394" y="170" width="13" height="13"/>
      <text x="446" y="180.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="820" fill="#1E3A8A" text-anchor="middle">m<tspan dy="1.8" font-size="6.6">2</tspan><tspan dy="-3.8" font-size="6.6">*</tspan><tspan dy="2.0"> &#x2192; m</tspan><tspan dy="1.8" font-size="6.6">3</tspan><tspan dy="-3.8" font-size="6.6">*</tspan></text>
    </svg>
    """


def main() -> None:
    ic_gate = b64_png(ICON_DIR / "icon_moe_gate.png")
    ic_pool = b64_png(ICON_DIR / "icon_llm_pool_v2.png")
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
  @page {{ size: 860px 312px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 860px; height: 312px; background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    color: #0F172A; overflow: hidden; position: relative;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .math {{ font-family: "Times New Roman", "STIXGeneral", Georgia, serif; font-style: italic; }}
  .cal {{ font-family: "STIXGeneral", "Apple Chancery", "Times New Roman", serif; font-style: normal; font-weight: 700; }}
  .wrap {{
    width: 860px; height: 312px; padding: 4px 5px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .top-grid {{
    display: grid; grid-template-columns: 332px 1fr; gap: 8px;
    flex: 1; min-height: 0;
  }}
  .panel {{
    border-radius: 10px; padding: 6px 8px 4px 8px;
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
    padding-bottom: 5px; border-bottom: 1px solid rgba(15, 23, 42, 0.09);
  }}
  .phdr-l {{ display: flex; align-items: center; gap: 7px; }}
  .pbadge {{
    font-size: 10.5px; font-weight: 850; padding: 2px 7px;
    border-radius: 5px; color: #FFFFFF; flex-shrink: 0;
  }}
  .ptitle {{ font-size: 12.2px; font-weight: 840; color: #0F172A; line-height: 1.15; }}

  .bank-bar {{
    height: 36px; border-radius: 9px; padding: 0 11px;
    background: linear-gradient(90deg, #F8FAFC 0%, #F0FDFA 50%, #EFF6FF 100%);
    border: 1.35px dashed #64748B;
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
  }}
  .bank-left {{ display: flex; align-items: center; gap: 9px; min-width: 0; }}
  .bank-badge {{
    background: #1E293B; color: #FFFFFF; font-size: 9.2px; font-weight: 830;
    padding: 3.5px 8px; border-radius: 5px; white-space: nowrap;
  }}
  .bank-title {{ font-size: 10.8px; font-weight: 800; color: #0F172A; white-space: nowrap; }}
  .bank-right {{ display: flex; align-items: center; gap: 7px; flex-shrink: 0; }}
  .logo-strip {{
    display: inline-flex; align-items: center; gap: 4.5px;
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 99px;
    padding: 3px 9px; font-size: 9.0px; font-weight: 760; color: #334155; white-space: nowrap;
  }}
  .logo-strip img {{ width: 12.5px; height: 12.5px; display: block; }}
  .lomo-pill {{
    background: #CCFBF1; border: 1px solid #0F766E; color: #0F766E;
    border-radius: 99px; padding: 3px 9px; font-size: 8.9px; font-weight: 820; white-space: nowrap;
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
          <div class="ptitle">Step 1: Query Retrieval &amp; Dispatch</div>
        </div>
        <img src="{ic_gate}" style="height:22px;width:auto;flex-shrink:0;" alt="MoE Gate"/>
      </div>
      {svg_a}
    </div>

    <div class="panel panel-b">
      <div class="phdr">
        <div class="phdr-l">
          <span class="pbadge" style="background:#1D4E89;">(b)</span>
          <div class="ptitle">Steps 2 &amp; 3: Decode-Free Verification &amp; 3-Hop Cascade</div>
        </div>
        <img src="{ic_pool}" style="height:22px;width:auto;flex-shrink:0;" alt="External Pool"/>
      </div>
      {svg_b}
    </div>
  </div>

  <div class="bank-bar">
    <div class="bank-left">
      <span class="bank-badge">OFFLINE BANK</span>
      <div class="bank-title">Shared Frozen MoE Space &#x2014; <span class="cal">&#x2133;</span><sub style="font-size:8px;">train</sub> = &#x7B;(<span class="math">q</span>(<span class="math">x</span><sub style="font-size:8px;">j</sub>), <span class="math">z&#x0303;</span>(<span class="math">x</span><sub style="font-size:8px;">j</sub>, <span class="math">y</span><sub style="font-size:8px;">j,m</sub>), <span class="math">r</span><sub style="font-size:8px;">j,m</sub>, <span class="math">c</span><sub style="font-size:8px;">j,m</sub>)&#x7D;</div>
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
      <span class="lomo-pill">+ 0-Label LOMO (Eq. 8)</span>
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
    print(f"Rendered clean minimalist 860x312 Figure 2: {pp}")


if __name__ == "__main__":
    main()
