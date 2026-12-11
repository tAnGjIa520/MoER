#!/usr/bin/env python3
"""Render clean, print-legible 2-Column Spanning Architecture Figure (Figure 2 for Page 2) for MoER:
  - Canvas: 860 x 352 px (print-legible fonts at >= 6.5-8.5 pt in two-column LaTeX)
  - 100% aligned with Section 4.2, Algorithm 1, and unified manuscript notation:
      * Panel (a): Step 1 Zero-Call Query Retrieval (Eqs. 4a, 4b, 3), Call m_1 -> y_{m1}, Skip verify?
      * Panel (b): Steps 2 & 3 Decode-Free Verification (Eqs. 5, 6) & 3-Hop Cascade (Eq. 7)
        with Stop-first decision (max_{m in A} P_m >= theta_h), Backup selection (Eq. 7),
        and zero-crossing feedback loop back to 1. Prefill.
      * Zero symbol collisions: P_{m_h} (not P_h), max_{m in A} P_m (not P_best),
        lambda_reg=1 (not lambda=1), calligraphic M_train (not italic M).
      * Offline Bank dashed arrows connect directly to Query Retrieval and Answer Verify.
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
    """Step 1: Zero-Call Query Retrieval & Initial Dispatch (314 x 242)."""
    W, H = 314, 242

    # Frozen MoE layer bars (x: 59..106, y: 36..57)
    layer_bars = []
    for i in range(7):
        lx = 59 + i * 6.8
        col = "#CBD5E1" if i < 2 else ("#0F766E" if 4 <= i <= 5 else "#2E6F95")
        op = "0.55" if i < 2 else ("0.95" if 4 <= i <= 5 else "0.78")
        layer_bars.append(
            f'<rect x="{lx:.1f}" y="37" width="4.8" height="20" rx="1.4" fill="{col}" fill-opacity="{op}"/>'
        )

    # Sparse gate bars (x: 112..154)
    gate_bars = []
    for i, bh in enumerate([3, 12, 3, 18, 3, 10]):
        gx = 113 + i * 6.8
        col = "#0F766E" if bh >= 10 else "#CBD5E1"
        gate_bars.append(
            f'<rect x="{gx:.1f}" y="{57 - bh:.1f}" width="4.6" height="{bh:.1f}" rx="1.0" fill="{col}"/>'
        )

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- Query x (x: 2..42, y: 31..87) -->
      <rect x="2" y="31" width="40" height="56" rx="8" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.3"/>
      <text x="22" y="51" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="10.0" font-weight="750" fill="#475569" text-anchor="middle">Query</text>
      <text x="22" y="74" font-family="Times New Roman,serif" font-style="italic" font-size="18.5" font-weight="700" fill="#0F172A" text-anchor="middle">x</text>

      <!-- Arrow Query -> Frozen MoE -->
      <path d="M 43 59 L 51 59" stroke="#64748B" stroke-width="1.6" fill="none" marker-end="url(#arrSlate)"/>

      <!-- Frozen MoE Gate Extractor (x: 52..168, y: 8..111) -->
      <rect x="52" y="8" width="116" height="103" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="58" y="14" width="104" height="18" rx="4.5" fill="#F0FDFA" stroke="#99F6E4" stroke-width="0.9"/>
      <text x="110" y="26.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.5" font-weight="820" fill="#0F766E" text-anchor="middle">Frozen mlp.gate</text>
      {''.join(layer_bars)}
      {''.join(gate_bars)}
      <text x="110" y="72" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="750" fill="#334155" text-anchor="middle">Prefill S<tspan dy="2" font-size="6.6">0</tspan><tspan dy="-2"> + Draft S</tspan><tspan dy="2" font-size="6.6">k</tspan></text>
      <text x="110" y="88" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="750" fill="#0F766E" text-anchor="middle">Hellinger &#x2192; <tspan font-family="Times New Roman,serif" font-style="italic" font-size="11.0" font-weight="700">q</tspan>(x) (Eq. 4a)</text>
      <text x="110" y="103" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="700" fill="#475569" text-anchor="middle">0 external calls</text>

      <!-- Arrow Frozen MoE -> 0-Train Query Retrieval -->
      <path d="M 110 112 L 110 122" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- 0-Train Query Retrieval (x: 4..182, y: 125..223) -->
      <rect x="4" y="125" width="178" height="98" rx="9" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.4"/>
      <rect x="11" y="131" width="164" height="18" rx="4" fill="#CCFBF1"/>
      <text x="93" y="143.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="830" fill="#0F766E" text-anchor="middle">0-TRAIN QUERY RETRIEVAL</text>
      <text x="93" y="164" font-family="Times New Roman,serif" font-style="italic" font-size="11.2" font-weight="700" fill="#0F172A" text-anchor="middle">p&#x0302;<tspan dy="-3.5" font-size="7.4" font-style="normal">(0)</tspan><tspan dy="5.6" font-size="7.6">m</tspan><tspan dy="-2.1">(x),  c&#x0302;</tspan><tspan dy="2.1" font-size="7.6">m</tspan><tspan dy="-2.1">(x)</tspan><tspan font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal" font-size="8.4" fill="#0F766E">  (Eq. 4b)</tspan></text>
      <text x="93" y="185" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="800" fill="#134E4A" text-anchor="middle">m<tspan dy="2" font-size="7.0">1</tspan><tspan dy="-2"> = argmax(p&#x0302;</tspan><tspan dy="-3" font-size="6.6">(0)</tspan><tspan dy="5" font-size="6.6">m</tspan><tspan dy="-2"> &#x2212; &#x03BB;</tspan><tspan dy="2" font-size="6.6">1</tspan><tspan dy="-2">c&#x0302;</tspan><tspan dy="2" font-size="6.6">m</tspan><tspan dy="-2">) (Eq. 3)</tspan></text>
      <!-- Call m_1 pill -->
      <rect x="28" y="194" width="130" height="22" rx="5.5" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.05"/>
      <text x="93" y="208.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.1" font-weight="800" fill="#0F172A" text-anchor="middle">Call m<tspan dy="1.8" font-size="6.8">1</tspan><tspan dy="-1.8"> &#x2192; </tspan><tspan font-family="Times New Roman,serif" font-style="italic" font-size="10.8" font-weight="700">y</tspan><tspan dy="2.0" font-size="6.6">m</tspan><tspan dy="1.2" font-size="5.2">1</tspan></text>

      <!-- Upward dashed arrow directly from Offline Bank into 0-Train Query Retrieval -->
      <path d="M 93 241 L 93 226" stroke="#0F766E" stroke-width="1.5" stroke-dasharray="3 2" fill="none" marker-end="url(#arrTeal)"/>
      <text x="136" y="236.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="750" fill="#475569" text-anchor="middle">from bank</text>

      <!-- Connector: 0-Train Retrieval -> Skip verify? -->
      <path d="M 183 162 L 192 162 L 192 117 L 198 117" stroke="#0F766E" stroke-width="1.65" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Skip verify? Pill (x: 201..310, y: 96..138) -->
      <rect x="201" y="96" width="109" height="42" rx="18" fill="#FFFFFF" stroke="#334155" stroke-width="1.35"/>
      <text x="255.5" y="113" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="830" fill="#0F172A" text-anchor="middle">Skip verify?</text>
      <text x="255.5" y="128" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="700" fill="#475569" text-anchor="middle">p&#x0302;<tspan dy="-2.5" font-size="6.2">(0)</tspan><tspan dy="4.2" font-size="6.2">m1</tspan><tspan dy="-1.7"> &#x2265; &#x03C4;</tspan><tspan dy="1.8" font-size="6.2">skip</tspan></text>

      <!-- UP Branch: Yes -> Return y_m1 -->
      <path d="M 255.5 95 L 255.5 64" stroke="#16A34A" stroke-width="1.7" fill="none" marker-end="url(#arrGreen)"/>
      <text x="272" y="83" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="800" fill="#15803D" text-anchor="middle">Yes</text>
      <rect x="201" y="14" width="109" height="47" rx="8" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.35"/>
      <text x="255.5" y="34" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.6" font-weight="830" fill="#15803D" text-anchor="middle">&#x2713; Return <tspan font-family="Times New Roman,serif" font-style="italic" font-size="11.2" font-weight="700">y</tspan><tspan dy="2.0" font-size="6.6">m</tspan><tspan dy="1.2" font-size="5.2">1</tspan></text>
      <text x="255.5" y="50" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="700" fill="#166534" text-anchor="middle">0 Step-2 cost</text>

      <!-- DOWN Branch: No -> Verify y_m1 -> (b) -->
      <path d="M 255.5 139 L 255.5 170" stroke="#1D4E89" stroke-width="1.7" stroke-dasharray="4 2.2" fill="none" marker-end="url(#arrNavy)"/>
      <text x="271" y="158" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="800" fill="#1D4E89" text-anchor="middle">No</text>
      <rect x="201" y="173" width="94" height="44" rx="8" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.25"/>
      <text x="248" y="191.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.4" font-weight="830" fill="#1D4E89" text-anchor="middle">Verify <tspan font-family="Times New Roman,serif" font-style="italic" font-size="11.0" font-weight="700">y</tspan><tspan dy="2.0" font-size="6.6">m</tspan><tspan dy="1.2" font-size="5.2">1</tspan></text>
      <text x="248" y="207.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="750" fill="#2563EB" text-anchor="middle">to Panel (b)</text>

      <!-- Right exit arrow to Panel (b) -->
      <path d="M 296 195 L 312 195" stroke="#1D4E89" stroke-width="1.8" fill="none" marker-end="url(#arrNavy)"/>
    </svg>
    """


def build_panel_b_svg(logo_claude: str, logo_deepseek: str) -> str:
    """Steps 2 & 3: Decode-Free Verification & 3-Hop Cascade (500 x 242)."""
    W, H = 500, 242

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
            f'<rect x="{lx:.1f}" y="122" width="7.0" height="24" rx="1.6" fill="{col}" fill-opacity="{op}"/>'
        )

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- ================= TOP FEEDBACK LOOP (Escalate m*_{{h+1}} -> 1. Prefill) ================= -->
      <path d="M 488 188 L 496 188 L 496 10 L 53 10 L 53 20" stroke="#1D4E89" stroke-width="1.5" stroke-dasharray="4 2.2" fill="none" marker-end="url(#arrNavy)"/>
      <rect x="190" y="2" width="166" height="15" rx="7.5" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="0.9"/>
      <text x="273" y="12.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.0" font-weight="800" fill="#1D4E89" text-anchor="middle">&#x21BA; Verify backup y<tspan dy="1.5" font-size="5.8">m*</tspan><tspan dy="-1.5"> (h &lt; 3, max T=3)</tspan></text>

      <!-- ================= BLOCK 1: 0-Decode Prefill (x: 2..104, y: 23..228) ================= -->
      <rect x="2" y="23" width="102" height="205" rx="9" fill="#FFFFFF" stroke="#2E6F95" stroke-width="1.35"/>
      <rect x="8" y="29" width="90" height="18" rx="4" fill="#EFF6FF"/>
      <text x="53" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="830" fill="#1D4E89" text-anchor="middle">1. Prefill</text>

      <!-- Candidate response card -->
      <rect x="8" y="53" width="90" height="40" rx="6.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>
      <image href="{logo_deepseek}" x="14" y="59" width="13" height="13"/>
      <text x="58" y="68.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="800" fill="#0F172A" text-anchor="middle">Model m<tspan dy="2" font-size="6.6">h</tspan></text>
      <text x="53" y="84.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="700" fill="#475569" text-anchor="middle">(<tspan font-family="Times New Roman,serif" font-style="italic" font-size="10.6">x, y</tspan><tspan dy="1.8" font-size="6.4">m</tspan><tspan dy="1.3" font-size="5.0">h</tspan><tspan dy="-3.1">&#x2009;)</tspan></text>

      <path d="M 53 94 L 53 103" stroke="#2E6F95" stroke-width="1.5" fill="none" marker-end="url(#arrNavy)"/>

      <!-- Frozen MoE deep bands -->
      <rect x="8" y="106" width="90" height="67" rx="7" fill="#FAFBFD" stroke="#0F766E" stroke-width="1.15"/>
      <text x="53" y="118.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.7" font-weight="800" fill="#0F766E" text-anchor="middle">Deep layers</text>
      <line x1="35" y1="120" x2="35" y2="148" stroke="#D97706" stroke-width="1.1" stroke-dasharray="2.5 2"/>
      {''.join(l_bars)}
      <text x="53" y="162.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="750" fill="#1D4E89" text-anchor="middle">body + ending</text>

      <text x="53" y="189" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="780" fill="#334155" text-anchor="middle">Strictly online</text>
      <text x="53" y="202" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.3" font-weight="680" fill="#64748B" text-anchor="middle">(unseen backups)</text>
      <text x="53" y="218" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="800" fill="#0F766E" text-anchor="middle">0-dec. prefill</text>

      <!-- Arrow 1 -> 2 -->
      <path d="M 105 126 L 115 126" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 2: Style Debiasing & 0-Label ZCA (Eq. 5) (x: 118..222, y: 23..228) ================= -->
      <rect x="118" y="23" width="104" height="205" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.35"/>
      <rect x="124" y="29" width="92" height="18" rx="4" fill="#CCFBF1"/>
      <text x="170" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.1" font-weight="830" fill="#0F766E" text-anchor="middle">2. Debias (Eq. 5)</text>

      <!-- Hellinger box -->
      <rect x="124" y="53" width="92" height="40" rx="7" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.0"/>
      <text x="170" y="68" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.9" font-weight="800" fill="#1E293B" text-anchor="middle">Hellinger &#x221A;p</text>
      <text x="170" y="83" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="700" fill="#475569" text-anchor="middle">body + ending &#x2192; z</text>

      <!-- Visual Center + 0-Label ZCA -->
      <rect x="124" y="99" width="92" height="87" rx="7" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.05"/>
      <text x="170" y="112" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="800" fill="#134E4A" text-anchor="middle">Center + ZCA (W)</text>
      <!-- Raw cluster left -->
      <circle cx="136" cy="131" r="3.3" fill="#C85A53"/>
      <circle cx="142" cy="137" r="3.3" fill="#C85A53"/>
      <circle cx="137" cy="154" r="3.3" fill="#2E6F95"/>
      <circle cx="143" cy="159" r="3.3" fill="#2E6F95"/>
      <text x="139" y="177" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="700" fill="#64748B" text-anchor="middle">Raw</text>
      <!-- Arrow -->
      <path d="M 151 145 L 171 145" stroke="#D97706" stroke-width="1.55" fill="none" marker-end="url(#arrAmber)"/>
      <text x="161" y="137" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="800" fill="#B45309" text-anchor="middle">&#x2212;z&#x0304;<tspan dy="1.5" font-size="5.8">m</tspan></text>
      <!-- Whitened cluster right -->
      <line x1="178" y1="145" x2="207" y2="145" stroke="#94A3B8" stroke-width="0.9"/>
      <line x1="192.5" y1="127" x2="192.5" y2="163" stroke="#94A3B8" stroke-width="0.9"/>
      <circle cx="187" cy="137" r="3.3" fill="#C85A53"/>
      <circle cx="197" cy="139" r="3.3" fill="#2E6F95"/>
      <circle cx="193" cy="133" r="3.3" fill="#0F766E"/>
      <circle cx="188" cy="155" r="2.9" fill="#94A3B8"/>
      <text x="192.5" y="177" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="800" fill="#0F766E" text-anchor="middle">Clean</text>

      <!-- Output pill -->
      <rect x="128" y="194" width="84" height="26" rx="6" fill="#0F766E"/>
      <text x="170" y="211" font-family="Times New Roman,serif" font-style="italic" font-size="11.2" font-weight="700" fill="#FFFFFF" text-anchor="middle">z&#x0303;(x, y<tspan dy="2.0" font-size="6.8" font-style="normal">m</tspan><tspan dy="1.2" font-size="5.2" font-style="normal">h</tspan><tspan dy="-3.2">&#x2009;)</tspan></text>

      <!-- Arrow 2 -> 3 -->
      <path d="M 223 126 L 233 126" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 3: 0-HP Single-Kernel Verify (x: 236..369, y: 23..228) ================= -->
      <rect x="236" y="23" width="133" height="205" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="242" y="29" width="121" height="18" rx="4" fill="#CCFBF1"/>
      <text x="302.5" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.1" font-weight="830" fill="#0F766E" text-anchor="middle">3. Answer Verify</text>

      <!-- Mini 2D Manifold Visual -->
      <rect x="242" y="52" width="121" height="75" rx="7" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.05"/>
      <text x="302.5" y="65" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="800" fill="#334155" text-anchor="middle">Bank Similarity</text>

      <!-- Correct cluster -->
      <ellipse cx="274" cy="91" rx="23" ry="15.5" fill="#CCFBF1" fill-opacity="0.7" stroke="#0F766E" stroke-width="1.1" stroke-dasharray="3 2"/>
      <circle cx="265" cy="87" r="3.3" fill="#0F766E"/>
      <circle cx="276" cy="84" r="3.3" fill="#16A34A"/>
      <circle cx="272" cy="96" r="3.3" fill="#0F766E"/>
      <text x="273" y="119" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="800" fill="#0F766E" text-anchor="middle">Correct</text>

      <!-- Wrong scatter -->
      <g stroke="#C85A53" stroke-width="1.55" stroke-linecap="round">
        <path d="M 326 78 L 332 84 M 332 78 L 326 84"/>
        <path d="M 342 91 L 348 97 M 348 91 L 342 97"/>
        <path d="M 328 100 L 334 106 M 334 100 L 328 106"/>
      </g>
      <text x="337" y="119" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="800" fill="#B4533C" text-anchor="middle">Wrong</text>

      <!-- Candidate star -->
      <line x1="300" y1="91" x2="281" y2="91" stroke="#0F766E" stroke-width="1.6"/>
      <line x1="306" y1="92" x2="334" y2="94" stroke="#C85A53" stroke-width="1.1" stroke-dasharray="3 2"/>
      <polygon points="303,83 305.3,88.5 311,89 306.6,92.6 308,98 303,95 298,98 299.4,92.6 295,89 300.7,88.5" fill="#D97706" stroke="#FFFFFF" stroke-width="0.7"/>

      <!-- 3 Clean Exact-Notation Kernel Lines -->
      <rect x="242" y="132" width="121" height="19" rx="5" fill="#F0FDFA" stroke="#99F6E4" stroke-width="0.9"/>
      <text x="302.5" y="144.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.9" font-weight="780" fill="#134E4A" text-anchor="middle">(1+e<tspan dy="-2.2" font-size="5.8">&#x2212;&#x03B3;q&#x2016;&#x0394;q&#x2016;</tspan><tspan dy="2.2">)&#x00B7;e</tspan><tspan dy="-2.2" font-size="5.8">&#x2212;&#x03B3;r&#x2016;&#x0394;z&#x0303;&#x2016;</tspan><tspan dy="2.2"> (Eq. 6)</tspan></text>

      <rect x="242" y="155" width="121" height="19" rx="5" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="0.9"/>
      <text x="302.5" y="167.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="780" fill="#5B21B6" text-anchor="middle">0 tuned HPs (&#x03BB;<tspan dy="1.8" font-size="5.8">reg</tspan><tspan dy="-1.8">=1)</tspan></text>

      <rect x="242" y="178" width="121" height="18" rx="5" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="0.9"/>
      <text x="302.5" y="190" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="780" fill="#1D4E89" text-anchor="middle">Residual weights &#x03B1;<tspan dy="1.6" font-size="6.0">j</tspan><tspan dy="-1.6"> + r&#x0304;</tspan><tspan dy="1.6" font-size="6.0">m</tspan></text>

      <!-- Output posterior pill: Score P_mh -->
      <rect x="244" y="200" width="117" height="23" rx="6" fill="#1D4E89"/>
      <text x="302.5" y="215" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.3" font-weight="820" fill="#FFFFFF" text-anchor="middle">Score <tspan font-family="Times New Roman,serif" font-style="italic" font-size="10.8">P</tspan><tspan dy="1.8" font-size="6.5">m</tspan><tspan dy="1.3" font-size="5.0">h</tspan><tspan dy="-3.1"> (Eq. 6)</tspan></text>

      <!-- Upward dashed arrow directly from Offline Bank into Block 3 -->
      <path d="M 302.5 241 L 302.5 231" stroke="#0F766E" stroke-width="1.5" stroke-dasharray="3 2" fill="none" marker-end="url(#arrTeal)"/>
      <text x="336" y="238" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.0" font-weight="750" fill="#475569" text-anchor="middle">from bank</text>

      <!-- Arrow 3 -> 4 (entering Stop? decision at top of Block 4) -->
      <path d="M 370 84 L 380 84" stroke="#1D4E89" stroke-width="1.7" fill="none" marker-end="url(#arrNavy)"/>

      <!-- ================= BLOCK 4: 3-Hop Cascade (Stop FIRST, then Backup Eq. 7) (x: 383..491, y: 23..228) ================= -->
      <rect x="383" y="23" width="108" height="205" rx="9" fill="#FFFFFF" stroke="#1D4E89" stroke-width="1.35"/>
      <rect x="388" y="29" width="98" height="18" rx="4" fill="#DBEAFE"/>
      <text x="437" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="830" fill="#1D4E89" text-anchor="middle">4. 3-Hop Cascade</text>

      <!-- TOP: Stop Decision FIRST (Algorithm 1 lines 5-6) -->
      <rect x="388" y="53" width="98" height="60" rx="7" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.3"/>
      <text x="437" y="67.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="830" fill="#15803D" text-anchor="middle">&#x2713; Stop? (h &#x2264; 2)</text>
      <text x="437" y="83" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="780" fill="#0F172A" text-anchor="middle">max<tspan dy="1.8" font-size="5.8">m&#x2208;A</tspan><tspan dy="-1.8"> P</tspan><tspan dy="1.8" font-size="6.0">m</tspan><tspan dy="-1.8"> &#x2265; &#x03B8;</tspan><tspan dy="1.8" font-size="6.0">h</tspan></text>
      <rect x="394" y="90" width="86" height="18" rx="4.5" fill="#16A34A"/>
      <text x="437" y="102" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="820" fill="#FFFFFF" text-anchor="middle">Yes &#x2192; Return best y</text>

      <!-- Downward arrow: No & h < 3 -> Backup (Eq. 7) -->
      <path d="M 437 114 L 437 129" stroke="#1D4E89" stroke-width="1.65" fill="none" marker-end="url(#arrNavy)"/>
      <text x="462" y="124.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="800" fill="#1D4E89" text-anchor="middle">No (h&lt;3)</text>

      <!-- BOTTOM: Escalate & Select Backup (Eq. 7, Algorithm 1 lines 7-8) -->
      <rect x="388" y="132" width="98" height="90" rx="7" fill="#EFF6FF" stroke="#1D4E89" stroke-width="1.3"/>
      <text x="437" y="146.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.7" font-weight="830" fill="#1D4E89" text-anchor="middle">&#x2191; Backup (Eq. 7)</text>
      <text x="437" y="162" font-family="Times New Roman,serif" font-style="italic" font-size="9.4" font-weight="700" fill="#0F172A" text-anchor="middle">argmax<tspan dy="1.8" font-size="6.0" font-family="-apple-system,Helvetica Neue,sans-serif" font-style="normal">m&#x2209;A</tspan><tspan dy="-1.8"> [p&#x0302;</tspan><tspan dy="-2.8" font-size="6.2" font-style="normal">(0)</tspan><tspan dy="4.6" font-size="6.2">m</tspan></text>
      <text x="437" y="177" font-family="Times New Roman,serif" font-style="italic" font-size="9.4" font-weight="700" fill="#B4533C" text-anchor="middle">&#x2212;&#x03BB;<tspan dy="1.8" font-size="6.2" font-style="normal">h+1</tspan><tspan dy="-1.8">(c&#x0302;</tspan><tspan dy="1.8" font-size="6.2">m</tspan><tspan dy="-1.8">+v&#x0302;</tspan><tspan dy="1.8" font-size="6.2">m</tspan><tspan dy="-1.8">)]</tspan></text>
      <image href="{logo_claude}" x="394" y="185" width="12" height="12"/>
      <text x="444" y="194.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="800" fill="#1E3A8A" text-anchor="middle">Call m<tspan dy="1.8" font-size="6.2">2</tspan><tspan dy="-3.6" font-size="6.2">*</tspan><tspan dy="1.8"> &#x2192; m</tspan><tspan dy="1.8" font-size="6.2">3</tspan><tspan dy="-3.6" font-size="6.2">*</tspan></text>
      <text x="437" y="213" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.9" font-weight="750" fill="#0F766E" text-anchor="middle">Final: argmax<tspan dy="1.6" font-size="5.6">m&#x2208;A</tspan><tspan dy="-1.6"> P</tspan><tspan dy="1.6" font-size="5.6">m</tspan></text>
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
  @page {{ size: 860px 352px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 860px; height: 352px; background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    color: #0F172A; overflow: hidden; position: relative;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .math {{ font-family: "Times New Roman", "STIXGeneral", Georgia, serif; font-style: italic; }}
  .cal {{ font-family: "STIXGeneral", "Apple Chancery", "Times New Roman", serif; font-style: normal; font-weight: 700; }}
  .wrap {{
    width: 860px; height: 352px; padding: 4px 5px;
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
    padding-bottom: 4px; border-bottom: 1px solid rgba(15, 23, 42, 0.09);
  }}
  .phdr-l {{ display: flex; align-items: center; gap: 7px; }}
  .pbadge {{
    font-size: 10.5px; font-weight: 850; padding: 2px 7px;
    border-radius: 5px; color: #FFFFFF; flex-shrink: 0;
  }}
  .ptitle {{ font-size: 12.0px; font-weight: 840; color: #0F172A; line-height: 1.15; }}
  .psub {{ font-size: 9.2px; color: #475569; font-weight: 600; margin-top: 1px; }}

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
  .bank-title {{ font-size: 10.1px; font-weight: 820; color: #0F172A; white-space: nowrap; }}
  .bank-sub {{ font-size: 8.7px; font-weight: 600; color: #475569; margin-top: 1px; white-space: nowrap; }}
  .bank-right {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
  .logo-strip {{
    display: inline-flex; align-items: center; gap: 4px;
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 99px;
    padding: 3px 8px; font-size: 8.7px; font-weight: 750; color: #334155; white-space: nowrap;
  }}
  .logo-strip img {{ width: 12px; height: 12px; display: block; }}
  .lomo-pill {{
    background: #CCFBF1; border: 1px solid #0F766E; color: #0F766E;
    border-radius: 99px; padding: 3px 8px; font-size: 8.6px; font-weight: 800; white-space: nowrap;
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
            <div class="ptitle">Step 1: Zero-Call Query Retrieval</div>
            <div class="psub">Prompt prefill + short draft &#x2014; 0 external calls</div>
          </div>
        </div>
        <img src="{ic_gate}" style="height:24px;width:auto;flex-shrink:0;" alt="MoE Gate"/>
      </div>
      {svg_a}
    </div>

    <div class="panel panel-b">
      <div class="phdr">
        <div class="phdr-l">
          <span class="pbadge" style="background:#1D4E89;">(b)</span>
          <div>
            <div class="ptitle">Steps 2 &amp; 3: Answer Verification &amp; 3-Hop Cascade</div>
            <div class="psub">Non-bypassed queries &#x2014; single-kernel verification &amp; A &#x2192; B &#x2192; C escalation</div>
          </div>
        </div>
        <img src="{ic_pool}" style="height:24px;width:auto;flex-shrink:0;" alt="External Pool"/>
      </div>
      {svg_b}
    </div>
  </div>

  <div class="bank-bar">
    <div class="bank-left">
      <span class="bank-badge">OFFLINE BANK</span>
      <div>
        <div class="bank-title">Shared Frozen MoE Routing Space &#x2014; <span class="cal">&#x2133;</span><sub style="font-size:7.5px;">train</sub> = &#x7B;(<span class="math">q</span>(<span class="math">x</span><sub style="font-size:7.5px;">j</sub>), <span class="math">z&#x0303;</span>(<span class="math">x</span><sub style="font-size:7.5px;">j</sub>, <span class="math">y</span><sub style="font-size:7.5px;">j,m</sub>), <span class="math">r</span><sub style="font-size:7.5px;">j,m</sub>, <span class="math">c</span><sub style="font-size:7.5px;">j,m</sub>)&#x7D;</div>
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
    print(f"Rendered crisp print-legible 860x352 Figure 2: {pp}")


if __name__ == "__main__":
    main()
