#!/usr/bin/env python3
"""Render clean, visual-first Concrete-Example Architecture Figure (Figure 2 for Page 2) for MoER:
  - Canvas: 860 x 342 px (print-legible, generous whitespace, zero crossings)
  - The scores and escalation path are illustrative. OpenSpec-940 query (`os-faffccb4e3899c7e8e3f`):
      * Query x: "2 sons (ages 12 & 8); 5 candles/pack cost $3. Total spent?" (Gold: $12)
      * Step 1 (0-Train NW, Eq. 4b & Eq. 3): LFM2-24B (p^(0)=0.90, 1.0x) beats GLM-4.7 (0.82, 1.4x)
        and Gemma-27B (0.96, 18x) -> calls m1 = LFM2-24B -> real wrong output "$3" (0.90 < tau_skip).
      * Step 2 (Decode-Free Prefill, Eqs. 5-6): The example assigns LFM2 the illustrative score P_m1 = 0.66 (< theta_1).
      * Step 3 (Eq. 7 Escalation): Calls m2* = GLM-4.7 -> real correct output "4 packs -> $12" ->
        loops to Step 2 -> P_m2* = 0.91 (>= theta_2) -> Stop & Return $12 (avoids 18x Gemma-27B!).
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
    """Step 1: Concrete Query Retrieval & Dispatch (322 x 232)."""
    W, H = 322, 232

    # Mini sparse gate bars inside Frozen mlp.gate (x: 204..294)
    gate_bars = []
    for i, bh in enumerate([4, 15, 4, 21, 5, 13, 3, 9]):
        gx = 205 + i * 11.2
        col = "#0F766E" if bh >= 12 else "#CBD5E1"
        gate_bars.append(
            f'<rect x="{gx:.1f}" y="{54 - bh:.1f}" width="7.2" height="{bh:.1f}" rx="1.4" fill="{col}"/>'
        )

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- Real Query Card (x: 2..176, y: 8..74) -->
      <rect x="2" y="8" width="174" height="66" rx="8" fill="#FFFFFF" stroke="#D97706" stroke-width="1.35"/>
      <rect x="2" y="8" width="4.5" height="66" rx="2" fill="#D97706"/>
      <text x="14" y="22.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="830" fill="#B45309">Query <tspan font-family="Times New Roman,serif" font-style="italic" font-size="10.8">x</tspan><tspan font-weight="650" fill="#64748B">  (OpenSpec-940)</tspan></text>
      <text x="14" y="38" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.3" font-weight="650" fill="#1E293B">"2 sons (ages 12 &amp; 8); 5 candles</text>
      <text x="14" y="51" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.3" font-weight="650" fill="#1E293B">per pack cost $3. Total spent?"</text>
      <text x="14" y="65" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="750" fill="#0F766E">Ground truth: 20/5 &#x00D7; $3 = $12</text>

      <!-- Arrow Query -> Frozen mlp.gate -->
      <path d="M 177 41 L 190 41" stroke="#64748B" stroke-width="1.65" fill="none" marker-end="url(#arrSlate)"/>

      <!-- Frozen mlp.gate (x: 193..318, y: 8..74) -->
      <rect x="193" y="8" width="125" height="66" rx="8" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.4"/>
      <rect x="199" y="13" width="113" height="16" rx="4" fill="#F0FDFA" stroke="#99F6E4" stroke-width="0.85"/>
      <text x="255.5" y="24" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.9" font-weight="830" fill="#0F766E" text-anchor="middle">Frozen mlp.gate</text>
      {''.join(gate_bars)}
      <text x="255.5" y="67" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="780" fill="#1E293B" text-anchor="middle">S<tspan dy="1.8" font-size="6.4">0</tspan><tspan dy="-1.8"> + S</tspan><tspan dy="1.8" font-size="6.4">k</tspan><tspan dy="-1.8"> &#x2192; </tspan><tspan font-family="Times New Roman,serif" font-style="italic" font-size="11.0" font-weight="700" fill="#0F766E">q</tspan><tspan fill="#0F766E">(x)</tspan></text>

      <!-- Arrow Frozen mlp.gate -> Retrieval (down-left curve into Retrieval top) -->
      <path d="M 255.5 75 L 255.5 85 L 92 85 L 92 94" stroke="#0F766E" stroke-width="1.65" fill="none" marker-end="url(#arrTeal)"/>

      <!-- 0-Train Retrieval with Real OpenSpec Scores (x: 2..184, y: 97..228) -->
      <rect x="2" y="97" width="182" height="131" rx="9" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.4"/>
      <rect x="8" y="103" width="170" height="18" rx="4.5" fill="#CCFBF1"/>
      <text x="93" y="115.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="830" fill="#0F766E" text-anchor="middle">0-Train Retrieval (Eqs. 4b, 3)</text>

      <!-- Mini real score/cost table -->
      <text x="14" y="133" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.6" font-weight="800" fill="#64748B">Model</text>
      <g>
        <text x="106.5" y="133" font-family="Times New Roman,serif" font-style="italic" font-size="9.2" font-weight="700" fill="#64748B">p</text>
        <path d="M 107.3 126.9 L 109.4 125.0 L 111.5 126.9" stroke="#64748B" stroke-width="0.95" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        <text x="111.8" y="129.8" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="5.7" font-weight="750" fill="#64748B">(0)</text>
      </g>
      <text x="155" y="133" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.6" font-weight="800" fill="#64748B" text-anchor="middle">Cost</text>

      <!-- Winner Row 1: LFM2-24B -->
      <rect x="8" y="138" width="170" height="20" rx="4.5" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.15"/>
      <text x="14" y="151" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="830" fill="#0F766E">&#x2605; LFM2-24B (m<tspan dy="1.5" font-size="6.0">1</tspan><tspan dy="-1.5">)</tspan></text>
      <text x="112" y="151" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.3" font-weight="820" fill="#0F172A" text-anchor="middle">0.90</text>
      <text x="155" y="151" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.3" font-weight="820" fill="#0F766E" text-anchor="middle">1.0&#x00D7;</text>

      <!-- Row 2: GLM-4.7 -->
      <text x="14" y="171" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="700" fill="#334155">GLM-4.7-Flash</text>
      <text x="112" y="171" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="700" fill="#334155" text-anchor="middle">0.82</text>
      <text x="155" y="171" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="700" fill="#334155" text-anchor="middle">1.4&#x00D7;</text>

      <!-- Row 3: Gemma-27B -->
      <text x="14" y="187" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="650" fill="#64748B">Gemma-3-27B</text>
      <text x="112" y="187" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="650" fill="#64748B" text-anchor="middle">0.96</text>
      <text x="155" y="187" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="700" fill="#B4533C" text-anchor="middle">18&#x00D7;</text>

      <!-- Call m1 real wrong answer -->
      <rect x="8" y="196" width="170" height="26" rx="5.5" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.05"/>
      <text x="93" y="212.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="780" fill="#991B1B" text-anchor="middle">y<tspan dy="1.8" font-size="6.2">m1</tspan><tspan dy="-1.8">: "...buy 1 pack &#x2192; </tspan><tspan font-weight="850">$3</tspan>" &#x2717;</text>

      <!-- Connector: Retrieval -> Skip check -->
      <path d="M 185 162 L 195 162" stroke="#0F766E" stroke-width="1.65" fill="none" marker-end="url(#arrTeal)"/>

      <!-- Skip check pill (x: 198..314, y: 143..181) -->
      <rect x="198" y="143" width="116" height="38" rx="18" fill="#FFFFFF" stroke="#334155" stroke-width="1.35"/>
      <g transform="translate(3.5, 0)">
        <text x="228.5" y="159.5" font-family="Times New Roman,serif" font-style="italic" font-size="9.8" font-weight="700" fill="#0F172A">p</text>
        <path d="M 229.3 153.1 L 231.5 151.1 L 233.7 153.1" stroke="#0F172A" stroke-width="1.0" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        <text x="234.0" y="155.8" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="5.6" font-weight="800" fill="#0F172A">(0)</text>
        <text x="233.8" y="162.2" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="5.6" font-weight="800" fill="#0F172A">m1</text>
        <text x="244.5" y="159.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="820" fill="#0F172A">&#x2265; &#x03C4;<tspan dy="1.8" font-size="6.0">skip</tspan><tspan dy="-1.8"> ?</tspan></text>
      </g>
      <text x="256" y="173.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.0" font-weight="750" fill="#B4533C" text-anchor="middle">0.90 &lt; &#x03C4;<tspan dy="1.5" font-size="5.8">skip</tspan></text>

      <!-- UP Branch: Yes (dimmed optional shortcut) -->
      <path d="M 256 142 L 256 123" stroke="#86EFAC" stroke-width="1.5" fill="none" marker-end="url(#arrGreenLight)"/>
      <text x="272" y="135.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="750" fill="#16A34A" text-anchor="middle">Yes</text>
      <rect x="204" y="95" width="104" height="26" rx="6.5" fill="#F0FDF4" stroke="#86EFAC" stroke-width="1.15" stroke-dasharray="3 2"/>
      <text x="256" y="111.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="750" fill="#15803D" text-anchor="middle">&#x2713; Skip &amp; Return</text>

      <!-- DOWN Branch: No -> Verify y_m1 -->
      <path d="M 256 182 L 256 198" stroke="#1D4E89" stroke-width="1.75" fill="none" marker-end="url(#arrNavy)"/>
      <text x="271" y="193" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.0" font-weight="820" fill="#1D4E89" text-anchor="middle">No</text>
      <rect x="198" y="201" width="104" height="27" rx="6.5" fill="#EFF6FF" stroke="#1D4E89" stroke-width="1.35"/>
      <text x="250" y="218" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="830" fill="#1D4E89" text-anchor="middle">Verify y<tspan dy="1.8" font-size="6.4">m1</tspan><tspan dy="-1.8"> ("$3")</tspan></text>

      <!-- Clean exit arrow to Panel (b) -->
      <path d="M 303 214.5 L 320 214.5" stroke="#1D4E89" stroke-width="1.85" fill="none" marker-end="url(#arrNavy)"/>
    </svg>
    """


def build_panel_b_svg(logo_zhipu: str) -> str:
    """Steps 2 & 3: Concrete Verification & Escalation Trace (492 x 232)."""
    W, H = 492, 232

    # Deep layer bars inside Block 1
    l_bars = []
    for i in range(8):
        lx = 13 + i * 9.0
        if i < 2:
            col, op = "#CBD5E1", "0.60"
        elif 5 <= i <= 6:
            col, op = "#0F766E", "0.95"
        else:
            col, op = "#2E6F95", "0.65"
        l_bars.append(
            f'<rect x="{lx:.1f}" y="144" width="6.6" height="24" rx="1.6" fill="{col}" fill-opacity="{op}"/>'
        )

    return f"""
    <svg width="100%" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="display:block;">
      <!-- ================= TOP FEEDBACK LOOP (Hop 2 GLM-4.7 "$12" -> 1. Prefill) ================= -->
      <path d="M 480 100 L 488 100 L 488 10 L 50 10 L 50 20" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="4 2.2" fill="none" marker-end="url(#arrTeal)"/>
      <rect x="172" y="2" width="188" height="16" rx="8" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="0.95"/>
      <text x="266" y="13" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="820" fill="#0F766E" text-anchor="middle">&#x21BA; Hop 2: Verify GLM-4.7 ("4 packs &#x2192; $12")</text>

      <!-- ================= BLOCK 1: 0-Decode Prefill (x: 2..98, y: 23..228) ================= -->
      <rect x="2" y="23" width="96" height="205" rx="9" fill="#FFFFFF" stroke="#2E6F95" stroke-width="1.35"/>
      <rect x="8" y="29" width="84" height="18" rx="4.5" fill="#EFF6FF"/>
      <text x="50" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.2" font-weight="830" fill="#1D4E89" text-anchor="middle">1. Prefill</text>

      <!-- Two concrete inputs -->
      <rect x="8" y="53" width="84" height="26" rx="5.5" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.05"/>
      <text x="50" y="64" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.5" font-weight="800" fill="#991B1B" text-anchor="middle">Hop 1 (LFM2)</text>
      <text x="50" y="75" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="780" fill="#7F1D1D" text-anchor="middle">(x, "$3") &#x2717;</text>

      <rect x="8" y="84" width="84" height="26" rx="5.5" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.05"/>
      <text x="50" y="95" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.5" font-weight="800" fill="#0F766E" text-anchor="middle">Hop 2 (GLM-4.7)</text>
      <text x="50" y="106" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="780" fill="#134E4A" text-anchor="middle">(x, "$12") &#x2713;</text>

      <path d="M 50 111 L 50 121" stroke="#2E6F95" stroke-width="1.5" fill="none" marker-end="url(#arrNavy)"/>

      <!-- Frozen MoE deep bands -->
      <rect x="8" y="124" width="84" height="68" rx="7" fill="#FAFBFD" stroke="#0F766E" stroke-width="1.15"/>
      <text x="50" y="136.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="820" fill="#0F766E" text-anchor="middle">Deep layers</text>
      <line x1="31" y1="141" x2="31" y2="170" stroke="#D97706" stroke-width="1.1" stroke-dasharray="2.5 2"/>
      {''.join(l_bars)}
      <text x="50" y="182" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.3" font-weight="750" fill="#1D4E89" text-anchor="middle">body + ending</text>

      <text x="50" y="212" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="820" fill="#0F766E" text-anchor="middle">0-decode pass</text>

      <!-- Arrow 1 -> 2 -->
      <path d="M 99 126 L 109 126" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 2: Debias (Eq. 5) (x: 112..212, y: 23..228) ================= -->
      <rect x="112" y="23" width="100" height="205" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.35"/>
      <rect x="118" y="29" width="88" height="18" rx="4.5" fill="#CCFBF1"/>
      <text x="162" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="830" fill="#0F766E" text-anchor="middle">2. Debias (Eq. 5)</text>

      <!-- Center + ZCA scatter graphic -->
      <rect x="118" y="54" width="88" height="122" rx="7" fill="#F0FDFA" stroke="#5EEAD4" stroke-width="1.05"/>
      <text x="162" y="70" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.9" font-weight="820" fill="#134E4A" text-anchor="middle">Center + ZCA</text>
      <!-- Raw cluster left -->
      <circle cx="129" cy="100" r="3.6" fill="#C85A53"/>
      <circle cx="136" cy="107" r="3.6" fill="#C85A53"/>
      <circle cx="130" cy="131" r="3.6" fill="#2E6F95"/>
      <circle cx="137" cy="137" r="3.6" fill="#2E6F95"/>
      <text x="133" y="160" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="750" fill="#64748B" text-anchor="middle">Raw</text>
      <!-- Arrow -->
      <path d="M 146 118 L 166 118" stroke="#D97706" stroke-width="1.65" fill="none" marker-end="url(#arrAmber)"/>
      <text x="156" y="109" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="820" fill="#B45309" text-anchor="middle">&#x2212;z&#x0304;<tspan dy="1.5" font-size="6.0">m</tspan></text>
      <!-- Whitened cluster right -->
      <line x1="171" y1="118" x2="201" y2="118" stroke="#94A3B8" stroke-width="0.9"/>
      <line x1="186" y1="96" x2="186" y2="140" stroke="#94A3B8" stroke-width="0.9"/>
      <circle cx="180" cy="107" r="3.6" fill="#C85A53"/>
      <circle cx="191" cy="110" r="3.6" fill="#2E6F95"/>
      <circle cx="187" cy="103" r="3.6" fill="#0F766E"/>
      <circle cx="181" cy="131" r="3.2" fill="#94A3B8"/>
      <text x="186" y="160" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.4" font-weight="820" fill="#0F766E" text-anchor="middle">Clean</text>

      <!-- Output pill -->
      <rect x="120" y="188" width="84" height="28" rx="6" fill="#0F766E"/>
      <text x="162" y="206" font-family="Times New Roman,serif" font-style="italic" font-size="11.4" font-weight="700" fill="#FFFFFF" text-anchor="middle">z&#x0303;(x, y<tspan dy="2.0" font-size="7.2" font-style="normal">m</tspan><tspan dy="-2.0">)</tspan></text>

      <!-- Arrow 2 -> 3 -->
      <path d="M 213 126 L 223 126" stroke="#0F766E" stroke-width="1.7" fill="none" marker-end="url(#arrTeal)"/>

      <!-- ================= BLOCK 3: Verify (Eq. 6) with BOTH concrete stars (x: 226..356, y: 23..228) ================= -->
      <rect x="226" y="23" width="130" height="205" rx="9" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.45"/>
      <rect x="232" y="29" width="118" height="18" rx="4.5" fill="#CCFBF1"/>
      <text x="291" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="830" fill="#0F766E" text-anchor="middle">3. Verify (Eq. 6)</text>

      <!-- Concrete 2D Bank Manifold: GLM "$12" inside Correct, LFM2 "$3" near Wrong -->
      <rect x="232" y="53" width="118" height="90" rx="7" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="1.05"/>
      <text x="291" y="66" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="820" fill="#334155" text-anchor="middle">0-HP Bank Similarity</text>

      <!-- Correct cluster -->
      <ellipse cx="263" cy="92" rx="23" ry="15.5" fill="#CCFBF1" fill-opacity="0.72" stroke="#0F766E" stroke-width="1.1" stroke-dasharray="3 2"/>
      <circle cx="250" cy="88" r="3.1" fill="#0F766E"/>
      <circle cx="260" cy="83" r="3.1" fill="#16A34A"/>
      <circle cx="256" cy="99" r="3.1" fill="#0F766E"/>
      <text x="262" y="136.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="820" fill="#0F766E" text-anchor="middle">Correct</text>

      <!-- Wrong scatter -->
      <g stroke="#C85A53" stroke-width="1.6" stroke-linecap="round">
        <path d="M 318 78 L 324 84 M 324 78 L 318 84"/>
        <path d="M 333 93 L 339 99 M 339 93 L 333 99"/>
        <path d="M 322 106 L 328 112 M 328 106 L 322 112"/>
      </g>
      <text x="325" y="136.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.1" font-weight="820" fill="#B4533C" text-anchor="middle">Wrong</text>

      <!-- Teal star: GLM "$12" inside Correct cluster -->
      <polygon points="274,85 276.1,90.0 281.5,90.5 277.3,93.9 278.6,99.0 274,96.1 269.4,99.0 270.7,93.9 266.5,90.5 271.9,90.0" fill="#0F766E" stroke="#FFFFFF" stroke-width="0.7"/>
      <text x="274" y="119.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.5" font-weight="830" fill="#0F766E" text-anchor="middle">"$12"</text>

      <!-- Coral star: LFM2 "$3" near Wrong scatter -->
      <polygon points="309,91 311.1,96.0 316.5,96.5 312.3,99.9 313.6,105.0 309,102.1 304.4,105.0 305.7,99.9 301.5,96.5 306.9,96.0" fill="#D95F02" stroke="#FFFFFF" stroke-width="0.7"/>
      <text x="309" y="119.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.5" font-weight="830" fill="#B4533C" text-anchor="middle">"$3"</text>

      <!-- Real OOF Score Pills -->
      <rect x="234" y="151" width="114" height="30" rx="6" fill="#FEF2F2" stroke="#F87171" stroke-width="1.15"/>
      <text x="291" y="164" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="800" fill="#991B1B" text-anchor="middle">Hop 1: LFM2 ("$3")</text>
      <text x="291" y="176.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="850" fill="#B91C1C" text-anchor="middle">P<tspan dy="1.6" font-size="6.4">m1</tspan><tspan dy="-1.6"> = 0.66  (&lt; &#x03B8;</tspan><tspan dy="1.6" font-size="6.4">1</tspan><tspan dy="-1.6">)</tspan></text>

      <rect x="234" y="188" width="114" height="30" rx="6" fill="#0F766E"/>
      <text x="291" y="201" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="760" fill="#CCFBF1" text-anchor="middle">Hop 2: GLM-4.7 ("$12")</text>
      <text x="291" y="213.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.8" font-weight="850" fill="#FFFFFF" text-anchor="middle">P<tspan dy="1.6" font-size="6.4">m2*</tspan><tspan dy="-1.6"> = 0.91  (&#x2265; &#x03B8;</tspan><tspan dy="1.6" font-size="6.4">2</tspan><tspan dy="-1.6">)</tspan></text>

      <!-- Arrow 3 -> 4 -->
      <path d="M 357 126 L 367 126" stroke="#1D4E89" stroke-width="1.7" fill="none" marker-end="url(#arrNavy)"/>

      <!-- ================= BLOCK 4: Concrete 3-Hop Cascade Trace (x: 370..483, y: 23..228) ================= -->
      <rect x="370" y="23" width="113" height="205" rx="9" fill="#FFFFFF" stroke="#1D4E89" stroke-width="1.35"/>
      <rect x="376" y="29" width="101" height="18" rx="4.5" fill="#DBEAFE"/>
      <text x="426.5" y="41.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="9.0" font-weight="830" fill="#1D4E89" text-anchor="middle">4. Cascade (Eq. 7)</text>

      <!-- Hop 1: Low score -> Escalate to GLM-4.7 -->
      <rect x="376" y="54" width="101" height="72" rx="7" fill="#EFF6FF" stroke="#1D4E89" stroke-width="1.3"/>
      <text x="426.5" y="68" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.2" font-weight="830" fill="#B91C1C" text-anchor="middle">Hop 1: 0.66 &lt; &#x03B8;<tspan dy="1.5" font-size="6.0">1</tspan></text>
      <text x="426.5" y="82.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="830" fill="#1D4E89" text-anchor="middle">&#x2191; Escalate (Eq. 7)</text>
      <image href="{logo_zhipu}" x="383" y="90" width="13" height="13"/>
      <text x="434" y="100" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.5" font-weight="820" fill="#0F172A" text-anchor="middle">m<tspan dy="1.6" font-size="6.2">2</tspan><tspan dy="-3.2" font-size="6.2">*</tspan><tspan dy="1.6">: GLM-4.7</tspan></text>
      <text x="426.5" y="117" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.8" font-weight="750" fill="#0F766E" text-anchor="middle">"4 packs &#x2192; $12"</text>

      <!-- Downward progression arrow (after Hop 2 returns 0.91) -->
      <path d="M 426.5 127 L 426.5 144" stroke="#16A34A" stroke-width="1.65" fill="none" marker-end="url(#arrGreen)"/>
      <text x="454" y="138" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.6" font-weight="800" fill="#15803D" text-anchor="middle">0.91 &#x2265; &#x03B8;<tspan dy="1.4" font-size="5.6">2</tspan></text>

      <!-- Hop 2: High score -> Stop & Return $12 -->
      <rect x="376" y="147" width="101" height="72" rx="7" fill="#ECFDF5" stroke="#16A34A" stroke-width="1.35"/>
      <rect x="382" y="154" width="89" height="20" rx="4.5" fill="#16A34A"/>
      <text x="426.5" y="167.5" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="8.6" font-weight="830" fill="#FFFFFF" text-anchor="middle">&#x2713; Stop &amp; Return</text>
      <text x="426.5" y="191" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="11.0" font-weight="850" fill="#14532D" text-anchor="middle">"$12" (GLM-4.7)</text>
      <text x="426.5" y="209" font-family="-apple-system,Helvetica Neue,sans-serif" font-size="7.6" font-weight="750" fill="#15803D" text-anchor="middle">Skips 18&#x00D7; Gemma-27B</text>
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
    logo_zhipu = b64_svg(LOGO_DIR / "zhipu-color.svg")

    svg_a = build_panel_a_svg()
    svg_b = build_panel_b_svg(logo_zhipu)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 860px 346px; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 860px; height: 346px; background: #FFFFFF;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", "Inter", Arial, sans-serif;
    color: #0F172A; overflow: hidden; position: relative;
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }}
  .math {{ font-family: "Times New Roman", "STIXGeneral", Georgia, serif; font-style: italic; }}
  .cal {{ font-family: "STIXGeneral", "Apple Chancery", "Times New Roman", serif; font-style: normal; font-weight: 700; }}
  .wrap {{
    width: 860px; height: 346px; padding: 4px 5px;
    display: flex; flex-direction: column; gap: 15px;
  }}
  .top-grid {{
    display: grid; grid-template-columns: 340px 1fr; gap: 8px;
    flex: 1; min-height: 0;
  }}
  .panel {{
    border-radius: 10px; padding: 6px 8px 6px 8px;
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
  .ptitle {{ font-size: 12.0px; font-weight: 840; color: #0F172A; line-height: 1.15; }}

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
  .bank-title {{ font-size: 10.6px; font-weight: 800; color: #0F172A; white-space: nowrap; }}
  .bank-right {{ display: flex; align-items: center; gap: 7px; flex-shrink: 0; }}
  .logo-strip {{
    display: inline-flex; align-items: center; gap: 4.5px;
    background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 99px;
    padding: 3px 9px; font-size: 8.9px; font-weight: 760; color: #334155; white-space: nowrap;
  }}
  .logo-strip img {{ width: 12px; height: 12px; display: block; }}
</style>
</head>
<body>
<svg style="position:absolute;inset:0;width:860px;height:346px;pointer-events:none;z-index:20;" viewBox="0 0 860 346" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#D97706"/></marker>
    <marker id="arrTeal"  viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#0F766E"/></marker>
    <marker id="arrNavy"  viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#1D4E89"/></marker>
    <marker id="arrSlate" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#64748B"/></marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#16A34A"/></marker>
    <marker id="arrGreenLight" viewBox="0 0 10 10" refX="7.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto"><path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#4ADE80"/></marker>
  </defs>
  <!-- External upward dashed arrows OUTSIDE both boxes in the gutter (y=305 -> y=292) -->
  <path d="M 107 306 L 107 293" stroke="#0F766E" stroke-width="1.8" stroke-dasharray="3.2 2" fill="none" marker-end="url(#arrTeal)"/>
  <path d="M 652 306 L 652 293" stroke="#0F766E" stroke-width="1.8" stroke-dasharray="3.2 2" fill="none" marker-end="url(#arrTeal)"/>
</svg>

<div class="wrap">
  <div class="top-grid">
    <div class="panel panel-a">
      <div class="phdr">
        <div class="phdr-l">
          <span class="pbadge" style="background:#D97706;">(a)</span>
          <div class="ptitle">Step 1: Query Retrieval &amp; Initial Call</div>
        </div>
        <img src="{ic_gate}" style="height:22px;width:auto;flex-shrink:0;" alt="MoE Gate"/>
      </div>
      {svg_a}
    </div>

    <div class="panel panel-b">
      <div class="phdr">
        <div class="phdr-l">
          <span class="pbadge" style="background:#1D4E89;">(b)</span>
          <div class="ptitle">Steps 2 &amp; 3: Verification &amp; Cascade</div>
          <span style="white-space:nowrap;color:#1D4E89;font-size:11px;font-weight:750;border:1px solid #93B8DE;background:white;border-radius:4px;padding:2px 5px;">Illustrative scores</span>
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
    print(f"Rendered concrete-example 860x342 Figure 2: {pp}")


if __name__ == "__main__":
    main()
