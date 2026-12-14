#!/usr/bin/env python3
"""Regenerate paper figures directly from the verified JSON files in `results/`.

Outputs publication-ready PDFs and PNG previews into `figures_out/`:
  - fig_exp2_pareto.pdf           (Figure 5: Cost-score frontiers)
  - fig_exp3_lomo_controls.pdf    (Figure 6: Zero-label LOMO, same-forward controls, live verification latency)
  - fig_app_multihop_occam.pdf    (Figure 7: Asymmetric multi-hop scaling T=1->4 & verifier families)
  - fig_exp_scaling.pdf           (Figure 8: Active-parameter scaling law)
  - fig1_teaser_page1.pdf         (Figure 1: Paradigm teaser; requires cairosvg)
  - fig2_moer_framework.pdf       (Figure 2: MoER architecture; requires cairosvg)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = ROOT / "experiments/plotting"

SCRIPTS = [
    ("Figures 5 & 6 (Pareto frontiers, LOMO, Controls, Latency)", PLOT_DIR / "plot_sec5_experiments.py"),
    ("Figure 7 (Multi-hop scaling & verifier families)", PLOT_DIR / "plot_fig_app_occam_multihop.py"),
    ("Figure 8 (Backbone active-parameter scaling law)", PLOT_DIR / "plot_model_scaling.py"),
]

OPTIONAL_SVG_SCRIPTS = [
    ("Figure 1 (Teaser diagram)", PLOT_DIR / "render_fig1_teaser_page1.py"),
    ("Figure 2 (Architecture diagram)", PLOT_DIR / "render_fig2_moer_framework_v2.py"),
]


def main() -> None:
    out_dir = ROOT / "figures_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    for title, script in SCRIPTS:
        print(f"-> Generating {title} via {script.name}...")
        subprocess.run([sys.executable, str(script)], check=True, cwd=str(ROOT))

    try:
        import cairosvg  # noqa: F401
        for title, script in OPTIONAL_SVG_SCRIPTS:
            print(f"-> Rendering {title} via {script.name}...")
            subprocess.run([sys.executable, str(script)], check=True, cwd=str(ROOT))
    except ImportError:
        print("Note: Skipping SVG vector diagrams (install `cairosvg` to re-render Figs. 1-2).")

    print(f"\nDone! Generated figures are in: {out_dir}")


if __name__ == "__main__":
    main()
