# MAE-263F Final Project: Unified Inverse Contact Sensing for Soft Slender Structures Under Nonlinear Deformation

**Author:** Brian Ye  
**Course:** MAE-263F — Mechanics of Flexible Structures & Soft Robots (Fall 2026, UCLA)

---

## Reports & Presentation

- **Proposal:** [proposal/Proposal.pdf](proposal/Proposal.pdf)
- **Midterm Report:** [midterm_report/MidtermReport_2026.pdf](midterm_report/MidtermReport_2026.pdf)
- **Final Report:** [final_report/FinalReport.pdf](final_report/FinalReport.pdf)
- **Presentation Slides:** [final_report/Presentation.pdf](final_report/Presentation.pdf)

---

## Project Overview

This project investigates physics-based inverse contact force sensing on a clamped planar silicone arch observed by sparse camera markers ($M = 33$ dots). Because elastic bending acts as a fourth-order spatial low-pass filter, deformed shape alone constrains net force and center of pressure (CoP) but cannot distinguish sharp rigid contacts from distributed soft patches below the physical resolution floor ($h_{\mathrm{model}} \approx 2.5\text{--}3.2\,$mm).

We present a unified, $O(N)$ banded coupled SQP/ADMM inverse contact solver built on Discrete Elastic Rods (DER) with rotating push-only Coulomb friction cones and a single bounded contact-prior parameter $\alpha \in [0, 1]$ (blending sparse $\ell_1$ for rigid point/edge contacts and smooth $\ell_2^2$ for soft distributed pads). Across 25 benchtop recordings (487 static loading holds) and an independent 6,360-DOF 2D continuum plane-strain Neo-Hookean FEM soft-pad benchmark, the solver achieves $7.1\%$ median force error, $0.51\,$mm CoP accuracy, $32/32$ rigid plate split detection, and $34\,$Hz warm-started single-core Python runtime.

---

## Repository Structure

```text
.
├── README.md                          # Project overview, report links, and run instructions
├── proposal/
│   └── Proposal.pdf                   # Course project proposal
├── midterm_report/
│   └── MidtermReport_2026.pdf         # Course midterm report
├── final_report/
│   ├── FinalReport.pdf                # Final report (RSS 2027 Stage 1 paper format)
│   └── Presentation.pdf               # Final project presentation slides
└── final_project_code/
    ├── requirements.txt               # Python dependencies
    ├── run_demo.py                    # Self-contained inverse contact demo (2D FEM soft pad)
    ├── mc/                            # Planar Discrete Elastic Rod (DER) mechanics core
    ├── qp_core/                       # Unified O(N) banded KKT/ADMM inverse contact solver
    ├── fem_soft_pad/                  # Independent 6,360-DOF Q9 2D Neo-Hookean FEM & data
    ├── scripts/                       # Linear baseline and 25-recording benchmark scripts
    ├── viewers/                       # Self-contained interactive 2D HTML viewers (open index.html)
    └── paper_src/                     # LaTeX source (main.tex, references.bib, vector figs)
```

---

## Interactive 2D HTML Viewers

Open `final_project_code/viewers/index.html` locally in any web browser (zero server or installation required) to interactively scrub through frames and compare recovered 2D contact forces:

- **[index.html](final_project_code/viewers/index.html)** — Viewer hub
- **[rigid_plate_split_viewer.html](final_project_code/viewers/rigid_plate_split_viewer.html)** — Real 30 mm rigid flat-plate video: free air $\to$ center touch $\to$ live 2-edge post-buckling split
- **[hardware_comparison_viewer.html](final_project_code/viewers/hardware_comparison_viewer.html)** — Real hardware comparison across single-probe, dual-probe buckling, and rigid plate trials
- **[soft_pad_viewer.html](final_project_code/viewers/soft_pad_viewer.html)** — Simulated distributed soft-pad contact recovery ($15\,\mu$m noise)
- **[hybrid_pad_pin_viewer.html](final_project_code/viewers/hybrid_pad_pin_viewer.html)** — Simulated simultaneous soft pad + rigid pin contact

---

## How to Run the Code

### 1. Environment Setup (Python 3.10+)
```bash
pip install -r final_project_code/requirements.txt
```

### 2. Run the Self-Contained Soft-Pad Inverse Demo (~5 seconds)
Evaluates Linear ($K_0$), Smooth ($\alpha = 0$), Hybrid ($\alpha \in \{0.25, 0.50, 0.75\}$), and Sparse ($\alpha = 1$) modes on noisy markers from the independent 6,360-DOF 2D continuum Neo-Hookean FEM soft-pad simulation:
```bash
python final_project_code/run_demo.py
```

### 3. Run the 2D Continuum FEM Verification Tests
Checks finite-difference derivatives, Timoshenko cantilever locking behavior at $\nu = 0.4865$, and rest-arch cross-model consistency against planar DER:
```bash
PYTHONPATH=final_project_code python final_project_code/fem_soft_pad/verify_fem2d.py
```

### 4. Re-run the Full 2D FEM Two-Body Forward Simulation (Optional)
Solves the 6,360-DOF Q9 plane-strain Neo-Hookean two-body contact problem from scratch (~2–3 minutes):
```bash
PYTHONPATH=final_project_code python final_project_code/fem_soft_pad/fem2d_soft_pad.py
```

*(Note: Hardware benchmark scripts in `final_project_code/scripts/` reproduce the 25-recording / 487-hold rigid-contact study when pointed to the raw tracked video CSV dataset.)*
