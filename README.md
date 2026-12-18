# Light Box Learning

> *"Transparency isn't something you bolt onto an AI after it's trained—it is a property of the environment you raise it in."*  
> — **N.K. Williams**

**Light Box Learning** is a developmental curriculum framework and reference benchmark for embodied AI. Instead of initializing agents inside an un-gated, high-dimensional "Black Box" (simultaneously exposing uncalibrated networks to raw visual pixels, floor friction, and full 1.0g gravity), this protocol stages environmental complexity sequentially—unlocking sensory modalities and annealing gravity (0.0g -> 1.0g) strictly when internal forward-model prediction error stabilizes.

## Core Architecture (3-Phase Protocol)

| Phase | Sensory Gate | Gravity | Developmental Objective |
| :--- | :--- | :--- | :--- |
| **Phase 1: Dark Box** | Off (`[1, 0, 0]`) | `0.0g` | Isolates internal proprioceptive body mapping without visual distraction or fall penalties. |
| **Phase 2a: Light Box** | On (`[1, 1, 1]`) | `0.0g` | Introduces a single directional light source and target object to learn spatial boundaries and Newtonian inertia. |
| **Phase 2b: Floor Transition** | On (`[1, 1, 1]`) | `0.2g -> 1.0g` | Smoothly anneals gravity onto a high-friction surface, isolating inverse motor control errors ("crawling backward" ground reaction forces). |

## Quick Start

```bash
pip install -r requirements.txt
python light_box_benchmark.py
```

Optional CLI flags:
```bash
python light_box_benchmark.py --seeds 10 --steps 800 --tau 0.008
```

Running `light_box_benchmark.py` evaluates the **Light Box Staged Learner** against an un-gated **Black Box Baseline** across 5 random seeds and saves `lightbox_results.png` in the same folder:
* **45.3% lower final 1.0g forward-dynamics MSE** (`0.002322` vs. `0.004245`).
* **97.2% lower kinematic drift under blind visual ablation** (`0.003710` vs. `0.131099`).

## Repository Contents
* `light_box_benchmark.py` — Self-contained reference implementation (`LightBoxEnv`, `CuriousForwardLearner`, `run_benchmark()`) and Matplotlib plot generator.
* `Light_Box_Learning_Research_Paper.pdf` — Full conceptual architecture preprint with formal equations, literature grounding, and empirical results.
* `requirements.txt` — Minimal Python dependencies (`numpy`, `matplotlib`).
* `LICENSE` — MIT Open-Source License (`Copyright (c) 2026 N.K. Williams`).

## Citation
```bibtex
@misc{williams2026lightbox,
  author       = {Williams, N. K.},
  title        = {From Black Box to Light Box: A Developmental Curriculum for Transparent Embodied Intelligence},
  year         = {2026},
  howpublished = {Preprint and Reference Implementation}
}
```
