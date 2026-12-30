<div align="center">

# Quantifying Experience in AI Agents

**An Axiomatic Framework for Valence, Epistemic Gain, and Competence Shift**

**Sagar Kulkarni** · Independent Researcher · December 2026

[![Categories](https://img.shields.io/badge/arXiv-cs.AI%20%7C%20cs.LG-b31b1b.svg)](#citation)
[![Code License](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Paper License](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](#reproduce-results)
<!-- Uncomment after minting via Zenodo / uploading to arXiv:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![arXiv](https://img.shields.io/badge/arXiv-2612.XXXXX-b31b1b.svg)](https://arxiv.org/abs/2612.XXXXX)
-->

[Read the Paper (PDF)](paper/main.pdf) · [LaTeX Source](paper/main.tex) · [Core Equations](#core-formulation) · [Benchmark Results](#benchmark-results) · [Reproduce](#reproduce-results) · [Cite](#citation)

</div>

---

## TL;DR

Reinforcement learning rests on exact mathematical primitives for behaviour (policy, $\pi$) and preference (reward, $R$), yet no equivalent primitive exists for **experience**. Deployed LLM agents still treat passive interaction logs as "experience"—frequently paying a **Memory Tax** that degrades performance below plain retrieval.

This repository contains the paper, LaTeX source, figures, and zero-oracle simulation suite formalising agentic experience as an **affine-reward-invariant state transition** $\mathbf{E}(\tau_t; Z_t) = (V_t, I_t, K_t)$, paired with a **two-phase online gate** (*ex-ante* provisional admission + *ex-post* causal audit) and unshielded negative-$X$ pruning across multi-clock memory.

<p align="center">
  <img src="figures/fig0_architecture.png" alt="Passive Context Logging vs. Two-Phase Closed-Loop Experiential Architecture" width="100%" />
</p>

---

## Core Formulation

Rather than scoring raw trajectory logs $\tau_t$, we evaluate the **effective internal state transition** $Z_t \to Z_{t+1}$, where $b_t(\cdot) := P(\cdot \mid \mathcal{M}_t, \theta_t)$ and $\pi_t(\cdot \mid s) := \pi(\cdot \mid s; \mathcal{M}_t, \theta_t)$ treat non-parametric memory edits and parametric weight updates symmetrically.

### 1. Atomic Experience Functional

```math
V_t = \frac{A^{\pi_t}(\tau_t)}{\sigma_A + \varepsilon} - \lambda_F \Delta F_t \qquad \text{(Standardised Evaluative Valence)}
```

```math
I_t = D_{\mathrm{KL}}\left(b_{t+1} \Vert b_t\right) \cdot \tanh\left(\kappa \max(0, \Delta C_t)\right) \qquad \text{(MDL-Gated Epistemic Gain)}
```

```math
K_t = \Delta \tilde{J}_t + \lambda_E \Delta \mathcal{E}_t \qquad \text{(Causal Competence and Empowerment Shift)}
```

### 2. Actionable Experience Value (with Concave Salience)

Using a Prospect-Theoretic concave, loss-averse salience operator $\Phi(V_t) = \alpha_+ \ln(1 + \max(V_t, 0)) + \alpha_- \ln(1 + \max(-V_t, 0))$ with $\alpha_- \gt \alpha_+ \gt 0$ (tempering a $50\sigma$ outlier from 38.50× under linear scaling to 6.66×):

```math
X(\tau_t; Z_t) = \rho_t \left[ \left(1 + w_V \Phi(V_t)\right) w_I I_t + w_K \max(K_t, 0) \right] + w_K \min(K_t, 0)
```

* **Phase 1 — Ex-Ante Admission ($T = t$):** Before future utility is observed ($\hat{K}_t^{(t)} = 0$), candidates enter provisionally using a neutral learnability prior $\gamma_0 \in (0, 1)$ at $n = 1$ (enabling one-shot guardrail formation after a single catastrophe) until prequential MDL $\Delta C_t$ kicks in at $n \ge 2$.
* **Phase 2 — Ex-Post Audit ($T \gt t$):** Retrieval telemetry updates $\hat{K}_t^{(T)}$. Because $\min(\hat{K}_t^{(T)}, 0)$ **bypasses the reliability gate $\rho_t$ unattenuated**, subtle deceptive shortcuts and post-shift stale skills flip $\hat{X}_t^{(T)} \lt 0$ and trigger rollback ($a_t \leftarrow 0$).

### 3. Active Multi-Clock Retained Experience

```math
\mathcal{X}(T) = \sum_{t=1}^{T} a_t(T) \hat{X}_t^{(T)} r_t(T), \qquad r_t(T) = \min\left(1, \sum_{s \in \mathcal{R}_t(T)} (T - s + 1)^{-d(\tau_t)}\right)
```

Combining ACT-R power-law rehearsal spacing with Continuum Memory Systems separates fast episodic traces ($d_{\mathrm{epi}} \approx 0.5$) from verified slow-clock semantic rules ($d_{\mathrm{sem}} \approx 0.1$).

---

## Axiomatic Guarantees and Unifications

Definitions 2–3 are **globally continuous**, **positive-affine reward invariant** (1.38 × 10<sup>-8</sup> max drift under $R' = 1000R + 5000$), and satisfy six axioms: *Passive-Log Nullity (A1)*, *Diminishing Redundancy and Affine Invariance (A2)*, *White-Noise Immunity (A3)*, *Valence–Value Decoupling (A4)*, *Concave Risk-Averse Salience (A5)*, and *Toxic-Update Detection (A6)*.

| Restriction | Recovered Learning Primitive | Reference |
| :--- | :--- | :--- |
| $\lambda_F = 0$, binary verifiable $r \in \{0, 1\}$, $G \to \infty$ | Asymptotic GRPO standardised advantage | Mroueh (2025) |
| $\kappa \Delta C_t \to +\infty$ | Bayesian Surprise $D_{\mathrm{KL}}(b_{t+1} \Vert b_t)$ | Itti & Baldi (2006) |
| Small $\Delta C_t$ at fixed $D_{\mathrm{KL}} = 1/\kappa$ | Compression Progress $\Delta C_t$ | Schmidhuber (2010) |
| $\tilde{A}^{\pi_t} = 0$ | Active-Inference Valence $-\lambda_F \Delta F_t$ | Joffily & Coricelli (2013) |
| $w_I = 0$, $\lambda_E = 0$, $\rho_t = 1$ | Causal Cross-Task Utility $w_K \Delta \tilde{J}_t$ | Chen et al. (2026); He et al. (2026) |

---

## Benchmark Results

### Non-Circular Bayesian Contextual Decision Benchmark

*50 seeds × 400 steps · tight capacity $M_{\max} = 8$ · mid-stream regime shift at $t = 200$ · trap penalty -8.0 · **zero oracle signals*** (all $D_{\mathrm{KL}}$, $\Delta F_t$, leave-one-out prequential MDL $\Delta C_t$, and $\hat{K}_t^{(T)}$ computed strictly from conjugate Dirichlet posteriors and retrieval telemetry).

| Memory Controller | True Return | Post-Shift | Net Memory Value | Struct. Acc. | Trap Safe | Contamination | $p$ vs. Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Memory (Stateless) | -89.2 ± 42.6 | -46.3 | +0.0 | 30.3% | 76.9% | 0.0% | 1.8 × 10<sup>-15</sup> |
| FIFO Context Log | -48.8 ± 37.6 | -25.0 | +40.5 | 40.0% | 80.6% | 68.0% | 3.6 × 10<sup>-15</sup> |
| PER Priority ($\lvert \delta \rvert$) | +8.7 ± 23.5 | +18.5 | +98.0 | 31.0% | 91.6% | 38.8% | 2.5 × 10<sup>-2</sup> |
| Bayesian Surprise ($D_{\mathrm{KL}}$) | -77.8 ± 38.6 | -45.5 | +11.4 | 32.2% | 78.1% | 87.5% | 1.8 × 10<sup>-15</sup> |
| Naive Valence ($V \gt 0$) | -83.3 ± 44.3 | -46.1 | +6.0 | 34.1% | 76.9% | 98.8% | 1.8 × 10<sup>-15</sup> |
| Ours w/o Comp. Gate | -2.4 ± 26.3 | +4.4 | +86.9 | 40.8% | 87.4% | 47.0% | 1.8 × 10<sup>-6</sup> |
| Ours w/o Reliab. Gate | +13.8 ± 26.0 | +16.1 | +103.0 | 44.9% | 88.8% | 27.1% | 0.23 |
| Ours w/o Salience Asym. | +15.8 ± 26.1 | +15.5 | +105.1 | 50.1% | 87.9% | 24.7% | 0.87 |
| Ours w/o Phase-2 Audit | +1.6 ± 28.0 | +7.6 | +90.9 | 35.7% | 89.3% | 47.0% | 4.0 × 10<sup>-6</sup> |
| **Ours (Full Two-Phase $X_t$)** | **+15.7 ± 28.1** | **+16.6** | **+104.9** | **47.0%** | **88.7%** | **25.2%** | — |

<p align="center">
  <img src="figures/fig2_benchmark.png" alt="Non-Circular Bayesian Benchmark Results" width="100%" />
</p>

**Key Takeaways:**
* **Two load-bearing mechanisms:** Removing either the prequential MDL compression gate (p = 1.8 × 10<sup>-6</sup>) or Phase-2 causal auditing (p = 4.0 × 10<sup>-6</sup>) nearly doubles buffer contamination (47.0% vs. 25.2%) and sharply hurts post-shift recovery.
* **Safety–efficiency Pareto frontier:** Symmetric salience ($\alpha_- = \alpha_+$) ties total return at trap -8.0 with higher routine skill accuracy (50.1% vs. 47.0%). Raising trap severity to -20.0 shifts the frontier in favour of loss aversion (**-83.0 vs. -93.3**, +10.3 return gain, 89.4% vs. 88.3% trap safety, p = 0.059).
* **Monte Carlo and Multi-Clock checks:** Core invariants hold across **100.0%** of 2,000 random valid hyperparameter draws. Over 50 interactions, an edge-of-competence curriculum retains **34.10** consolidated units vs. **0.90** for routine repetition (**37.8×** ratio); periodic rehearsal lifts episodic retention from 11.38 to 28.17.

<details>
<summary><b>View Additional Figures (Boundary Audit and Multi-Clock Retention / GRPO Frontier)</b></summary>
<br />
<p align="center">
  <img src="figures/fig1_scenarios.png" alt="Single-Event Boundary Audit across 9 Scenarios" width="100%" />
  <br /><br />
  <img src="figures/fig3_multiclock_grpo.png" alt="Multi-Clock Retention and GRPO Advantage Frontier" width="100%" />
</p>
</details>

---

## Reproduce Results

```bash
git clone [https://github.com/sagarkulkarni63/quantifying-agent-experience.git](https://github.com/sagarkulkarni63/quantifying-agent-experience.git)
cd quantifying-agent-experience
pip install numpy pandas scipy matplotlib
python src/simulate.py
```

This prints the affine-invariance check, 50σ outlier check, 2,000-trial Monte Carlo audit, both benchmark tables (-8.0 and -20.0 traps), and multi-clock retention numbers, and regenerates all four 300-DPI figures in `figures/`.

To compile the paper locally with TeX Live (or upload the repo directly to [Overleaf](https://www.overleaf.com)):

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Repository Structure

```text
quantifying-agent-experience/
├── paper/
│   ├── main.tex                  # arXiv-ready LaTeX manuscript
│   ├── references.bib            # 37 verified BibTeX entries (1-to-1 matched)
│   └── main.pdf                  # Compiled preprint PDF
├── figures/
│   ├── fig0_architecture.png     # Passive logging vs. two-phase architecture
│   ├── fig1_scenarios.png        # 9-scenario axiomatic boundary audit
│   ├── fig2_benchmark.png        # Non-circular Bayesian benchmark (10 controllers)
│   └── fig3_multiclock_grpo.png  # Multi-clock retention & GRPO frontier
├── src/
│   └── simulate.py               # Zero-oracle simulation & figure generator
├── build_release.py              # Linter, PDF builder, and release zipper
├── CITATION.cff                  # GitHub citation metadata
├── LICENSE                       # Dual MIT (code) / CC-BY-4.0 (paper)
└── README.md
```

---

## Scope and Limitations

This work is a **formal axiomatic framework and controlled empirical validation**. While the Bayesian benchmark is strictly non-circular and uses zero oracle signals, it operates in a 4-action tabular environment rather than a live LLM agent harness. Evaluating proxy-estimated $\hat{X}_t^{(T)}$ on end-to-end benchmarks (e.g., ALFWorld, WebArena-Lite, SWE-Bench, and Lean theorem proving) is left as the primary direction for future empirical work.

---

## Citation

If you find this framework useful in your research or agent architecture, please cite it using GitHub's **"Cite this repository"** button or:

```bibtex
@misc{kulkarni2026quantifying,
  title  = {Quantifying Experience in {AI} Agents: An Axiomatic Framework for Valence, Epistemic Gain, and Competence Shift},
  author = {Kulkarni, Sagar},
  year   = {2026},
  month  = dec,
  note   = {Preprint. Code and manuscript available at \url{[https://github.com/sagarkulkarni63/quantifying-agent-experience](https://github.com/sagarkulkarni63/quantifying-agent-experience)}}
}
```

---

## License

* **Code (`src/`, `build_release.py`):** [MIT License](LICENSE)
* **Manuscript & Figures (`paper/`, `figures/`):** [CC BY 4.0](LICENSE)

---

## Acknowledgments and AI Disclosure

The author acknowledges the use of **Gemini 4 Neon** for assistance with cross-disciplinary literature synthesis, axiomatic stress-testing, simulation scripting, and LaTeX formatting. All mathematical formulations, proofs, citations, and analytical results were reviewed and verified by the author, who assumes full responsibility for the final content.