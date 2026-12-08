# Markov chain stationary vectors: twins vs MLA / SAM

Solve A x = 0 with A = I − 𝒫ᵀ. Start from a random positive vector, normalize every cycle, and stop at
‖Ax‖₁/‖Ax₀‖₁ < 1e-10. The work rule is the same strict one for all methods. For MLA and SAM it includes re-assembling the coarse operators every cycle, which their multiplicative form requires. The twins' one-time setup is not charged.

Code: `markov_problems.py`, `markov_baselines.py` (MLA and SAM implemented here), `markov_study.py`. Data: `results_markov_study.jsonl`.

Cycles/WU at three sizes (tandem3: N = 16/24/32, i.e. N³ states; others: m = 64/128/256, i.e. m² states):

| problem | trivial twin | twin F | twin FC | SAM V | MLA W |
|---|---|---|---|---|---|
| tandem, heavy traffic | 34/260, 69/541, 100/813 | 16/120, 17/130, 26/203 | 16/214, 18/249, 28/391 | 24/326, 24/328, 24/329 | 125/1094, fail, fail |
| tandem3 (3 queues) | 15/174, 26/417, 35/690 | fail, 27/327, 33/427 | 13/317, 14/385, 19/551 | fail ×3 | 101/844, 150/1274, fail |
| rotating drift | 15/169, 17/229, 24/355 | 20/167, fail, 113/1022 | 12/181, 16/250, 16/256 | fail ×3 | 81/742, 135/1209, fail |
| tandem (standard) | 79/587, fail, fail | 16/120, 30/232, 82/642 | 18/239, 45/615, 121/1674 | 24/326, fail, fail | 136/1189, fail, fail |
| lattice walk | 121/815, fail, fail | 19/125, 45/301, 128/862 | 18/247, 32/449, 73/1035 | 26/385, 28/414, 29/432 | 112/1009, fail, fail |
| planar walk | fail ×3 | 38/276, 78/577, fail | 15/180, fail, fail | 51/660, 62/850, 62/858 | fail ×3 |

Reading:
- **Directed (non-reversible) chains: tandem-heavy, tandem3, drift.** The FC twin converges at every size, with mild growth in cycles. SAM fails on tandem3 and drift, and MLA fails at the largest size everywhere. On tandem-heavy, twin F is 1.6–2.7× cheaper than SAM, though its cycles grow from 17 to 26 at m=256.
- **The trivial twin** fails or degrades on 5 of the 6 chains. The exception is drift, where it stays competitive (24/355 at m=256).
- **Diffusion-like walks (lattice, planar):** SAM wins clearly and is flat. All twins degrade, as reduction-based methods are expected to.
- **Standard tandem** (arrivals faster than service, stationary vector spanning about 11 orders of magnitude): only the twins converge at m=256, and slowly.

**Caveat:** SAM here is our implementation. The lumping step is simplified (positive coarse off-diagonals moved to the diagonal), and the restriction is smoothed so that zero column sums are kept. Its failures on directed chains must be checked against published SAM numbers before any claim is made.
