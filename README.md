# Reverse Engineering the KGW LLM Watermark

Final project for CS 4782 (Cornell, Spring 2026). Author: Henry Toll (hht26). Repo: [github.com/henrycashe26/Final_Project](https://github.com/henrycashe26/Final_Project).

Re-implementation of Kirchenbauer et al. 2023, *A Watermark for Large Language Models* ([arXiv 2301.10226](https://arxiv.org/abs/2301.10226)), plus a watermark-stealing extension from Jovanović et al. 2024 ([arXiv 2402.19361](https://arxiv.org/abs/2402.19361)) and a single follow-up cell against the v2 PRF from Kirchenbauer et al. 2024 ([arXiv 2306.04634](https://arxiv.org/abs/2306.04634)).

## 1. Introduction

KGW watermarking plants a statistical signal at generation time. At each step a hash of the previous `h` tokens partitions the vocabulary into a green set (size γ|V|) and a red set, and the LM's green-token logits get a δ bias. The detector counts green tokens in a passage and runs a one-sided z-test against the binomial null.

h=1 KGW leaks, and I wanted to measure how much. This repo reproduces the watermark, runs the Jovanović bigram stealing attack against it, and probes whether bumping the PRF context to h=2 closes the forging leak.

## 2. Chosen Result

Primary: Kirchenbauer et al. 2023 Table 2. Detection rate and PPL across δ ∈ {0,1,2,5,10}, γ ∈ {0.25, 0.5}, OPT-1.3B, C4 realnewslike.

Extension: the precision/recall structure of Jovanović et al. 2024's attack and the resulting forge/scrub success rates, at a smaller query-budget regime than the paper (N ∈ {1k, 5k, 9k} vs. their ~30k).

## 3. GitHub Contents

```
code/      KGW implementation (watermark/), attack pipeline (attacks/),
           generation + eval drivers, runpod launcher
data/      Script for fetching C4 realnewslike prompts
results/   Figures (PDF + PNG), result JSONs, attack jsonls
poster/    Poster shown at the in-class session
report/    2-page report PDF + LaTeX source
LICENSE, requirements.txt, .gitignore
```

## 4. Re-implementation Details

- Victim LM: OPT-1.3B (fp16). Perplexity oracle: OPT-2.7B. Paraphrase attack model: T5-large.
- Watermark config: γ=0.25, δ=2.0, hash key 15485863, context width h=1. The follow-up cell uses an h=2 anchored-minhash PRF (KGW v2 selfhash); my implementation backs it with a 1M-entry permutation table, which is not specified by the paper. KGW v2's recommended default is h=4 selfhash; I test h=2 as a directional probe.
- Data: C4 realnewslike validation, 50-token prompt prefix, 200-token continuation.
- Sweep: δ × γ grid, 250 prompts per cell. Paper used 500; I halved it for compute budget. About 5,500 generations total across watermarked and baseline.
- Stealer: per-prev-token bigram (prev, curr) log-ratio between watermarked and baseline corpora, Laplace-smoothed with α=0.1. Up to γ|V| = 12,568 curr-tokens per prev form that prev's stolen green list. Forge substitutes the stolen bias at sampling time. Scrub swaps stolen-green tokens with the clean LM's argmax. Scrub uses the true green list (oracle) for upper-bound numbers. This is a simplification of Jovanović's method, which uses an auxiliary LM (rather than Laplace-smoothed empirical bigrams) and variable-length context (rather than fixed h=1).
- Changes from the paper: 250 prompts per cell instead of 500, single random seed per cell, no LLaMA-7B reproduction.

## 5. Reproduction Steps

```bash
pip install -r requirements.txt

# Local smoke (OPT-125M, CPU, ~5 min). Confirms watermarked z > baseline.
python code/scripts/smoke_test.py

# Full sweep on a 24 GB GPU. ~$10 of RunPod 4090 credit.
bash code/runpod/setup.sh          # pip deps, model + dataset cache, smoke
bash code/runpod/launch_sweep.sh   # generation + eval + plots

# Stealing pipeline (runs on an A100 or H100 for the full N=9k budget).
python code/attacks/run_stealing.py --budgets 1000 5000 9000
python code/attacks/finish_stealing.py
python code/attacks/plot_stealing.py
```

Dataset is fetched on first run (see `data/fetch_c4.py`). Results land in `results/`.

## 6. Results

Reproduction. Multinomial run at γ=0.25, δ=2.0: TPR=0.956, AUROC=0.995, PPL_wm=11.93 (vs. baseline PPL=8.75). Beam-4 matches the paper's headline: TPR=0.984, FNR=0.016 against KGW v1 Table 2's FNR ≤ 1.6% at z=4. Full sweep in `results/sweep_summary.json` and `results/eval.parquet`.

Paraphrase robustness (not reproduced). T5-large filled the RunPod container disk during the sweep, the t5-small fallback returned empty fills, so I have no own numbers here. KGW v1/v2 report paraphrase survival in the ~30 to 75% range. The poster's robustness panel reports the paper's values (with an asterisk), not mine.

Stealing. With h=1 on both sides, forge peaks at low query budget (70% flag@z>4 at N=1k) and drops to 48% at N=9k. More queries dilute the bigram stealer's high-precision recovery, so forge is precision-bound. Scrub goes the opposite way (75% / 95% / 95% across N=1k / 5k / 9k) because it's coverage-bound, getting better with every additional bigram. Scrubbed text scores PPL ~271 under OPT-2.7B vs. 11.5 watermarked (~23.5x).

h=2 cross-condition (one cell, N=1k). Forge collapses from 70% to 6% flag-rate. Scrub stays nearly flat (75% to 72% below-threshold). Per-suffix edit count rises (49 swaps at h=1 to 69 swaps at h=2). The asymmetry is the takeaway: widening the PRF context kills forging but barely dents scrubbing.

Figures: `results/figures/` (PDF + PNG). Underlying numbers: `results/stealing/*.json`, `results/stealing_h2/*.json`, `results/oracle_scrub/summary.json`. Full write-up in `report/toll_kgw_watermark_2page_report.pdf`.

## 7. Conclusion

KGW does what it claims, but at h=1 it leaks. A few thousand queries are enough to forge convincing watermarks from bigram counts. Going to h=2 (KGW v2) kills the forging leak without any retraining. It doesn't kill the scrubbing leak, because scrubbing only needs the clean LM as a fallback and that fallback works no matter what seed function the watermarker uses. The 23.5x perplexity hit on scrubbed text is itself a tell, if the verifier is willing to use a reference model.

## 8. References

1. Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., Goldstein, T. *A Watermark for Large Language Models.* ICML 2023. [arXiv:2301.10226](https://arxiv.org/abs/2301.10226).
2. Kirchenbauer, J., Geiping, J., Wen, Y., Shu, M., Saifullah, K., Kong, K., Fernando, K., Saha, A., Goldblum, M., Goldstein, T. *On the Reliability of Watermarks for Large Language Models.* ICLR 2024. [arXiv:2306.04634](https://arxiv.org/abs/2306.04634).
3. Jovanović, N., Staab, R., Vechev, M. *Watermark Stealing in Large Language Models.* ICML 2024. [arXiv:2402.19361](https://arxiv.org/abs/2402.19361).

The detector and processor in `code/watermark/` were written from scratch and cross-checked against the reference implementation at [jwkirchenbauer/lm-watermarking](https://github.com/jwkirchenbauer/lm-watermarking).

## 9. Acknowledgements

Submitted as the final project for CS 4782 (Cornell, Spring 2026).
