"""Render the stealing attack figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
S = ROOT / "results" / "stealing"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(name: str):
    return json.loads((S / name).read_text())


est = load("estimate_summary.json")
forge = load("forge_summary.json")
scrub = load("scrub_summary.json")

budgets = [r["budget"] for r in est]

# Fig 1: stealing precision/recall/F1 vs query budget
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(budgets, [r["precision"] for r in est], "o-", label="Precision")
ax.plot(budgets, [r["recall"] for r in est], "s-", label="Recall")
ax.plot(budgets, [r["f1"] for r in est], "^-", label="F1")
ax.axhline(0.25, ls=":", color="gray", label="γ=0.25 (random)")
ax.set_xscale("log")
ax.set_xlabel("Query budget N")
ax.set_ylabel("Score (vs ground truth)")
ax.set_title("Watermark Stealing — Precision/Recall vs Budget")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "stealing_pr.pdf")
print(f"wrote {OUT / 'stealing_pr.pdf'}")

# Fig 2: forge effectiveness
fig, ax = plt.subplots(figsize=(6, 4))
mean_z = [r["mean_z"] for r in forge]
flag = [r["flag_rate"] for r in forge]
ax.plot(budgets, mean_z, "o-", color="C2", label="Mean z of forged text")
ax.axhline(4.0, ls=":", color="C3", label="z=4 threshold")
ax.set_xscale("log")
ax.set_xlabel("Query budget N")
ax.set_ylabel("Mean z-score")
ax.set_title("Forgery: bias clean LM with stolen list, run TRUE detector")
ax2 = ax.twinx()
ax2.plot(budgets, flag, "s--", color="C0", label="Flag rate (z>4)")
ax2.set_ylabel("Flag rate", color="C0")
ax2.tick_params(axis="y", labelcolor="C0")
ax.legend(loc="lower left")
ax2.legend(loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "stealing_forge.pdf")
print(f"wrote {OUT / 'stealing_forge.pdf'}")

# Fig 3: scrub effectiveness
fig, ax = plt.subplots(figsize=(6, 4))
z_pre = [r["z_pre_mean"] for r in scrub]
z_post = [r["z_post_mean"] for r in scrub]
swap = [r["swap_rate_mean"] for r in scrub]
below = [r["scrub_below_thr_rate"] for r in scrub]
ax.plot(budgets, z_pre, "o--", color="gray", label="Pre-scrub z")
ax.plot(budgets, z_post, "o-", color="C3", label="Post-scrub z")
ax.axhline(4.0, ls=":", color="C3", alpha=0.5, label="z=4 threshold")
ax.set_xscale("log")
ax.set_xlabel("Query budget N (used to build stolen list)")
ax.set_ylabel("Mean z-score")
ax.set_title(f"Scrubbing: swap stolen-green tokens with clean-LM argmax")
ax2 = ax.twinx()
ax2.plot(budgets, below, "s--", color="C0", label="Frac scrubbed below threshold")
ax2.set_ylabel("Frac below z=4", color="C0")
ax2.tick_params(axis="y", labelcolor="C0")
ax.legend(loc="upper right")
ax2.legend(loc="center right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "stealing_scrub.pdf")
print(f"wrote {OUT / 'stealing_scrub.pdf'}")
