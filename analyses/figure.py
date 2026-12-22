"""The README figure: one dot per person for each test, and the time course of face information."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS

FIG = os.path.join(os.path.dirname(RESULTS), "figures")
os.makedirs(FIG, exist_ok=True)


def per_person(folder, get):
    d = os.path.join(RESULTS, folder)
    return np.array([get(json.load(open(os.path.join(d, f)))) for f in sorted(os.listdir(d)) if f.startswith("sub-")])


cols = [("Flip test\n(attention flips)", per_person("flip", lambda r: r["full_score"]), "#c0392b"),
        ("Balanced\n(attention equal)", per_person("balanced", lambda r: r["full"]["female_vs_male"]["face"]), "#1f3a68"),
        ("Balanced,\nheld-out faces", per_person("heldout_faces", lambda r: r["H_full"]), "#1f3a68"),
        ("Held-out faces,\nbefore next face", per_person("heldout_faces", lambda r: r["clean"]), "#1f3a68"),
        ("Shuffled\nlabels", per_person("balanced", lambda r: r["full"]["female_vs_male"]["shuffled"]), "#8a8a8a")]
tc = json.load(open(os.path.join(RESULTS, "heldout_faces", "summary.json")))["time_course"]

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
rng = np.random.default_rng(0)
for i, (label, v, c) in enumerate(cols):
    a.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=c, alpha=0.55, lw=0)
    a.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color=c, lw=2.5)
a.axhline(0.5, color="k", lw=0.8, ls="--")
a.set_xticks(range(len(cols))); a.set_xticklabels([c[0] for c in cols], fontsize=8.5)
a.set_ylabel("Female vs male decoding (AUC)"); a.set_title("Each dot is one of 30 people", fontsize=10)
x = np.array([w["centre_ms"] for w in tc]); m = np.array([w["mean"] for w in tc]); s = np.array([w["fdr_sig"] for w in tc])
b.plot(x, m, color="#1f3a68", lw=2); b.scatter(x[s], m[s], color="#1f3a68", s=18, zorder=3, label="FDR q < 0.05")
b.axvspan(500, x.max() + 25, color="#d9d9d9", alpha=0.5, lw=0); b.text(510, m.min(), "next face\non screen", fontsize=8, color="#555555", va="bottom")
b.axhline(0.5, color="k", lw=0.8, ls="--"); b.axvline(0, color="k", lw=0.6)
b.set_xlabel("Time after face onset, delay-corrected (ms)"); b.set_ylabel("AUC, held-out faces")
b.set_title("When face information appears (attention balanced)", fontsize=10); b.legend(frameon=False, fontsize=8)
for ax in (a, b): ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "main.png"), dpi=200)
print("saved figures/main.png")
