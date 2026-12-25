"""Figures from recorded/measured values only. Run from the project root after build_evidence.py."""
import csv, json, re, subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("research_reports/preprint_v0.2")
FIG = OUT / "figures"
C = ["#257de0", "#f47230", "#00b894"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True, "legend.frameon": False, "svg.fonttype": "none"})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def log(commit, nb, cell):
    nbj = json.loads(subprocess.check_output(["git", "show", f"{commit}:{nb}"]))
    return "".join("".join(o.get("text", [])) + "".join(o.get("data", {}).get("text/plain", []))
                   for o in nbj["cells"][cell]["outputs"])


b = np.array([[float(v) for v in l.split()] for l in log("5408bc5", "notebooks/03_train_bilstm_ctc.ipynb", 7).splitlines()
              if re.match(r"^\s*\d+\s+\d", l)])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].plot(b[:, 0], b[:, 1], color=C[0], lw=2, marker="o", ms=4)
ax[0].set(xlabel="epoch", ylabel="train CTC loss")
ax[1].plot(b[:, 0], b[:, 2], color=C[0], lw=2, marker="o", ms=4, label="WER")
ax[1].plot(b[:, 0], b[:, 3], color=C[1], lw=2, marker="s", ms=4, label="CER")
ax[1].set(xlabel="epoch", ylabel="dev error rate", ylim=(0, 1))
ax[1].legend()
fig.suptitle("BiLSTM-CTC, partial local CPU run (logged epochs 6-15 only)")
save(fig, "fig1_bilstm_partial_curve")

t = np.array([[float(v) for v in l.split()] for l in log("9f4d0b8", "notebooks/04_train_small_transformer.ipynb", 7).splitlines()
              if re.match(r"^\s*\d+\s+\d", l)])
fig, ax = plt.subplots(figsize=(4.5, 2.8))
ax.plot(t[:, 0], t[:, 1], color=C[0], lw=2, marker="o", ms=4, label="train")
ax.plot(t[:, 0], t[:, 2], color=C[1], lw=2, marker="s", ms=4, label="dev")
ax.set(xlabel="epoch", ylabel="cross-entropy loss", title="Small Transformer (logged epochs 43-50)")
ax.legend()
save(fig, "fig2_translator_loss_tail")

res = list(csv.DictReader(open(OUT / "11_TRANSLATION_RESULTS.csv", encoding="utf-8")))
get = lambda tr, key: next(float(r["exact_match"]) for r in res if r["track"] == tr and r["split"] == "test"
                           and r["subset"] == "all" and r["system"].startswith(key))
names = [("Exact phrase lookup", "phrase_lookup_exact"), ("Nearest-gloss lookup", "phrase_lookup_nearest"),
         ("Small Transformer", "small_transformer")]
fig, ax = plt.subplots(figsize=(6, 3))
x = np.arange(3)
for i, (tr, lab) in enumerate((("SI", "SI test subset (n=1022)"), ("US", "US test subset (n=50)"))):
    bars = ax.bar(x + (i - .5) * .38, [100 * get(tr, k) for _, k in names], .36, color=C[i], label=lab)
    ax.bar_label(bars, fmt="%.1f", padding=2)
ax.set(xticks=x, xticklabels=[n for n, _ in names], ylabel="exact match (%)", ylim=(0, 135),
       title="Gloss to Arabic, reference-gloss input")
ax.legend(loc="upper right", ncols=2)
ax.grid(axis="x", visible=False)
save(fig, "fig3_translation_exact_match")

fig, ax = plt.subplots(figsize=(6, 3))
for i, s in enumerate(("train", "dev", "test")):
    L = [len(r["gloss_text"].split()) for r in csv.DictReader(open(f"data/translation/{s}.csv", encoding="utf-8"))]
    k = np.arange(1, 13)
    ax.plot(k, [100 * L.count(v) / len(L) for v in k], color=C[i], lw=2, marker="os^"[i], ms=4, label=f"{s} (n={len(L)})")
ax.set(xlabel="glosses per sentence", ylabel="% of rows", title="Gloss length, SI deduplicated subset")
ax.legend()
save(fig, "fig4_gloss_length")

perf = list(csv.DictReader(open(OUT / "15_COMPUTATIONAL_PERFORMANCE.csv", encoding="utf-8")))
med = lambda n: float(next(r for r in perf if r["component"] == n)["median"])
T = [64, 187, 400]
fig, ax = plt.subplots(figsize=(5, 3))
for i, (lab, k) in enumerate((("Conformer encoder", "conformer_forward"), ("BiLSTM encoder", "bilstm_forward"),
                              ("Normalize + smooth", "normalize_smooth"))):
    ax.plot(T, [med(f"{k}_T{v}") for v in T], color=C[i], lw=2, marker="os^"[i], ms=5, label=lab)
ax.set(xlabel="frames", ylabel="median latency (ms)", title="CPU latency, 4 threads")
ax.legend()
save(fig, "fig5_cpu_latency")
