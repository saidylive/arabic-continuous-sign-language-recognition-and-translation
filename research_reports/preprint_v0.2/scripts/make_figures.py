"""Figures from recorded/measured values only. Run from the project root after the evaluation scripts."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("research_reports/preprint_v0.2")
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#7b5bd6"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True, "legend.frameon": False, "svg.fonttype": "none"})
read = lambda p: list(csv.DictReader(open(OUT / p, encoding="utf-8")))
col = lambda rows, k: np.array([float(r[k]) for r in rows])


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)


bi, co, mt = (read(f"histories/{n}_history.csv") for n in ("bilstm", "conformer", "mt5"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for i, (lab, h) in enumerate((("BiLSTM-CTC", bi), ("Conformer-CTC", co))):
    for a, k in zip(ax, ("train_loss", "wer")):
        a.plot(col(h, "epoch"), col(h, k) * (100 if k == "wer" else 1), color=C[i], lw=2, label=lab)
ax[0].set(xlabel="epoch", ylabel="train CTC loss (log)", yscale="log")
ax[1].set(xlabel="epoch", ylabel="dev WER (%)", ylim=(0, 105))
ax[1].legend()
save(fig, "fig1_recognition_training")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].plot(col(mt, "epoch"), col(mt, "train_loss"), color=C[0], lw=2, label="train")
ax[0].plot(col(mt, "epoch"), col(mt, "dev_loss"), color=C[1], lw=2, label="dev")
ax[0].set(xlabel="epoch", ylabel="loss")
ax[1].plot(col(mt, "epoch"), col(mt, "bleu"), color=C[0], lw=2, label="BLEU")
ax[1].plot(col(mt, "epoch"), col(mt, "chrf"), color=C[1], lw=2, label="chrF")
ax[1].set(xlabel="epoch", ylabel="score, first 300 dev rows", ylim=(0, 105))
for a in ax:
    a.legend()
fig.suptitle("mT5-small, reference-gloss input")
save(fig, "fig2_mt5_training")

res = [r for r in read("11_TRANSLATION_RESULTS.csv") if r["track"] == "SI" and r["split"] == "test" and r["subset"] == "all"]
get = lambda sys, inp: 100 * next(float(r["exact_match"]) for r in res if r["system"].startswith(sys) and r["input"].startswith(inp))
names = [("Exact\nlookup", "phrase_lookup_exact"), ("Nearest-gloss\nlookup", "phrase_lookup_nearest"),
         ("mT5-small", "mT5"), ("Small\nTransformer", "small_transformer")]
inputs = [("reference gloss", "reference gloss"), ("Conformer gloss", "predicted gloss (conformer"), ("BiLSTM gloss", "predicted gloss (bilstm")]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = np.arange(len(names))
for i, (lab, inp) in enumerate(inputs):
    bars = ax.bar(x + (i - 1) * .27, [get(n, inp) for _, n in names], .25, color=C[i], label=lab)
    ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
ax.set(xticks=x, xticklabels=[n for n, _ in names], ylabel="exact Arabic match (%)", ylim=(0, 128),
       title="Signer-independent test (n=4,000)")
ax.legend(loc="upper right", ncols=3)
ax.grid(axis="x", visible=False)
save(fig, "fig3_translation_exact_match")

fig, ax = plt.subplots(figsize=(6, 3))
for i, s in enumerate(("train", "dev", "test")):
    T = col(read(f"manifests/si_{s}.csv"), "frames")
    ax.hist(T, bins=np.arange(0, 880, 40), weights=np.full(len(T), 100 / len(T)), histtype="step", lw=2, color=C[i],
            label=f"{s} (n={len(T)})")
ax.axvline(400, color="#666", lw=1, ls="--")
ax.text(405, ax.get_ylim()[1] * .6, "Conformer\nframe cap", fontsize=8, color="#444")
ax.set(xlabel="frames per clip", ylabel="% of clips", title="Clip length, signer-independent split")
ax.legend()
save(fig, "fig4_frame_length")

perf = read("15_COMPUTATIONAL_PERFORMANCE.csv")
med = lambda n: float(next(r for r in perf if r["component"] == n)["median"])
T = [64, 187, 400]
fig, ax = plt.subplots(figsize=(5, 3))
for i, (lab, k) in enumerate((("Conformer encoder", "conformer_forward"), ("BiLSTM encoder", "bilstm_forward"),
                              ("Normalize + smooth", "normalize_smooth"))):
    ax.plot(T, [med(f"{k}_T{v}") for v in T], color=C[i], lw=2, marker="os^"[i], ms=5, label=lab)
ax.set(xlabel="frames", ylabel="median latency (ms)", title="CPU latency, 4 threads")
ax.legend()
save(fig, "fig5_cpu_latency")

rec = [r for r in read("09_RECOGNITION_RESULTS.csv") if r["decoder"] == "greedy" and r["group"] in ("all", "signer")]
groups = ["all", "08", "10", "11", "12"]
fig, ax = plt.subplots(figsize=(6.5, 3))
x = np.arange(len(groups))
for i, (lab, m) in enumerate((("BiLSTM-CTC", "bilstm"), ("Conformer-CTC", "conformer"))):
    v = [100 * next(float(r["wer"]) for r in rec if r["model"] == m and r["value"] == g) for g in groups]
    bars = ax.bar(x + (i - .5) * .38, v, .36, color=C[i], label=lab)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
ax.set(xticks=x, xticklabels=["all\n(n=4,000)"] + [f"signer {g}\n(n=1,000)" for g in groups[1:]], ylabel="WER (%), lower is better",
       ylim=(0, 100), title="Unseen-signer test WER, greedy decoding")
ax.legend(ncols=2)
ax.grid(axis="x", visible=False)
save(fig, "fig6_test_wer")
