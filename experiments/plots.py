"""Draw the figures and print the README tables, from the CSVs in results/ only.

Nothing here talks to Qdrant, so figures can be redrawn without re-running anything.
The Markdown tables printed to stdout are the ones in README.md: copy them from here
instead of typing numbers by hand, so every number in the README comes from a CSV.

Output: results/e1_scale.png, e2_hnsw.png, e3_quantization.png, e4_dimensions.png,
        memory_tradeoff.png (E3 and E4 on one RAM-vs-recall chart)
Run:    uv run python -m experiments.plots
"""

import csv

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.transforms  # noqa: E402

from bench.config import ROOT  # noqa: E402

RESULTS = ROOT / "results"

# Categorical colors in fixed order; text stays in neutral inks, never series colors.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 6,
})

QUANT_LABELS = {
    "none": "float32",
    "float16": "float16",
    "int8": "int8",
    "binary_2bit": "binary 2-bit",
    "binary_1bit": "binary 1-bit",
}


def read(name: str) -> list[dict]:
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def num(row: dict, key: str) -> float:
    return float(row[key])


def gb(row: dict) -> float:
    return num(row, "ram_mb") / 1024


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> results/{name}.png")


def table(header: list[str], rows: list[list]) -> None:
    """Print one Markdown table."""
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(":---" if isinstance(c, str) and not c.replace(".", "").isdigit()
                         else "---:" for c in rows[0]) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


def n_label(n: int) -> str:
    return f"{n // 1_000_000}M" if n >= 1_000_000 else f"{n // 1_000}K"


# ---------------------------------------------------------------------------- E1


def e1() -> None:
    rows = read("e1_scale")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for color, method, label in [(COLORS[1], "exact", "Brute force"), (COLORS[0], "hnsw", "HNSW")]:
        rs = [r for r in rows if r["method"] == method]
        xs = [int(r["n"]) for r in rs]
        ys = [num(r, "p50_ms") for r in rs]
        ax.plot(xs, ys, marker="o", color=color, label=label)
        for x, y, r in zip(xs, ys, rs):
            ax.annotate(
                f"{y:.1f} ms\nrecall {num(r, 'recall_at_10'):.4f}",
                (x, y), textcoords="offset points",
                xytext=(6, -22) if method == "hnsw" else (-8, 14),
                ha="left" if method == "hnsw" else "right", fontsize=8, color=TEXT,
                va="center",
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([10_000, 100_000, 1_000_000], ["10K", "100K", "1M"])
    ax.set_xlim(4_000, 3_000_000)
    ax.set_ylim(1.5, 3_000)
    ax.set_xlabel("Vectors in the collection")
    ax.set_ylabel("p50 latency per query (ms, log)")
    ax.set_title("E1: brute force grows with the data, HNSW barely moves")
    ax.legend(loc="upper left")
    save(fig, "e1_scale")

    print("\nE1 table:")
    table(
        ["Vectors", "Method", "Recall@10", "p50 ms", "p99 ms", "QPS", "RAM MiB"],
        [[n_label(int(r["n"])), "brute force" if r["method"] == "exact" else "HNSW",
          r["recall_at_10"], r["p50_ms"], r["p99_ms"], r["qps"], r["ram_mb"]] for r in rows],
    )


# ---------------------------------------------------------------------------- E2

E2_CHOSEN = ("16", "100", "128")  # m, ef_construct, hnsw_ef picked for E3/E4 (PLAN.md)


def e2() -> None:
    rows = read("e2_hnsw")
    builds = list(dict.fromkeys((r["m"], r["ef_construct"]) for r in rows))  # CSV order
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.8, 1]}
    )
    for color, (m, efc) in zip(COLORS, builds):
        rs = [r for r in rows if (r["m"], r["ef_construct"]) == (m, efc)]
        left.plot(
            [num(r, "recall_at_10") for r in rs], [num(r, "qps") for r in rs],
            marker="o", color=color, label=f"m={m}, ef_construct={efc}",
        )
    # hnsw_ef labels go on the outermost line (top right), where no other line passes; the
    # order is the same on every line.
    outer = [r for r in rows if (r["m"], r["ef_construct"]) == ("16", "256")]
    for r in outer:
        left.annotate(f"ef={r['hnsw_ef']}", (num(r, "recall_at_10"), num(r, "qps")),
                      textcoords="offset points", xytext=(6, 6), fontsize=7.5, color=TEXT)
    chosen = next(r for r in rows if (r["m"], r["ef_construct"], r["hnsw_ef"]) == E2_CHOSEN)
    left.plot(num(chosen, "recall_at_10"), num(chosen, "qps"), "o", ms=14,
              mfc="none", mec=TEXT, mew=1.5)
    left.annotate("chosen for E3/E4:\nm=16, ef_construct=100, ef=128",
                  (num(chosen, "recall_at_10"), num(chosen, "qps")),
                  textcoords="offset points", xytext=(-150, -55), fontsize=8, color=TEXT,
                  arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    left.axvline(0.99, color=MUTED, lw=0.8, ls="--")
    left.text(0.99, 355, " recall 0.99", fontsize=7.5, color=MUTED, va="top")
    # Logit scale: most points sit between 0.98 and 1.0, a linear axis squeezes them together.
    left.set_xscale("logit")
    ticks = [0.9, 0.95, 0.98, 0.99, 0.995, 0.998]
    left.set_xticks(ticks, [f"{t:g}" for t in ticks])
    left.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    left.set_xlim(0.85, 0.9996)
    left.set_ylim(30, 365)
    left.set_xlabel("Recall@10 (axis stretched towards 1.0)")
    left.set_ylabel("Queries per second (single client)")
    left.set_title("E2: more recall costs speed\n(points along each line: hnsw_ef 16 to 512, "
                   "labelled on the top line)")
    left.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93))

    names = [f"m={m}\nef_construct={efc}" for m, efc in builds]
    minutes = [num(next(r for r in rows if (r["m"], r["ef_construct"]) == b), "build_s") / 60
               for b in builds]
    right.barh(names, minutes, color=COLORS[: len(builds)], height=0.6)
    for y, v in enumerate(minutes):
        right.text(v + 0.4, y, f"{v:.0f} min", va="center", fontsize=8, color=TEXT)
    right.invert_yaxis()
    right.grid(axis="y", visible=False)
    right.set_xlabel("Build time, 1M vectors (min)")
    right.set_title("Build time\n")
    save(fig, "e2_hnsw")

    print("\nE2 table (hnsw_ef=128 per build; full grid in the CSV):")
    table(
        ["m", "ef_construct", "Build min", "Recall@10 (ef=128)", "QPS (ef=128)", "RAM MiB"],
        [[r["m"], r["ef_construct"], f"{num(r, 'build_s') / 60:.1f}", r["recall_at_10"],
          r["qps"], r["ram_mb"]] for r in rows if r["hnsw_ef"] == "128"],
    )
    print("\nE2 table (default build m=16, ef_construct=100, every hnsw_ef):")
    table(
        ["hnsw_ef", "Recall@10", "p50 ms", "p99 ms", "QPS"],
        [[r["hnsw_ef"], r["recall_at_10"], r["p50_ms"], r["p99_ms"], r["qps"]]
         for r in rows if (r["m"], r["ef_construct"]) == E2_CHOSEN[:2]],
    )


# ---------------------------------------------------------------------------- E3


def e3_label(r: dict) -> str:
    if r["rescore"] == "":
        return QUANT_LABELS[r["quantization"]]
    if r["rescore"] == "False":
        return f"{QUANT_LABELS[r['quantization']]}, no rescore"
    return f"{QUANT_LABELS[r['quantization']]}, rescore x{float(r['oversampling']):g}"


E3_SETTINGS = [  # (rescore, oversampling) as in the CSV -> marker label, color, marker
    (("", ""), "full precision (one setting)", TEXT, "o"),
    (("False", "1.0"), "quantized, no rescore", COLORS[1], "o"),
    (("True", "1.0"), "rescore, oversampling x1", COLORS[2], "s"),
    (("True", "2.0"), "rescore, oversampling x2", COLORS[0], "D"),
    (("True", "4.0"), "rescore, oversampling x4", COLORS[4], "^"),
]


def e3() -> None:
    rows = read("e3_quantization")
    configs = list(dict.fromkeys(r["quantization"] for r in rows))
    names = [QUANT_LABELS[q] for q in configs]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.8), sharey=True, gridspec_kw={"width_ratios": [1, 1.25]}
    )

    # Left: RAM per config. Solid = measured right after a restart (clean); light extension =
    # after the last rescoring run (upper bound, includes originals read from disk).
    clean = [gb(next(r for r in rows if r["quantization"] == q)) for q in configs]
    peak = [max(gb(r) for r in rows if r["quantization"] == q) for q in configs]
    ys = range(len(configs))
    left.barh(ys, clean, color=COLORS[0], height=0.55, label="before rescoring")
    left.barh(ys, [p - c for p, c in zip(peak, clean)], left=clean, color="#b6d5f8",
              height=0.55, label="after rescoring runs (upper bound)")
    for y, c, p in zip(ys, clean, peak):
        text = f"{c:.1f} GiB" if p - c < 0.05 else f"{c:.1f} - {p:.1f} GiB"
        left.text(p + 0.1, y, text, va="center", fontsize=8.5, color=TEXT)
    left.set_yticks(list(ys), names)
    left.invert_yaxis()
    left.grid(axis="y", visible=False)
    left.set_xlim(0, 7.6)
    left.set_xlabel("Qdrant RAM (GiB, Pss)")
    left.set_title("RAM")
    left.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    # Right: recall per config. Each search setting gets its own sub-row inside the config's
    # row: several settings reach almost the same recall (int8 x1/x2/x4 are identical), and on
    # one line their markers would hide each other.
    sub_row = {("", ""): 0.0, ("False", "1.0"): -0.16, ("True", "1.0"): -0.01,
               ("True", "2.0"): 0.14, ("True", "4.0"): 0.29}
    header_y = -0.34  # config name above its sub-rows, so the panel reads on its own
    sub_label = {("False", "1.0"): "no rescore", ("True", "1.0"): "rescore x1",
                 ("True", "2.0"): "rescore x2", ("True", "4.0"): "rescore x4"}
    left_edge = matplotlib.transforms.blended_transform_factory(right.transAxes, right.transData)
    for y, q in enumerate(configs):  # faint band marks which sub-rows belong together
        right.text(0.01, y + header_y, QUANT_LABELS[q], transform=left_edge, va="center",
                   fontsize=8.5, fontweight="bold", color=TEXT)
        if any(r["rescore"] for r in rows if r["quantization"] == q):
            right.axhspan(y - 0.46, y + 0.42, color="#f5f5f5", zorder=0)
            for key, text in sub_label.items():  # name each sub-row: height is only a label
                right.text(0.01, y + sub_row[key], text, transform=left_edge, va="center",
                           fontsize=7, color=MUTED)
    for (key, label, color, marker) in E3_SETTINGS:
        rs = [r for r in rows if (r["rescore"], r["oversampling"]) == key]
        xs = [num(r, "recall_at_10") for r in rs]
        ys = [configs.index(r["quantization"]) + sub_row[key] for r in rs]
        right.plot(xs, ys, marker, color=color, ms=7, ls="none", label=label,
                   mec="white", mew=0.8)
        for x, y in zip(xs, ys):
            right.annotate(f"{x:.4f}", (x, y), textcoords="offset points", xytext=(7, 0),
                           va="center", fontsize=7.5, color=TEXT)
    right.axvline(0.99, color=MUTED, lw=0.8, ls="--")
    right.text(0.99, 0.55, "recall 0.99 ", fontsize=7.5, color=MUTED, ha="right", va="center")
    # Logit scale: 10 of the 14 points sit between 0.95 and 1.0.
    right.set_xscale("logit")
    ticks = [0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    right.set_xticks(ticks, [f"{t:g}" for t in ticks])
    right.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    right.set_xlim(0.5, 0.9965)  # room on the left for the sub-row names
    right.grid(axis="y", visible=False)
    right.set_xlabel("Recall@10 (axis stretched towards 1.0)")
    right.set_title("Recall")
    right.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

    fig.suptitle("E3: quantization cuts RAM; rescoring wins the recall back",
                 fontweight="bold", fontsize=12)
    fig.text(0.5, -0.06, "Oversampling counts per segment: Qdrant searches each segment separately, "
             "so even x1 rescores 10 candidates from every segment.",
             ha="center", fontsize=8, color=MUTED)
    save(fig, "e3_quantization")

    print("\nE3 table:")
    table(
        ["Config", "Recall@10", "p50 ms", "QPS", "RAM MiB", "Build min"],
        [[e3_label(r), r["recall_at_10"], r["p50_ms"], r["qps"], r["ram_mb"],
          f"{num(r, 'build_s') / 60:.1f}"] for r in rows],
    )


# ---------------------------------------------------------------------------- E4


def e4() -> None:
    rows = read("e4_dimensions")
    dims = [r["dims"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
    left.plot(dims, [num(r, "recall_at_10") for r in rows], marker="o", color=COLORS[0])
    for r in rows:
        left.annotate(f"{num(r, 'recall_at_10'):.4f}", (r["dims"], num(r, "recall_at_10")),
                      textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8,
                      color=TEXT)
    left.set_ylim(0.5, 1.05)
    left.set_xlabel("Dimensions kept (of 1536)")
    left.set_ylabel("Recall@10 vs. 1536-dim exact top-10")
    left.set_title("Recall")

    right.bar(dims, [gb(r) for r in rows], color=COLORS[0], width=0.55)
    for r in rows:
        right.text(r["dims"], gb(r) + 0.1, f"{gb(r):.1f}", ha="center", fontsize=8, color=TEXT)
    right.grid(axis="x", visible=False)
    right.set_xlabel("Dimensions kept (of 1536)")
    right.set_ylabel("Qdrant RAM (GiB, Pss)")
    right.set_title("RAM")
    fig.suptitle("E4: fewer dimensions save RAM in proportion, but recall falls fast",
                 fontweight="bold", fontsize=11)
    save(fig, "e4_dimensions")

    print("\nE4 table:")
    table(
        ["Dims", "Recall@10", "p50 ms", "QPS", "RAM MiB", "Build min"],
        [[r["dims"], r["recall_at_10"], r["p50_ms"], r["qps"], r["ram_mb"],
          f"{num(r, 'build_s') / 60:.1f}"] for r in rows],
    )


# ------------------------------------------------------------- E3 + E4 together


def e3_best(rows: list[dict]) -> list[dict]:
    """One point per E3 config: the first search setting reaching recall 0.99,
    else the one with the highest recall (float32/float16 have only one row)."""
    best = []
    for q in dict.fromkeys(r["quantization"] for r in rows):
        rs = [r for r in rows if r["quantization"] == q]
        hit = [r for r in rs if num(r, "recall_at_10") >= 0.99]
        best.append(hit[0] if hit else max(rs, key=lambda r: num(r, "recall_at_10")))
    return best


def memory_tradeoff() -> None:
    e3_rows = read("e3_quantization")
    quant = e3_best(e3_rows)
    dims = read("e4_dimensions")
    # RAM of each E3 config right after a restart, before any rescoring: its first CSV row.
    # E4's RAM is measured the same way, so both series show the same kind of number. Rescored
    # RAM is an upper bound (originals read from disk stay cached) and goes in the label only.
    clean = {q: gb(next(r for r in e3_rows if r["quantization"] == q)) for q in QUANT_LABELS}
    fig, ax = plt.subplots(figsize=(10, 5.8))

    ax.plot([gb(r) for r in dims], [num(r, "recall_at_10") for r in dims], marker="s", ms=8,
            color=COLORS[1], label="Cut dimensions (E4, float32)")
    for r in dims[1:]:  # 1536 dims is the float32 point, labelled with the E3 points
        ax.annotate(f"{r['dims']} dims\n{gb(r):.1f} GiB, recall {num(r, 'recall_at_10'):.4f}",
                    (gb(r), num(r, "recall_at_10")), textcoords="offset points",
                    xytext=(10, -4), fontsize=8.5, color=TEXT, va="top")
    ax.plot([clean[r["quantization"]] for r in quant], [num(r, "recall_at_10") for r in quant],
            "o", ms=9, color=COLORS[0], mec="white",
            label="Quantization / float16 (E3, all 1536 dims)")
    place = {  # (dx, dy, ha): alternate above/below so neighbouring labels do not collide
        "none": (-6, 12, "right"), "float16": (0, -12, "center"), "int8": (10, 12, "left"),
        # The two binary points sit close together: the left one (1-bit) is labelled above,
        # the right one (2-bit) below, each with a leader line to its own point.
        "binary_1bit": (-55, 16, "left"), "binary_2bit": (10, -16, "left"),
    }
    for r in quant:
        q = r["quantization"]
        ram, recall = clean[q], num(r, "recall_at_10")
        if q == "none":  # E4's 1536-dim point is the same build, measured again
            text = (f"float32 (E3): {ram:.1f} GiB, recall {recall:.4f}\n"
                    f"1536 dims (E4): {gb(dims[0]):.1f} GiB, "
                    f"recall {num(dims[0], 'recall_at_10'):.4f}")
        elif r["rescore"] == "True":
            text = (f"{e3_label(r)}\n{ram:.1f} GiB (up to {gb(r):.1f} while rescoring)\n"
                    f"recall {recall:.4f}")
        else:
            text = f"{e3_label(r)}\n{ram:.1f} GiB, recall {recall:.4f}"
        dx, dy, ha = place[q]
        leader = {"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkB": 5}
        ax.annotate(text, (ram, recall), textcoords="offset points", xytext=(dx, dy), ha=ha,
                    va="bottom" if dy > 0 else "top", fontsize=8.5, color=TEXT,
                    arrowprops=leader if q.startswith("binary") else None)
    ax.axhline(0.99, color=MUTED, lw=0.8, ls="--")
    ax.text(4.5, 0.986, "0.99: target for picking E3 points", fontsize=7.5,
            color=MUTED, ha="left", va="top")
    ax.set_xlim(0, 7)
    ax.set_ylim(0.58, 1.07)
    ax.set_xlabel("Qdrant RAM (GiB, Pss), measured before any rescoring")
    ax.set_ylabel("Recall@10 vs. 1536-dim exact top-10")
    ax.set_title("Same RAM budget: quantization with rescoring keeps recall, "
                 "cutting dimensions does not", fontsize=12)
    ax.legend(loc="lower right")
    ax.text(0.0, -0.13, "E3 points: per config, the first search setting that reaches recall 0.99 "
            "(binary 1-bit never does; its best is shown). Rescoring also caches original\n"
            "vectors read from disk, so RAM while rescoring is higher; the labels give that "
            "upper bound.", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
    save(fig, "memory_tradeoff")


def main() -> None:
    e1()
    e2()
    e3()
    e4()
    memory_tradeoff()


if __name__ == "__main__":
    main()
