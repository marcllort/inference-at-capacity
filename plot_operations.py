"""Look for interference between live requests and for abandoned work."""

from pathlib import Path
from statistics import median
from analyze import lines
from chart import GREEN, RUST, BLUE, INK, PAPER, GOLD, MUTED, sheet, finish
from interference.design import PAUSE_MS, DOC_MS
from plot_engines import table
from gateway.design import BUDGET_MS, DELAY
from gateway.report import by_group


def pairs(ax, rows, key, labels, colors, title, ceiling=None, unit="", digits=0):
    ax.set_title(title, loc="left")
    ymax = max(max(xs) for xs in rows)
    top = max(ymax, ceiling or 0)
    ax.set_ylim(0, top * 1.29)
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.36, 1.36)
    if ceiling is not None:
        ax.axhline(ceiling, color=GOLD, lw=1.5, ls="--")
    offset = lambda i, n: (i - (n - 1) / 2) * min(0.32 / n, 0.04)
    for i, vs in enumerate(rows):
        shift = offset(i, len(rows))
        ax.plot([shift, 1 + shift], vs, lw=1.1, color="#A9BCBA", zorder=1)
    for j, c in enumerate(colors):
        y = [v[j] for v in rows]
        x = [j + offset(i, len(rows)) for i in range(len(rows))]
        center = median(y)
        ax.scatter(x, y, s=45, c=c, edgecolor=PAPER, linewidth=0.9, zorder=3)
        ax.hlines(center, j - 0.25, j + 0.25, lw=2.8, color=c, zorder=2)
        ax.annotate(
            f"{center:,.{digits}f}{unit}",
            (j, max(y)),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            color=c,
            weight="bold",
            bbox=dict(facecolor=PAPER, edgecolor="none", pad=0.6),
            fontsize=11,
        )


def scheduling():
    rows = table("interference-waves.csv")
    db = {
        (r["block"], r["wave"], int(r["budget"])): r
        for r in rows
        if r["mixed"] == "True"
    }
    idx = sorted({(b, k) for b, k, _ in db})
    fig, axes = sheet(
        "11    /    vLLM     •     Concurrent prefill and decode     •     FP16",
        "What happens when four documents arrive mid-answer?",
        "In each of 36 paired bursts, two agents stream replies while four 1,536-token prompts enter the scheduler. Lines match bursts.",
        height=5.94,
    )
    fig.subplots_adjust(bottom=0.22)
    for ax, (key, title, ceiling) in zip(
        axes,
        [
            ("worst_pause_ms", "Worst chat pause in a burst   /   ms", PAUSE_MS),
            ("last_doc_ms", "Last document to finish   /   ms", DOC_MS),
        ],
    ):
        data = [
            [float(db[b, k, budget][key]) for budget in (2048, 256)] for b, k in idx
        ]
        pairs(
            ax,
            data,
            key,
            ["2,048 tokens", "256 tokens"],
            [BLUE, GREEN],
            title,
            ceiling=ceiling,
            digits=1,
        )
        ax.set_xlabel(
            "Maximum tokens scheduled per iteration", labelpad=9, fontsize=9.6
        )
    finish(
        fig,
        "figures/scheduling.png",
        "Bars mark medians of burst maxima. Dashed lines show the example limits. The per-request distribution and chat-only controls are in the tables.",
    )


def disconnect():
    fig, axes = sheet(
        "12    /    Go gateway     •     vLLM     •     Eight paired arrivals",
        "Who pays for an abandoned stream?",
        "Three customers leave after 16 text events each. Four more users arrive at +600 ms. Only upstream cancellation policy changes.",
        height=5.85,
    )
    fig.subplots_adjust(bottom=0.212)
    rows = table("disconnect-trials.csv")
    db = {(int(r["block"]), r["mode"]): r for r in rows}
    idx = sorted({b for b, _ in db})
    for ax, (key, title, ceiling) in zip(
        axes,
        [
            ("leaver_tokens", "Tokens generated for three early exits", None),
            ("first95_ms", "Follower p95 first text in a wave   /   ms", BUDGET_MS),
        ],
    ):
        data = [[float(db[b, mode][key]) for mode in ("drain", "cancel")] for b in idx]
        pairs(
            ax,
            data,
            key,
            ["Read to the end", "Forward cancel"],
            [RUST, GREEN],
            title,
            ceiling=ceiling,
        )
    finish(
        fig,
        "figures/disconnect.png",
        "Lines connect identical arrival plans. Bars show the median across waves. Right panel uses four followers per wave. See pooled tails in the table.",
    )


def spans():
    root = Path("results/gateway")
    clients = by_group(lines(root / "clients.jsonl"))
    edges = by_group(lines(root / "gateway.jsonl"))
    fig, axes = sheet(
        "13    /    Streaming request traces     •     First paired block",
        "Where did each request spend its time?",
        "The first three users close their streams. Blue marks admission wait. Amber marks work after a customer leaves. Green marks other service.",
        height=6.3,
        cols=2,
    )
    fig.subplots_adjust(left=0.119, right=0.963, wspace=0.31, bottom=0.211)
    longest = 0
    for ax, (mode, title) in zip(
        axes, [("drain", "Read to the end"), ("cancel", "Forward the disconnect")]
    ):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        ax.set_yticks(
            range(7),
            ["Exit 1", "Exit 2", "Exit 3", "Next 1", "Next 2", "Next 3", "Next 4"],
            fontsize=9.7,
        )
        ax.set_ylim(6.6, -0.6)
        ax.axvline(DELAY, ls="--", color=MUTED, lw=1.15)
        ax.set_xlabel("Seconds since wave start", labelpad=9)
        for c, s in zip(clients[0, mode], edges[0, mode], strict=True):
            i = c["i"]
            x = c["start_ms"] / 1000
            admit = x + s["wait_ms"] / 1000
            end = x + s["finished_ms"] / 1000
            gone = c.get("closed_ms", end * 1000) / 1000
            longest = max(longest, end)
            for a, b, col in (
                (x, admit, BLUE),
                (admit, min(end, gone), GREEN),
                (gone, end, GOLD),
            ):
                if b > a:
                    ax.broken_barh([(a, b - a)], (i - 0.24, 0.48), facecolors=col)
            if c["leaves"]:
                ax.plot(gone, i, marker="|", ms=17, mew=1.9, color=INK, zorder=4)
    for ax in axes:
        ax.set_xlim(-0.01 * longest, longest * 1.04)
    finish(
        fig,
        "figures/spans.png",
        "Client dispatch anchors each gateway span. Local transit offsets are omitted. Dark ticks show observed closes. The dashed line marks scheduled arrivals.",
    )


if __name__ == "__main__":
    scheduling()
    disconnect()
    spans()
