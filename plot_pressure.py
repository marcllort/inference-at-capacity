"""A single wave timeline anchors the resource counter to client-side timing."""

from chart import RUST, GREEN, INK, BLUE, finish, sheet, PAPER
from pathlib import Path
from analyze import lines
from pressure.design import PAUSE_MS

ROOT = Path("results/pressure")


def event_times(r):
    t = (r["start_ms"] + r["ttft_ms"]) / 1000
    yield t
    for gap in r["event_deltas_us"]:
        t += gap / 1e6
        yield t


def pressure():
    fig, axes = sheet(
        "16    /    vLLM     •     KV capacity     •     Eight simultaneous requests",
        "What happens as all eight answers grow?",
        "First measured wave of block 01. Each request starts with 768 prompt tokens and generates 384. Only the reserved KV bytes change.",
        rows=2,
        height=7.6,
    )
    fig.subplots_adjust(
        left=0.095, right=0.96, bottom=0.18, hspace=0.41, top=0.75, wspace=0.265
    )
    longest = 0
    for j, mib in enumerate([1024, 256]):
        d = ROOT / f"b0-{mib}"
        ss = [s for s in lines(d / "samples.jsonl") if s["wave"] == 0]
        wave = lines(d / "waves.jsonl")[0]
        longest = max(longest, wave["seconds"])
        rows = [r for r in lines(d / "requests.jsonl") if r["wave"] == 0]
        ax = axes[j]
        ax.set_title(f"{mib:,} MiB   /   observed KV use", loc="left")
        ax.set_ylim(-5, 105)
        ax.set_yticks([0, 25, 50, 75, 100], [f"{k}%" for k in (0, 25, 50, 75, 100)])
        ax.plot(
            [s["s"] for s in ss],
            [s["kv_cache_usage_perc"] * 100 for s in ss],
            lw=2.2,
            drawstyle="steps-post",
            color=BLUE,
        )
        current = wave["before"]["vllm:num_preemptions_total"]
        for s in ss:
            n = s["num_preemptions_total"]
            if n > current:
                ax.axvline(s["s"], ls="--", color=RUST, lw=1.6)
                current = n
        total = (
            wave["after"]["vllm:num_preemptions_total"]
            - wave["before"]["vllm:num_preemptions_total"]
        )
        ax.text(
            0.96,
            0.095,
            f"{total:.0f} preemptions",
            color=RUST if total else INK,
            transform=ax.transAxes,
            ha="right",
            weight="bold",
            bbox=dict(fc=PAPER, ec="none", pad=2),
        )
        ax = axes[2 + j]
        ax.set_title("Arriving text   /   by request", loc="left")
        ax.set_yticks(range(8), range(1, 9))
        ax.set_ylim(7.7, -0.7)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        ax.set_xlabel("Seconds since dispatch", labelpad=9)
        for r in rows:
            i = r["i"]
            xs = list(event_times(r))
            ax.vlines(xs, i - 0.32, i + 0.32, lw=0.60, color=GREEN, zorder=3)
            for x1, x2 in zip(xs, xs[1:]):
                if (x2 - x1) * 1000 > PAUSE_MS:
                    ax.hlines(i, x1, x2, color=RUST, lw=2.2, zorder=4)
    for ax in axes:
        ax.set_xlim(0, longest * 1.03)
    fig.text(
        0.05, 0.088, "Green   text events", color=GREEN, weight="bold", fontsize=10
    )
    fig.text(
        0.31,
        0.088,
        "Red   gap longer than 250 ms",
        color=RUST,
        weight="bold",
        fontsize=10,
    )
    fig.text(
        0.62,
        0.088,
        "Dashed   counter increased at scrape",
        color=RUST,
        weight="bold",
        fontsize=10,
    )
    finish(
        fig,
        "figures/pressure.png",
        "Counter timestamps are sampled. The counter reports events across all requests. Client timings do not identify which request was preempted.",
    )


if __name__ == "__main__":
    pressure()
