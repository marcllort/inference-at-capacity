"""Plot every scheduled routing request and the decision as a function of budget."""

import math
from pathlib import Path

from matplotlib.lines import Line2D

from chart import BLUE, GOLD, GREEN, GRID, INK, PAPER, RUST, finish, sheet
from routing.design import DEADLINE_S, ENGINES, NOMINAL_S, ORDER, TARGET
from routing.report import exact, good, group, latency, trial

ROOT = Path("results/routing")
NAMES = {"vllm": "vLLM", "sglang": "SGLang"}
COLORS = (BLUE, GREEN)


def timeline(groups):
    fig, axes = sheet(
        "17    /    Dispatch under load     •     Same prompts and clock     •     Four paired blocks",
        "Did the right answer reach the customer by the deadline?",
        "One mark per offer. The shaded interval has four arrivals per second. The two outside intervals each have one arrival per second.",
        height=6.9,
    )
    fig.subplots_adjust(bottom=0.215, wspace=0.23, left=0.082, right=0.949)
    top = max(latency(r) for g in groups for a in g for r in a["rows"])
    classes = [
        ("Correct in time", GREEN, "o"),
        ("Correct but late", GOLD, "s"),
        ("Wrong or incomplete", RUST, "x"),
    ]
    for ax, arms in zip(axes, groups):
        total = group(arms)
        ax.set_title(
            f"{NAMES[total['engine']]}     /     {total['good']} of {total['n']} qualify",
            loc="left",
        )
        ax.axvspan(8, 16, color=GRID, alpha=0.46, lw=0)
        ax.axhline(DEADLINE_S, color=INK, linestyle="--", linewidth=1.35)
        for i, (_, color, marker) in enumerate(classes):
            points = [
                r
                for a in arms
                for r in a["rows"]
                if (0 if good(r) else 1 if exact(r) else 2) == i
            ]
            ax.scatter(
                [r["scheduled_s"] for r in points],
                [latency(r) for r in points],
                s=25 if i < 2 else 35,
                color=color,
                marker=marker,
                alpha=0.77 if i < 2 else 0.9,
                linewidths=0.5 if i < 2 else 1.35,
                **({"edgecolor": PAPER} if i < 2 else {}),
                zorder=3,
            )
        ax.set_ylim(0, max(8, math.ceil(top * 1.06)))
        ax.set_xlim(-0.2, NOMINAL_S + 0.2)
        ax.set_xticks(range(0, NOMINAL_S + 1, 4))
        ax.set_xlabel("Planned arrival  /  s")
        ax.set_ylabel("Time from planned arrival to finish  /  s")
    legend = [
        Line2D([], [], lw=0, marker=marker, markersize=7, color=color, label=label)
        for label, color, marker in classes
    ]
    legend.append(
        Line2D([], [], color=INK, linestyle="--", label=f"{DEADLINE_S} s limit")
    )
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.5, 0.102), ncol=4)
    finish(
        fig,
        "figures/routing.png",
        "A passing answer must have the expected queue letter, a normal stop and an on-time finish. Overlapping marks can hide identical times.",
    )


def budget(groups):
    fig, axes = sheet(
        "18    /    Service contract     •     Fixed offers     •     Illustrative $1 per GPU-hour",
        "What changes if the customer can wait longer?",
        "Re-score the same responses. The dashed lines mark the original 6-second deadline and the 95% qualifying share required for release.",
        height=6.35,
    )
    fig.subplots_adjust(bottom=0.22, wspace=0.26)
    for ax, title in zip(
        axes,
        [
            "Correct and timely   /   %",
            "GPU cost per 1,000 qualifying replies   /   USD",
        ],
    ):
        ax.set_title(title, loc="left")
        ax.axvline(DEADLINE_S, color=INK, linestyle="--", lw=1.15)
        ax.set_xlabel("Deadline from scheduled arrival  /  s")
        ax.set_xlim(1.75, 12.25)
        ax.set_xticks(range(2, 13, 2))
    axes[0].axhline(TARGET * 100, color=INK, linestyle="--", lw=1.15)
    for i, (g, color) in enumerate(zip(groups, COLORS)):
        budgets = [group(g, d) for d in range(2, 13)]
        for ax, metric in zip(axes, ["good_pct", "usd_1k"]):
            ax.plot(
                [row["deadline_s"] for row in budgets],
                [row[metric] for row in budgets],
                marker=["s", "o"][i],
                color=color,
                lw=2,
                markersize=6,
                markeredgecolor=PAPER,
                markeredgewidth=0.8,
                label=NAMES[g[0]["engine"]],
            )
    axes[0].set_ylim(-2, 104)
    axes[0].set_yticks(range(0, 101, 20))
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.108))
    finish(
        fig,
        "figures/routing-price.png",
        "Exposure includes drain after each burst. No price is plotted when zero replies qualify. The example rate excludes startup and platform costs.",
    )


if __name__ == "__main__":
    groups = [[trial(ROOT, b, e) for b in range(len(ORDER))] for e in ENGINES]
    timeline(groups)
    budget(groups)
