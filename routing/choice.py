"""An output-format intervention on fresh, counterbalanced routing directories."""

import argparse
import asyncio
import hashlib
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import CONTROL_FOOTER, CONTROL_HEADER, Board, append, clock, snapshot, write
from routing.capture import issue, launch_flags, prepare, settled
from routing.design import NOMINAL_S, SOURCES, WARM, cases

ORDER = (("free", "choice"), ("choice", "free"), ("choice", "free"), ("free", "choice"))
DESKS = ("Order tracking", "Billing dispute", "Product return", "Warranty claim")
LETTERS = "ABCD"
FILES = (*SOURCES, "routing/choice.py")


def hashes():
    return {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}


def directories(block):
    """Reuse the arrival clock only. Rotate desks to remove a fixed letter shortcut."""
    rng = random.Random(39611 + block)
    requests = []
    labels = list(LETTERS)
    for row in cases(block):
        i = row["i"]
        if i % 4 == 0:
            rng.shuffle(labels)
        shift = (i // 4 + block) % 4
        mapping = {k: DESKS[(j + shift) % 4] for j, k in enumerate(LETTERS)}
        code = f"C-{4000 + 100 * block + i}"
        answer = labels[i % 4]
        desk = mapping[answer]
        text = (
            "Assign this support ticket to the correct queue using its own directory. "
            "Return only the queue letter A, B, C or D.\n\n"
            + "\n".join(f"{letter} = {name}" for letter, name in mapping.items())
            + f"\n\nTicket {code}\nRequired department: {desk}\nQueue letter:"
        )
        requests.append(
            dict(
                i=i,
                ticket=code,
                desk=desk,
                shift=shift,
                expected=answer,
                scheduled_s=row["scheduled_s"],
                phase=row["phase"],
                prompt=CONTROL_HEADER + text + CONTROL_FOOTER,
            )
        )
    return requests


def intervention(body, mode):
    if mode == "free":
        return body.copy()
    if mode == "choice":
        return dict(body, structured_outputs={"choice": list(LETTERS)})
    raise ValueError("unrecognized treatment")


async def window(c, board, root, block, mode, flags):
    out = root / f"b{block}-{mode}"
    out.mkdir()
    specs = []
    for case in directories(block):
        row, request = await prepare(c, "vllm", case)
        specs.append((row, intervention(request, mode)))
    t = clock()
    warm = await asyncio.gather(*(issue(c, t, r, b) for r, b in specs[:WARM]))
    for r in warm:
        append(out / "warmup.jsonl", r)
    if any("error" in r for r in warm):
        raise RuntimeError("warm-up transport or protocol failure")
    await asyncio.sleep(2)
    cfg = dict(
        engine="vllm", block=block, mode=mode, flags=flags, files=hashes(), **board.spec
    )
    cfg["before"] = await snapshot(c)
    cfg["utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    origin = clock()

    def sample():
        point = board.sample()
        if point["core_c"] >= 83:
            raise RuntimeError("temperature ceiling")
        append(out / "gpu.jsonl", dict(s=round(clock() - origin, 6), **point))

    tasks = [asyncio.create_task(issue(c, origin, r, b)) for r, b in specs[WARM:]]
    remaining = set(tasks)
    sample()
    while remaining or clock() < origin + NOMINAL_S:
        if remaining:
            _, remaining = await asyncio.wait(
                remaining, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
            )
        else:
            await asyncio.sleep(max(0, min(0.2, origin + NOMINAL_S - clock())))
        sample()
    cfg["seconds"] = round(clock() - origin, 6)
    sample()
    rows = [t.result() for t in tasks]
    for r in rows:
        append(out / "requests.jsonl", r)
    cfg["after"] = await settled(c, "vllm", cfg["before"], rows)
    board.check(2500)
    write(out / "trial.json", cfg)
    (out / "COMPLETE").write_text("ok\n")
    print(
        block,
        mode,
        len(rows),
        "requests",
        sum("error" in r for r in rows),
        "errors",
        flush=True,
    )


async def capture(root, pid):
    root.mkdir(exist_ok=False, parents=True)
    board = Board()
    board.check(2500)
    flags = launch_flags(pid, "vllm")
    async with aiohttp.ClientSession(
        "http://127.0.0.1:18641", timeout=aiohttp.ClientTimeout(total=90)
    ) as c:
        for i, order in enumerate(ORDER):
            for mode in order:
                await window(c, board, root, i, mode, flags)
    (root / "COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/choice"))
    p.add_argument(
        "--pid",
        type=int,
        required=True,
        help="PID of the dedicated graph-enabled vLLM server",
    )
    args = p.parse_args()
    asyncio.run(capture(args.root, args.pid))
