"""A finite trace simulator for a bucketed support API.

Every worker admits one homogeneous wave at a time and waits for it to drain.
No claim of simulating a continuous-batching scheduler inside the engine.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import heapq
import itertools
import json
import random

# Input tokens, output tokens, first-text budget (s), completion budget (s).
CLASSES = {"ticket": (192, 48, 0.75, 2.0), "history": (768, 96, 2.0, 5.0)}
BATCH_LIMIT = 4
HOLD = 0.040
FIXED_QUEUE = 40


@dataclass(frozen=True)
class Request:
    at: float
    i: int
    kind: str


def arrivals(seed, segments, history=0.2):
    """Piecewise Poisson. Durations in seconds, rates in requests per second."""
    gen = random.Random(seed)
    trace = []
    offset = 0
    for duration, rate in segments:
        t = 0
        while rate > 0:
            t += gen.expovariate(rate)
            if t >= duration:
                break
            kind = "history" if gen.random() < history else "ticket"
            trace.append(Request(round(offset + t, 6), len(trace), kind))
        offset += duration
    return trace, offset


class Queue:
    def __init__(self):
        self.by_class = {k: deque() for k in CLASSES}

    def __len__(self):
        return sum(map(len, self.by_class.values()))

    def push(self, request):
        self.by_class[request.kind].append(request)

    def next(self, now, policy="oldest", limit=BATCH_LIMIT, hold=HOLD):
        """Return a wave or its next wakeup. Queue before shedding is bounded."""
        nonempty = [q for q in self.by_class.values() if q]
        if not nonempty:
            return [], None
        if policy == "deadline":
            q = min(nonempty, key=lambda v: v[0].at + CLASSES[v[0].kind][2])
        elif policy == "oldest":
            q = min(nonempty, key=lambda v: v[0].at)
        else:
            raise ValueError(policy)
        due = q[0].at + hold
        if len(q) < limit and now < due:
            return [], due
        return [q.popleft() for _ in range(min(limit, len(q)))], None


def result(r, replica, when, first, last, status="ok"):
    kind = r.kind
    ttft = first - r.at if first is not None else None
    e2e = last - r.at if last is not None else None
    passed = status == "ok" and ttft <= CLASSES[kind][2] and e2e <= CLASSES[kind][3]
    return dict(
        i=r.i,
        kind=kind,
        at=r.at,
        replica=replica,
        started=when,
        wait_s=when - r.at,
        ttft_s=ttft,
        e2e_s=e2e,
        passed=passed,
        status=status,
    )


def profiles(path):
    table = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        w = json.loads(line)
        table[w["kind"], len(w["rows"])].append(w)
    for k in CLASSES:
        for b in range(1, BATCH_LIMIT + 1):
            if not table[k, b]:
                raise ValueError(f"no calibration for {k} x {b}")
    return table


def simulate(
    trace,
    duration,
    table,
    seed,
    replicas=1,
    policy="oldest",
    fault=None,
    ceiling=None,
    boot=45.0,
    hold=HOLD,
    queue_size=FIXED_QUEUE,
    limit=BATCH_LIMIT,
):
    """A central FIFO per class, capacity per replica, no inter-GPU speedup.

    The outage kills in-flight requests on replica zero without retry. A scale-out
    check runs every 5 s. A queue of at least two adds one paid replica at a time.
    No scale-in during this short window, including drain.
    """
    if not (
        1 <= limit <= BATCH_LIMIT
        and replicas >= 1
        and (ceiling or replicas) >= replicas
        and duration > 0
        and hold >= 0
        and boot >= 0
        and queue_size >= 1
    ):
        raise ValueError("invalid serving configuration")
    if len(set(r.i for r in trace)) != len(trace) or any(
        r.at < 0 or r.at >= duration for r in trace
    ):
        raise ValueError("invalid trace")
    events = []
    ids = itertools.count()
    draws = defaultdict(int)
    pools = {}
    for k, values in table.items():
        draw = random.Random(f"{seed}/{k[0]}/{k[1]}")
        pools[k] = draw

    def add(t, kind, info=None):
        heapq.heappush(events, (t, next(ids), kind, info))

    for req in trace:
        add(req.at, "arrival", req)
    if fault:
        if not 0 <= fault[0] < fault[1]:
            raise ValueError("fault must have a positive duration")
        add(fault[0], "fail", 0)
        add(fault[1], "ready", 0)
    if ceiling and ceiling > replicas:
        add(5, "scale")
    ready = set(range(replicas))
    starts = [0.0] * replicas
    active = {}
    rows = {}
    q = Queue()
    backlog = 0
    waves = 0
    end = duration
    while events:
        now, _, typ, obj = heapq.heappop(events)
        if typ == "arrival":
            if len(q) >= queue_size:
                rows[obj.i] = result(obj, None, now, None, None, "rejected")
            else:
                q.push(obj)
        elif typ == "fail":
            ready.discard(obj)
            for req in active.pop(obj, ([], None))[0]:
                if rows[req.i]["e2e_s"] + req.at > now:
                    rows[req.i] = result(
                        req, obj, rows[req.i]["started"], None, None, "lost"
                    )
        elif typ == "ready":
            ready.add(obj)
        elif typ == "done":
            idx, wave_id = obj
            if idx in active and active[idx][1] == wave_id:
                del active[idx]
                end = max(end, now)
        elif typ == "scale":
            if len(q) >= 2 and len(starts) < ceiling:
                add(now + boot, "ready", len(starts))
                starts.append(now)
            if now + 5 < duration and len(starts) < ceiling:
                add(now + 5, "scale")
        backlog = max(backlog, len(q))
        for idx in sorted(ready - active.keys()):
            wave, due = q.next(now, policy, limit, hold)
            if not wave:
                if due is not None:
                    add(due, "timer")
                break
            k = wave[0].kind, len(wave)
            profile = pools[k].choice(table[k])
            draws[k] += 1
            waves += 1
            active[idx] = (wave, waves)
            for req, measure in zip(wave, profile["rows"], strict=True):
                rows[req.i] = result(
                    req, idx, now, now + measure["first"], now + measure["last"]
                )
            add(now + profile["duration"], "done", (idx, waves))
    if len(rows) != len(trace) or active or q:
        raise RuntimeError("requests not conserved")
    billed = sum(end - t for t in starts)
    meta = dict(
        seconds=end,
        billable_gpu_s=billed,
        peak_replicas=len(starts),
        starts=starts,
        peak_queue=backlog,
        waves=waves,
    )
    return [rows[r.i] for r in trace], meta
