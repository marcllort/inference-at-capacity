"""Reconcile client budgets with server counters. Report cache reuse and engine drift."""

import argparse
import json
from pathlib import Path
from statistics import median

from analyze import benchmark_configs, lines, quantile, read, save
from scripts.verify_control import verify
from scripts.chat_check import verify as chat_verify


def delta(trial, name):
    key = "vllm:" + name
    diff = trial["after"][key] - trial["before"][key]
    if diff < 0:
        raise ValueError("counter reset within a trial")
    return diff


def metrics(trial, rs):
    calls = delta(trial, "request_queue_time_seconds_count")
    prompt = delta(trial, "prompt_tokens_total")
    generated = delta(trial, "generation_tokens_total")
    queries = delta(trial, "prefix_cache_queries_total")
    hits = delta(trial, "prefix_cache_hits_total")
    if hits > queries:
        raise ValueError("impossible cache counters")
    usage = (
        sum(r["cached"] for r in rs)
        if all(r.get("cached") is not None for r in rs)
        else None
    )
    good = (
        calls == len(rs)
        and prompt == sum(r["input_tokens"] for r in rs)
        and generated == sum(r["output_tokens"] for r in rs)
    )
    return dict(
        calls=calls,
        prompt=prompt,
        generated=generated,
        aligned=good,
        cache_queries=queries,
        cache_hits=hits,
        cached_usage=usage,
        cache_delta=None if usage is None else hits - usage,
        preemptions=delta(trial, "num_preemptions_total"),
        queue_s=delta(trial, "request_queue_time_seconds_sum"),
        prefill_s=delta(trial, "request_prefill_time_seconds_sum"),
        decode_s=delta(trial, "request_decode_time_seconds_sum"),
    )


def phases(path):
    cfg, groups = read(path)
    detail = []
    summary = []
    for level, group in sorted(groups.items()):
        rows = [r for t, rs, samples in group for r in rs]
        if cfg["unique_trials"] and len({r["prompt_sha256"] for r in rows}) != len(
            rows
        ):
            raise ValueError("repeated prompt")
        counters = []
        for t, rs, _ in group:
            data = metrics(t, rs)
            counters.append(data)
            detail.append(dict(run=path.name, trial=t["trial"], level=level, **data))

        def total(k):
            return sum(r[k] for r in counters)

        def mean_time(k):
            return 1000 * total(k) / total("calls") if total("calls") else None

        cached = [r["cached"] for r in rows if r.get("cached") is not None]
        if any(c < 0 or c > cfg["input"] for c in cached):
            raise ValueError("impossible hit count")
        summary.append(
            dict(
                run=path.name,
                level=level,
                n=len(rows),
                aligned_trials=sum(x["aligned"] for x in counters),
                trials=len(counters),
                queue_mean_ms=mean_time("queue_s"),
                prefill_mean_ms=mean_time("prefill_s"),
                decode_mean_ms=mean_time("decode_s"),
                preemptions=total("preemptions"),
                hit_pct=100 * total("cache_hits") / total("cache_queries")
                if total("cache_queries")
                else None,
                client_hit_pct=100 * sum(cached) / (len(rows) * cfg["input"])
                if len(cached) == len(rows)
                else None,
                median_cached_tokens=median(cached) if cached else None,
                p95_cached_tokens=quantile(cached, 0.95) if cached else None,
                client_first_mean_ms=sum(r["ttft_ms"] for r in rows) / len(rows),
            )
        )
    return detail, summary


def answers(path):
    data = {}
    for row in lines(path / "requests.jsonl"):
        trial = row["trial"]
        key = (trial, row["i"])
        if key in data:
            raise ValueError("duplicate key")
        data[key] = (row["prompt_sha256"], row["text_sha256"])
    return data


def paired(a, b):
    first = answers(a)
    second = answers(b)
    if {k: x[0] for k, x in first.items()} != {k: x[0] for k, x in second.items()}:
        raise ValueError("workload order differs")
    return dict(
        baseline=a.name,
        candidate=b.name,
        n=len(first),
        identical_text=sum(v == second[k] for k, v in first.items()),
    )


def low_reuse_check(root, dest):
    """Post-hoc sensitivity only. Retain the full sample in the primary comparison."""
    paths = [root / "low-off", root / "low-on"]
    observations = []
    for path in paths:
        cfg, groups = read(path)
        observations.append(
            {
                (r["trial"], r["i"]): (level, r)
                for level, group in groups.items()
                for _, rows, _ in group
                for r in rows
            }
        )
    base, changed = observations
    if base.keys() != changed.keys():
        raise ValueError("unmatched low-reuse prompts")
    checks = []
    for level in sorted({v[0] for v in changed.values()}):
        keys = [k for k, (load, r) in changed.items() if load == level]
        kept = [k for k in keys if changed[k][1]["cached"] == 0]
        if not kept:
            raise ValueError("no uncached pairs")
        for path, db in zip(paths, observations, strict=True):
            checks.append(
                dict(
                    run=path.name,
                    level=level,
                    all_n=len(keys),
                    paired_exclusions=len(keys) - len(kept),
                    retained_n=len(kept),
                    all_ttft95_ms=quantile([db[k][1]["ttft_ms"] for k in keys], 0.95),
                    no_hit_ttft95_ms=quantile(
                        [db[k][1]["ttft_ms"] for k in kept], 0.95
                    ),
                )
            )
    save(dest / "reuse-sensitivity.csv", checks)


def format_checks(root, dest):
    formatted = sorted(root.glob("format-*.jsonl"))
    if not formatted:
        raise ValueError("missing behavior checks")
    chat_verify(formatted)
    summary = []
    for p in formatted:
        dataset = lines(p)
        for version in ("plain", "chat"):
            rs = [r for r in dataset if r["mode"] == version]
            if not rs:
                continue
            summary.append(
                dict(
                    launch=p.stem.removeprefix("format-"),
                    condition=version,
                    n=len(rs),
                    cap=rs[0]["cap"],
                    exact=sum(r["answer"] == r["expected"] for r in rs),
                    truncated=sum(r["reason"] == "length" for r in rs),
                    output_tokens=sum(r["output_tokens"] for r in rs),
                )
            )
    save(dest / "format.csv", summary)


def tokens(path):
    cfg, groups = read(path)
    engine = cfg["engine"]
    prefix = "llamacpp:" if engine == "llama" else engine + ":"
    prompt = prefix + "prompt_tokens_total"
    output = prefix + (
        "tokens_predicted_total" if engine == "llama" else "generation_tokens_total"
    )
    out = []
    for level, group in sorted(groups.items()):
        for t, rs, _ in group:
            inp = t["after"][prompt] - t["before"][prompt]
            generated = t["after"][output] - t["before"][output]
            if min(inp, generated) < 0:
                raise ValueError("counter reset")
            n = sum(r["input_tokens"] for r in rs)
            m = sum(r["output_tokens"] for r in rs)
            out.append(
                dict(
                    run=path.name,
                    trial=t["trial"],
                    level=level,
                    client_input=n,
                    engine_input=inp,
                    client_generated=m,
                    engine_generated=generated,
                    aligned=n == inp and m == generated,
                )
            )
    return out


def rescore(group, first_ms, token_ms):
    seconds = sum(t["seconds"] for t, _, _ in group)
    matches = [
        sum(
            "error" not in r and r["ttft_ms"] <= first_ms and r["tpot_ms"] <= token_ms
            for r in rows
        )
        for _, rows, _ in group
    ]
    n = sum(len(rows) for _, rows, _ in group)
    return dict(
        n=n,
        passed=sum(matches),
        pass_pct=100 * sum(matches) / n,
        min_pass=min(matches),
        max_pass=max(matches),
        good_req_s=sum(matches) / seconds,
        cost_per_1k_good=seconds * 1000 / 3600 / sum(matches) if sum(matches) else None,
    )


def sensitivity(root, dest):
    """Post-hoc economic sensitivity, no extra GPU runs or threshold optimization."""
    rows = []
    for run in ("float-eager", "float-sglang"):
        _, groups = read(root / run)
        group = groups[8]
        for field, levels in (
            ("first", range(50, 221)),
            ("token", (i / 10 for i in range(160, 301))),
            ("primary", [750]),
        ):
            for limit in levels:
                first, token = (750, limit) if field == "token" else (limit, 35)
                rows.append(
                    dict(
                        run=run,
                        axis=field,
                        first_ms=first,
                        token_ms=token,
                        **rescore(group, first, token),
                    )
                )
    save(dest / "contracts.csv", rows)


def run(root, dest, checks=Path("compatibility")):
    dest.mkdir(exist_ok=True, parents=True)
    compare = []
    for members in [
        ["engine-llama", "engine-vllm", "engine-sglang"],
        ["engine-vllm", "float-eager"],
        ["float-eager", "float-sglang"],
        ["engine-sglang", "float-sglang"],
        ["float-no-graph", "float-graph"],
        ["float-sglang", "float-sg-graph"],
        ["float-graph", "float-sg-graph"],
        ["cache-off", "cache-on"],
        ["low-off", "low-on"],
    ]:
        paths = [root / name for name in members]
        verify(paths)
        for candidate in paths[1:]:
            compare.append(paired(paths[0], candidate))
    save(dest / "agreement.csv", compare)
    server_rows = []
    raw = []
    combined = []
    for cfg in benchmark_configs(root):
        if cfg.parent.name.startswith(("engine-", "float-")):
            server_rows.extend(tokens(cfg.parent))
        if json.loads(cfg.read_text())["engine"] != "vllm":
            continue
        detail, summary = phases(cfg.parent)
        raw += detail
        combined += summary
    save(dest / "budget-audit.csv", server_rows)
    save(dest / "metrics.csv", raw)
    save(dest / "phases.csv", combined)
    format_checks(checks, dest)
    low_reuse_check(root, dest)
    sensitivity(root, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--checks", type=Path, default=Path("compatibility"))
    a = p.parse_args()
    run(a.root, a.dest, a.checks)
