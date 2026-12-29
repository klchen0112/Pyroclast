"""Spec-Bench runner for Pyroclast (stdlib Python 3, matches tools/bench.py style).

Streams requests sequentially against a running Pyroclast HTTP server (/v1/chat/completions)
using tools/data/spec_bench/question.jsonl (480 prompts across 6 canonical tasks:
mt_bench [80 2-turn prompts across 8 subcategories], translation [80], summarization [80],
qa [80], math_reasoning [80], rag [80]).

Examples:
    python3 tools/spec_bench.py --base http://127.0.0.1:18083 --per-task 10 \
        --label dflash2 --out docs/bench-results/2026-12-27-qwen4-dflash2-spec-bench/dflash2.json
    python3 tools/spec_bench.py --compare docs/bench-results/2026-12-27-qwen4-dflash2-spec-bench
"""
import argparse
import collections
import datetime
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "tools" / "data" / "spec_bench" / "question.jsonl"
MT_BENCH_SUBCATS = ("writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities")
TASKS = ("mt_bench", "translation", "summarization", "qa", "math_reasoning", "rag")


def task_of(category):
    return "mt_bench" if category in MT_BENCH_SUBCATS else category


def load_questions(path, per_task):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_task = collections.defaultdict(list)
    for row in rows:
        by_task[task_of(row["category"])].append(row)
    selected = []
    for task in TASKS:
        items = by_task[task]
        if per_task <= 0 or per_task >= len(items):
            selected.extend(items)
        elif task == "mt_bench":
            # Deterministic round-robin across the 8 MT-Bench subcategories.
            buckets = collections.defaultdict(list)
            for row in items:
                buckets[row["category"]].append(row)
            picked = []
            idx = 0
            while len(picked) < per_task:
                added = False
                for sub in MT_BENCH_SUBCATS:
                    if idx < len(buckets[sub]):
                        picked.append(buckets[sub][idx])
                        added = True
                        if len(picked) >= per_task:
                            break
                if not added:
                    break
                idx += 1
            selected.extend(picked)
        else:
            selected.extend(items[:per_task])
    return selected


def get_json(base, path):
    try:
        with urllib.request.urlopen(base.rstrip("/") + path, timeout=30) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code == 503:
            return json.load(e)
        raise


def stream_chat(base, body):
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    out = {
        "text": "", "think": "", "finish": None, "usage": None, "timings": None,
        "ttft_s": None, "total_s": None, "error": None,
    }
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    break
                chunk = json.loads(line[6:])
                out["usage"] = chunk.get("usage") or out["usage"]
                out["timings"] = chunk.get("timings") or out["timings"]
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta") or {}
                    now = time.monotonic() - t0
                    if delta.get("reasoning_content"):
                        out["think"] += delta["reasoning_content"]
                        if out["ttft_s"] is None:
                            out["ttft_s"] = now
                    if delta.get("content"):
                        out["text"] += delta["content"]
                        if out["ttft_s"] is None:
                            out["ttft_s"] = now
                    out["finish"] = choice.get("finish_reason") or out["finish"]
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["total_s"] = time.monotonic() - t0
    return out


def agg_stats(records):
    ok = [r for r in records if r["status"] in ("completed", "truncated")]
    gen_tokens = sum(r["predicted_n"] for r in ok)
    decode_tokens = sum(max(r["predicted_n"] - 1, 0) for r in ok)
    decode_s = sum(r["predicted_ms"] / 1000.0 for r in ok)
    draft_n = sum(r["draft_n"] for r in ok)
    draft_acc = sum(r["draft_n_accepted"] for r in ok)
    passes = sum(max(r["predicted_n"] - r["draft_n_accepted"], 1) for r in ok)
    prompt_n = sum(r["prompt_n"] for r in ok)
    prompt_s = sum(r["prompt_ms"] / 1000.0 for r in ok)
    tps_vals = [r["predicted_per_second"] for r in ok if r["predicted_per_second"] is not None]
    return {
        "turns": len(ok),
        "failed": len(records) - len(ok),
        "gen_tokens": gen_tokens,
        "prompt_n": prompt_n,
        "prompt_tps": prompt_n / prompt_s if prompt_s > 0 else None,
        "decode_s": decode_s,
        "decode_tps": decode_tokens / decode_s if decode_s > 0 else None,
        "median_tps": statistics.median(tps_vals) if tps_vals else None,
        "draft_n": draft_n,
        "draft_accepted": draft_acc,
        "passes": passes,
        "tok_per_pass": gen_tokens / passes if passes > 0 else None,
        "accept_rate": draft_acc / draft_n if draft_n > 0 else None,
    }


def run_benchmark(args):
    data_path = Path(args.data)
    questions = load_questions(data_path, args.per_task)
    health = get_json(args.base, "/health")
    models = get_json(args.base, "/v1/models")
    if health.get("engine") != "pyroclast" or health.get("status") != "ok":
        print(f"{args.base} is not a ready Pyroclast server: {health}", file=sys.stderr)
        return 2
    model_id = models["data"][0]["id"] if models.get("data") else "unknown"

    print(
        f"[{args.label}] Pyroclast {health.get('version')} at {args.base}: "
        f"{health.get('vram_experts')}/{health.get('total_experts')} experts in VRAM, "
        f"max_ctx={health.get('max_ctx')}, {len(questions)} questions (per_task={args.per_task})",
        flush=True,
    )

    # Warmup
    _ = stream_chat(args.base, {
        "messages": [{"role": "user", "content": "Reply with READY and nothing else."}],
        "temperature": 0.0,
        "seed": args.seed,
        "max_tokens": 16,
        "reasoning_effort": "none",
    })

    records = []
    outputs = []
    started = datetime.datetime.now(datetime.timezone.utc)
    for qi, q in enumerate(questions, 1):
        task = task_of(q["category"])
        messages = []
        for ti, turn in enumerate(q["turns"], 1):
            messages.append({"role": "user", "content": turn})
            body = {
                "messages": messages,
                "temperature": args.temperature,
                "seed": args.seed,
                "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
            }
            if args.temperature > 0:
                body["top_p"] = 0.95
            res = stream_chat(args.base, body)
            t = res["timings"] or {}
            pred_n = int(t.get("predicted_n") or 0)
            pred_ms = float(t.get("predicted_ms") or 0.0)
            prompt_n = int(t.get("prompt_n") or 0)
            prompt_ms = float(t.get("prompt_ms") or 0.0)
            draft_n = int(t.get("draft_n") or 0)
            draft_acc = int(t.get("draft_n_accepted") or 0)
            cache_n = int(t.get("cache_n") or 0)
            tps = t.get("predicted_per_second")
            status = "failed" if res["error"] or res["finish"] is None else ("truncated" if res["finish"] == "length" else "completed")
            sha = hashlib.sha256(res["text"].encode("utf-8")).hexdigest()[:16]
            key = f"{q['question_id']}-t{ti}"
            rec = {
                "key": key,
                "question_id": q["question_id"],
                "task": task,
                "category": q["category"],
                "turn": ti,
                "status": status,
                "finish_reason": res["finish"],
                "error": res["error"],
                "prompt_n": prompt_n,
                "prompt_ms": prompt_ms,
                "cache_n": cache_n,
                "predicted_n": pred_n,
                "predicted_ms": pred_ms,
                "predicted_per_second": tps,
                "draft_n": draft_n,
                "draft_n_accepted": draft_acc,
                "ttft_s": res["ttft_s"],
                "total_s": res["total_s"],
                "text_sha256": sha,
                "text_len": len(res["text"]),
                "snippet": res["text"][:120],
            }
            records.append(rec)
            outputs.append({
                "key": key,
                "question_id": q["question_id"],
                "task": task,
                "category": q["category"],
                "turn": ti,
                "text": res["text"],
                "reasoning": res["think"],
                "finish_reason": res["finish"],
                "timings": res["timings"],
                "usage": res["usage"],
                "error": res["error"],
            })
            messages.append({"role": "assistant", "content": res["text"]})
        if qi % 10 == 0 or qi == len(questions):
            ov = agg_stats(records)
            print(
                f"  [{qi}/{len(questions)}] {task}: decode={ov['decode_tps'] or 0:.1f} tok/s, "
                f"tok/pass={ov['tok_per_pass'] or 0:.2f}, accept={((ov['accept_rate'] or 0) * 100):.1f}%",
                flush=True,
            )

    summary = {
        "overall": agg_stats(records),
        "by_task": {task: agg_stats([r for r in records if r["task"] == task]) for task in TASKS if any(r["task"] == task for r in records)},
    }
    payload = {
        "protocol": "spec-bench-v1",
        "label": args.label,
        "started_utc": started.isoformat(),
        "elapsed_s": (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds(),
        "dataset": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        "per_task": args.per_task,
        "questions": len(questions),
        "turns": len(records),
        "settings": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "seed": args.seed,
            "reasoning_effort": args.reasoning_effort,
        },
        "server": {"model_id": model_id, "health": health},
        "summary": summary,
        "records": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    jsonl_path = out_path.with_suffix(".jsonl")
    jsonl_path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outputs), encoding="utf-8")

    ov = summary["overall"]
    print(
        f"[{args.label}] DONE: {ov['turns']} turns ({ov['failed']} failed), "
        f"{ov['gen_tokens']} tokens, decode={ov['decode_tps']:.1f} tok/s (median {ov['median_tps']:.1f}), "
        f"tok/pass={ov['tok_per_pass']:.2f}, accept={((ov['accept_rate'] or 0) * 100):.1f}% -> {out_path}",
        flush=True,
    )
    return 0


def compare_dir(comp_path):
    d = Path(comp_path)
    modes = ("none", "mtp", "dflash2", "dmtp", "dspine2")
    data = {}
    for name in modes:
        p = d / f"{name}.json"
        if p.exists():
            data[name] = json.loads(p.read_text(encoding="utf-8"))
    if not data:
        print(f"no benchmark json files found in {d}", file=sys.stderr)
        return 2

    def match_counts(cand_name, ref_name):
        if cand_name not in data or ref_name not in data:
            return None
        ref = {r["key"]: r["text_sha256"] for r in data[ref_name]["records"]}
        cand = {r["key"]: r["text_sha256"] for r in data[cand_name]["records"]}
        keys = sorted(set(ref) & set(cand))
        exact = sum(ref[k] == cand[k] for k in keys)
        return exact, len(keys)

    lines = [
        "# Qwen4 35B-A3B Spec-Bench: DMTP vs DFlash2 vs MTP vs No-Draft",
        "",
        "- Machine: `i12400` (Intel i5-12400 6c/12t AVX2, 30 GiB RAM, AMD Radeon RX 7900 XTX `gfx1100` 24 GiB VRAM, ROCm 10.2)",
        "- Model: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`--table disk --reserve 2`)",
        "- Dataset: [`tools/data/spec_bench/question.jsonl`](../../../tools/data/spec_bench/question.jsonl) (`--per-task " + str(next(iter(data.values()))["per_task"]) + "`)",
    ]
    st = next(iter(data.values()))["settings"]
    lines.append(f"- Settings: `max_tokens={st['max_tokens']}`, `temperature={st['temperature']}`, `seed={st['seed']}`, `reasoning_effort={st['reasoning_effort']}`")
    for name in modes:
        if name in data:
            h = data[name]["server"]["health"]
            lines.append(f"- `{name}`: {h.get('vram_experts')}/{h.get('total_experts')} experts in VRAM, `max_ctx={h.get('max_ctx')}`, Pyroclast `{h.get('version')}`")
    lines.append("")

    # Greedy exactness check
    for name in ("mtp", "dflash2", "dmtp", "dspine2"):
        m = match_counts(name, "none")
        if m is not None:
            lines.append(f"- Exact output SHA-256 match (`{name}` vs `none`): **{m[0]}/{m[1]}** turns")
    lines.append("")

    active = [m for m in ("mtp", "dflash2", "dmtp", "dspine2") if m in data]
    labels = {"mtp": "MTP", "dflash2": "DFlash2", "dmtp": "DMTP", "dspine2": "DSpine2"}
    header = "| Task | Turns | Tokens | None (tok/s) | " + " | ".join(f"{labels[m]} (tok/s / speedup / tok/pass / acc)" for m in active) + " |"
    sep = "| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in active) + " |"
    lines.extend([header, sep])

    def fmt_cell(stats, base_tps):
        if stats is None or stats["decode_tps"] is None:
            return "-"
        spd = f"{stats['decode_tps'] / base_tps:.2f}x" if base_tps else "-"
        tpp = f"{stats['tok_per_pass']:.2f}" if stats["tok_per_pass"] is not None else "-"
        acc = f"{stats['accept_rate'] * 100:.1f}%" if stats["accept_rate"] is not None else "-"
        return f"{stats['decode_tps']:.1f} / {spd} / {tpp} / {acc}"

    def add_row(label, task_key=None):
        get_s = lambda name: (data[name]["summary"]["overall"] if task_key is None else data[name]["summary"]["by_task"].get(task_key)) if name in data else None
        sn = get_s("none")
        base_tps = sn["decode_tps"] if sn else None
        ref = next((get_s(m) for m in reversed(active) if get_s(m)), sn)
        turns = ref["turns"] if ref else 0
        toks = ref["gen_tokens"] if ref else 0
        none_s = f"{sn['decode_tps']:.1f}" if sn and sn["decode_tps"] is not None else "-"
        cells = " | ".join(fmt_cell(get_s(m), base_tps) for m in active)
        lines.append(f"| **{label}** | {turns} | {toks} | {none_s} | {cells} |")

    for task in TASKS:
        if any(task in data[n]["summary"]["by_task"] for n in data):
            add_row(task, task)
    add_row("overall", None)
    lines.append("")
    lines.append("Run full 480-question suite with: `python3 tools/spec_bench.py --base http://127.0.0.1:18083 --per-task 0 --max-tokens 512 --temperature 0 --reasoning-effort none --label <mode> --out <out.json>`")
    text = "\n".join(lines) + "\n"
    (d / "README.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--compare", help="Directory containing none.json, mtp.json, dflash2.json, dmtp.json")
    ap.add_argument("--base", default="http://127.0.0.1:18083")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--per-task", type=int, default=0, help="0 = all 480 questions; >0 = first N per task (round-robin on MT-Bench)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="spec_bench.json")
    args = ap.parse_args()
    if args.compare:
        return compare_dir(args.compare)
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
