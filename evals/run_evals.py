"""Offline eval: run the real Formulator -> checks -> Critic -> solver pipeline on gold problems.

Each case is run k times. A run passes when the solver status matches and, for solvable cases,
the objective matches the gold value (relative tolerance 0.5%). Approval is automatic here;
in the app a person approves the rules.

  uv run python evals/run_evals.py --suite cases --k 3
  uv run python evals/run_evals.py --suite nl4opt --k 3 --limit 20
  uv run python evals/run_evals.py --suite cases --k 3 --no-critic        # ablation
  uv run python evals/run_evals.py --suite cases --k 3 --rung 0           # no escalation
  uv run python evals/run_evals.py --suite nl4opt --offset 20 --limit 20  # the 20 NL4Opt problems not used before

Baselines (same problems, same scoring):
  --mode direct              Gemini answers by itself, no solver (status + objective). --rung picks model/effort
                             from the ladder; default is the strongest rung, to be fair to the baseline.
  --mode single-shot         one Formulator draft, no Critic, no retries, no escalation, then the solver.

Writes evals/results/<name>.json and prints a Markdown summary with pass@1, pass@k, pass^k,
cost and latency per task.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pipeline  # noqa: E402
from datafiles import parse_upload  # noqa: E402
from typing import Literal  # noqa: E402
from agents import Agent, AgentOutputSchema  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
import modeling  # noqa: E402
from pipeline import RunContext  # noqa: E402
from modeling import OptModel  # noqa: E402

SUITES = {
    "cases": "feasible_cases.jsonl",
    "nl4opt": "nl4opt_40.jsonl",
    "industryor": "industryor_easy_medium.jsonl",
}
REL_TOL = 5e-3


def load(suite: str, limit: int | None, offset: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / "evals/data" / SUITES[suite]).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[offset:]
    return rows[:limit] if limit else rows


def case_tables(case: dict) -> list:
    return [parse_upload(f, (ROOT / "static/examples" / f).read_bytes()) for f in case.get("attachments", [])]


def objective_matches(got, want) -> bool:
    if got is None or want is None:
        return False
    return math.isclose(float(got), float(want), rel_tol=REL_TOL, abs_tol=1e-6)


DirectAnswer, DIRECT = pipeline.DirectAnswer, pipeline.DIRECT


async def run_direct(case: dict, rung: int) -> dict:
    """Baseline: the LLM alone, no solver and no checks."""
    ctx = RunContext()
    t0 = time.monotonic()
    out = {"id": case["id"], "passed": False}
    model, effort = pipeline.LADDER[rung]
    convo = "\n\n".join(f"[User] {t}" for t in case["turns"])
    for t in case_tables(case):  # the LLM alone gets the full table as text
        convo += f"\n\nAttached table {t.name}:\n" + "\n".join(",".join(r) for r in [t.columns, *t.rows])
    try:
        ans = await pipeline.run_agent(ctx, DIRECT, model, effort, convo, note="direct baseline")
        out.update(status=ans.status, objective=ans.objective)
        ok = ans.status == case["expected_status"]
        if ok and case["expected_status"] == "optimal":
            ok = objective_matches(ans.objective, case["expected_objective"])
        out["passed"] = ok
        if not ok:
            out["failure"] = f"got {ans.status} {ans.objective}, want {case['expected_status']} {case.get('expected_objective')}"
    except Exception as exc:
        out["failure"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    out.update(seconds=round(time.monotonic() - t0, 2), usd=round(ctx.usd, 6), tokens=ctx.tokens_in + ctx.tokens_out,
               llm_calls=ctx.cost()["llm_calls"], formulator_attempts=0, escalated=False, check_failures=0,
               trace=[{k: (v[:400] if isinstance(v, str) else v) for k, v in e.items()} for e in ctx.trace])
    return out


async def run_once(case: dict, use_critic: bool, rung: int | None) -> dict:
    ctx = RunContext(use_critic=use_critic, fixed_rung=rung, tables=case_tables(case))
    t0 = time.monotonic()
    messages: list[dict] = []
    model = None
    out = {"id": case["id"], "passed": False}
    try:
        for turn in case["turns"]:
            messages.append({"role": "user", "content": turn})
            r = await pipeline.formulate(ctx, messages, model)
            if r["action"] != "model":
                out.update(failure=f"formulator returned {r['action']}: {r.get('message', '')[:200]}")
                break
            model = OptModel.model_validate(r["model"])
            messages.append({"role": "assistant", "content": r["message"]})
            out["critic"] = r["critic"]["verdict"]
        else:
            compiled = modeling.compile_model(model, ctx.tables)
            result = await asyncio.to_thread(modeling.solve, compiled)
            out.update(status=result["status"], objective=result.get("objective"))
            ok = result["status"] == case["expected_status"] or (
                case["expected_status"] == "optimal" and result["status"] == "feasible")
            if ok and case["expected_status"] == "optimal":
                ok = objective_matches(result.get("objective"), case["expected_objective"])
            if ok and case["expected_status"] == "infeasible":
                diag = await asyncio.to_thread(modeling.diagnose, compiled)
                out["conflict"] = diag["conflict"]
                # Ties are possible (several rules can each be loosened by 1), so match on label + location.
                where = " ".join(f"{x['rule']} {x['where']}" for x in diag["relaxation"]).lower()
                out["relaxation"] = diag["relaxation"]
                # Each entry is a list of alternatives, e.g. [["tue"], ["am", "morning"]].
                needed = case.get("checks", {}).get("relaxation_mentions", [])
                size = case.get("checks", {}).get("conflict_size")
                ok = (diag["kind"] == "rules" and all(any(a in where for a in alts) for alts in needed)
                      and (size is None or len(diag["conflict"]) == size))
            out["passed"] = ok
            if not ok:
                out["failure"] = f"got {result['status']} {result.get('objective')}, want {case['expected_status']} {case.get('expected_objective')}"
    except Exception as exc:  # a crash is a failed sample, not a failed eval run
        out["failure"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    out["final_model"] = model.model_dump(mode="json") if model is not None else None
    out["trace"] = [{k: (v[:400] if isinstance(v, str) else v) for k, v in e.items()} for e in ctx.trace]
    formulator_calls = [e for e in ctx.trace if e["agent"] == "formulator" and "model" in e]
    out.update(seconds=round(time.monotonic() - t0, 2), usd=round(ctx.usd, 6),
               tokens=ctx.tokens_in + ctx.tokens_out, llm_calls=ctx.cost()["llm_calls"],
               formulator_attempts=len(formulator_calls),
               escalated=len({(e["model"], e["effort"]) for e in formulator_calls}) > 1,
               check_failures=sum(1 for e in ctx.trace if e["agent"] == "checks" and not e.get("ok")))
    return out


def comb(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def pass_at_k(n, c, k):
    """Chance at least one of k samples passes (unbiased estimator from n samples, c correct)."""
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n, c, k):
    """Chance all k samples pass (reliability)."""
    return comb(c, k) / comb(n, k)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), default="cases")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--rung", type=int, help="pin the escalation ladder to one rung")
    ap.add_argument("--offset", type=int, default=0, help="skip the first N problems of the suite")
    ap.add_argument("--mode", choices=["full", "single-shot", "direct"], default="full")
    ap.add_argument("--name")
    args = ap.parse_args()

    cases = load(args.suite, args.limit, args.offset)
    if args.mode == "single-shot":
        pipeline.MAX_ATTEMPTS = 1
        args.no_critic = True
        args.rung = 0 if args.rung is None else args.rung
    sem = asyncio.Semaphore(args.concurrency)

    async def guarded(case):
        async with sem:
            if args.mode == "direct":
                return await run_direct(case, len(pipeline.LADDER) - 1 if args.rung is None else args.rung)
            return await run_once(case, not args.no_critic, args.rung)

    jobs = [guarded(c) for c in cases for _ in range(args.k)]
    runs = await asyncio.gather(*jobs)
    by_case: dict[str, list[dict]] = {}
    for r in runs:
        by_case.setdefault(r["id"], []).append(r)

    n = args.k
    per_case = []
    for cid, rs in by_case.items():
        c = sum(r["passed"] for r in rs)
        per_case.append({"id": cid, "correct": c, "n": n, "failures": [r.get("failure") for r in rs if not r["passed"]]})
    summary = {
        "suite": args.suite, "mode": args.mode, "offset": args.offset, "cases": len(by_case), "k": n,
        "critic": not args.no_critic, "rung": args.rung,
        "pass@1": statistics.mean(pass_at_k(n, p["correct"], 1) for p in per_case),
        f"pass@{n}": statistics.mean(pass_at_k(n, p["correct"], n) for p in per_case),
        f"pass^{n}": statistics.mean(pass_hat_k(n, p["correct"], n) for p in per_case),
        "usd_per_task_mean": statistics.mean(r["usd"] for r in runs),
        "usd_per_task_p90": sorted(r["usd"] for r in runs)[int(0.9 * (len(runs) - 1))],
        "seconds_per_task_mean": statistics.mean(r["seconds"] for r in runs),
        "llm_calls_mean": statistics.mean(r["llm_calls"] for r in runs),
        "escalated_rate": statistics.mean(r["escalated"] for r in runs),
        "check_failure_rate": statistics.mean(r["check_failures"] > 0 for r in runs),
    }
    name = args.name or f"{args.suite}_{args.mode}_k{n}{'_nocritic' if args.no_critic and args.mode == 'full' else ''}{'' if args.rung is None else f'_rung{args.rung}'}"
    out_dir = ROOT / "evals/results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps({"summary": summary, "per_case": per_case, "runs": runs}, indent=1, default=str), encoding="utf-8")

    print(f"\n## {name}\n")
    for key, val in summary.items():
        print(f"- **{key}**: {round(val, 4) if isinstance(val, float) else val}")
    print("\n| case | correct |\n|---|---|")
    for p in per_case:
        print(f"| {p['id']} | {p['correct']}/{p['n']} |")
    fails = [(p["id"], f) for p in per_case for f in p["failures"] if f]
    if fails:
        print("\nFailures:")
        for cid, f in fails[:30]:
            print(f"- {cid}: {f}")


if __name__ == "__main__":
    asyncio.run(main())
