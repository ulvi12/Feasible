"""The eval harness itself: gold models must pass, and the pass@k math must be right."""
import asyncio
import json
import sys
from pathlib import Path

import pipeline as agents
from fakes import use_script

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
import run_evals  # noqa: E402

CASES = run_evals.load("cases", None)


def gold_script(case):
    gold = json.loads((ROOT / "evals/gold" / f"{case['id']}.json").read_text(encoding="utf-8"))

    async def fake(model, effort, system, user, schema_name):
        if schema_name == "TopicCheck":
            return {"on_topic": True, "reason": "ok"}, {"in": 1, "out": 1}
        if schema_name == "FormulatorReply":
            return {"action": "model", "message": "ok", "model": gold}, {"in": 10, "out": 10}
        return {"verdict": "approve", "issues": [], "notes_for_user": []}, {"in": 10, "out": 10}
    return fake


def test_every_gold_model_passes_its_own_case(monkeypatch):
    for case in CASES:
        use_script(monkeypatch, gold_script(case))
        r = asyncio.run(run_evals.run_once(case, use_critic=True, rung=None))
        assert r["passed"], (case["id"], r.get("failure"))


def test_wrong_model_fails(monkeypatch):
    case = next(c for c in CASES if c["id"] == "bakery_revenue")
    gold = json.loads((ROOT / "evals/gold/bakery_revenue.json").read_text(encoding="utf-8"))
    gold["constraints"][3]["expr"] = "c <= 120"  # misread demand cap

    async def fake(model, effort, system, user, schema_name):
        if schema_name == "TopicCheck":
            return {"on_topic": True, "reason": "ok"}, {"in": 1, "out": 1}
        if schema_name == "FormulatorReply":
            return {"action": "model", "message": "ok", "model": gold}, {"in": 1, "out": 1}
        return {"verdict": "approve", "issues": [], "notes_for_user": []}, {"in": 1, "out": 1}
    use_script(monkeypatch, fake)
    assert not asyncio.run(run_evals.run_once(case, True, None))["passed"]


def test_pass_at_k_math():
    assert run_evals.pass_at_k(3, 0, 1) == 0
    assert abs(run_evals.pass_at_k(3, 1, 1) - 1 / 3) < 1e-9
    assert run_evals.pass_at_k(3, 1, 3) == 1
    assert run_evals.pass_hat_k(3, 2, 3) == 0
    assert run_evals.pass_hat_k(3, 3, 3) == 1


def test_direct_baseline_scores_the_llms_own_answer(monkeypatch):
    case = next(c for c in CASES if c["id"] == "bakery_revenue")

    async def fake(model, effort, system, user, schema_name):
        assert schema_name == "DirectAnswer" and (model, effort) == agents.LADDER[-1]
        return {"status": "optimal", "objective": 406, "plan": "100 croissants, 8 loaves"}, {"in": 10, "out": 10}
    use_script(monkeypatch, fake)
    assert asyncio.run(run_evals.run_direct(case, len(agents.LADDER) - 1))["passed"]

    async def wrong(model, effort, system, user, schema_name):
        return {"status": "optimal", "objective": 420, "plan": "120 croissants"}, {"in": 10, "out": 10}
    use_script(monkeypatch, wrong)
    assert not asyncio.run(run_evals.run_direct(case, 3))["passed"]


def test_offset_selects_unseen_problems():
    first = run_evals.load("nl4opt", 20)
    rest = run_evals.load("nl4opt", 20, offset=20)
    assert len(rest) == 20 and not {c["id"] for c in first} & {c["id"] for c in rest}
