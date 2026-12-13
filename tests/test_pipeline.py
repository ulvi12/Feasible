"""End-to-end pipeline with a scripted stand-in for Gemini (no network)."""
import asyncio
import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
import pipeline as agents
from fakes import Script, use_script

ROOT = Path(__file__).resolve().parents[1]
CAFE = json.loads((ROOT / "examples/cafe_model.json").read_text(encoding="utf-8"))
CAFE_REQUEST = ("I run a small café with 4 staff: Maria, Jon, Ana and Leo. We're open Monday to Friday with a morning and an "
                "afternoon shift. Mornings need exactly 2 people and afternoons exactly 1. Maria can't work Tuesdays. Jon and Ana "
                "shouldn't work the same shift. Everyone gets at least 1 day off. Keep the number of shifts as even as possible.")


def broken_cafe():
    m = copy.deepcopy(CAFE)
    m["constraints"][0]["expr"] = "sum(x[d,e,s] for e in E) >= need[s]"  # wrong index order
    return m


@pytest.fixture
def client():
    return TestClient(app_module.app)


def test_compile_error_escalates_and_critic_loop_then_approval_gate(monkeypatch, client):
    script = Script({
        "formulator": [
            {"action": "model", "message": "Draft.", "model": broken_cafe()},
            {"action": "model", "message": "Fixed.", "model": CAFE},
        ],
        "critic": [{"verdict": "approve", "issues": [], "notes_for_user": ["Assumed 2 shifts a day."]}],
        "explainer": [{"summary": "Everyone gets 4 shifts.", "suggestions": [
            {"title": "Give Leo Friday off", "request": "Give Leo Friday off."}]}],
    })
    use_script(monkeypatch, script)
    msgs = [{"role": "user", "content": CAFE_REQUEST}]
    r = client.post("/api/formulate", json={"messages": msgs}).json()
    assert r["action"] == "model"
    # First draft failed to compile, so the second attempt climbed one rung and got the error as feedback.
    f_calls = [c for c in script.calls if c["agent"] == "formulator"]
    assert (f_calls[0]["model"], f_calls[0]["effort"]) == agents.LADDER[0]
    assert (f_calls[1]["model"], f_calls[1]["effort"]) == agents.LADDER[1]
    assert "index order" in f_calls[1]["user"]
    assert r["critic"]["notes"] == ["Assumed 2 shifts a day."]
    assert any(e["agent"] == "checks" and e["ok"] is False for e in r["trace"])
    assert r["cost"]["llm_calls"] == 4 and r["cost"]["usd"] > 0  # topic guard + 2 drafts + critic

    # Not approved -> refused.
    body = {"messages": msgs, "model": r["model"], "approval_token": r["approval_token"], "approved": False}
    assert client.post("/api/solve", json=body).status_code == 403
    # Changed after review -> refused.
    tampered = copy.deepcopy(r["model"])
    tampered["params"][0]["entries"][0]["value"] = 0
    assert client.post("/api/solve", json={**body, "model": tampered, "approved": True}).status_code == 403
    # Approved and unchanged -> solved and explained.
    s = client.post("/api/solve", json={**body, "approved": True}).json()
    assert s["status"] == "optimal" and s["objective"] == 1
    assert s["views"][0]["title"] == "Weekly schedule"
    assert s["suggestions"][0]["title"] == "Give Leo Friday off"


def test_critic_revision_is_fed_back(monkeypatch, client):
    wrong = copy.deepcopy(CAFE)
    wrong["params"][0]["entries"][0]["value"] = 1  # mornings need 1 instead of 2
    script = Script({
        "formulator": [{"action": "model", "message": "d1", "model": wrong},
                       {"action": "model", "message": "d2", "model": CAFE}],
        "critic": [{"verdict": "revise", "issues": [{"label": "Each shift has exactly the staff it needs",
                                                     "problem": "Mornings need 2, model says 1.",
                                                     "fix": "Set need[AM] = 2."}], "notes_for_user": []},
                   {"verdict": "approve", "issues": [], "notes_for_user": []}],
    })
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    assert r["critic"]["verdict"] == "approve"
    assert "Set need[AM] = 2." in [c for c in script.calls if c["agent"] == "formulator"][1]["user"]
    assert r["model"]["params"][0]["entries"][0]["value"] == 2


def test_infeasible_solve_includes_diagnosis(monkeypatch, client):
    m = copy.deepcopy(CAFE)
    m["constraints"].insert(2, {"label": "Leo is off Monday and Tuesday", "kind": "rule", "source": "",
                                "forall": "for d in ['Mon','Tue'] for s in S", "expr": "x['Leo',d,s] == 0"})
    model = agents.OptModel.model_validate(m)
    script = Script({"explainer": [{"summary": "Tuesday morning can't be staffed.", "suggestions": []}]})
    use_script(monkeypatch, script)
    body = {"messages": [{"role": "user", "content": "Leo is off Mon and Tue"}], "model": model.model_dump(mode="json"),
            "approval_token": agents.sign(model), "approved": True}
    s = client.post("/api/solve", json=body).json()
    assert s["status"] == "infeasible"
    assert s["diagnosis"]["relaxation"][0]["where"] == "d=Tue, s=AM"
    assert "single_fixes" in script.calls[0]["user"]


def test_off_topic_is_declined(monkeypatch, client):
    use_script(monkeypatch, Script({"formulator": [
        {"action": "off_topic", "message": "I plan schedules and resources; I can't write poems.", "model": None}]}))
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": "write a poem"}]}).json()
    assert r["action"] == "off_topic" and "model" not in r


def test_router_starts_edits_cheap_and_long_requests_higher():
    small = agents.OptModel.model_validate(CAFE)
    assert agents.route([{"role": "user", "content": "Leo is off Friday."}], small)[0] == 0
    long = "If we open the second oven then we need 2 bakers. " * 10
    assert agents.route([{"role": "user", "content": long}], None)[0] == 1


def test_reasoning_summaries_are_kept_in_the_trace(monkeypatch, client):
    script = Script({"formulator": [{"action": "model", "message": "ok", "model": CAFE}],
                     "critic": [{"verdict": "approve", "issues": [], "notes_for_user": []}]},
                    usage={"in": 1000, "out": 200, "reasoning_tokens": 150, "thoughts": "**Mapping rules** I read four requirements."})
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    f = next(e for e in r["trace"] if e["agent"] == "formulator")
    assert f["reasoning_tokens"] == 150 and "Mapping rules" in f["thoughts"]


def test_unreadable_reply_is_still_charged_and_retried(monkeypatch, client):
    calls = {"n": 0}

    async def flaky(model, effort, system, user, schema_name):
        if schema_name == "TopicCheck":
            return {"on_topic": True, "reason": "ok"}, {"in": 0, "out": 0}
        if schema_name == "FormulatorReply":
            calls["n"] += 1
            if calls["n"] == 1:
                return '{"action": "model", "message": "unterminated', {"in": 5000, "out": 16000}
            return {"action": "model", "message": "ok", "model": CAFE}, {"in": 1000, "out": 200}
        return {"verdict": "approve", "issues": [], "notes_for_user": []}, {"in": 1000, "out": 200}
    use_script(monkeypatch, flaky)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    assert r["action"] == "model"
    assert r["cost"]["tokens_out"] == 16000 + 200 + 200
    assert any(e["agent"] == "checks" and e.get("problem") == "schema" for e in r["trace"])


def test_input_guardrail_stops_off_topic_requests(monkeypatch, client):
    script = Script({"topic": [{"on_topic": False, "reason": "asks for a poem"}],
                     "formulator": [{"action": "model", "message": "ok", "model": CAFE}]})
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": "write me a poem"}]}).json()
    assert r["action"] == "off_topic"
    assert any(e["agent"] == "guardrail" and e["tripped"] == "on_topic" for e in r["trace"])


def test_guardrail_skipped_for_edits(monkeypatch, client):
    script = Script({"formulator": [{"action": "model", "message": "ok", "model": CAFE}],
                     "critic": [{"verdict": "approve", "issues": [], "notes_for_user": []}]})
    use_script(monkeypatch, script)
    client.post("/api/formulate", json={"messages": [{"role": "user", "content": "Leo is off Friday"}], "model": CAFE})
    assert not any(c["agent"] == "topic" for c in script.calls)


def test_streamed_formulate_sends_progress_then_result(monkeypatch, client):
    script = Script({"formulator": [{"action": "model", "message": "ok", "model": CAFE}],
                     "critic": [{"verdict": "approve", "issues": [], "notes_for_user": []}]})
    use_script(monkeypatch, script)
    res = client.post("/api/formulate?stream=1", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]})
    assert res.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(l) for l in res.text.splitlines() if l.strip()]
    progress = [l["event"] for l in lines if l["type"] == "progress"]
    assert any(e["agent"] == "formulator" and e.get("phase") == "start" for e in progress)
    assert any(e["agent"] == "review" for e in progress)
    assert all("thoughts" not in e for e in progress)
    assert lines[-1]["type"] == "result" and lines[-1]["body"]["action"] == "model"


def test_tables_feed_the_model_and_are_covered_by_approval(monkeypatch, client):
    table = {"name": "products.csv", "columns": ["product", "price", "cap"],
             "rows": [["Croissant", "$3.50", "100"], ["Scone", "$2.75", "70"]]}
    model = {
        "title": "Bake", "sets": [{"name": "P", "from_table": {"table": "products", "column": "product"}}],
        "params": [{"name": "price", "index": ["P"], "from_table": {"table": "products", "key_columns": ["product"], "value_column": "price"}},
                   {"name": "cap", "index": ["P"], "from_table": {"table": "products", "key_columns": ["product"], "value_column": "cap"}}],
        "variables": [{"name": "q", "index": ["P"], "type": "integer", "meaning": "how many to bake"}],
        "constraints": [{"label": "Sales limits", "kind": "rule", "forall": "for p in P", "expr": "q[p] <= cap[p]"}],
        "objective": {"sense": "maximize", "expr": "sum(price[p]*q[p] for p in P)", "label": "Revenue"}}
    script = Script({"formulator": [{"action": "model", "message": "ok", "model": model}],
                     "critic": [{"verdict": "approve", "issues": [], "notes_for_user": []}],
                     "explainer": [{"summary": "ok", "suggestions": []}]})
    use_script(monkeypatch, script)
    msgs = [{"role": "user", "content": "Use my product list"}]
    r = client.post("/api/formulate", json={"messages": msgs, "tables": [table]}).json()
    assert r["action"] == "model"
    f_user = next(c for c in script.calls if c["agent"] == "formulator")["user"]
    assert "Table 'products' (2 rows)" in f_user and "Croissant | $3.50 | 100" in f_user
    assert r["formulation"]["params"][0]["entries"][0] == {"key": "Croissant", "value": "3.5"}
    body = {"messages": msgs, "model": r["model"], "approval_token": r["approval_token"], "approved": True}
    changed = {**table, "rows": [["Croissant", "$9.99", "100"], ["Scone", "$2.75", "70"]]}
    assert client.post("/api/solve", json={**body, "tables": [changed]}).status_code == 403
    s = client.post("/api/solve", json={**body, "tables": [table]}).json()
    assert s["status"] == "optimal" and s["objective"] == 3.5 * 100 + 2.75 * 70


def test_upload_parses_csv_and_rejects_other_files(client):
    ok = client.post("/api/parse_table", files={"file": ("staff.csv", b"name,hours\nMaria,20\n", "text/csv")})
    assert ok.json() == {"name": "staff.csv", "columns": ["name", "hours"], "rows": [["Maria", "20"]]}
    bad = client.post("/api/parse_table", files={"file": ("notes.pdf", b"%PDF", "application/pdf")})
    assert bad.status_code == 422


def test_examples_include_parsed_attachments(client):
    ex = client.get("/api/examples").json()
    with_data = [e for e in ex if e.get("attachments")]
    assert len(with_data) == len(ex) == 3  # every example comes with its spreadsheets
    tables = {t["name"].split(".")[0]: t for e in ex for t in e["tables"]}
    assert len(tables["bakery_products"]["rows"]) == 30 and len(tables["delivery_stops"]["rows"]) == 30  # .xlsx parsed too


def _timeout():
    import litellm
    return litellm.Timeout(message="Read timed out", model="gemini", llm_provider="vertex_ai")


def test_slow_critic_does_not_sink_the_request(monkeypatch, client):
    async def script(model, effort, system, user, schema_name):
        if schema_name == "TopicCheck":
            return {"on_topic": True, "reason": "ok"}, {"in": 1, "out": 1}
        if schema_name == "FormulatorReply":
            return {"action": "model", "message": "ok", "model": CAFE}, {"in": 1000, "out": 200}
        raise _timeout()
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    assert r["action"] == "model" and r["critic"]["verdict"] == "unavailable"
    assert any("didn't answer in time" in n for n in r["critic"]["notes"])


def test_slow_formulator_attempt_is_retried(monkeypatch, client):
    calls = {"n": 0}

    async def script(model, effort, system, user, schema_name):
        if schema_name == "TopicCheck":
            return {"on_topic": True, "reason": "ok"}, {"in": 1, "out": 1}
        if schema_name == "FormulatorReply":
            calls["n"] += 1
            if calls["n"] == 1:
                raise _timeout()
            return {"action": "model", "message": "ok", "model": CAFE}, {"in": 1000, "out": 200}
        return {"verdict": "approve", "issues": [], "notes_for_user": []}, {"in": 1, "out": 1}
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    assert r["action"] == "model" and calls["n"] == 2
    assert any(e["agent"] == "checks" and e.get("problem") == "timeout" for e in r["trace"])


def test_slow_explainer_still_returns_the_plan(monkeypatch, client):
    async def script(model, effort, system, user, schema_name):
        raise _timeout()
    use_script(monkeypatch, script)
    model = agents.OptModel.model_validate(CAFE)
    body = {"messages": [{"role": "user", "content": "x"}], "model": model.model_dump(mode="json"),
            "approval_token": agents.sign(model), "approved": True}
    s = client.post("/api/solve", json=body).json()
    assert s["status"] == "optimal" and s["views"] and "summary" not in s


def test_compare_flags_an_impossible_chatbot_claim(monkeypatch, client):
    async def script(model, effort, system, user, schema_name):
        assert schema_name == "DirectAnswer" and (model, effort) == (agents.FAST, "low")
        assert "Attached table products.csv" in user
        return {"status": "optimal", "objective": 971.25, "plan": "bake lots"}, {"in": 2000, "out": 3000}
    use_script(monkeypatch, script)
    body = {"messages": [{"role": "user", "content": "Use my product list"}, {"role": "assistant", "content": "ok"}],
            "tables": [{"name": "products.csv", "columns": ["p"], "rows": [["a"]]}],
            "status": "optimal", "objective": 956.5, "sense": "maximize"}
    r = client.post("/api/compare", json=body).json()
    assert r["verdict"]["kind"] == "impossible" and "971.25" in r["verdict"]["text"] and "956.5" in r["verdict"]["text"]
    assert r["cost"]["usd"] > 0


def test_compare_verdicts():
    D = agents.DirectAnswer
    v = agents.compare_verdict
    assert v({"status": "optimal", "objective": 100, "sense": "minimize"}, D(status="optimal", objective=90, plan=""))["kind"] == "impossible"
    assert v({"status": "optimal", "objective": 100, "sense": "minimize"}, D(status="optimal", objective=120, plan=""))["kind"] == "worse"
    assert v({"status": "optimal", "objective": 100, "sense": "minimize"}, D(status="optimal", objective=100.004, plan=""))["kind"] == "match"
    assert v({"status": "infeasible", "objective": None, "sense": "minimize"}, D(status="optimal", objective=5, plan=""))["kind"] == "impossible"
    assert v({"status": "infeasible", "objective": None, "sense": "minimize"}, D(status="infeasible", objective=None, plan=""))["kind"] == "agree"
    assert v({"status": "optimal", "objective": 1, "sense": "minimize"}, D(status="infeasible", objective=None, plan=""))["kind"] == "wrong"


def test_pinning_a_shift_resolves_without_the_llm(monkeypatch, client):
    model = agents.OptModel.model_validate(CAFE)
    base = {"model": model.model_dump(mode="json"), "approval_token": agents.sign(model)}
    use_script(monkeypatch, Script({"explainer": [{"summary": "ok", "suggestions": []}]}))
    view = client.post("/api/solve", json={**base, "messages": [{"role": "user", "content": "x"}], "approved": True}).json()["views"][0]
    assert view["variable"] == "x" and view["cells"]
    first = next(h for row in view["cells"] for cell in row for h in cell)
    pin = {"variable": "x", "key": first["key"], "value": 0, "label": f"{first['label']} off {first['key'][1]} {first['key'][2]}"}

    async def no_llm(*a, **k):
        raise AssertionError("no model call expected")
    use_script(monkeypatch, no_llm)
    e = client.post("/api/edit_plan", json={**base, "add": [pin]}).json()
    assert e["status"] == "optimal" and e["model"]["constraints"][-1]["source"] == "Set by you in the plan"
    assert any(c["label"] == pin["label"] for c in e["checklist"])
    # The pinned person is no longer in that cell
    d, sh = first["key"][1], first["key"][2]
    new_view = e["views"][0]
    row = next(i for i, r in enumerate(new_view["rows"]) if r[0] == d)
    col = new_view["columns"].index(sh) - 1
    assert first["key"][0] not in [h["key"][0] for h in new_view["cells"][row][col]]
    # Undo with the new token
    u = client.post("/api/edit_plan", json={"model": e["model"], "approval_token": e["approval_token"], "remove": [pin["label"]]}).json()
    assert u["status"] == "optimal" and not any(c["label"] == pin["label"] for c in u["checklist"])
    # A forged edit on an unapproved model is refused
    assert client.post("/api/edit_plan", json={"model": e["model"], "approval_token": "nope", "remove": []}).status_code == 403


def test_pins_that_break_the_week_get_a_diagnosis(monkeypatch, client):
    use_script(monkeypatch, Script({}))
    model = agents.OptModel.model_validate(CAFE)
    pins = [{"variable": "x", "key": [e, "Mon", "AM"], "value": 0, "label": f"{e} off Mon AM"} for e in ["Jon", "Ana", "Leo"]]
    r = client.post("/api/edit_plan", json={"model": model.model_dump(mode="json"), "approval_token": agents.sign(model), "add": pins}).json()
    assert r["status"] == "infeasible" and "impossible" in r["summary"]
    assert {"Jon off Mon AM", "Ana off Mon AM", "Leo off Mon AM"} & set(r["diagnosis"]["conflict"])


def _cafe_assignments(pairs):
    return [{"variable": "x", "key": list(k), "value": 1} for k in pairs]


def test_chatbot_plan_is_checked_against_every_rule(monkeypatch, client):
    # A plan that staffs every shift but puts Jon and Ana together on Mon AM and Maria on Tuesday.
    days, plan = ["Mon", "Tue", "Wed", "Thu", "Fri"], []
    for d in days:
        am = ("Jon", "Ana") if d == "Mon" else (("Maria", "Leo") if d == "Tue" else ("Leo", "Jon"))
        plan += [(p, d, "AM") for p in am] + [("Maria" if d != "Fri" else "Ana", d, "PM")]

    async def script(model, effort, system, user, schema_name):
        assert "REPORT FORMAT" in user and "x[e,d,s]" not in user  # no hints from our model
        return {"status": "optimal", "objective": 0, "plan": "see assignments",
                "assignments": _cafe_assignments(plan)}, {"in": 100, "out": 100}
    use_script(monkeypatch, script)
    model = agents.OptModel.model_validate(CAFE)
    body = {"messages": [{"role": "user", "content": "cafe"}], "status": "optimal", "objective": 1, "sense": "minimize",
            "model": model.model_dump(mode="json"), "approval_token": agents.sign(model)}
    r = client.post("/api/compare", json=body).json()
    broken = {b["rule"] for b in r["check"]["broken"]}
    assert {"Maria can't work Tuesdays", "Jon and Ana never on the same shift"} <= broken
    assert r["verdict"]["kind"] == "breaks" and r["check"]["views"][0]["rows"]
    jon_ana = next(b for b in r["check"]["broken"] if b["rule"].startswith("Jon"))
    assert any("Mon" in w for w in jon_ana["where"])
    assert [["Jon", "Mon", "AM"], ["Ana", "Mon", "AM"]] in jon_ana["spots"]  # the exact cells to mark


def test_a_valid_chatbot_plan_gets_its_true_score(monkeypatch, client):
    model = agents.OptModel.model_validate(CAFE)
    import modeling
    sol = modeling.solve(modeling.compile_model(model))["values"]["x"]
    plan = [k for k, v in sol.items() if v]

    async def script(model_name, effort, system, user, schema_name):
        return {"status": "optimal", "objective": 0, "plan": "", "assignments": _cafe_assignments(plan)}, {"in": 1, "out": 1}
    use_script(monkeypatch, script)
    body = {"messages": [{"role": "user", "content": "cafe"}], "status": "optimal", "objective": 1, "sense": "minimize",
            "model": model.model_dump(mode="json"), "approval_token": agents.sign(model)}
    r = client.post("/api/compare", json=body).json()
    assert r["check"]["broken"] == [] and r["check"]["objective"] == 1
    assert r["verdict"]["kind"] == "match" and r["verdict"]["text"] == "Its plan follows every rule and ties the proven best."


def test_fractional_count_is_sent_back_as_integer(monkeypatch, client):
    # 83.38 croissants: the draft declared a count as continuous. The guardrail rejects it before the user sees it.
    def bake(kind):
        return {"title": "Croissants", "sets": [], "params": [],
                "variables": [{"name": "c", "index": [], "type": kind, "meaning": "how many croissants to bake"}],
                "constraints": [{"label": "Flour: at most 7 kg", "kind": "rule", "source": "7 kg of flour", "expr": "2 * c <= 7"}],
                "objective": {"sense": "maximize", "expr": "3 * c", "label": "Revenue"}, "views": []}
    loose, gold = bake("continuous"), bake("integer")
    script = Script({
        "formulator": [{"action": "model", "message": "Draft.", "model": loose},
                       {"action": "model", "message": "Fixed.", "model": gold}],
        "critic": [{"verdict": "approve", "issues": [], "notes_for_user": []}],
    })
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": "I bake croissants and have 7 kg of flour. How many to bake for the most revenue?"}]}).json()
    f_calls = [c for c in script.calls if c["agent"] == "formulator"]
    assert r["action"] == "model" and len(f_calls) == 2
    assert "came out fractional" in f_calls[1]["user"] and "Make them integer" in f_calls[1]["user"]
    assert all(v["type"] != "continuous" for v in r["model"]["variables"])


def test_measured_amounts_may_stay_continuous():
    m = agents.OptModel.model_validate({"title": "t", "sets": [], "params": [],
        "variables": [{"name": "f", "index": [], "type": "continuous", "meaning": "kg of flour to buy"}],
        "constraints": [{"label": "c", "kind": "rule", "source": "", "expr": "f <= 2.5"}],
        "objective": {"sense": "maximize", "expr": "f", "label": "flour"}, "views": []})
    assert agents.counted_but_fractional(m, {"values": {"f": {(): 2.5}}}) == ""


def test_loosening_a_rule_to_escape_a_conflict_is_sent_back(monkeypatch, client):
    # The café edit (Leo off Mon/Tue, 2 days off) has no plan. A draft that quietly lowers Tuesday's staffing must not pass.
    loose = copy.deepcopy(CAFE)
    loose["assumptions"] = ["Tuesday morning staffing adjusted to 1 person due to limited staff availability."]
    script = Script({
        "formulator": [{"action": "model", "message": "Draft.", "model": loose},
                       {"action": "model", "message": "Fixed.", "model": CAFE}],
        "critic": [{"verdict": "approve", "issues": [], "notes_for_user": []}],
    })
    use_script(monkeypatch, script)
    r = client.post("/api/formulate", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    f_calls = [c for c in script.calls if c["agent"] == "formulator"]
    assert r["action"] == "model" and len(f_calls) == 2
    assert "loosen the user's rules" in f_calls[1]["user"] and not r["model"]["assumptions"]


def test_reviewer_cannot_invent_rules_and_quotes_must_be_real(monkeypatch, client):
    # The reviewer asks for "no double shifts", which the user never said: ignored, the model is approved as is.
    script = Script({
        "formulator": [{"action": "model", "message": "Draft.", "model": CAFE}],
        "critic": [{"verdict": "revise", "notes_for_user": [], "issues": [
            {"label": "missing", "problem": "Employees can work both shifts on one day, which is unrealistic.",
             "fix": "Add at most one shift per day.", "quote": "at most one shift per day"}]}],
    })
    use_script(monkeypatch, script)
    msgs = [{"role": "user", "content": CAFE_REQUEST}]
    r = client.post("/api/formulate", json={"messages": msgs}).json()
    assert r["action"] == "model" and r["critic"]["verdict"] == "approve"
    assert len([c for c in script.calls if c["agent"] == "formulator"]) == 1
    assert any(e["agent"] == "review_filter" for e in r["trace"])
    # A rule whose "source" isn't the user's words is sent back to the Formulator.
    made_up = copy.deepcopy(CAFE)
    made_up["constraints"].append({"label": "At most one shift per day", "kind": "rule", "source": "at most one shift per day",
                                   "forall": "for e in E for d in D", "expr": "sum(x[e,d,s] for s in S) <= 1"})
    assert "never wrote" in agents.unquoted_rules(agents.OptModel.model_validate(made_up), CAFE_REQUEST)
    assert agents.unquoted_rules(agents.OptModel.model_validate(CAFE), CAFE_REQUEST) == ""


def test_chatbot_starts_early_and_its_plain_names_are_checked(monkeypatch, client):
    # /api/chatbot runs before any model exists; the plan comes back as names only, and the later comparison
    # maps those names onto the approved model and checks them.
    plan = [("Jon", "Mon", "AM"), ("Ana", "Mon", "AM"), ("Leo", "Mon", "PM")]

    async def script(model, effort, system, user, schema_name):
        return {"status": "optimal", "objective": 0, "plan": "see assignments",
                "assignments": [{"key": [d, e, s], "value": 1} for e, d, s in plan]}, {"in": 100, "out": 100}
    use_script(monkeypatch, script)
    early = client.post("/api/chatbot", json={"messages": [{"role": "user", "content": CAFE_REQUEST}]}).json()
    assert early["chatbot"]["assignments"] and early["signature"]
    model = agents.OptModel.model_validate(CAFE)
    body = {"messages": [{"role": "user", "content": CAFE_REQUEST}], "status": "optimal", "objective": 1, "sense": "minimize",
            "model": model.model_dump(mode="json"), "approval_token": agents.sign(model),
            "chatbot": early["chatbot"], "chatbot_signature": early["signature"]}

    async def no_second_call(*a, **k):
        raise AssertionError("the comparison must reuse the early answer")
    use_script(monkeypatch, no_second_call)
    r = client.post("/api/compare", json=body).json()
    assert r["verdict"]["kind"] == "breaks" and r["check"]["reported"] == 3
    assert "Jon and Ana never on the same shift" in {b["rule"] for b in r["check"]["broken"]}
    # A tampered answer is not trusted: the server asks again (and here the script refuses), so it errors out.
    body["chatbot"] = {**early["chatbot"], "objective": 99}
    assert client.post("/api/compare", json=body).status_code != 200


def test_a_slightly_worse_plan_is_not_called_a_tie():
    said = agents.DirectAnswer(status="optimal", objective=488.1, plan="", assignments=[])
    check = {"reported": 30, "broken": [], "structural": False, "status": "optimal", "objective": 488.1}
    v = agents.compare_verdict({"status": "optimal", "objective": 486.65, "sense": "minimize"}, said, check)
    assert v["kind"] == "worse" and "488.1" in v["text"] and "486.65" in v["text"]


def test_stream_sends_keep_alive_lines_while_a_model_thinks(monkeypatch, client):
    # A silent 30-second reviewer call must not let proxies drop the connection.
    import app as app_module

    async def slow():
        await asyncio.sleep(0.25)
        return {"action": "ok"}
    monkeypatch.setattr(app_module.asyncio, "wait", _fast_wait(asyncio.wait))

    async def run():
        resp = await app_module.guarded(slow(), app_module.RunContext(), stream=True)
        return [line async for line in resp.body_iterator]
    lines = asyncio.run(run())
    assert any('"ping"' in line for line in lines) and '"result"' in lines[-1]


def _fast_wait(real):
    async def wait(aws, timeout=None, return_when=asyncio.ALL_COMPLETED):
        return await real(aws, timeout=0.05 if timeout else None, return_when=return_when)
    return wait


def test_results_page_is_served(client):
    r = client.get("/results")
    assert r.status_code == 200 and "Eval results" in r.text
    assert 'href="/results"' in client.get("/").text
