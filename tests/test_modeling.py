import json
from pathlib import Path

import pytest

from modeling import ModelError, OptModel, compile_model, diagnose, solve

ROOT = Path(__file__).resolve().parents[1]


def model(**overrides):
    base = {
        "title": "t", "sets": [], "params": [], "variables": [], "constraints": [],
        "objective": {"sense": "none", "expr": "0", "label": "none"}, "views": [],
    }
    base.update(overrides)
    return OptModel.model_validate(base)


def cafe():
    return json.loads((ROOT / "examples/cafe_model.json").read_text(encoding="utf-8"))


def test_cafe_schedule_is_fair_and_respects_rules():
    c = compile_model(OptModel.model_validate(cafe()))
    r = solve(c)
    assert r["status"] == "optimal" and r["objective"] == 1
    x = r["values"]["x"]
    assert x[("Maria", "Tue", "AM")] == 0 and x[("Maria", "Tue", "PM")] == 0
    for d in ["Mon", "Tue", "Wed", "Thu", "Fri"]:
        for s in ["AM", "PM"]:
            assert x[("Jon", d, s)] + x[("Ana", d, s)] <= 1
            assert sum(x[(e, d, s)] for e in ["Maria", "Jon", "Ana", "Leo"]) == (2 if s == "AM" else 1)


def test_infeasible_edit_is_explained_by_the_four_conflicting_rules():
    d = cafe()
    d["constraints"].insert(2, {"label": "Leo is off Monday and Tuesday", "kind": "rule",
                                "forall": "for d in ['Mon','Tue'] for s in S", "expr": "x['Leo',d,s] == 0"})
    c = compile_model(OptModel.model_validate(d))
    assert solve(c)["status"] == "infeasible"
    diag = diagnose(c)
    assert diag["kind"] == "rules"
    assert set(diag["conflict"]) == {"Each shift has exactly the staff it needs", "Maria can't work Tuesdays",
                                     "Leo is off Monday and Tuesday", "Jon and Ana never on the same shift"}
    assert "Everyone gets at least 1 day off" not in diag["single_fixes"]
    assert diag["relaxation"] == [{"rule": "Each shift has exactly the staff it needs", "where": "d=Tue, s=AM",
                                   "by": 1, "direction": "short"}]


def test_nl4opt_pizza_matches_gold_objective():
    # NL4Opt prob_238 (cleaned LLM4OR copy); gold objective 10060.
    m = model(
        variables=[{"name": "L", "index": [], "type": "integer", "meaning": "large pizzas"},
                   {"name": "M", "index": [], "type": "integer", "meaning": "medium pizzas"}],
        constraints=[
            {"label": "Use at least 10000 dough", "kind": "rule", "expr": "12*L + 8*M >= 10000"},
            {"label": "Use at least 4400 toppings", "kind": "rule", "expr": "5*L + 4*M >= 4400"},
            {"label": "At least 200 medium", "kind": "rule", "expr": "M >= 200"},
            {"label": "Twice as many large as medium", "kind": "rule", "expr": "L >= 2*M"},
        ],
        objective={"sense": "minimize", "expr": "12*L + 8*M", "label": "Minimize baking time"},
    )
    assert solve(compile_model(m))["objective"] == 10060


def test_structure_infeasibility_is_flagged_as_a_model_bug():
    m = model(variables=[{"name": "y", "index": [], "type": "continuous", "meaning": "y"}],
              constraints=[{"label": "a", "kind": "structure", "expr": "y >= 5"},
                           {"label": "b", "kind": "structure", "expr": "y <= 3"}])
    c = compile_model(m)
    assert solve(c)["status"] == "infeasible"
    assert diagnose(c)["kind"] == "structure"


def test_unbounded_is_reported():
    m = model(variables=[{"name": "y", "index": [], "type": "continuous", "meaning": "y"}],
              objective={"sense": "maximize", "expr": "y", "label": "max"})
    assert solve(compile_model(m))["status"] == "unbounded"


@pytest.mark.parametrize("expr, message", [
    ("y * y >= 1", "not linear"),
    ("__import__('os').system('ls') >= 0", "only sum()"),
    ("open('/etc/passwd') >= 0", "not allowed"),
    ("y.__class__ >= 0", "not allowed"),
    ("[c for c in ().__class__.__bases__] >= 0", "not allowed"),
    ("lambda: 1", "comparison"),
    ("y > 1", "strict"),
    ("zz >= 1", "unknown name"),
])
def test_unsafe_or_nonlinear_formulas_are_rejected(expr, message):
    m = model(variables=[{"name": "y", "index": [], "type": "continuous", "meaning": "y"}],
              constraints=[{"label": "bad", "kind": "rule", "expr": expr}])
    with pytest.raises(ModelError) as err:
        compile_model(m)
    assert message in str(err.value)


def test_index_arithmetic_and_filters_on_numbered_sets():
    m = model(
        sets=[{"name": "T", "elements": ["1", "2", "3", "4"]}],
        variables=[{"name": "stock", "index": ["T"], "type": "continuous", "meaning": "stock"},
                   {"name": "make", "index": ["T"], "type": "continuous", "meaning": "production"}],
        params=[{"name": "demand", "index": ["T"], "entries": [{"key": [str(t)], "value": v} for t, v in
                                                               zip(range(1, 5), [5, 10, 0, 20])]}],
        constraints=[
            {"label": "Start with no stock", "kind": "structure", "expr": "stock[1] == make[1] - demand[1]"},
            {"label": "Stock balance", "kind": "structure", "forall": "for t in T if t > 1",
             "expr": "stock[t] == stock[t-1] + make[t] - demand[t]"},
            {"label": "Make at most 12 per period", "kind": "rule", "forall": "for t in T", "expr": "make[t] <= 12"},
        ],
        objective={"sense": "minimize", "expr": "sum(stock[t] for t in T)", "label": "min holding"},
    )
    r = solve(compile_model(m))
    assert r["status"] == "optimal"
    assert r["values"]["make"][(4,)] == 12  # must build ahead for the period-4 spike


def test_wrong_index_gives_a_fixable_message():
    d = cafe()
    d["constraints"][0]["expr"] = "sum(x[d,e,s] for e in E) >= need[s]"
    with pytest.raises(ModelError) as err:
        compile_model(OptModel.model_validate(d))
    assert "index order" in str(err.value) and err.value.where.startswith("constraint 'Each shift")


def test_lenient_spellings_the_llm_produces():
    # Seen in live evals: quoted numbers for numbered sets, and empty brackets on scalars.
    m = model(
        sets=[{"name": "T", "elements": ["1", "2"]}],
        params=[{"name": "cap", "index": [], "entries": [{"key": [], "value": 5}]}],
        variables=[{"name": "make", "index": ["T"], "type": "continuous", "meaning": "m"}],
        constraints=[{"label": "cap", "kind": "rule", "forall": "for t in T", "expr": "make[t] <= cap[]"},
                     {"label": "first", "kind": "rule", "expr": "make['1'] >= 2"},
                     {"label": "filter", "kind": "rule", "forall": "for t in T if t != '1'", "expr": "make[t] >= 3"}],
        objective={"sense": "minimize", "expr": "sum(make[t] for t in T)", "label": "min"},
    )
    r = solve(compile_model(m))
    assert r["status"] == "optimal" and r["objective"] == 5


def test_bad_view_is_repaired_not_fatal_and_int_str_are_allowed():
    d = cafe()
    d["views"].append({"title": "Bad", "variable": "x", "rows": "E,D", "columns": ""})
    d["constraints"][1]["expr"] = "x['Maria', str('Tue'), s] == int(0.0)"
    c = compile_model(OptModel.model_validate(d))
    assert c.warnings and "Bad" in c.warnings[0]  # repaired, not shown to the user
    r = solve(c)
    assert r["status"] == "optimal" and [v["title"] for v in r["views"]] == ["Weekly schedule", "All nonzero values"]  # one table per variable


def test_bad_or_missing_views_still_give_a_timetable():
    d = cafe()
    d["views"] = [{"title": "Weekly Shift Schedule", "variable": "x", "rows": "E,D", "columns": ""}]
    c = compile_model(OptModel.model_validate(d))
    view = solve(c)["views"][0]
    # A person-by-day layout would cram both shifts into one cell; time goes down the side instead.
    assert view["title"] == "Weekly Shift Schedule" and view["columns"] == ["D", "AM", "PM"] and view.get("cells")
    d["views"] = []
    view = solve(compile_model(OptModel.model_validate(d)))["views"][0]
    assert view["title"] == "Plan" and view["columns"] == ["D", "AM", "PM"]


def test_sets_are_ordered_so_next_day_rules_can_be_written():
    from datafiles import parse_upload
    root = Path(__file__).parent.parent
    m = json.loads((root / "evals/gold/bistro_week.json").read_text(encoding="utf-8"))
    tables = [parse_upload(f, (root / "static/examples" / f).read_bytes()) for f in ("bistro_staff.csv", "bistro_availability.csv")]
    r = solve(compile_model(OptModel.model_validate(m), tables), 30)
    assert r["status"] == "optimal" and r["objective"] == 7496
    rows = {row[0]: row for row in r["views"][0]["rows"]}
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for a, b in zip(days, days[1:]):  # nobody closes and then opens the next morning
        assert not set(rows[a][2].split(", ")) & set(rows[b][1].split(", "))
    bad = OptModel.model_validate({**m, "constraints": [{**m["constraints"][5], "expr": "x[e,D[i+7],'Open'] <= 1"}]})
    with pytest.raises(ModelError, match="out of range"):
        compile_model(bad, tables)
