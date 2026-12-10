"""Optimization model format, safe expression compiler, solver, and conflict diagnosis.

The LLM never writes code that runs. It writes a JSON model whose formulas are short
strings in a small Python-like math language. Each formula is parsed with `ast` and
walked by this module; only numbers, set/parameter/variable lookups, arithmetic,
comparisons, `sum(... for ...)`, `len`, `min`, and `max` are accepted. Anything else is
rejected with an error message the Formulator can read and fix.
"""
from __future__ import annotations

import ast
import itertools
import math
import re
import time
from dataclasses import dataclass, field
from typing import Literal

import pulp
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Model format (also the Formulator's structured-output schema)
# ---------------------------------------------------------------------------


class SetSource(BaseModel):
    table: str = Field(description="Name of an attached data table.")
    column: str = Field(description="Column whose distinct values are the members.")


class SetDef(BaseModel):
    name: str = Field(description="Short identifier, e.g. 'E' or 'Days'.")
    elements: list[str] = Field(default_factory=list, description="Members. Use '1','2',... for numbered sets; they become integers. Leave empty when from_table is set.")
    from_table: SetSource | None = Field(default=None, description="Read the members from an attached table instead of listing them.")


class ParamSource(BaseModel):
    table: str = Field(description="Name of an attached data table.")
    key_columns: list[str] = Field(description="Columns holding the index members, in the same order as the parameter's index sets. Empty for a scalar.")
    value_column: str = Field(description="Column holding the numbers.")


class ParamEntry(BaseModel):
    key: list[str] = Field(description="One member per index set, in order. Empty for a scalar.")
    value: float


class ParamDef(BaseModel):
    name: str
    index: list[str] = Field(description="Names of the sets that index this parameter. Empty for a scalar.")
    entries: list[ParamEntry] = Field(default_factory=list, description="Values typed from the conversation. Leave empty when from_table is set.")
    default: float | None = Field(default=None, description="Value for keys that are not listed. Null means every key must be listed.")
    from_table: ParamSource | None = Field(default=None, description="Read the values from an attached table instead of typing them.")


class VarDef(BaseModel):
    name: str
    index: list[str] = Field(description="Names of the sets that index this variable. Empty for a single variable.")
    type: Literal["binary", "integer", "continuous"]
    lower: float | None = Field(default=0, description="Lower bound. Null for unbounded below.")
    upper: float | None = Field(default=None, description="Upper bound. Null for none.")
    meaning: str = Field(description="Plain-English meaning without repeating the symbol, e.g. '1 if employee e works shift s on day d'.")


class ConstraintDef(BaseModel):
    label: str = Field(description="Plain-English rule a non-expert can approve, e.g. 'Mornings need 2 people'.")
    kind: Literal["rule", "structure"] = Field(description="'rule' = a requirement from the user that could be relaxed. 'structure' = bookkeeping that defines helper variables.")
    source: str = Field(default="", description="The words in the user's request this implements. Empty for structure.")
    forall: str = Field(default="", description="Optional loop, e.g. 'for d in D for s in S if s != \"Night\"'. Empty for a single constraint.")
    expr: str = Field(description="Linear comparison using <=, >= or ==, e.g. 'sum(x[e,d,s] for e in E) >= need[s]'.")


class ObjectiveDef(BaseModel):
    sense: Literal["minimize", "maximize", "none"]
    expr: str = Field(description="Linear expression. Use '0' when sense is 'none'.")
    label: str = Field(description="Plain-English goal, e.g. 'Minimize total labor cost'.")


class ViewDef(BaseModel):
    title: str
    variable: str
    rows: str = Field(default="", description="Index set of the variable to use as table rows.")
    columns: str = Field(default="", description="Index set of the variable to use as table columns, or empty.")


class OptModel(BaseModel):
    title: str
    sets: list[SetDef]
    params: list[ParamDef]
    variables: list[VarDef]
    constraints: list[ConstraintDef]
    objective: ObjectiveDef
    views: list[ViewDef] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list, description="Anything assumed that the user did not say.")
    unsupported: list[str] = Field(default_factory=list, description="Requests that could not be written as linear rules.")


class DataTable(BaseModel):
    """A spreadsheet the user attached. Cells are text; numbers are parsed where a parameter reads them."""
    name: str
    columns: list[str]
    rows: list[list[str]]


def table_key(name: str) -> str:
    base = re.sub(r"\.(csv|tsv|txt|xlsx|xlsm)$", "", name.strip(), flags=re.I)
    return re.sub(r"[^0-9a-z]+", "_", base.lower()).strip("_") or "table"


def _number(cell: str) -> float | None:
    """'$3.50' -> 3.5, '1,200' -> 1200, '30%' -> 0.3, '' -> None."""
    t = str(cell).strip().replace("\u00a0", "")
    if not t:
        return None
    pct = t.endswith("%")
    t = re.sub(r"[\s$€£,]", "", t.rstrip("%"))
    if t.startswith("(") and t.endswith(")"):
        t = "-" + t[1:-1]
    v = float(t)
    return v / 100 if pct else v


def table_summary(tables: list[DataTable]) -> str:
    """What the agents see about attached data: names, columns, size, a few rows. Never every value."""
    out = []
    for t in tables:
        lines = [f"Table '{table_key(t.name)}' ({len(t.rows)} rows). Columns: {', '.join(t.columns)}"]
        for row in t.rows[:6]:
            lines.append("  " + " | ".join(row))
        if len(t.rows) > 6:
            lines.append(f"  ... {len(t.rows) - 6} more rows")
        out.append("\n".join(lines))
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# Safe expression evaluation
# ---------------------------------------------------------------------------

MAX_VARIABLES = 20_000
MAX_CONSTRAINTS = 20_000
MAX_STEPS = 3_000_000


class ModelError(ValueError):
    """A problem in the model that the Formulator should fix. `where` names the part."""

    def __init__(self, where: str, message: str):
        super().__init__(f"{where}: {message}")
        self.where = where
        self.message = message


def _is_expr(v) -> bool:
    return isinstance(v, (pulp.LpAffineExpression, pulp.LpVariable))


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _coerce(element: str):
    s = element.strip()
    try:
        return int(s)
    except ValueError:
        return s


@dataclass
class Compiled:
    model: OptModel
    sets: dict[str, list]
    params: dict[str, dict]
    vars: dict[str, dict]
    var_defs: dict[str, VarDef]
    # label -> list of (instance description, pulp constraint)
    groups: dict[str, list[tuple[str, pulp.LpConstraint]]]
    kinds: dict[str, str]
    objective: object
    sense: str
    stats: dict = field(default_factory=dict)
    views: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


class _Evaluator:
    def __init__(self, sets, params, variables, var_defs):
        self.sets, self.params, self.vars, self.var_defs = sets, params, variables, var_defs
        self.steps = 0

    def tick(self, n=1):
        self.steps += n
        if self.steps > MAX_STEPS:
            raise ValueError("model is too large (too many loop steps)")

    # -- loops -------------------------------------------------------------
    def bindings(self, generators: list[ast.comprehension], env: dict):
        """Yield every environment produced by `for ... in ... if ...` clauses."""
        def walk(i, env):
            if i == len(generators):
                yield env
                return
            gen = generators[i]
            if gen.is_async:
                raise ValueError("async loops are not allowed")
            iterable = self.iterable(gen.iter, env)
            for item in iterable:
                self.tick()
                inner = dict(env)
                self.bind(gen.target, item, inner)
                if all(self.condition(c, inner) for c in gen.ifs):
                    yield from walk(i + 1, inner)
        yield from walk(0, env)

    def bind(self, target, item, env):
        if isinstance(target, ast.Name):
            env[target.id] = item
        elif isinstance(target, ast.Tuple) and isinstance(item, tuple) and len(item) == len(target.elts):
            for t, v in zip(target.elts, item):
                self.bind(t, v, env)
        else:
            raise ValueError("loop variables must be simple names")

    def iterable(self, node, env):
        if isinstance(node, ast.Name) and node.id in self.sets and node.id not in env:
            return self.sets[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.value(e, env) for e in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            args = [self.value(a, env) for a in node.args]
            if not all(isinstance(a, int) for a in args) or not 1 <= len(args) <= 3:
                raise ValueError("range() needs 1-3 whole numbers")
            r = range(*args)
            if len(r) > 100_000:
                raise ValueError("range() is too long")
            return list(r)
        raise ValueError(f"can only loop over a set name, a list, or range(); got '{ast.unparse(node)}'")

    def condition(self, node, env) -> bool:
        v = self.value(node, env)
        if _is_expr(v):
            raise ValueError(f"'{ast.unparse(node)}' uses decision variables; 'if' filters may only use sets, indices and parameters")
        return bool(v)

    # -- values ------------------------------------------------------------
    def value(self, node, env):
        self.tick()
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return _coerce(node.value)  # '1' means member 1, matching how set members are read
            if isinstance(node.value, bool) or isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"constant {node.value!r} is not allowed")
        if isinstance(node, ast.Name):
            n = node.id
            if n in env:
                return env[n]
            if n in self.vars:
                if self.var_defs[n].index:
                    raise ValueError(f"variable '{n}' needs an index, e.g. {n}[...]")
                return self.vars[n][()]
            if n in self.params:
                p = self.params[n]
                if p["index"]:
                    raise ValueError(f"parameter '{n}' needs an index, e.g. {n}[...]")
                return self.lookup_param(n, ())
            if n in self.sets:
                raise ValueError(f"set '{n}' can only be used after 'in' or inside len()")
            if n in ("True", "False"):
                return n == "True"
            raise ValueError(f"unknown name '{n}'")
        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name):
                raise ValueError("only variables and parameters can be indexed")
            n = node.value.id
            sl = node.slice
            parts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            key = tuple(self.value(p, env) for p in parts)
            if any(_is_expr(k) for k in key):
                raise ValueError("an index cannot contain decision variables")
            key = tuple(int(k) if isinstance(k, float) and k.is_integer() else k for k in key)
            if n in self.vars:
                table = self.vars[n]
                if key not in table:
                    raise ValueError(f"{n}{list(key)} does not exist; check the index order {self.var_defs[n].index} and members")
                return table[key]
            if n in self.params:
                return self.lookup_param(n, key)
            if n in self.sets:
                # Sets are ordered: D[i] is the i-th member (from 0), so D[i+1] is "the next day".
                members = self.sets[n]
                if len(key) != 1 or not isinstance(key[0], int) or isinstance(key[0], bool):
                    raise ValueError(f"a set is indexed by one whole number position, like {n}[i]")
                if not -len(members) <= key[0] < len(members):
                    raise ValueError(f"{n}[{key[0]}] is out of range; {n} has {len(members)} members (positions 0 to {len(members) - 1})")
                return members[key[0]]
            raise ValueError(f"unknown variable or parameter '{n}'")
        if isinstance(node, ast.UnaryOp):
            v = self.value(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Not) and not _is_expr(v):
                return not v
            raise ValueError("unsupported unary operator")
        if isinstance(node, ast.BinOp):
            a, b = self.value(node.left, env), self.value(node.right, env)
            op = node.op
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                if _is_expr(a) and _is_expr(b):
                    raise ValueError(f"'{ast.unparse(node)}' multiplies two decision variables, which is not linear")
                return a * b
            if isinstance(op, ast.Div):
                if _is_expr(b):
                    raise ValueError(f"'{ast.unparse(node)}' divides by a decision variable, which is not linear")
                if b == 0:
                    raise ValueError("division by zero")
                return a / b if not _is_expr(a) else a * (1.0 / b)
            if isinstance(op, (ast.Mod, ast.FloorDiv, ast.Pow)):
                if _is_expr(a) or _is_expr(b):
                    raise ValueError(f"'{ast.unparse(node)}' is not linear")
                if isinstance(op, ast.Pow):
                    if abs(b) > 10:
                        raise ValueError("exponent too large")
                    return a ** b
                return a % b if isinstance(op, ast.Mod) else a // b
            raise ValueError("unsupported arithmetic operator")
        if isinstance(node, ast.BoolOp):
            vals = [self.condition(v, env) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.Compare):
            # Only for filters on constants; constraints are handled by `constraint()`.
            left = self.value(node.left, env)
            for op, right_node in zip(node.ops, node.comparators):
                right = self.value(right_node, env) if not isinstance(op, (ast.In, ast.NotIn)) else None
                if _is_expr(left) or _is_expr(right):
                    raise ValueError("comparisons with decision variables are only allowed as the whole constraint")
                if isinstance(op, (ast.In, ast.NotIn)):
                    members = self.iterable(right_node, env)
                    ok = (left in members) == isinstance(op, ast.In)
                    right = left
                else:
                    ok = {ast.Eq: left == right, ast.NotEq: left != right, ast.Lt: _cmp(left, right, "<"),
                          ast.LtE: _cmp(left, right, "<="), ast.Gt: _cmp(left, right, ">"),
                          ast.GtE: _cmp(left, right, ">=")}.get(type(op))
                    if ok is None:
                        raise ValueError("unsupported comparison")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("only sum(), len(), min(), max(), abs(), int(), float() and str() of numbers are allowed")
            f = node.func.id
            if f == "sum":
                if len(node.args) != 1:
                    raise ValueError("sum() takes one 'for' expression")
                arg = node.args[0]
                if isinstance(arg, (ast.GeneratorExp, ast.ListComp)):
                    terms = [self.value(arg.elt, e) for e in self.bindings(arg.generators, env)]
                else:
                    raise ValueError("sum() needs a loop, e.g. sum(x[i] for i in I)")
                self.tick(len(terms))
                if any(_is_expr(t) for t in terms):
                    return pulp.lpSum(terms)
                return sum(terms)
            if f == "len":
                if len(node.args) == 1 and isinstance(node.args[0], ast.Name) and node.args[0].id in self.sets:
                    return len(self.sets[node.args[0].id])
                raise ValueError("len() takes a set name")
            if f in ("int", "float", "str") and len(node.args) == 1:
                v = self.value(node.args[0], env)
                if _is_expr(v):
                    raise ValueError(f"{f}() of a decision variable is not allowed")
                return _coerce(str(v)) if f == "str" else {"int": int, "float": float}[f](v)
            if f in ("min", "max", "abs"):
                vals = [self.value(a, env) for a in node.args]
                if any(_is_expr(v) for v in vals):
                    raise ValueError(f"{f}() of decision variables is not linear; use a helper variable with two constraints instead")
                return {"min": min, "max": max, "abs": abs}[f](*vals) if f != "abs" else abs(vals[0])
            raise ValueError(f"function '{f}' is not allowed")
        if isinstance(node, ast.IfExp):
            return self.value(node.body, env) if self.condition(node.test, env) else self.value(node.orelse, env)
        raise ValueError(f"'{ast.unparse(node)}' is not allowed here")

    def lookup_param(self, name, key):
        p = self.params[name]
        if len(key) != len(p["index"]):
            raise ValueError(f"parameter '{name}' takes {len(p['index'])} index value(s), got {len(key)}")
        if key in p["values"]:
            return p["values"][key]
        if p["default"] is not None:
            return p["default"]
        raise ValueError(f"parameter {name}{list(key)} has no value and no default")

    # -- constraints -------------------------------------------------------
    def constraint(self, node, env) -> list[pulp.LpConstraint]:
        if not isinstance(node, ast.Compare):
            raise ValueError("a constraint must be a comparison using <=, >= or ==")
        values = [self.value(node.left, env)] + [self.value(c, env) for c in node.comparators]
        out = []
        for (a, b), op in zip(itertools.pairwise(values), node.ops):
            if isinstance(op, ast.LtE):
                c = a <= b
            elif isinstance(op, ast.GtE):
                c = a >= b
            elif isinstance(op, ast.Eq):
                c = a == b
            elif isinstance(op, (ast.Lt, ast.Gt)):
                raise ValueError("strict < or > is not allowed; use <= or >= (with +1 for whole numbers)")
            else:
                raise ValueError("a constraint must use <=, >= or ==")
            if isinstance(c, bool):
                if not c:
                    out.append(_ALWAYS_FALSE)
                continue
            out.append(c)
        return out


_ALWAYS_FALSE = object()


def _cmp(a, b, op):
    try:
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
    except TypeError:
        raise ValueError(f"cannot compare {a!r} and {b!r}")


_EMPTY_INDEX = re.compile(r"\b([A-Za-z_]\w*)\[\s*\]")


def _parse(text: str, where: str, mode="eval") -> ast.AST:
    if len(text) > 2000:
        raise ModelError(where, "formula is too long")
    text = _EMPTY_INDEX.sub(r"\1", text)  # 'cap[]' on a scalar means 'cap'

    try:
        return ast.parse(text.strip(), mode=mode).body
    except SyntaxError as exc:
        raise ModelError(where, f"syntax error in '{text}': {exc.msg}")


def _forall_generators(text: str, where: str) -> list[ast.comprehension]:
    text = text.strip()
    if not text:
        return []
    if not text.startswith("for "):
        text = "for " + text
    node = _parse(f"[0 {text}]", where)
    if not isinstance(node, ast.ListComp):
        raise ModelError(where, f"'forall' must look like 'for d in D for s in S', got '{text}'")
    return node.generators


def _describe(env: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in env.items())


def _table(tables: dict, ref: str, where: str) -> DataTable:
    t = tables.get(table_key(ref))
    if t is None and not tables:
        raise ModelError(where, f"uses from_table '{ref}', but no files are attached. Type these values as entries instead "
                                "(a table written in the message is not an attached file).")
    if t is None:
        raise ModelError(where, f"no attached table named '{ref}' (attached: {', '.join(tables)})")
    return t


def _column(t: DataTable, col: str, where: str) -> int:
    want = col.strip().lower()
    for i, c in enumerate(t.columns):
        if c.strip().lower() == want:
            return i
    raise ModelError(where, f"table '{table_key(t.name)}' has no column '{col}' (columns: {', '.join(t.columns)})")


_TIME_WORDS = {"mon", "tue", "wed", "thu", "fri", "sat", "sun", "monday", "tuesday", "wednesday", "thursday", "friday",
               "saturday", "sunday", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
               "q1", "q2", "q3", "q4", "spring", "summer", "fall", "autumn", "winter"}


def _time_like(name: str, members: list) -> bool:
    if re.search(r"day|week|month|period|time|quarter|season|date|shift_day|^d$|^t$", name, re.I):
        return True
    text = [str(m).lower() for m in members]
    if text and sum(1 for m in text if m[:3] in _TIME_WORDS or re.match(r"^(day|week|month|period|q)\s*\d+$", m)) >= len(text) / 2:
        return True
    return bool(members) and all(isinstance(m, int) for m in members)


def _auto_axes(index: list[str], sets: dict) -> tuple[str, str]:
    """Rows = a time-like set (else the largest); columns = the smallest other set if it's small."""
    if len(index) == 1:
        return index[0], ""
    timey = [ix for ix in index if _time_like(ix, sets[ix])]
    rows = timey[0] if timey else max(index, key=lambda ix: len(sets[ix]))
    others = [ix for ix in index if ix != rows]
    small = min(others, key=lambda ix: len(sets[ix]))
    cols = small if len(index) >= 3 or len(sets[small]) <= 8 else ""
    return rows, cols


def fix_views(model: "OptModel", var_defs: dict, sets: dict) -> tuple[list, list[str]]:
    """Repair the Formulator's table definitions; build one when there's none usable. Returns (views, notes)."""
    views, notes = [], []
    by_lower = {k.lower(): k for k in var_defs}
    for v in model.views:
        var = v.variable if v.variable in var_defs else by_lower.get(v.variable.lower())
        if var is None:
            notes.append(f"view '{v.title}': unknown variable '{v.variable}'")
            continue
        idx = var_defs[var].index
        tok = lambda text: [t for t in re.split(r"[\s,/;|x×*]+", text or "") if t in idx]
        r, c = tok(v.rows), tok(v.columns)
        rows = r[0] if r else ""
        cols = next((t for t in c if t != rows), "") or next((t for t in r[1:] if t != rows), "")
        if not rows and idx:
            rows, auto_cols = _auto_axes(idx, sets)
            cols = cols if cols and cols != rows else auto_cols
        if (rows, cols) != (v.rows, v.columns) or var != v.variable:
            notes.append(f"view '{v.title}': axes repaired to rows={rows}, columns={cols}")
        views.append(ViewDef(title=v.title, variable=var, rows=rows, columns=cols))
    # One table per variable: the same schedule shown three times, or a person-by-"day, shift" layout, is noise.
    # Keep the one with time down the side and a set across the top; for 3+ index variables, fix the axes if needed.
    best: dict[str, ViewDef] = {}
    for vd in views:
        idx = var_defs[vd.variable].index
        score = (_time_like(vd.rows, sets[vd.rows]) if vd.rows in sets else False, bool(vd.columns))
        cur = best.get(vd.variable)
        if cur is None or score > (_time_like(cur.rows, sets[cur.rows]) if cur.rows in sets else False, bool(cur.columns)):
            best[vd.variable] = vd
    if len(best) < len(views):
        notes.append(f"dropped {len(views) - len(best)} duplicate table(s)")
    views = []
    for vd in best.values():
        idx = var_defs[vd.variable].index
        timey = [ix for ix in idx if _time_like(ix, sets[ix])]
        if len(idx) >= 3 and timey and vd.rows not in timey:
            rows, cols = _auto_axes(idx, sets)
            notes.append(f"view '{vd.title}': axes repaired to rows={rows}, columns={cols}")
            vd = ViewDef(title=vd.title, variable=vd.variable, rows=rows, columns=cols)
        views.append(vd)
    if not views:
        # Prefer yes/no assignments with two or more indices (a schedule), then any indexed quantity.
        def rank(vd):
            return (vd.type == "binary" and len(vd.index) >= 2, len(vd.index) >= 1, len(vd.index))
        candidates = sorted((vd for vd in var_defs.values() if vd.index), key=rank, reverse=True)
        if candidates:
            vd = candidates[0]
            rows, cols = _auto_axes(vd.index, sets)
            views.append(ViewDef(title="Plan", variable=vd.name, rows=rows, columns=cols))
            notes.append(f"no usable view; built one for {vd.name}")
    return views, notes


def resolve_data(model: OptModel, tables: list[DataTable] | None = None) -> tuple[dict, dict]:
    """Sets and parameters with their values, read from the model and any attached tables."""
    tdict = {table_key(t.name): t for t in (tables or [])}
    sets: dict[str, list] = {}
    for s in model.sets:
        where = f"set '{s.name}'"
        if not s.name.isidentifier():
            raise ModelError(where, "name must be an identifier")
        if s.name in sets:
            raise ModelError(where, "defined twice")
        if s.from_table:
            t = _table(tdict, s.from_table.table, where)
            i = _column(t, s.from_table.column, where)
            members = list(dict.fromkeys(_coerce(r[i]) for r in t.rows if i < len(r) and str(r[i]).strip()))
        else:
            members = [_coerce(e) for e in s.elements]
            if len(set(members)) != len(members):
                raise ModelError(where, "has duplicate members")
        if not members:
            raise ModelError(where, "has no members")
        sets[s.name] = members

    names = set(sets)
    params: dict[str, dict] = {}
    for p in model.params:
        where = f"parameter '{p.name}'"
        if not p.name.isidentifier() or p.name in names:
            raise ModelError(where, "name must be a new identifier")
        for ix in p.index:
            if ix not in sets:
                raise ModelError(where, f"index set '{ix}' is not defined")
        values = {}
        if p.from_table:
            src = p.from_table
            t = _table(tdict, src.table, where)
            if len(src.key_columns) != len(p.index):
                raise ModelError(where, f"needs {len(p.index)} key column(s) to match its index {p.index}")
            kcols = [_column(t, c, where) for c in src.key_columns]
            vcol = _column(t, src.value_column, where)
            for n, row in enumerate(t.rows, start=2):  # row 1 is the header
                if vcol >= len(row):
                    continue
                try:
                    v = _number(row[vcol])
                except ValueError:
                    raise ModelError(where, f"row {n} of '{table_key(t.name)}': '{row[vcol]}' in column '{src.value_column}' is not a number")
                if v is None:
                    continue
                key = tuple(_coerce(row[i]) if i < len(row) else "" for i in kcols)
                if key in values:
                    raise ModelError(where, f"row {n} of '{table_key(t.name)}' repeats the key {list(key)}")
                values[key] = v
        for entry in p.entries:
            key = tuple(_coerce(k) for k in entry.key)
            if len(key) != len(p.index):
                raise ModelError(where, f"key {entry.key} should have {len(p.index)} part(s)")
            values[key] = entry.value
        for key, v in values.items():
            for k, ix in zip(key, p.index):
                if k not in sets[ix]:
                    raise ModelError(where, f"key member {k!r} is not in set '{ix}'")
            if not math.isfinite(v):
                raise ModelError(where, "values must be finite numbers")
        params[p.name] = {"index": p.index, "values": values, "default": p.default}
        names.add(p.name)
    return sets, params


def compile_model(model: OptModel, tables: list[DataTable] | None = None) -> Compiled:
    """Build solver objects. Raises ModelError with a fixable message."""
    sets, params = resolve_data(model, tables)
    names = set(sets) | set(params)

    variables: dict[str, dict] = {}
    var_defs: dict[str, VarDef] = {}
    count = 0
    for v in model.variables:
        where = f"variable '{v.name}'"
        if not v.name.isidentifier() or v.name in names:
            raise ModelError(where, "name must be a new identifier")
        for ix in v.index:
            if ix not in sets:
                raise ModelError(where, f"index set '{ix}' is not defined")
        keys = list(itertools.product(*(sets[ix] for ix in v.index)))
        count += len(keys)
        if count > MAX_VARIABLES:
            raise ModelError(where, f"model has more than {MAX_VARIABLES} variables")
        cat = {"binary": pulp.LpBinary, "integer": pulp.LpInteger, "continuous": pulp.LpContinuous}[v.type]
        lo = None if v.type == "binary" else v.lower
        hi = None if v.type == "binary" else v.upper
        table = {}
        for i, key in enumerate(keys):
            table[key] = pulp.LpVariable(f"{v.name}_{i}", lowBound=lo, upBound=hi, cat=cat)
        variables[v.name] = table
        var_defs[v.name] = v
        names.add(v.name)

    ev = _Evaluator(sets, params, variables, var_defs)
    groups: dict[str, list] = {}
    kinds: dict[str, str] = {}
    total = 0
    for c in model.constraints:
        where = f"constraint '{c.label}'"
        if c.label in groups:
            raise ModelError(where, "two constraints have the same label; labels must be unique")
        gens = _forall_generators(c.forall, where)
        node = _parse(c.expr, where)
        instances = []
        try:
            for env in ev.bindings(gens, {}):
                for con in ev.constraint(node, env):
                    if con is _ALWAYS_FALSE:
                        raise ValueError(f"is always false when {_describe(env) or 'evaluated'} (no variables involved)")
                    instances.append((_describe(env), con))
        except ModelError:
            raise
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            raise ModelError(where, str(exc))
        total += len(instances)
        if total > MAX_CONSTRAINTS:
            raise ModelError(where, f"model has more than {MAX_CONSTRAINTS} constraints")
        groups[c.label] = instances
        kinds[c.label] = c.kind

    where = "objective"
    if model.objective.sense == "none":
        objective = 0
    else:
        try:
            objective = ev.value(_parse(model.objective.expr, where), {})
        except ModelError:
            raise
        except (ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
            raise ModelError(where, str(exc))
        if not (_is_expr(objective) or _is_num(objective)):
            raise ModelError(where, "must be a linear expression, not a comparison")

    # Views only shape the result tables: a bad one is repaired, and a plan always gets at least one table.
    good_views, warnings = fix_views(model, var_defs, sets)

    return Compiled(model, sets, params, variables, var_defs, groups, kinds, objective, model.objective.sense,
                    stats={"variables": count, "constraints": total,
                           "per_constraint": {k: len(v) for k, v in groups.items()}},
                    views=good_views, warnings=warnings)


# ---------------------------------------------------------------------------
# Solving and diagnosis
# ---------------------------------------------------------------------------

STATUS = {1: "optimal", 0: "not_solved", -1: "infeasible", -2: "unbounded", -3: "undefined"}


def _problem(c: Compiled, skip: set[str] = frozenset(), with_objective=True) -> pulp.LpProblem:
    sense = pulp.LpMaximize if c.sense == "maximize" else pulp.LpMinimize
    prob = pulp.LpProblem("model", sense)
    prob += (c.objective if with_objective and c.sense != "none" else 0), "objective"
    n = 0
    for label, items in c.groups.items():
        if label in skip:
            continue
        for _, con in items:
            n += 1
            prob += con, f"c{n}"
    return prob


def _run(prob: pulp.LpProblem, time_limit: float) -> str:
    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=max(1, int(time_limit))))
    status = STATUS.get(prob.status, "undefined")
    if status == "optimal" and prob.sol_status == 2:
        return "feasible"  # stopped at the time limit with a good but unproven solution
    if status in ("not_solved", "undefined") and prob.sol_status == 2:
        return "feasible"
    # CBC reports "undefined" for some infeasible integer programs.
    if status == "undefined" and prob.sol_status in (-1, 0, -3):
        return "infeasible"
    return status


def _num(v: float | None):
    if v is None:
        return None
    r = round(v, 6)
    return int(r) if float(r).is_integer() else r


def solve(c: Compiled, time_limit: float = 20) -> dict:
    started = time.monotonic()
    prob = _problem(c)
    status = _run(prob, time_limit)
    result = {"status": status, "seconds": round(time.monotonic() - started, 3), "stats": c.stats}
    if status in ("optimal", "feasible"):
        result["objective"] = _num(pulp.value(prob.objective)) if c.sense != "none" else None
        result["values"] = {name: {k: _num(var.value()) for k, var in table.items()}
                            for name, table in c.vars.items()}
        result["views"] = render_views(c, result["values"])
    return result


def diagnose(c: Compiled, time_limit: float = 30) -> dict:
    """Explain infeasibility at the level of the user's labeled rules.

    1. If the structure alone is infeasible, the model itself is wrong.
    2. Single-rule test: which one rule, if dropped, makes the problem solvable.
    3. Deletion filter: a minimal set of rules that cannot all hold together.
    4. Minimal relaxation: the smallest total change to the conflicting rules (slack).
    """
    deadline = time.monotonic() + time_limit
    rules = [label for label, kind in c.kinds.items() if kind == "rule"]

    def feasible(skip):
        left = max(1, deadline - time.monotonic())
        return _run(_problem(c, set(skip), with_objective=False), min(5, left)) in ("optimal", "feasible")

    if feasible(rules):
        pass
    else:
        return {"kind": "structure", "conflict": [], "single_fixes": [], "relaxation": [],
                "message": "The model is infeasible even without any user rules, so a structure constraint is wrong."}

    single = []
    for r in rules:
        if time.monotonic() > deadline:
            break
        if feasible([r]):
            single.append(r)

    conflict = list(rules)
    for r in list(conflict):
        if time.monotonic() > deadline:
            break
        trial = [x for x in conflict if x != r]
        if not feasible([x for x in rules if x not in trial]):
            conflict = trial  # still infeasible without r, so r is not needed for the conflict

    relaxation = _min_relaxation(c, conflict, max(1, deadline - time.monotonic()))
    return {"kind": "rules", "conflict": conflict, "single_fixes": single, "relaxation": relaxation,
            "complete": time.monotonic() <= deadline}


def _min_relaxation(c: Compiled, labels: list[str], time_limit: float, skip: set = frozenset()) -> list[dict]:
    """Add slack to the conflicting rules and minimize the total slack (groups in `skip` are left out)."""
    prob = pulp.LpProblem("relax", pulp.LpMinimize)
    slacks = []
    n = 0
    for label, items in c.groups.items():
        if label in skip:
            continue
        for desc, con in items:
            n += 1
            if label not in labels:
                prob += con, f"c{n}"
                continue
            expr = pulp.LpAffineExpression(con)
            if con.sense == pulp.LpConstraintLE:
                s = pulp.LpVariable(f"s{n}", lowBound=0)
                prob += pulp.LpConstraint(expr - s, pulp.LpConstraintLE, rhs=0), f"c{n}"
                slacks.append((label, desc, s, "over"))
            elif con.sense == pulp.LpConstraintGE:
                s = pulp.LpVariable(f"s{n}", lowBound=0)
                prob += pulp.LpConstraint(expr + s, pulp.LpConstraintGE, rhs=0), f"c{n}"
                slacks.append((label, desc, s, "short"))
            else:
                s1, s2 = pulp.LpVariable(f"s{n}a", lowBound=0), pulp.LpVariable(f"s{n}b", lowBound=0)
                prob += pulp.LpConstraint(expr + s1 - s2, pulp.LpConstraintEQ, rhs=0), f"c{n}"
                slacks.append((label, desc, s1, "short"))
                slacks.append((label, desc, s2, "over"))
    if not slacks:
        return []
    prob += pulp.lpSum(s for *_, s, _ in slacks)
    if _run(prob, min(10, time_limit)) not in ("optimal", "feasible"):
        return []
    out = []
    for label, desc, s, direction in slacks:
        v = s.value() or 0
        if v > 1e-6:
            out.append({"rule": label, "where": desc, "by": _num(v), "direction": direction})
    return out


# ---------------------------------------------------------------------------
# Result tables
# ---------------------------------------------------------------------------


def _fmt_member(v):
    return str(v)


def render_views(c: Compiled, values: dict) -> list[dict]:
    views = []
    for view in c.views:
        views.append(_render(c, view, values))
    # Always include a compact table of every nonzero value.
    rows = []
    for name, table in values.items():
        vd = c.var_defs[name]
        for key, val in table.items():
            if val:
                rows.append([name + (f"[{', '.join(map(_fmt_member, key))}]" if key else ""), val])
    views.append({"title": "All nonzero values", "columns": ["Variable", "Value"], "rows": rows[:500],
                  "truncated": len(rows) > 500})
    return views


def _render(c: Compiled, view: ViewDef, values: dict) -> dict:
    vd = c.var_defs[view.variable]
    table = values[view.variable]
    idx = vd.index
    if not idx:
        return {"title": view.title, "columns": ["Value"], "rows": [[table[()]]]}
    r = idx.index(view.rows) if view.rows else 0
    col = idx.index(view.columns) if view.columns and view.columns != idx[r] else None
    rest = [i for i in range(len(idx)) if i != r and i != col]
    binary = vd.type == "binary"

    def cell(keys):
        if not rest:
            v = table[keys[0]] if keys else None
            return "✓" if binary and v else ("" if binary else v)
        parts = []
        for key in keys:
            v = table[key]
            if v:
                label = " / ".join(_fmt_member(key[i]) for i in rest)
                parts.append(label if binary or v == 1 else f"{label} ({v})")
        return ", ".join(parts)

    def handles(keys):
        """For yes/no assignments: which variable each name in the cell stands for, so the UI can take it off."""
        return [{"label": " / ".join(_fmt_member(key[i]) for i in rest), "key": list(key)} for key in keys if table[key]]

    row_members = c.sets[idx[r]]
    col_members = c.sets[idx[col]] if col is not None else [None]
    rows, cells = [], []
    for rm in row_members:
        line, hline = [_fmt_member(rm)], []
        for cm in col_members:
            keys = [k for k in table if k[r] == rm and (col is None or k[col] == cm)]
            line.append(cell(keys))
            hline.append(handles(keys) if binary and rest else [])
        rows.append(line)
        cells.append(hline)
    if col is not None:
        columns = [idx[r]] + [_fmt_member(m) for m in col_members]
    else:
        columns = [idx[r], ", ".join(idx[i] for i in rest) if rest else "Value"]
    out = {"title": view.title, "columns": columns, "rows": rows}
    if binary and rest:
        out.update(variable=view.variable, cells=cells)
    return out


# ---------------------------------------------------------------------------
# Direct edits to the plan (no language model): pin a yes/no assignment
# ---------------------------------------------------------------------------

PIN_SOURCE = "Set by you in the plan"


def _literal(member) -> str:
    return str(member) if isinstance(member, int) else repr(str(member))


def apply_pins(model: OptModel, add: list[dict], remove: list[str]) -> OptModel:
    """Return a new model with assignments pinned (value 0 = take off, 1 = keep) or earlier pins removed."""
    data = model.model_dump(mode="json")
    cons = [c for c in data["constraints"] if not (c["label"] in remove and c.get("source") == PIN_SOURCE)]
    labels = {c["label"] for c in cons}
    var_index = {v["name"]: v["index"] for v in data["variables"]}
    for pin in add:
        var, key, value, label = pin["variable"], pin["key"], int(pin["value"]), pin["label"].strip()[:120]
        if var not in var_index or len(key) != len(var_index[var]) or value not in (0, 1) or not label:
            raise ModelError("edit", f"can't pin {var}{key}")
        if label in labels:
            continue
        cons.append({"label": label, "kind": "rule", "source": PIN_SOURCE, "forall": "",
                     "expr": f"{var}[{', '.join(_literal(k) for k in key)}] == {value}"})
        labels.add(label)
    data["constraints"] = cons
    return OptModel.model_validate(data)


def checklist(model: OptModel) -> list[dict]:
    """Plain-English rules for the approval screen."""
    return [{"label": c.label, "kind": c.kind, "source": c.source,
             "math": (f"{c.forall.strip()}:  " if c.forall.strip() else "") + c.expr}
            for c in model.constraints]


# ---------------------------------------------------------------------------
# Typeset formulation (LaTeX for KaTeX), built from the same parsed formulas the solver uses
# ---------------------------------------------------------------------------

_TEX_CMP = {ast.LtE: r"\le", ast.GtE: r"\ge", ast.Eq: "=", ast.NotEq: r"\ne", ast.Lt: "<", ast.Gt: ">",
            ast.In: r"\in", ast.NotIn: r"\notin"}


def _tex_text(s: str) -> str:
    s = re.sub(r"([#$%&_{}])", r"\\\1", str(s)).replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    return r"\text{" + s + "}"


def _tex_name(n: str) -> str:
    if len(n) == 1:
        return n
    return r"\mathrm{" + n.replace("_", r"\_") + "}"  # multi-letter names upright, as in OR texts


def _tex_num(v) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v)


class _Tex:
    def __init__(self, sets):
        self.sets = sets

    def expr(self, n) -> str:
        if isinstance(n, ast.Constant):
            if isinstance(n.value, str):
                c = _coerce(n.value)
                return _tex_num(c) if isinstance(c, int) else _tex_text(n.value)
            return _tex_num(n.value)
        if isinstance(n, ast.Name):
            return _tex_name(n.id)
        if isinstance(n, ast.Subscript):
            parts = n.slice.elts if isinstance(n.slice, ast.Tuple) else [n.slice]
            return f"{self.expr(n.value)}_{{{','.join(self.expr(p) for p in parts)}}}"
        if isinstance(n, ast.UnaryOp):
            inner = self.wrap(n.operand)
            return {ast.USub: "-", ast.UAdd: "+", ast.Not: r"\lnot "}[type(n.op)] + inner
        if isinstance(n, ast.BinOp):
            a, b = n.left, n.right
            if isinstance(n.op, ast.Add):
                return f"{self.expr(a)} + {self.expr(b)}"
            if isinstance(n.op, ast.Sub):
                return f"{self.expr(a)} - {self.wrap(b)}"
            if isinstance(n.op, ast.Mult):
                left, right = self.wrap(a), self.wrap(b)
                if isinstance(a, ast.Constant) and not isinstance(b, ast.Constant):
                    return f"{left}\\,{right}"
                return f"{left} \\cdot {right}"
            if isinstance(n.op, ast.Div):
                return rf"\frac{{{self.expr(a)}}}{{{self.expr(b)}}}"
            if isinstance(n.op, ast.Pow):
                return f"{self.wrap(a)}^{{{self.expr(b)}}}"
            if isinstance(n.op, ast.Mod):
                return rf"{self.wrap(a)} \bmod {self.wrap(b)}"
            if isinstance(n.op, ast.FloorDiv):
                return rf"\left\lfloor {self.expr(a)}/{self.expr(b)} \right\rfloor"
        if isinstance(n, ast.Compare):
            out = self.expr(n.left)
            for op, c in zip(n.ops, n.comparators):
                out += f" {_TEX_CMP[type(op)]} {self.expr(c)}"
            return out
        if isinstance(n, ast.BoolOp):
            j = r" \land " if isinstance(n.op, ast.And) else r" \lor "
            return j.join(self.wrap(v) for v in n.values)
        if isinstance(n, (ast.List, ast.Tuple)):
            return r"\{" + ", ".join(self.expr(e) for e in n.elts) + r"\}"
        if isinstance(n, ast.IfExp):
            return rf"\left({self.expr(n.body)} \text{{ if }} {self.expr(n.test)} \text{{ else }} {self.expr(n.orelse)}\right)"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            f, args = n.func.id, n.args
            if f == "sum" and args and isinstance(args[0], (ast.GeneratorExp, ast.ListComp)):
                g = args[0]
                return rf"\sum_{{{self.loops(g.generators)}}} {self.wrap(g.elt)}"
            if f == "len" and args:
                return f"|{self.expr(args[0])}|"
            if f == "abs" and args:
                return f"\\left|{self.expr(args[0])}\\right|"
            if f in ("min", "max"):
                return rf"\{f}\left({', '.join(self.expr(a) for a in args)}\right)"
            if f in ("int", "float", "str") and args:
                return self.expr(args[0])
            if f == "range":
                a = [self.expr(x) for x in args]
                lo, hi = ("0", a[0]) if len(a) == 1 else (a[0], a[1])
                return rf"\{{{lo}, \dots, {hi} - 1\}}"
        raise ValueError("cannot typeset")

    def wrap(self, n) -> str:
        s = self.expr(n)
        return f"\\left({s}\\right)" if isinstance(n, (ast.BinOp, ast.BoolOp)) and isinstance(
            getattr(n, "op", None), (ast.Add, ast.Sub, ast.And, ast.Or)) else s

    def loops(self, generators) -> str:
        parts = []
        for g in generators:
            parts.append(f"{self.expr(g.target)} \\in {self.expr(g.iter)}")
            parts += [self.expr(c) for c in g.ifs]
        return r",\ ".join(parts)


def _tex_constraint(t: _Tex, c: ConstraintDef) -> str | None:
    try:
        body = t.expr(_parse(c.expr, "tex"))
        gens = _forall_generators(c.forall, "tex")
        return body + (rf"\qquad \forall\, {t.loops(gens)}" if gens else "")
    except (ModelError, ValueError, KeyError, AttributeError):
        return None


def formulation(model: OptModel, tables: list[DataTable] | None = None) -> dict:
    """The whole model for the Math view: sets, data, variables, objective, constraints."""
    try:
        rsets, rparams = resolve_data(model, tables)
    except ModelError:
        rsets, rparams = {}, {}
    t = _Tex({s.name for s in model.sets})
    used: set[str] = set()

    def letter(set_name: str) -> str:
        base = set_name[0].lower() if set_name[0].isalpha() else "i"
        cand, k = base, 1
        while cand in used:
            k += 1
            cand = f"{base}_{k}" if len(base) == 1 else f"{base}{k}"
        used.add(cand)
        return cand

    sets = []
    for s in model.sets:
        raw = rsets.get(s.name, [_coerce(e) for e in s.elements])
        members = [_tex_num(e) if isinstance(e, int) else _tex_text(e) for e in raw]
        shown = members if len(members) <= 12 else members[:10] + [r"\dots", members[-1]]
        sets.append({"name": s.name, "tex": rf"{_tex_name(s.name)} = \{{{', '.join(shown)}\}}", "size": len(members),
                     "symbol": _tex_name(s.name), "members": [str(e) for e in raw[:8]],
                     "source": f"{s.from_table.table}, column {s.from_table.column}" if s.from_table else ""})

    params = []
    for p in model.params:
        if p.name in rparams:
            entries = [{"key": ", ".join(str(k) for k in key), "value": _tex_num(v)}
                       for key, v in rparams[p.name]["values"].items()]
        else:
            entries = [{"key": ", ".join(e.key), "value": _tex_num(e.value)} for e in p.entries]
        if not p.index and not entries and p.default is not None:
            entries = [{"key": "", "value": _tex_num(p.default)}]  # a single number given as the default
        if p.index:
            used.clear()
            idx = [letter(ix) for ix in p.index]
            sym = rf"{_tex_name(p.name)}_{{{','.join(idx)}}}"
        else:
            sym = _tex_name(p.name)
        params.append({"name": p.name, "tex": sym, "scalar": not p.index, "index": list(p.index),
                       "column": p.from_table.value_column if p.from_table else "",
                       "entries": entries[:60], "more": max(0, len(entries) - 60),
                       "default": None if p.default is None else _tex_num(p.default),
                       "source": f"{p.from_table.table}, column {p.from_table.value_column}" if p.from_table else ""})

    variables = []
    for v in model.variables:
        used.clear()
        idx = [letter(ix) for ix in v.index]
        sym = _tex_name(v.name) + (f"_{{{','.join(idx)}}}" if idx else "")
        if v.type == "binary":
            dom = r"\in \{0, 1\}"
        else:
            kind = r"\mathbb{Z}" if v.type == "integer" else r"\mathbb{R}"
            lo, hi = v.lower, v.upper
            if lo is not None and hi is not None:
                dom = rf"\in [{_tex_num(lo)}, {_tex_num(hi)}]" + (r" \cap \mathbb{Z}" if v.type == "integer" else "")
            elif lo is not None:
                dom = rf"\in {kind}" + (r"_{\ge 0}" if lo == 0 else rf",\ \ge {_tex_num(lo)}")
            elif hi is not None:
                dom = rf"\in {kind},\ \le {_tex_num(hi)}"
            else:
                dom = rf"\in {kind}"
        ranges = ", ".join(i + r" \in " + _tex_name(ix) for i, ix in zip(idx, v.index))
        over = r"\quad " + ranges if idx else ""
        variables.append({"name": v.name, "tex": f"{sym} {dom}{over}", "meaning": v.meaning})

    obj = model.objective
    try:
        obj_tex = None if obj.sense == "none" else t.expr(_parse(obj.expr, "tex"))
    except (ModelError, ValueError, KeyError, AttributeError):
        obj_tex = None
    return {
        "sets": sets, "params": params, "variables": variables,
        "objective": {"sense": obj.sense, "label": obj.label, "tex": obj_tex,
                      "prefix": {"minimize": r"\min", "maximize": r"\max"}.get(obj.sense, "")},
        "constraints": [{"label": c.label, "kind": c.kind, "source": c.source, "tex": _tex_constraint(t, c),
                         "raw": (f"{c.forall.strip()}:  " if c.forall.strip() else "") + c.expr}
                        for c in model.constraints],
    }


# ---------------------------------------------------------------------------
# Check someone else's plan (e.g. a plain chatbot's) against the model's rules
# ---------------------------------------------------------------------------


def plan_variables(c: Compiled) -> list[str]:
    """The decisions a plan is made of: the variables the result tables show (helpers excluded)."""
    names = list(dict.fromkeys(v.variable for v in c.views))
    return names or [n for n, vd in c.var_defs.items() if vd.index]


def report_format(c: Compiled, names: list[str]) -> str:
    """How to report a plan so it can be checked: variable, meaning, and the allowed names for each index."""
    lines = []
    for n in names:
        vd = c.var_defs[n]
        sig = f"{n}[{','.join(ix.lower() for ix in vd.index)}]" if vd.index else n
        lines.append(f"- {sig} ({vd.type}): {vd.meaning}")
        for ix in vd.index:
            members = c.sets[ix]
            shown = ", ".join(str(m) for m in members[:40]) + (" ..." if len(members) > 40 else "")
            lines.append(f"    {ix.lower()} is one of: {shown}")
    return "\n".join(lines)


def _norm(x) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())


def map_entries(c: Compiled, names: list[str], entries: list[dict]) -> list[dict]:
    """The chatbot reports its plan as names (["Maria", "Mon", "Open"], ["Croissant"]) without knowing our variables.
    Put each entry on the plan variable whose index sets contain exactly those names, in the right order."""
    lookup = {n: [{_norm(m): m for m in c.sets[ix]} for ix in c.var_defs[n].index] for n in names}
    out = []
    for e in entries:
        var, key = e.get("variable") or "", [str(k) for k in e.get("key", [])]
        if var in names and len(key) == len(c.var_defs[var].index):
            out.append({"variable": var, "key": key, "value": e.get("value", 0)})
            continue
        toks = [_norm(k) for k in key]
        placed = None
        for n in names:
            sets = lookup[n]
            if len(sets) != len(toks) or placed:
                continue
            # each index set takes the one token that is a member of it
            order = []
            for members in sets:
                hit = [t for t in toks if t in members and t not in order]
                if not hit:
                    break
                order.append(hit[0])
            if len(order) == len(sets):
                placed = {"variable": n, "key": [str(sets[i][t]) for i, t in enumerate(order)], "value": e.get("value", 0)}
        out.append(placed or {"variable": var or "?", "key": key, "value": e.get("value", 0)})
    return out


def check_plan(c: Compiled, assignments: list[dict], names: list[str], time_limit: float = 20) -> dict:
    """Lock the plan's values into the model (unlisted values = 0), let helper variables adjust,
    and test each rule on its own: a rule that can't hold with this plan is a rule the plan breaks."""
    values = {n: {k: 0 for k in c.vars[n]} for n in names}
    unknown, reported = [], 0
    for a in assignments:
        n = a.get("variable")
        key = tuple(_coerce(str(k)) for k in a.get("key", []))
        try:
            val = float(a.get("value", 0))
        except (TypeError, ValueError):
            continue
        if n in values and key in values[n]:
            values[n][key] = val
            reported += 1
        else:
            unknown.append(f"{n}{list(key)}")
    # Fractions in whole-number variables are reported separately; relax integrality while checking
    # so 55.44 baguettes still gets tested against the oven, flour and other rules.
    relaxed = [(var, var.cat) for n in names for var in c.vars[n].values() if var.cat != pulp.LpContinuous]
    for var, _ in relaxed:
        var.cat = pulp.LpContinuous
    label = "__plan_under_check__"
    c.groups[label] = [("", c.vars[n][k] == v) for n in names for k, v in values[n].items()]
    c.kinds[label] = "structure"
    deadline = time.monotonic() + time_limit
    try:
        prob = _problem(c)
        status = _run(prob, 10)
        objective = _num(pulp.value(prob.objective)) if status in ("optimal", "feasible") and c.sense != "none" else None
        broken, structural = [], False
        if status not in ("optimal", "feasible"):
            rules = [l for l, k in c.kinds.items() if k == "rule"]
            if _run(_problem(c, set(rules), with_objective=False), 5) not in ("optimal", "feasible"):
                structural = True  # e.g. a value outside a variable's bounds
            else:
                owner = {var.name: (n, k) for n in names for k, var in c.vars[n].items()}
                for r in rules:
                    if time.monotonic() > deadline:
                        break
                    others = set(rules) - {r}
                    if _run(_problem(c, others, with_objective=False), 5) not in ("optimal", "feasible"):
                        rel = _min_relaxation(c, [r], max(1, deadline - time.monotonic()), skip=others)
                        wheres = [x["where"] for x in rel]
                        # The plan's own assignments inside each broken instance: exact cells (and people) to mark.
                        # One list per broken instance, e.g. [["Maria","Wed","Close"], ["Maria","Thu","Open"]].
                        spots = []
                        for desc, con in c.groups[r]:
                            if desc in wheres:
                                inst = [[str(m) for m in hit[1]] for var in con.keys()
                                        if (hit := owner.get(var.name)) and values[hit[0]][hit[1]]]
                                if inst and len(inst) <= 4:  # a sum over the whole plan isn't a "spot"
                                    spots.append(inst)
                        broken.append({"rule": r, "where": [w for w in wheres if w][:4],
                                       "by": _num(sum(x["by"] for x in rel)),
                                       "direction": rel[0]["direction"] if rel else "",
                                       "spots": spots[:20]})
    finally:
        c.groups.pop(label, None)
        c.kinds.pop(label, None)
        for var, cat in relaxed:
            var.cat = cat
    views = [_render(c, v, values) for v in c.views if v.variable in values]
    # Whole-number variables the plan gave a fraction (55.44 baguettes).
    fractional = [{"variable": n, "key": ", ".join(str(m) for m in k), "value": _num(v)}
                  for n in names if c.var_defs[n].type in ("integer", "binary")
                  for k, v in values[n].items() if abs(v - round(v)) > 1e-6][:10]
    # What the plan's own numbers add up to, when the goal only uses the reported variables.
    plan_value = None
    obj = c.objective
    if c.sense != "none" and hasattr(obj, "items"):
        mine = {var.name: values[n][k] for n in names for k, var in c.vars[n].items()}
        if all(var.name in mine for var, _ in obj.items()):
            plan_value = _num(sum(coef * mine[var.name] for var, coef in obj.items()) + (obj.constant or 0))
    return {"reported": reported, "unknown": unknown[:5], "status": status, "objective": objective,
            "broken": broken, "structural": structural, "views": views, "fractional": fractional,
            "plan_value": plan_value}
