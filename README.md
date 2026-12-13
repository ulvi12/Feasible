# Feasible

Feasible turns a plain-English planning problem (a staff schedule, a production plan, who covers which route) into a mixed-integer linear model. The user approves the rules in plain English, then a real solver finds a plan that is guaranteed to follow every rule. When the rules can't all hold, Feasible finds which ones collide, how far apart they are, and which single change would fix it.

**Deployed agent:** https://feasible.cloud.run/ (Columbia sign-in)

**Design doc:** [DESIGN.md](DESIGN.md) (user story, architecture, evaluation, cost, metrics, risks)

The language model never writes code that runs. It writes a JSON model whose formulas use a small math language. `modeling.py` parses each formula with Python's `ast` module, accepts only arithmetic, lookups, comparisons and `sum(... for ...)`, and builds the model for the CBC solver through PuLP.

![Feasible architecture](docs/figures/architecture.png)

Blue boxes are Gemini agents, green boxes are plain code, grey boxes are the user, and dashed boxes name the course concept each step uses. The Router (code) picks the starting rung of the escalation ladder; the Topic guard runs alongside the Formulator's first draft. A failed model check or a Critic revision sends the draft back one rung up (more thinking, then the stronger model), for up to 3 drafts. In parallel, a plain chatbot (Gemini Flash-Lite, no solver) answers the same request, and its plan is checked rule by rule against the approved model.

## Try it: three tasks for the grader

Results come from Gemini, so rule wording varies between runs. The numbers come from the solver and should match. Each task takes about 20–60 seconds, and the chat shows each step live while the agents work ("Drafting the model", "Reviewer is checking the rules…").

**1. Schedule a 12-person bistro for a week**
1. Click **Examples** (below the message box), choose **Bistro week**, then click **Send**. This attaches `bistro_staff.csv` (12 people with wages, contract minimum and maximum shifts, who holds keys, who cooks) and `bistro_availability.csv` (who can work which day).
2. While the agents draft the model, a plain chatbot (the same Gemini, no solver) is already answering the same question in the background.
3. The right side opens on the **Rules** tab: about ten rules in plain English (staffing per shift, a key-holder and a cook on every shift, availability, no closing and then opening the next morning, contract limits, Jon and Ana apart, two key-holders on Friday and Saturday closes) and the goal. Click a rule to see the words it came from. **Show math** shows the formulation; **Data** shows the attached files.
4. Click **Solve with these rules** (top right). The **Plan** tab shows **7,496**, the weekly wage cost, and a Mon–Sun timetable of opening and closing shifts.
5. Click **Compare with a plain chatbot**. Its plan is checked against every rule with the solver. The panel lists the rules it breaks with the exact people and shifts, and shows its timetable with those names outlined. If its plan follows every rule, the panel says whether it ties the proven best or scores worse.

**2. Plan a day's baking from a 30-product spreadsheet**
1. Click **New problem**, then **Examples**, then **Bakery production**. This attaches `bakery_products.csv`: 30 products with price, flour, butter, sugar, eggs, oven minutes and baker minutes per item, plus daily sales limits and minimums. Click **Send**.
2. Check the rules (six resource limits, sales limits, daily minimums), then solve. You should see daily revenue **2,150.49**, with every product at or above its minimum and whole numbers only.
3. Compare with the plain chatbot. With 30 products and six limits at once, its plan typically goes over a limit or uses fractions of items; the panel names each problem and shows its plan next to the proven one.

**3. Assign 30 delivery stops to 6 vans from an Excel file**
1. Click **New problem**, then **Examples**, then **Delivery vans**. This attaches `delivery_stops.xlsx` (30 stops with packages, refrigerated or not, downtown or not) and `delivery_vans.csv` (6 vans with capacity, cost per package, daily cost, refrigerated, tall, and the most stops a driver can do).
2. Solve. You should see total cost **486.65**, with each van's stops listed and the unused vans empty.
3. Compare with the plain chatbot. Breaks show up as specific stops on specific vans (a refrigerated stop on a van without a fridge, a tall van sent downtown).

You can attach your own CSV or Excel files with **Attach data**. The conversation survives a page reload; **New problem** starts over. **Eval results** (next to New problem) shows how the full system compares with single-shot and Gemini alone.

## Concepts used

The agents are built on the **OpenAI Agents SDK**, with Gemini on Vertex AI through the SDK's LiteLLM model adapter.

| Concept (group) | Where |
|---|---|
| **Structured output** (Tools & Harnesses) | `pipeline.py`: every agent has an `output_type` (`FormulatorReply`, `CriticReply`, `Explanation`, `TopicCheck`). The Formulator's output *is* the optimization model (`modeling.py` `OptModel`). |
| **Guardrails** (Tools & Harnesses) | `pipeline.py`: the `@output_guardrail` `model_compiles` compiles the Formulator's model with an allow-list parser (`modeling.py` `_Evaluator`: no `eval`, no attributes, no imports, no nonlinear terms, size limits) and preview-solves it, then checks that every rule quotes the user's own words, that no rule was loosened to make a plan possible, and that counted items aren't fractional. The tripwire message becomes feedback for the next draft. Critic requests for rules the user never stated are dropped in code. The `@input_guardrail` `on_topic` runs a cheap classifier in parallel and stops off-topic requests. |
| **Human-in-the-loop approval** (Tools & Harnesses) | `index.html`: the rules list and **Solve with these rules**. `app.py`: `/api/solve` refuses unless `approved` is true and the HMAC token (`pipeline.sign` / `pipeline.verify`) matches the reviewed model *and* the attached data, so nothing unreviewed, or changed after review, is solved. After an edit, new, changed and removed rules are tagged so the person sees exactly what they're approving. |
| **RunContext / State** (Tools & Harnesses) | `pipeline.py` `FeasibleContext`, passed to every `Runner.run` as the SDK's `RunContextWrapper`. Agents, guardrails and hooks share it (trace, cost, the guardrail's compiled model). The current model carries across turns (`formulate(..., current)`). |
| **Hooks** (Tools & Harnesses) | `pipeline.py` `FeasibleHooks(RunHooks)`: `on_llm_start` streams a live progress event, and `on_llm_end` records each call's model, reasoning effort, tokens, cost and reasoning summary. That feeds the live steps in the chat (`app.py` streams them as NDJSON), the **Agent activity** panel, and the eval cost numbers. |
| **Dynamic reasoning effort** (Reasoning) | `pipeline.py` `route()` picks the starting rung, and `LADDER` climbs from Flash-Lite low to Flash-Lite high, Flash medium, then Flash high after each failed draft, via `agent.clone(model=..., model_settings=ModelSettings(reasoning=...))`. |
| **Inspecting reasoning tokens** (Reasoning) | `FeasibleHooks.on_llm_end` reads Gemini's reasoning items and `reasoning_tokens`. `index.html` shows them under **Agent activity**, below the result, as **Reasoning summary**. |
| **Generator/Critic pattern** (Multi-Agent) | `pipeline.py` `formulate()`: the Formulator drafts, the Critic agent reviews against the user's words, and its issues go back to the Formulator for up to 3 attempts. |
| **Offline eval suite** (Evaluation) | `evals/run_evals.py` runs the real pipeline on gold data: `evals/data/feasible_cases.jsonl` (11 small-business cases, three with attached spreadsheets; gold models in `evals/gold/`), plus held-out `nl4opt_40.jsonl` and `industryor_easy_medium.jsonl`. The checks are deterministic: solver status, objective within 0.5%, and the conflict set and location for infeasible cases. Baselines on the same problems: `--mode direct` (Gemini alone, no solver) and `--mode single-shot` (one draft, no Critic or retries). |
| **pass@1, pass@k, pass^k** (Evaluation) | `evals/run_evals.py` `pass_at_k` / `pass_hat_k`, reported for every run. |

## Run locally

```bash
uv sync
gcloud auth application-default login           # Vertex AI access
export GOOGLE_CLOUD_PROJECT=your-project
uv run app.py                                    # http://localhost:8080
uv run pytest                                    # 54 tests, scripted model, no Gemini calls
```

## Evaluation results

The full write-up with charts is on the app's **Eval results** page (`/results`, the button next to New problem). Final runs from December 12, 2026; raw results with every trace are in `evals/results/final_*.json`.

Three setups get the same words and data:
- **Full system:** Feasible as in the app (router, escalation ladder, automatic checks, Critic, up to 3 drafts, CBC solver).
- **Single-shot:** one Formulator draft on Flash-Lite with low thinking, automatic checks, then the solver; no Critic, no retries.
- **Gemini alone:** Gemini 3.5 Flash with high thinking answers directly; no solver, no checks.

**Small-business cases** (11 problems, 3 runs each; answers verified with the solver)

| Setup | pass@1 | pass@3 | pass^3 | Cost / problem | Time / problem |
|---|---|---|---|---|---|
| Full system | **100%** (33/33) | **100%** | **100%** | $0.019 | 21 s |
| Single-shot | 87.9% | 90.9% | 81.8% | $0.006 | 6 s |
| Gemini alone | 72.7% | 81.8% | 63.6% | $0.138 | 50 s |

**Public benchmarks** (1 run each). "Fair" removes problems whose published answer key is wrong or depends on a reading the problem doesn't support; all three setups agree with each other and disagree with the key on each one.

| Setup | NL4Opt (40) | NL4Opt, fair (37) | IndustryOR (30) | IndustryOR, fair (29) |
|---|---|---|---|---|
| Full system | **92.5%** | **100%** | 86.7% | 89.7% |
| Single-shot | 90.0% | 97.3% | 73.3% | 75.9% |
| Gemini alone | 85.0% | 91.9% | **93.3%** | **96.6%** |

Removed: NL4Opt #89 and #99 (key 0 contradicts "larger than"), NL4Opt #6 (key ignores the stated preference), IndustryOR #25 (key exempts year-end stock from the stated storage fee; solving both readings reproduces both numbers). Three of the full system's four IndustryOR misses are unit errors (#6, #12, #26), the one weakness found. With one run per problem, 1–3 problems of difference is within run-to-run noise. Small-business models are far larger than benchmark ones (median 30 decisions vs 2 on NL4Opt and 6 on IndustryOR, largest 186), which is where reasoning alone breaks down. Gemini alone got 2 minutes per problem; the problems where that ran out were re-run with 5 minutes (`DIRECT_TIMEOUT=300`).

### Reproduce

```bash
uv run python evals/run_evals.py --suite cases      --mode full        --k 3
uv run python evals/run_evals.py --suite cases      --mode single-shot --k 3
uv run python evals/run_evals.py --suite cases      --mode direct      --k 3
uv run python evals/run_evals.py --suite nl4opt     --mode full        --k 1   # also --mode single-shot, --mode direct
uv run python evals/run_evals.py --suite industryor --mode full        --k 1   # also --mode single-shot, --mode direct
uv run python evals/run_evals.py --suite cases --k 3 --no-critic   # ablation: no Critic
uv run python evals/run_evals.py --suite cases --k 3 --rung 0      # ablation: no escalation
```

Each run prints pass@1, pass@k, pass^k, mean and p90 cost per task, latency, escalation rate, and every failure, and saves the full results to `evals/results/`.

NL4Opt and IndustryOR problems come from the cleaned benchmark copies published with the LLM4OR survey (Xiao et al., 2025, https://github.com/LLM4OR/LLM4OR), originally from the NL4Opt competition (Ramamonjison et al., 2023) and ORLM (Tang et al., 2024).

## Files

- `app.py`: FastAPI routes: `/api/formulate` and `/api/solve` (approval gate; `?stream=1` streams progress with keep-alive lines), `/api/parse_table` (CSV/Excel upload), `/api/chatbot` (the plain chatbot, started when the user sends), `/api/compare` (its plan checked rule by rule with the solver and judged against the proven result), `/api/examples`, `/results`
- `datafiles.py`: reads uploaded CSV, TSV and Excel files into tables
- `pipeline.py`: OpenAI Agents SDK agents (Formulator, Critic, Explainer, Topic guard, plain chatbot), guardrails, hooks, run context, router and escalation ladder
- `modeling.py`: model schema (sets and parameters can come from attached tables), safe formula compiler, CBC solve, infeasibility diagnosis, checking an outside plan against the rules, result tables, LaTeX for the math view
- `index.html`: chat with live progress, rule approval with Show math, timetable with change highlights, agent activity; the session is kept in the browser across reloads
- `results.html`: the evaluation results page at `/results`
- `static/`: KaTeX (math typesetting, served locally) and example data
- `evals/`: datasets, gold models, runner, and the final results (`evals/results/final_*.json`)
- `DESIGN.md` and `docs/figures/`: the design doc and its two figures
- `tests/`: engine, pipeline and eval-harness tests. `tests/fakes.py` is a scripted SDK `Model` that stands in for Gemini.
