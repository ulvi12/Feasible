# Feasible

Feasible turns a plain-English planning problem (a staff schedule, a production plan, who covers which route) into a mixed-integer linear model. The user approves the rules in plain English, then a real solver finds a plan that is guaranteed to follow every rule. When the rules can't all hold, Feasible finds which ones collide, how far apart they are, and which single change would fix it.

**Deployed agent:** https://feasible.cloud.run/ (Columbia sign-in)

The language model never writes code that runs. It writes a JSON model whose formulas use a small math language. `modeling.py` parses each formula with Python's `ast` module, accepts only arithmetic, lookups, comparisons and `sum(... for ...)`, and builds the model for the CBC solver through PuLP.

```
message ─► Router ─► Formulator ─► deterministic checks ─► Critic ──► rules shown to user ─► Approve ─► CBC solver
             │        (Gemini,      (compile, preview        (Gemini)        (human in the loop)            │
             │         structured    solve, unbounded?)        │                                             ├─ optimal ─► tables + Explainer
             │         output)            │                    │                                             └─ infeasible ─► Diagnoser ─► Explainer + fix buttons
             └── start rung ◄── any failure climbs one rung (more thinking, then the stronger model) ◄──┘
```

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

You can attach your own CSV or Excel files with **Attach data**. The conversation survives a page reload; **New problem** starts over.

## Concepts used

The agents are built on the **OpenAI Agents SDK**, with Gemini on Vertex AI through the SDK's LiteLLM model adapter.

| Concept (group) | Where |
|---|---|
| **Structured output** (Tools & Harnesses) | `pipeline.py`: every agent has an `output_type` (`FormulatorReply`, `CriticReply`, `Explanation`, `TopicCheck`). The Formulator's output *is* the optimization model (`modeling.py` `OptModel`). |
| **Guardrails** (Tools & Harnesses) | `pipeline.py`: the `@output_guardrail` `model_compiles` compiles the Formulator's model with an allow-list parser (`modeling.py` `_Evaluator`: no `eval`, no attributes, no imports, no nonlinear terms, size limits) and preview-solves it. The tripwire message becomes feedback for the next draft. The `@input_guardrail` `on_topic` runs a cheap classifier in parallel and stops off-topic requests. |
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
uv run pytest                                    # 52 tests, scripted model, no Gemini calls
```

## Evals

```bash
uv run python evals/run_evals.py --suite cases --k 3
uv run python evals/run_evals.py --suite nl4opt --k 3 --limit 20
uv run python evals/run_evals.py --suite cases --k 3 --no-critic   # ablation: no Critic
uv run python evals/run_evals.py --suite cases --k 3 --rung 0      # ablation: no escalation
uv run python evals/run_evals.py --suite nl4opt --offset 20 --limit 20 --mode direct       # baseline: LLM alone
uv run python evals/run_evals.py --suite nl4opt --offset 20 --limit 20 --mode single-shot  # baseline: one draft
```

Each run prints pass@1, pass@k, pass^k, mean and p90 cost per task, latency, escalation rate, and every failure. Full results are saved to `evals/results/`.

NL4Opt and IndustryOR problems come from the cleaned benchmark copies published with the LLM4OR survey (Xiao et al., 2025, https://github.com/LLM4OR/LLM4OR), originally from the NL4Opt competition (Ramamonjison et al., 2023) and ORLM (Tang et al., 2024).

## Deploy

Cloud Run with continuous deployment from GitHub (Developer Connect), as in the course guide. Use the included **Dockerfile** as the build type. The buildpack with entrypoint `uvicorn app:app --host 0.0.0.0 --port $PORT` also works. Set `APPROVAL_SECRET` to a random string in the service's variables. The service account needs the **Vertex AI User** role. While it's being graded or demoed, set **Minimum instances** to 1 so the first request doesn't wait for a cold start. Progress is streamed in the same response, so it works with any number of instances.

## Files

- `app.py`: FastAPI routes: `/api/formulate` and `/api/solve` (approval gate; `?stream=1` streams progress), `/api/parse_table` (CSV/Excel upload), `/api/compare` (plain-chatbot answer; its plan is checked rule by rule with the solver and judged against the proven result), `/api/examples`
- `datafiles.py`: reads uploaded CSV, TSV and Excel files into tables
- `pipeline.py`: OpenAI Agents SDK agents (Formulator, Critic, Explainer, Topic guard), guardrails, hooks, run context, router and escalation ladder
- `modeling.py`: model schema (sets and parameters can come from attached tables), safe formula compiler, CBC solve, infeasibility diagnosis, result tables, LaTeX for the math view
- `index.html`: chat with live progress, rule approval with Show math, timetable with change highlights, agent activity; the session is kept in the browser across reloads
- `static/`: KaTeX (math typesetting, served locally) and example data
- `evals/`: datasets, gold models, runner
- `tests/`: engine, pipeline and eval-harness tests. `tests/fakes.py` is a scripted SDK `Model` that stands in for Gemini.
