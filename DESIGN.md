# Feasible: design

## 1. User story

As a small business owner (such as a café, or a delivery service), I have issues organizing and planning my business. I would like to have a tool that helps me out in my operations with tasks like staff scheduling and production planning. I can explain my problem in plain language and attach my spreadsheets for context. I want the tool to be reliable and not create false plans.

## 2. Design

OpenAI Agents SDK was used for the agentic patterns, and Gemini models on Gemini Platform were used and reached through LiteLLM. The LLM generates the mathematical optimization model and feeds it to the MILP (Mixed Integer Linear Programming) solver CBC, which outputs the optimal plan. The LLM doesn’t generate code or do any arithmetic.

![Figure 1: Feasible architecture](docs/figures/architecture.png)

1. **Topic guard** (LLM) prevents irrelevant inquiries.
2. **Router** (code) runs in parallel with Topic Guard and decides which model/reasoning level to begin with. For instance, small edits to existing model start from Flash-Lite low, but a prompt with more than 160 words start with Flash-Lite high. The whole ladder is Flash-Lite low, Flash-Lite high, Flash medium, Flash high.
3. **Formulator** (LLM) generates the optimization model in JSON with sets, parameters, variables, objective, and rules.
4. **Model checks** (code) are a guardrail for the Formulator’s output that compiles the JSON with an allow-listed ast parser and runs a quick test solve. It rejects the draft and sends it back to the formulator (which uses a stronger or higher reasoning effort model in the next iteration) in cases such as using fractions for integer entities, a formula that doesn’t compile, unbounded model and more.
5. **Critic** (LLM) checks the mathematical model against the description, searches for faulty, missing, or unnecessary rules. If it finds any errors, sends the issue back to the Formulator with a higher-level model.
6. **Approval**: The human in the loop approves or objects to the model before proceeding with the solver.
7. **Solver** (code) CBC solver finds the optimal solution. If it is infeasible, a deletion filter finds the smallest set of clashing rules and a slack model finds the smallest fix.
8. **Explainer** (LLM) presents the optimal plan with options for quick modifications.

In parallel to these steps the problem is also fed to an ordinary Gemini model comparing its results with our agent in the end.

The agents read the prompts and attached files and only write the mathematical model’s JSON.

## 3. Evaluation

There are 3 configurations I compared. The first is the full system (Feasible). Single shot consists of 1 draft, with no Critic to assess and suggest changes to it. Gemini alone is Gemini 3.5 Flash, at high reasoning, with no solver.

I created 11 small business scenarios, with correct solutions, and ran each 3 times. I also used 40 NL4Opt and 30 IndustryOR problems, removing 4 whose solutions contradicted the problem statement. An answer is correct if its status and objective are within 0.5% of the correct values. For infeasible cases, the clashing rules must also be the same.

![Figure 2: Eval results](docs/figures/results.png)

Since the problems in the benchmark sets have very few decisions to make, on average, the agent's performance is not really emphasized. For instance, Gemini alone had better results on the IndustryOR set. (Though, agent’s mistakes were all measurement unit-related)

## 4. Token Cost

I compared the cost estimates to the Google Cloud bills and they differed by 4%.

| Per problem | Small business | NL4Opt | IndustryOR |
| --- | --- | --- | --- |
| Feasible | $0.019, 21 s | $0.007, 9 s | $0.027, 24 s |
| Gemini alone | $0.138, 50 s | $0.042, 20 s | $0.076, 37 s |

## 5. Metrics

- Percentage of inquiries resolved.
- Where the fails happened.
- How often users have to change their model to correctly express their problem.
- How often more expensive models have to be used.
- Cost and time to respond to an inquiry, agent timeouts, etc.
- Number and type of guardrails tripped.

## 6. Risks

I was wondering if it is possible for a low cost LLM to correctly create a plan with 186 variables, which it did. Of the errors we made using IndustryOR, all were caused by using inconsistent units of measure, e.g. kg and g, or dollars and thousands of dollars. Implementing unit checking at compile time would eliminate some of these errors.

Lastly, the big question was, do you even need an agent or solver to solve some problems? For very small problems, perhaps gemini by itself would suffice. For larger problems, an agent is helpful.
