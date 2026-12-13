"""Cloud Run entrypoint for Feasible."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

import pipeline
from datafiles import DataFileError, parse_upload
from pipeline import ModelNotConfigured, RunContext
from modeling import DataTable, ModelError, OptModel, table_key

ROOT = Path(__file__).parent
app = FastAPI(title="Feasible")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")  # KaTeX, served locally
slots = asyncio.Semaphore(int(os.getenv("MAX_CONCURRENT_REQUESTS", "4")))


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=8000)


class TableIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    columns: list[str] = Field(min_length=1, max_length=40)
    rows: list[list[str]] = Field(max_length=2000)


class FormulateRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    model: dict | None = None
    tables: list[TableIn] = Field(default_factory=list, max_length=5)


class SolveRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    model: dict
    approval_token: str
    approved: bool
    tables: list[TableIn] = Field(default_factory=list, max_length=5)


def data_tables(items: list[TableIn]) -> list[DataTable]:
    return [DataTable(name=t.name, columns=[c[:80] for c in t.columns], rows=[[str(c)[:200] for c in r] for r in t.rows])
            for t in items]


@app.get("/results")
async def results():
    # The evaluation results page (numbers from evals/results/final_*.json).
    return HTMLResponse((ROOT / "results.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/")
async def index():
    # no-store: always serve the current page, never a copy the browser kept from an earlier version
    return HTMLResponse((ROOT / "index.html").read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health():
    return {"status": "ok", "fast_model": pipeline.FAST, "strong_model": pipeline.STRONG,
            "model_configured": await asyncio.to_thread(pipeline.model_configured)}


@app.get("/api/examples")
async def examples():
    items = json.loads((ROOT / "examples/prompts.json").read_text(encoding="utf-8"))
    for item in items:  # attach example spreadsheets, parsed the same way as uploads
        item["tables"] = [parse_upload(f, (ROOT / "static/examples" / f).read_bytes()).model_dump()
                          for f in item.get("attachments", [])]
    return items


@app.post("/api/parse_table")
async def parse_table(file: UploadFile = File(...)):
    data = await file.read(2_000_001)
    try:
        table = await asyncio.to_thread(parse_upload, file.filename or "data.csv", data)
    except DataFileError as exc:
        raise HTTPException(422, str(exc))
    return table.model_dump()


async def execute(work, ctx: RunContext) -> tuple[dict, int]:
    try:
        async with slots:
            async with asyncio.timeout(int(os.getenv("REQUEST_DEADLINE_SECONDS", "240"))):
                body = await work
        status = 200
    except ModelNotConfigured as exc:
        body, status = {"action": "error", "message": f"The language model is not configured: {exc}"}, 503
    except TimeoutError:
        body, status = {"action": "error", "message": "That took too long. Try a smaller problem."}, 504
    except Exception as exc:  # keep the trace for the UI; don't leak internals
        logging.exception("request failed")
        body, status = {"action": "error", "message": f"Something went wrong ({type(exc).__name__}). Please retry."}, 502
    body["trace"] = ctx.trace
    body["cost"] = ctx.cost()
    return body, status


def _light(event: dict) -> dict:
    return {k: v for k, v in event.items() if k != "thoughts"}


async def guarded(work, ctx: RunContext, stream: bool = False):
    """Run one request. With stream=True, send progress events as NDJSON lines while it works, then the result."""
    if not stream:
        body, status = await execute(work, ctx)
        return JSONResponse(body, status_code=status)
    queue: asyncio.Queue = asyncio.Queue()
    ctx.listener = lambda e: queue.put_nowait({"type": "progress", "event": _light(e)})
    task = asyncio.create_task(execute(work, ctx))

    async def lines():
        getter = None
        while True:
            getter = getter or asyncio.create_task(queue.get())
            # A model can think for 30+ seconds without an event. Proxies and load balancers drop connections that
            # go quiet that long, so send a tiny keep-alive line every 10 seconds; the page ignores it.
            done, _ = await asyncio.wait({getter, task}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                yield '{"type":"ping"}\n'
                continue
            if getter in done:
                yield json.dumps(getter.result(), default=str) + "\n"
                getter = None
                continue
            getter.cancel()
            break
        while not queue.empty():
            yield json.dumps(queue.get_nowait(), default=str) + "\n"
        body, status = task.result()
        yield json.dumps({"type": "result", "status": status, "body": body}, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/formulate")
async def formulate(req: FormulateRequest, stream: bool = False):
    if req.messages[-1].role != "user":
        raise HTTPException(422, "The last message must be from the user.")
    current = None
    if req.model:
        try:
            current = OptModel.model_validate(req.model)
        except ValidationError:
            current = None
    ctx = RunContext(tables=data_tables(req.tables))
    msgs = [m.model_dump() for m in req.messages]
    return await guarded(pipeline.formulate(ctx, msgs, current), ctx, stream)


class Pin(BaseModel):
    variable: str = Field(max_length=60)
    key: list[str | int] = Field(max_length=6)
    value: int = Field(ge=0, le=1)
    label: str = Field(min_length=1, max_length=120)


class EditRequest(BaseModel):
    model: dict
    approval_token: str
    tables: list[TableIn] = Field(default_factory=list, max_length=5)
    add: list[Pin] = Field(default_factory=list, max_length=10)
    remove: list[str] = Field(default_factory=list, max_length=20)


@app.post("/api/edit_plan")
async def edit_plan(req: EditRequest):
    """Take someone off a shift (or undo it) and re-solve, with no language model in the loop."""
    try:
        model = OptModel.model_validate(req.model)
    except ValidationError:
        raise HTTPException(422, "The model is not valid.")
    tables = data_tables(req.tables)
    if not pipeline.verify(model, req.approval_token, tables):
        raise HTTPException(403, "This model changed after review. Ask Feasible to update it, then approve again.")
    ctx = RunContext(tables=tables)
    try:
        body, status = await execute(pipeline.edit_plan(ctx, model, [p.model_dump() for p in req.add], req.remove), ctx)
    except ModelError as exc:
        raise HTTPException(422, str(exc))
    return JSONResponse(body, status_code=status)


class CompareRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    tables: list[TableIn] = Field(default_factory=list, max_length=5)
    status: str = Field(max_length=20)
    objective: float | None = None
    sense: str = Field(default="minimize", pattern="^(minimize|maximize|none)$")
    model: dict | None = None
    approval_token: str = ""
    chatbot: dict | None = None  # the answer from /api/chatbot, fetched while the user was reviewing the rules
    chatbot_signature: str = ""


class ChatbotRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    tables: list[TableIn] = Field(default_factory=list, max_length=5)


@app.post("/api/chatbot")
async def chatbot(req: ChatbotRequest):
    """Start the plain chatbot as soon as the user sends the problem; its answer doesn't depend on our model."""
    ctx = RunContext(tables=data_tables(req.tables))
    body, status = await execute(pipeline.ask_chatbot(ctx, [m.model_dump() for m in req.messages]), ctx)
    return JSONResponse(body, status_code=status)


@app.post("/api/compare")
async def compare(req: CompareRequest):
    """What a plain chatbot (same Gemini, no solver) says, judged against the proven result and the rules."""
    tables = data_tables(req.tables)
    model = None
    if req.model:
        try:
            model = OptModel.model_validate(req.model)
        except ValidationError:
            model = None
        if model is not None and not pipeline.verify(model, req.approval_token, tables):
            model = None  # only check plans against a model the user approved
    ctx = RunContext(tables=tables)
    msgs = [m.model_dump() for m in req.messages]
    proven = {"status": req.status, "objective": req.objective, "sense": req.sense}
    answer = None
    if req.chatbot is not None and hmac.compare_digest(pipeline.sign_answer(req.chatbot), req.chatbot_signature):
        answer = req.chatbot  # only an answer this server produced
    body, status = await execute(pipeline.compare_with_chatbot(ctx, msgs, proven, model, answer), ctx)
    return JSONResponse(body, status_code=status)


@app.post("/api/solve")
async def solve(req: SolveRequest, stream: bool = False):
    # Human-in-the-loop gate: only a model the user saw and approved, unchanged since review, is solved.
    if not req.approved:
        raise HTTPException(403, "Approve the rules before solving.")
    try:
        model = OptModel.model_validate(req.model)
    except ValidationError:
        raise HTTPException(422, "The model is not valid.")
    tables = data_tables(req.tables)
    if not pipeline.verify(model, req.approval_token, tables):
        raise HTTPException(403, "This model changed after review. Ask Feasible to update it, then approve again.")
    ctx = RunContext(tables=tables)
    msgs = [m.model_dump() for m in req.messages]
    try:
        return await guarded(pipeline.solve_and_explain(ctx, msgs, model), ctx, stream)
    except ModelError as exc:
        raise HTTPException(422, str(exc))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
