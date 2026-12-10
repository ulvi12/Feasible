"""A scripted stand-in for Gemini that plugs into the OpenAI Agents SDK as a real `Model`.

Tests write scripts as `script(model, effort, system, user, schema_name) -> (data, usage)`, where data is a dict
(sent as JSON) or a raw string (sent as-is, e.g. to simulate a cut-off reply).
"""
from __future__ import annotations

import json

from agents import ModelResponse, Usage
from agents.models.interface import Model
from openai.types.responses import ResponseOutputMessage, ResponseOutputText, ResponseReasoningItem
from openai.types.responses.response_reasoning_item import Summary
from openai.types.responses.response_usage import OutputTokensDetails

import pipeline

AGENT_FOR_SCHEMA = {"FormulatorReply": "formulator", "CriticReply": "critic", "Explanation": "explainer", "DirectAnswer": "direct",
                    "TopicCheck": "topic"}


class ScriptModel(Model):
    def __init__(self, name, effort, script):
        self.model, self.effort, self.script = name, effort, script

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs,
                           tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        user = input if isinstance(input, str) else json.dumps(input, default=str)
        data, usage = await self.script(self.model, self.effort, system_instructions, user, output_schema.name())
        text = data if isinstance(data, str) else json.dumps(data)
        output = []
        if usage.get("thoughts"):
            output.append(ResponseReasoningItem(id="r1", type="reasoning",
                                                summary=[Summary(text=usage["thoughts"], type="summary_text")]))
        output.append(ResponseOutputMessage(id="m1", type="message", role="assistant", status="completed",
                                            content=[ResponseOutputText(text=text, type="output_text", annotations=[])]))
        u = Usage(requests=1, input_tokens=usage["in"], output_tokens=usage["out"],
                  total_tokens=usage["in"] + usage["out"],
                  output_tokens_details=OutputTokensDetails(reasoning_tokens=usage.get("reasoning_tokens", 0)))
        return ModelResponse(output=output, usage=u, response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


def use_script(monkeypatch, script):
    """Route every agent call through `script` instead of Vertex AI."""
    from agents import ModelSettings
    from openai.types.shared import Reasoning

    monkeypatch.setattr(pipeline, "model_for",
                        lambda name, effort: (ScriptModel(name, effort, script),
                                              ModelSettings(reasoning=Reasoning(effort=effort))))


class Script:
    """Queued replies per agent; records every call. The topic guard says 'on topic' unless scripted."""

    def __init__(self, replies, usage=None):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.calls = []
        self.usage = usage or {"in": 1000, "out": 200}

    async def __call__(self, model, effort, system, user, schema_name):
        agent = AGENT_FOR_SCHEMA[schema_name]
        self.calls.append({"agent": agent, "model": model, "effort": effort, "user": user})
        if agent == "topic" and not self.replies.get("topic"):
            return {"on_topic": True, "reason": "planning request"}, {"in": 100, "out": 20}
        return self.replies[agent].pop(0), dict(self.usage)
