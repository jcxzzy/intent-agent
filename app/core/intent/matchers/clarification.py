from __future__ import annotations

import inspect
import json
import logging
from typing import List

from ..models import IntentResult
from ..registry import IntentRegistry

logger = logging.getLogger(__name__)


async def _invoke_llm(llm_client, prompt: str, **kwargs) -> str:
    raw = llm_client.invoke(prompt, **kwargs)
    if inspect.isawaitable(raw):
        return await raw
    return raw

CLARIFICATION_PROMPT = """用户说: "{message}"

我无法确定用户意图。最可能的候选意图:
{candidates_text}

请生成 1-2 个简短澄清问题。JSON 格式输出:
{{"questions": ["问题1", "问题2"]}}"""


class ClarificationGenerator:
    def __init__(self, llm_client, registry: IntentRegistry):
        self._llm = llm_client
        self._registry = registry

    async def generate(
        self, message: str, candidates: List[IntentResult]
    ) -> IntentResult:
        top_candidates = sorted(candidates, key=lambda x: x.confidence, reverse=True)[:3]

        candidates_text = "\n".join(
            f"- {c.intent} (置信度: {c.confidence:.2f})"
            for c in top_candidates
        )
        prompt = CLARIFICATION_PROMPT.format(
            message=message, candidates_text=candidates_text
        )

        questions = await self._get_questions(prompt)

        return IntentResult(
            intent="clarification_needed",
            confidence=0.0,
            layer="clarification",
            clarification_questions=questions,
            metadata={"candidates": [{"intent": c.intent, "confidence": c.confidence} for c in top_candidates]},
        )

    async def _get_questions(self, prompt: str) -> List[str]:
        try:
            response = await _invoke_llm(self._llm, prompt, response_format="json")
            result = json.loads(response)
            questions = result.get("questions", [])
            if questions:
                return questions
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("ClarificationGenerator LLM error: %s", e)

        return ["请问您能更具体地描述您的需求吗？"]
