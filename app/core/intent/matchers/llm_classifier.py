from __future__ import annotations

import inspect
import json
import logging
from typing import Dict, List, Optional, Tuple

from ..models import IntentDef, IntentResult
from ..registry import IntentRegistry

logger = logging.getLogger(__name__)


async def _invoke_llm(llm_client, prompt: str, **kwargs) -> str:
    raw = llm_client.invoke(prompt, **kwargs)
    if inspect.isawaitable(raw):
        return await raw
    return raw

CLASSIFICATION_PROMPT = """你是一个意图分类器。根据用户输入，从以下意图中选择最匹配的一个：

{intent_list}

用户输入: {message}

请以 JSON 格式输出：
{{"reasoning": "简要分析", "intent": "意图ID", "confidence": 0.0-1.0}}"""


class LLMClassifier:
    def __init__(self, llm_client, registry: IntentRegistry):
        self._llm = llm_client
        self._registry = registry
        self._thresholds = registry.get_thresholds()

    async def classify(
        self,
        message: str,
        candidates: List[Tuple[str, float]],
        context: Optional[Dict] = None,
    ) -> IntentResult:
        candidate_intents = self._resolve_candidates(candidates)
        prompt = self._build_prompt(message, candidate_intents, context)

        try:
            response = await _invoke_llm(self._llm, prompt, response_format="json")
            result = json.loads(response)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning("LLMClassifier parse error: %s", e)
            return self._make_clarification(message, candidate_intents)

        confidence = float(result.get("confidence", 0.0))
        if confidence < self._thresholds.llm:
            return self._make_clarification(message, candidate_intents)

        intent_id = result.get("intent", "")
        intent_def = self._registry.get_intent(intent_id)
        if not intent_def:
            return self._make_clarification(message, candidate_intents)

        return IntentResult(
            intent=intent_id,
            confidence=confidence,
            layer="llm",
            route_to=intent_def.route_to,
            reasoning=result.get("reasoning"),
        )

    def _resolve_candidates(
        self, candidates: List[Tuple[str, float]]
    ) -> List[IntentDef]:
        intents = []
        seen = set()
        for cid, _ in candidates:
            defn = self._registry.get_intent(cid)
            if defn and cid not in seen:
                intents.append(defn)
                seen.add(cid)
        default = self._registry.get_default_intent()
        if default and default.id not in seen:
            intents.append(default)
        return intents

    def _build_prompt(
        self,
        message: str,
        candidates: List[IntentDef],
        context: Optional[Dict],
    ) -> str:
        lines = []
        for intent in candidates:
            lines.append(f"- {intent.id}: {intent.description}")
            if intent.examples:
                for ex in intent.examples[:2]:
                    lines.append(f'  示例: "{ex}"')

        intent_list = "\n".join(lines)
        prompt = CLASSIFICATION_PROMPT.format(intent_list=intent_list, message=message)

        if context and context.get("recent_turns"):
            turns = context["recent_turns"][-3:]
            history = "\n".join(f"  {t}" for t in turns)
            prompt += f"\n\n对话历史:\n{history}"

        return prompt

    def _make_clarification(
        self, message: str, candidates: List[IntentDef]
    ) -> IntentResult:
        return IntentResult(
            intent="clarification_needed",
            confidence=0.0,
            layer="clarification",
            metadata={"candidate_ids": [c.id for c in candidates]},
        )
