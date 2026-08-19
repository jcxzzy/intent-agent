from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional, Tuple

from ..models import IntentDef, IntentResult
from ..registry import IntentRegistry
from ._llm_utils import invoke_llm
from ._slot_utils import context_turns_from, format_slot_lines, merge_validated_slots

logger = logging.getLogger(__name__)

JOINT_CLASSIFICATION_PROMPT = """你是一个意图与槽位联合预测器。根据用户输入，从以下意图（指令API）中选择最匹配的一个，并在同一次输出中完成该意图槽位参数的填充：

{intent_list}

用户输入: {message}

请以 JSON 格式输出：
{{"reasoning": "简要分析", "intent": "意图ID", "confidence": 0.0-1.0, "slots": {{"槽位名": {{"value": "值或null", "evidence": "输入中的原文依据", "confidence": 0.0-1.0}}}}}}

要求:
1. 槽位值只能来自用户输入或对话历史，未提及的槽位 value 必须为 null
2. 参考示例仅展示输出格式，示例中的输入和值绝对禁止作为抽取结果
3. enum 槽位的 value 必须是给定可选值之一
4. evidence 必须原文引用用户输入/对话历史中支持该值的最小依据片段
{context_rules}"""


class LLMClassifier:
    """Layer 2 大模型联合预测：一次调用同时返回意图与槽位参数。"""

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
            response = await invoke_llm(self._llm, prompt, response_format="json")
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

        slots: dict = {}
        context_turns = context_turns_from(context)
        merge_validated_slots(
            intent_def.slots,
            result.get("slots"),
            skip_names=set(),
            message=message,
            context_turns=context_turns,
            into=slots,
            logger=logger,
        )

        return IntentResult(
            intent=intent_id,
            confidence=confidence,
            layer="llm",
            route_to=intent_def.route_to,
            reasoning=result.get("reasoning"),
            slots=slots,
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
            for ex in intent.examples[:2]:
                lines.append(f'  示例: "{ex}"')
            if intent.slots:
                def_lines, example_lines = format_slot_lines(intent.slots)
                lines.append("  槽位:")
                lines.extend(f"  {l}" for l in def_lines)
                if example_lines:
                    lines.append("  槽位参考示例（仅展示格式，值绝对禁止照抄）:")
                    lines.extend(f"    {l}" for l in example_lines)

        context_turns = context_turns_from(context)
        if context_turns:
            history = "\n".join(f"  {t}" for t in context_turns[-3:])
            context_rules = f"5. 对话历史（可作为抽取依据）:\n{history}"
        else:
            context_rules = ""

        return JOINT_CLASSIFICATION_PROMPT.format(
            intent_list="\n".join(lines),
            message=message,
            context_rules=context_rules,
        )

    def _make_clarification(
        self, message: str, candidates: List[IntentDef]
    ) -> IntentResult:
        return IntentResult(
            intent="clarification_needed",
            confidence=0.0,
            layer="clarification",
            metadata={"candidate_ids": [c.id for c in candidates]},
        )
