from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ..models import IntentResult, SlotDef, SlotValue
from ..registry import IntentRegistry
from ._llm_utils import invoke_llm
from ._slot_utils import (
    context_turns_from,
    format_slot_lines,
    merge_validated_slots,
    validate_slot_value,
)

logger = logging.getLogger(__name__)

SLOT_JOINT_PROMPT_TEMPLATE = """你是意图与槽位联合预测器。请从【用户输入】中判断意图（指令API），并在同一次输出中完成该意图槽位参数的填充。

候选意图:
{intent_list}

规则:
1. intent 必须是候选意图之一
2. 槽位值只能依据【用户输入】和【对话历史】抽取；未提及的槽位 value 必须为 null
3. 参考示例仅展示输出格式，示例中的输入和值绝对禁止作为抽取结果
4. evidence 必须原文引用【用户输入】或【对话历史】中支持该值的最小片段
5. enum 槽位的 value 必须是给定可选值之一
{context_rules}
【用户输入】
{message}
【/用户输入】

只输出 JSON:
{{"intent": "意图ID", "confidence": 0.0-1.0, "slots": {{"槽位名": {{"value": 值或null, "evidence": "原文片段", "confidence": 0.0-1.0}}}}}}"""


class SlotExtractor:
    """意图命中后的槽位抽取器：正则优先，LLM 联合预测兜底。

    - Stage 1 正则抽取：零成本，覆盖显式值，可对枚举值归一化。
    - Stage 2 小模型层联合预测：必填槽位缺失时发起一次 LLM 调用，
      在候选意图范围内同时完成意图确认/修正与槽位填充。
      llm_joint_used=True 表示上游（大模型层）已完成联合预测，不再重复调用。
    - 防样例污染：LLM 返回的每个槽位必须携带 evidence 且能在用户输入或
      对话历史中定位，照抄 few-shot 示例的值会因证据缺失被结构性拦截。
    """

    def __init__(self, llm_client, registry: IntentRegistry):
        self._llm = llm_client
        self._registry = registry

    async def extract(
        self,
        message: str,
        result: IntentResult,
        context: Optional[Dict] = None,
        candidates: Optional[List[str]] = None,
        llm_joint_used: bool = False,
    ) -> IntentResult:
        if not self._registry.slot_extraction_enabled:
            return result
        compiled = self._registry.get_compiled_slots(result.intent)
        if not compiled:
            return result

        # Stage 1: 正则抽取（跳过已填充的槽位，保留上游联合预测结果）
        self._regex_stage(compiled, message, result)

        missing_required = [s for s, _ in compiled if s.required and s.name not in result.slots]

        # Stage 2: 小模型层联合预测（仅必填缺失且上游未做过联合预测时）
        if (
            missing_required
            and not llm_joint_used
            and self._registry.slot_llm_fallback
            and self._llm is not None
        ):
            compiled = await self._joint_llm_stage(message, result, compiled, candidates, context)

        result.missing_required_slots = [
            s.name for s, _ in compiled if s.required and s.name not in result.slots
        ]
        if result.missing_required_slots:
            questions = [
                s.prompt_when_missing
                for s, _ in compiled
                if s.name in result.missing_required_slots and s.prompt_when_missing
            ]
            if questions:
                result.clarification_questions = questions
        return result

    # ── Stage 1: 正则 ──────────────────────────────────────────

    def _regex_stage(
        self,
        compiled: List[Tuple[SlotDef, list]],
        message: str,
        result: IntentResult,
    ) -> None:
        for slot, patterns in compiled:
            if slot.name in result.slots:
                continue
            value = self._regex_extract(slot, patterns, message)
            if value is not None:
                result.slots[slot.name] = SlotValue(value=value, source="rule", confidence=1.0)

    def _regex_extract(
        self, slot: SlotDef, patterns: List[Tuple[re.Pattern, Optional[str]]], message: str
    ) -> Optional[Any]:
        for regex, fixed_value in patterns:
            m = regex.search(message)
            if not m:
                continue
            value = fixed_value
            if value is None:
                if m.groups():
                    value = next((g for g in m.groups() if g is not None), m.group(0))
                else:
                    value = m.group(0)
            if not validate_slot_value(slot, value):
                logger.debug("slot %s regex value %r rejected by validation", slot.name, value)
                continue
            return value
        return None

    # ── Stage 2: 小模型层联合预测 ──────────────────────────────

    async def _joint_llm_stage(
        self,
        message: str,
        result: IntentResult,
        compiled: List[Tuple[SlotDef, list]],
        candidates: Optional[List[str]],
        context: Optional[Dict],
    ) -> List[Tuple[SlotDef, list]]:
        """一次 LLM 调用完成候选内意图确认/修正 + 槽位填充。

        返回最终意图对应的 compiled 槽位表（意图可能被修正）。
        """
        candidate_ids = list(candidates) if candidates else [result.intent]
        prompt = self._build_prompt(message, candidate_ids, context)
        try:
            response = await invoke_llm(self._llm, prompt, response_format="json")
            data = json.loads(response)
        except Exception as e:
            logger.warning("SlotExtractor joint LLM error: %s", e)
            return compiled
        if not isinstance(data, dict):
            return compiled

        # 意图修正：仅允许切换到候选内的意图
        llm_intent = data.get("intent") or result.intent
        if llm_intent != result.intent:
            if llm_intent in candidate_ids and self._registry.get_intent(llm_intent):
                intent_def = self._registry.get_intent(llm_intent)
                result.intent = llm_intent
                result.route_to = intent_def.route_to
                result.layer = "llm"
                try:
                    result.confidence = max(0.0, min(1.0, float(data.get("confidence", result.confidence))))
                except (TypeError, ValueError):
                    pass
                logger.info("joint prediction switched intent to %s", llm_intent)
                # 意图已切换：旧意图的槽位作废，对新意图重跑正则
                result.slots = {}
                compiled = self._registry.get_compiled_slots(llm_intent)
                self._regex_stage(compiled, message, result)
            else:
                logger.info("joint prediction intent %r outside candidates, ignored", llm_intent)

        # 槽位合并：只接受最终意图的槽位定义中尚未填充的
        filled_before = set(result.slots.keys())
        merge_validated_slots(
            [s for s, _ in compiled],
            data.get("slots"),
            skip_names=filled_before,
            message=message,
            context_turns=context_turns_from(context),
            into=result.slots,
            logger=logger,
        )
        return compiled

    def _build_prompt(
        self,
        message: str,
        candidate_ids: List[str],
        context: Optional[Dict],
    ) -> str:
        lines = []
        for cid in candidate_ids:
            intent = self._registry.get_intent(cid)
            if not intent:
                continue
            lines.append(f"- {cid}: {intent.description}")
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
            context_rules = f"\n对话历史（可作为抽取依据）:\n{history}"
        else:
            context_rules = ""

        return SLOT_JOINT_PROMPT_TEMPLATE.format(
            intent_list="\n".join(lines),
            context_rules=context_rules,
            message=message,
        )
