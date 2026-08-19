from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from ..models import SlotDef, SlotValue


def normalize_text(text: str) -> str:
    """去空白 + 小写，用于证据片段的宽松包含匹配。"""
    return re.sub(r"\s+", "", str(text or "")).casefold()


def evidence_found(evidence: str, message: str, context_turns: List[str]) -> bool:
    """证据片段必须能在用户输入或对话历史中定位，否则视为不可信（含样例污染）。"""
    if not evidence:
        return False
    ne = normalize_text(evidence)
    if not ne:
        return False
    if ne in normalize_text(message):
        return True
    return any(ne in normalize_text(t) for t in context_turns)


def validate_slot_value(slot: SlotDef, value: Any) -> bool:
    if slot.type == "enum" and slot.enum_values:
        return value in slot.enum_values
    if slot.type == "number":
        try:
            float(str(value))
        except (TypeError, ValueError):
            return False
    return True


def clamp_confidence(raw: Any, default: float = 0.8) -> float:
    try:
        return max(0.0, min(1.0, float(raw)))
    except (TypeError, ValueError):
        return default


def context_turns_from(context: Optional[Dict]) -> List[str]:
    if context and context.get("recent_turns"):
        return [str(t) for t in context["recent_turns"]]
    return []


def format_slot_lines(slots: List[SlotDef]) -> Tuple[List[str], List[str]]:
    """把槽位定义格式化为提示词片段，返回 (定义行, 样例行)。

    样例行即 few-shot：输入 → {"槽位": {"value", "evidence"}}，
    仅供 LLM 理解输出格式，抽取结果必须以 evidence 在真实输入中定位。
    """
    def_lines: List[str] = []
    example_lines: List[str] = []
    for slot in slots:
        req = ", 必填" if slot.required else ""
        line = f"- {slot.name} ({slot.type}{req})"
        if slot.description:
            line += f": {slot.description}"
        def_lines.append(line)
        if slot.enum_values:
            def_lines.append(f"  可选值: {' | '.join(slot.enum_values)}")
        for ex in slot.examples:
            inp = ex.get("input", "")
            val = ex.get("value", "")
            evi = ex.get("evidence", val)
            example_lines.append(
                f'输入: "{inp}" → {{"{slot.name}": {{"value": "{val}", "evidence": "{evi}"}}}}'
            )
    return def_lines, example_lines


def merge_validated_slots(
    slots: List[SlotDef],
    raw_slots: Optional[Dict],
    *,
    skip_names: set,
    message: str,
    context_turns: List[str],
    into: Dict[str, SlotValue],
    logger=None,
) -> None:
    """校验并合并 LLM 联合预测返回的槽位，未通过校验的一律丢弃。"""
    if not isinstance(raw_slots, dict):
        return
    for slot in slots:
        if slot.name in skip_names or slot.name in into:
            continue
        entry = raw_slots.get(slot.name)
        if not isinstance(entry, dict):
            continue
        value = entry.get("value")
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        evidence = str(entry.get("evidence") or "")
        if not evidence_found(evidence, message, context_turns):
            if logger:
                logger.info(
                    "rejected slot %s=%r: evidence %r not found in input (possible example contamination)",
                    slot.name, value, evidence,
                )
            continue
        if not validate_slot_value(slot, value):
            if logger:
                logger.info("rejected slot %s=%r: value failed validation", slot.name, value)
            continue
        into[slot.name] = SlotValue(
            value=value,
            source="llm",
            confidence=clamp_confidence(entry.get("confidence", 0.8)),
        )
