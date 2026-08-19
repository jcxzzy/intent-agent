from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RuleDef:
    patterns: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    confidence: float = 0.85


@dataclass
class IntentDef:
    id: str
    display_name: str
    description: str
    route_to: str
    rules: List[RuleDef] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    requires_context: bool = False
    is_default: bool = False
    is_special: bool = False
    slots: List["SlotDef"] = field(default_factory=list)


@dataclass
class SlotDef:
    """意图槽位定义：正则与 LLM 样例抽取共用同一份定义。

    patterns 支持两种形式：
      - 字符串 "（上次|最近一次）"：捕获组文本即槽位值
      - 映射 {regex: "上次|最近一次", value: "上次"}：命中即取固定值（枚举归一化）
    examples 为 few-shot 样例（input/value/evidence），仅用于 LLM 提示词，
    绝不允许样例中的值被当作真实抽取结果（由 SlotExtractor 校验拦截）。
    """

    name: str
    type: str = "string"                    # string / number / enum
    required: bool = False
    description: str = ""
    patterns: List[Any] = field(default_factory=list)
    enum_values: List[str] = field(default_factory=list)
    prompt_when_missing: str = ""
    examples: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class SlotValue:
    value: Any
    source: str                             # rule / llm
    confidence: float = 1.0


@dataclass
class Thresholds:
    rule: float = 0.85
    embedding: float = 0.78
    llm: float = 0.60

    @classmethod
    def from_config(cls, config: Dict) -> Thresholds:
        defaults = {k: f.default for k, f in cls.__dataclass_fields__.items()}
        return cls(**{k: config.get(k, defaults[k]) for k in defaults})


@dataclass
class IntentResult:
    intent: str
    confidence: float
    layer: str
    route_to: Optional[str] = None
    reasoning: Optional[str] = None
    clarification_questions: Optional[List[str]] = None
    metadata: Optional[Dict] = None
    slots: Dict[str, SlotValue] = field(default_factory=dict)
    missing_required_slots: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """标准 JSON 输出：指令API（route_to）+ 意图 + 槽位参数一次性返回。"""
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "layer": self.layer,
            "route_to": self.route_to,
            "reasoning": self.reasoning,
            "slots": {
                name: {"value": v.value, "source": v.source, "confidence": v.confidence}
                for name, v in self.slots.items()
            },
            "missing_required_slots": list(self.missing_required_slots),
            "clarification_questions": list(self.clarification_questions or []),
        }

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


@dataclass
class IntentMetrics:
    classify_total: int = 0
    classify_by_layer: Dict[str, int] = field(default_factory=dict)
    classify_by_intent: Dict[str, int] = field(default_factory=dict)
    classify_errors: int = 0

    def record(self, result: IntentResult) -> None:
        self.classify_total += 1
        self.classify_by_layer[result.layer] = self.classify_by_layer.get(result.layer, 0) + 1
        self.classify_by_intent[result.intent] = self.classify_by_intent.get(result.intent, 0) + 1

    def record_error(self) -> None:
        self.classify_errors += 1
