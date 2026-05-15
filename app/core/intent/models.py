from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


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
