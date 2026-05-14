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
