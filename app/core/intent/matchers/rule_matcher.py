from __future__ import annotations

import logging
from typing import Optional

from ..models import IntentResult
from ..registry import IntentRegistry

logger = logging.getLogger(__name__)


class RuleMatcher:
    def __init__(self, registry: IntentRegistry):
        self._registry = registry
        self._thresholds = registry.get_thresholds()
        self._rules = registry.get_compiled_rules()

    def match(self, message: str) -> Optional[IntentResult]:
        best_intent: Optional[str] = None
        best_conf = 0.0

        for intent_id, rules in self._rules.items():
            for regex, keywords, confidence in rules:
                if regex and regex.search(message) and confidence > best_conf:
                    best_intent = intent_id
                    best_conf = confidence
                for kw in keywords:
                    if kw in message and confidence > best_conf:
                        best_intent = intent_id
                        best_conf = confidence

        if best_intent and best_conf >= self._thresholds.rule:
            intent_def = self._registry.get_intent(best_intent)
            return IntentResult(
                intent=best_intent,
                confidence=best_conf,
                layer="rule",
                route_to=intent_def.route_to if intent_def else None,
            )
        return None
