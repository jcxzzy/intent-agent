from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from numpy.typing import NDArray

from .models import IntentDef, RuleDef, SlotDef, Thresholds

logger = logging.getLogger(__name__)

CompiledRules = Dict[str, List[Tuple[Optional[re.Pattern], List[str], float]]]
EmbeddingMap = Dict[str, List[NDArray]]
# intent_id -> [(SlotDef, [(compiled_regex, fixed_value_or_None)])]
CompiledSlots = Dict[str, List[Tuple[SlotDef, List[Tuple[re.Pattern, Optional[str]]]]]]


class IntentRegistry:
    def __init__(self, config_path: str, embedding_client=None):
        self._config_path = config_path
        self._embedding_client = embedding_client
        self._intents: Dict[str, IntentDef] = {}
        self._thresholds = Thresholds()
        self._compiled_rules: CompiledRules = {}
        self._example_embeddings: EmbeddingMap = {}
        self._compiled_slots: CompiledSlots = {}
        self._llm_candidate_top_k = 3
        self._slot_extraction_enabled = True
        self._slot_llm_fallback = True

    @property
    def intents(self) -> Dict[str, IntentDef]:
        return dict(self._intents)

    async def load(self) -> None:
        with open(self._config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        self._thresholds = Thresholds.from_config(raw.get("thresholds", {}))

        llm_cfg = raw.get("llm", {})
        self._llm_candidate_top_k = llm_cfg.get("candidate_top_k", 3)

        slot_cfg = raw.get("slot_extraction", {})
        self._slot_extraction_enabled = slot_cfg.get("enabled", True)
        self._slot_llm_fallback = slot_cfg.get("llm_fallback", True)

        intents_raw = raw.get("intents", [])
        self._intents.clear()
        self._compiled_rules.clear()
        self._example_embeddings.clear()
        self._compiled_slots.clear()

        for item in intents_raw:
            intent = self._parse_intent(item)
            if intent.id in self._intents:
                raise ValueError(f"duplicate intent id: {intent.id}")
            self._intents[intent.id] = intent

        self._validate()
        self._compile_rules()
        self._compile_slots()
        await self._compute_embeddings()

        logger.info("IntentRegistry loaded %d intents from %s", len(self._intents), self._config_path)

    async def reload(self) -> None:
        await self.load()

    def get_intent(self, intent_id: str) -> Optional[IntentDef]:
        return self._intents.get(intent_id)

    def get_all_routes(self) -> Dict[str, str]:
        return {iid: i.route_to for iid, i in self._intents.items()}

    def get_llm_prompt_snippet(self) -> str:
        lines = []
        for intent in self._intents.values():
            if intent.is_special:
                continue
            lines.append(f"- {intent.id}: {intent.description}")
        return "\n".join(lines)

    def get_compiled_rules(self) -> CompiledRules:
        return dict(self._compiled_rules)

    def get_compiled_slots(self, intent_id: str) -> List[Tuple[SlotDef, List[Tuple[re.Pattern, Optional[str]]]]]:
        return self._compiled_slots.get(intent_id, [])

    def get_intent_slots(self, intent_id: str) -> List[SlotDef]:
        intent = self._intents.get(intent_id)
        return list(intent.slots) if intent else []

    @property
    def slot_extraction_enabled(self) -> bool:
        return self._slot_extraction_enabled

    @property
    def slot_llm_fallback(self) -> bool:
        return self._slot_llm_fallback

    def get_example_embeddings(self) -> EmbeddingMap:
        return dict(self._example_embeddings)

    def get_default_intent(self) -> IntentDef:
        for i in self._intents.values():
            if i.is_default:
                return i
        raise ValueError("no default intent configured")

    def get_thresholds(self) -> Thresholds:
        return self._thresholds

    @property
    def llm_candidate_top_k(self) -> int:
        return self._llm_candidate_top_k

    def _parse_intent(self, raw: dict) -> IntentDef:
        rules = []
        for r in raw.get("rules", []):
            rules.append(RuleDef(
                patterns=r.get("patterns", []),
                keywords=r.get("keywords", []),
                confidence=r.get("confidence", 0.85),
            ))
        slots = []
        for s in raw.get("slots", []):
            slots.append(SlotDef(
                name=s["name"],
                type=s.get("type", "string"),
                required=s.get("required", False),
                description=s.get("description", ""),
                patterns=s.get("patterns", []),
                enum_values=s.get("enum_values", []),
                prompt_when_missing=s.get("prompt_when_missing", ""),
                examples=s.get("examples", []),
            ))
        return IntentDef(
            id=raw["id"],
            display_name=raw["display_name"],
            description=raw["description"],
            route_to=raw["route_to"],
            rules=rules,
            examples=raw.get("examples", []),
            requires_context=raw.get("requires_context", False),
            is_default=raw.get("is_default", False),
            is_special=raw.get("is_special", False),
            slots=slots,
        )

    def _validate(self) -> None:
        if not self._intents:
            raise ValueError("no intents configured")
        has_default = any(i.is_default for i in self._intents.values())
        if not has_default:
            raise ValueError("no default intent configured; set is_default: true on one intent")

    def _compile_rules(self) -> None:
        self._compiled_rules.clear()
        for intent_id, intent in self._intents.items():
            compiled = []
            for rule in intent.rules:
                regex = None
                if rule.patterns:
                    combined = "|".join(rule.patterns)
                    regex = re.compile(combined)
                compiled.append((regex, list(rule.keywords), rule.confidence))
            if compiled:
                self._compiled_rules[intent_id] = compiled

    def _compile_slots(self) -> None:
        self._compiled_slots.clear()
        for intent in self._intents.values():
            entries = []
            for slot in intent.slots:
                compiled = []
                for p in slot.patterns:
                    if isinstance(p, dict):
                        compiled.append((re.compile(p["regex"]), p.get("value")))
                    else:
                        compiled.append((re.compile(p), None))
                entries.append((slot, compiled))
            if entries:
                self._compiled_slots[intent.id] = entries

    async def _compute_embeddings(self) -> None:
        self._example_embeddings.clear()
        if not self._embedding_client:
            return
        for intent_id, intent in self._intents.items():
            if not intent.examples:
                continue
            vecs = await self._embedding_client.embed_batch(intent.examples)
            self._example_embeddings[intent_id] = [np.asarray(v, dtype=np.float32) for v in vecs]
