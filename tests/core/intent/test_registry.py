import os

import numpy as np
import pytest

from app.core.intent.models import IntentDef, Thresholds
from app.core.intent.registry import IntentRegistry


class TestIntentRegistryLoad:
    @pytest.mark.asyncio
    async def test_load_valid_config(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        assert len(reg.intents) == 2

    @pytest.mark.asyncio
    async def test_get_intent(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        intent = reg.get_intent("interview_analysis")
        assert intent is not None
        assert intent.display_name == "面试分析"

    @pytest.mark.asyncio
    async def test_get_intent_not_found(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        assert reg.get_intent("nonexistent") is None

    @pytest.mark.asyncio
    async def test_get_default_intent(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        default = reg.get_default_intent()
        assert default is not None
        assert default.id == "general_qa"

    @pytest.mark.asyncio
    async def test_get_thresholds(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        t = reg.get_thresholds()
        assert t.rule == 0.85
        assert t.embedding == 0.78
        assert t.llm == 0.60

    @pytest.mark.asyncio
    async def test_compiled_rules(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        rules = reg.get_compiled_rules()
        assert "interview_analysis" in rules
        assert len(rules["interview_analysis"]) > 0

    @pytest.mark.asyncio
    async def test_example_embeddings(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        embeddings = reg.get_example_embeddings()
        assert "interview_analysis" in embeddings
        assert len(embeddings["interview_analysis"]) == 3
        assert embeddings["interview_analysis"][0].shape == (128,)

    @pytest.mark.asyncio
    async def test_llm_candidate_top_k(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        assert reg.llm_candidate_top_k == 3

    @pytest.mark.asyncio
    async def test_get_all_routes(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        routes = reg.get_all_routes()
        assert routes["interview_analysis"] == "interview_agent"
        assert routes["general_qa"] == "general_agent"


class TestIntentRegistryValidation:
    @pytest.mark.asyncio
    async def test_duplicate_id_raises(self, tmp_path, mock_embedding_client):
        cfg = tmp_path / "bad.yaml"
        cfg.write_text("""
thresholds:
  rule: 0.85
  embedding: 0.78
  llm: 0.60
llm:
  model: "test"
  temperature: 0.0
  max_tokens: 200
  use_cot: true
  candidate_top_k: 3
intents:
  - id: dup
    display_name: "A"
    description: "desc"
    route_to: "agent_a"
  - id: dup
    display_name: "B"
    description: "desc"
    route_to: "agent_b"
""")
        reg = IntentRegistry(str(cfg), embedding_client=mock_embedding_client)
        with pytest.raises(ValueError, match="duplicate intent id"):
            await reg.load()

    @pytest.mark.asyncio
    async def test_no_default_raises(self, tmp_path, mock_embedding_client):
        cfg = tmp_path / "no_default.yaml"
        cfg.write_text("""
thresholds:
  rule: 0.85
  embedding: 0.78
  llm: 0.60
llm:
  model: "test"
  temperature: 0.0
  max_tokens: 200
  use_cot: true
  candidate_top_k: 3
intents:
  - id: only
    display_name: "Only"
    description: "desc"
    route_to: "agent"
""")
        reg = IntentRegistry(str(cfg), embedding_client=mock_embedding_client)
        with pytest.raises(ValueError, match="default"):
            await reg.load()
