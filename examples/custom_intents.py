#!/usr/bin/env python3
"""
自定义意图配置示例

演示如何编写自己的 intent_config.yaml 来适配不同业务场景。
本例使用客服场景（退款、投诉、咨询、闲聊）。

运行方式:
  cd /path/to/intent-agent
  python3 examples/custom_intents.py
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.intent import IntentRouter, IntentResult


class DemoEmbeddingClient:
    def __init__(self, dims: int = 128):
        self._dims = dims

    async def embed(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode()).digest()
        vec = np.frombuffer(h * (self._dims // 32 + 1), dtype=np.float32)[: self._dims]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [await self.embed(t) for t in texts]


class DemoLLMClient:
    def invoke(self, prompt: str, *, response_format: str | None = None) -> str:
        if "退款" in prompt or "退钱" in prompt:
            return json.dumps({"reasoning": "用户要退款", "intent": "refund_request", "confidence": 0.90})
        if "投诉" in prompt or "不满" in prompt:
            return json.dumps({"reasoning": "用户要投诉", "intent": "complaint", "confidence": 0.88})
        if "价格" in prompt or "多少钱" in prompt or "规格" in prompt:
            return json.dumps({"reasoning": "用户咨询产品", "intent": "consultation", "confidence": 0.85})
        return json.dumps({"reasoning": "闲聊", "intent": "general_chat", "confidence": 0.72})


async def main():
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_intent_config.yaml")

    print("=" * 60)
    print("自定义意图配置示例 — 客服场景")
    print("=" * 60)
    print()

    embedding_client = DemoEmbeddingClient()
    llm_client = DemoLLMClient()
    router = IntentRouter(config_path, embedding_client=embedding_client, llm_client=llm_client)
    await router.initialize()

    intents = router._registry.intents
    print(f"已加载 {len(intents)} 个意图:")
    for iid, idef in intents.items():
        print(f"  - {iid}: {idef.display_name} → {idef.route_to}")
    print()

    # 测试用例
    test_cases = [
        ("我要退款", "Layer 0 正则命中 — 退款"),
        ("这个东西我想退掉", "Layer 0 正则命中 — 退款"),
        ("我要投诉你们的服务", "Layer 0 正则命中 — 投诉"),
        ("服务态度太差了", "Layer 0 关键词命中 — 投诉"),
        ("这个多少钱", "Layer 0 正则命中 — 咨询"),
        ("请问有尺寸参数吗", "Layer 0 正则命中 — 咨询"),
        ("你好", "走完全链路 — 闲聊"),
        ("发货了吗", "走完全链路 — 闲聊/其他"),
    ]

    for msg, desc in test_cases:
        result = await router.classify(msg)
        print(f"  {desc}")
        print(f'    输入: "{msg}"')
        print(f"    → {result.intent} ({result.layer}, {result.confidence:.2f}) → {result.route_to}")
        print()

    print("-" * 60)
    print(f"总分类: {router.metrics.classify_total}  |  层级: {dict(router.metrics.classify_by_layer)}")


if __name__ == "__main__":
    asyncio.run(main())
