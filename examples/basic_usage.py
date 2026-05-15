#!/usr/bin/env python3
"""
Intent Router 基础使用示例

演示三层短路分类的完整流程：
  Layer 0: 正则/关键词匹配 (<5ms)
  Layer 1: 向量语义相似度 (~30ms)
  Layer 2: LLM few-shot 分类 (~300ms)

运行方式:
  cd /path/to/intent-agent
  python3 examples/basic_usage.py
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys

import numpy as np

# 将项目根目录加入 sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.intent import IntentRouter, IntentResult


# ── Mock 客户端（无需真实 API）─────────────────────────────────


class DemoEmbeddingClient:
    """确定性 embedding 客户端，基于文本哈希生成向量"""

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
    """模拟 LLM 客户端，根据候选意图返回合理分类结果"""

    def invoke(self, prompt: str, *, response_format: str | None = None) -> str:
        # 从 prompt 中提取候选意图
        if "面试" in prompt or "分析" in prompt:
            return json.dumps({"reasoning": "用户与面试相关", "intent": "interview_analysis", "confidence": 0.82})
        if "报告" in prompt or "导出" in prompt:
            return json.dumps({"reasoning": "用户要生成报告", "intent": "report_generation", "confidence": 0.88})
        if "上次" in prompt or "之前" in prompt:
            return json.dumps({"reasoning": "用户回忆历史", "intent": "memory_recall", "confidence": 0.78})
        return json.dumps({"reasoning": "通用问答", "intent": "general_qa", "confidence": 0.75})


# ── 工具函数 ─────────────────────────────────────────────────


def print_result(message: str, result: IntentResult) -> None:
    """格式化打印分类结果"""
    print(f'  输入: "{message}"')
    print(f"  → 意图: {result.intent}  |  层级: {result.layer}  |  置信度: {result.confidence:.2f}")
    if result.route_to:
        print(f"  → 路由: {result.route_to}")
    if result.reasoning:
        print(f"  → 推理: {result.reasoning}")
    if result.clarification_questions:
        print(f"  → 澄清问题: {result.clarification_questions}")
    print()


# ── 主流程 ──────────────────────────────────────────────────


async def main():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "app", "core", "intent", "config", "intent_config.yaml",
    )

    print("=" * 60)
    print("Intent Router 基础使用示例")
    print("=" * 60)
    print()

    # 初始化
    embedding_client = DemoEmbeddingClient()
    llm_client = DemoLLMClient()
    router = IntentRouter(config_path, embedding_client=embedding_client, llm_client=llm_client)
    await router.initialize()
    print(f"已加载 {len(router._registry.intents)} 个意图配置\n")

    # ── 场景 1: Layer 0 正则命中 ──
    print("--- 场景 1: Layer 0 正则匹配 (最快, <5ms) ---")
    result = await router.classify("帮我分析一下这次面试表现")
    print_result("帮我分析一下这次面试表现", result)

    # ── 场景 2: Layer 0 关键词命中 ──
    print("--- 场景 2: Layer 0 关键词匹配 ---")
    result = await router.classify("我想做一个复盘")
    print_result("我想做一个复盘", result)

    # ── 场景 3: Layer 0 正则命中（报告生成）──
    print("--- 场景 3: Layer 0 正则匹配（报告生成意图）---")
    result = await router.classify("帮我生成面试分析报告")
    print_result("帮我生成面试分析报告", result)

    # ── 场景 4: 走完全链路（embedding + LLM）──
    print("--- 场景 4: 走完全链路 (Embedding → LLM) ---")
    result = await router.classify("你好呀")
    print_result("你好呀", result)

    # ── 场景 5: 默认兜底 ──
    print("--- 场景 5: 通用问候（默认兜底意图）---")
    result = await router.classify("你能做什么")
    print_result("你能做什么", result)

    # ── 场景 6: 多样化输入 ──
    print("--- 场景 6: 多样化输入批量测试 ---")
    test_messages = [
        "面试评估怎么样",
        "上次面试我犯过什么错误",
        "设置偏好为中文",
        "今天天气不错",
        "导出面试总结",
    ]
    for msg in test_messages:
        result = await router.classify(msg)
        layer_icon = {"rule": "R", "embedding": "E", "llm": "L", "default": "D", "clarification": "C"}
        icon = layer_icon.get(result.layer, "?")
        print(f"  [{icon}] {msg:30s} → {result.intent:20s} ({result.confidence:.2f})")
    print()

    # ── 统计指标 ──
    print("=" * 60)
    print("分类统计")
    print("=" * 60)
    print(f"  总分类次数: {router.metrics.classify_total}")
    print(f"  按层级分布: {dict(router.metrics.classify_by_layer)}")
    print(f"  按意图分布: {dict(router.metrics.classify_by_intent)}")
    print(f"  异常次数:   {router.metrics.classify_errors}")


if __name__ == "__main__":
    asyncio.run(main())
