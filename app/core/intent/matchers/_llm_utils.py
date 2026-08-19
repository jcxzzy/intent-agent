from __future__ import annotations

import inspect


async def invoke_llm(llm_client, prompt: str, **kwargs) -> str:
    """调用 LLM 客户端，兼容同步与异步 invoke 两种实现。"""
    raw = llm_client.invoke(prompt, **kwargs)
    if inspect.isawaitable(raw):
        return await raw
    return raw
