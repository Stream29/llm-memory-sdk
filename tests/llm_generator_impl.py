import os
import sys
from collections.abc import Sequence

from openai import AsyncOpenAI

from llm_memory_sdk.core import LlmGenerator
from llm_memory_sdk.core.entities import Message


class LlmGeneratorImpl(LlmGenerator):
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=os.getenv("ALIBABA_QWEN_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
    
    async def generate(self, messages: Sequence[Message]) -> str:
        # 将 Message 对象转换为 OpenAI 格式
        openai_messages = [
            {"role": message.role, "content": message.content}
            for message in messages
        ]
        
        response = await self.client.chat.completions.create(
            model="qwen3-30b-a3b-thinking-2507",
            messages=openai_messages,
            stream=True
        )
        
        full_content = ""
        async for chunk in response:
            delta = chunk.choices[0].delta
            
            # 处理 reasoning_content 字段，使用黄色显示
            reasoning_content = getattr(delta, 'reasoning_content', None)
            if reasoning_content:
                # 使用 ANSI 转义序列将文字变成黄色
                yellow_start = "\033[33m"
                color_reset = "\033[0m"
                print(f"{yellow_start}{reasoning_content}{color_reset}", end="")
                sys.stdout.flush()
            
            # 处理 content 字段
            content = getattr(delta, 'content', None)
            if content:
                full_content += content
                print(content, end="")
                sys.stdout.flush()
        
        return full_content