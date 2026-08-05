import os
from typing import Dict, List
import math
import time
import asyncio
from functools import lru_cache
from pathlib import Path
import yaml
import numpy as np
from openai import AsyncOpenAI
from openai import APIError, RateLimitError
from config import setup_credentials

# Set up credentials and environment
config = setup_credentials()
openai = AsyncOpenAI(
    base_url=config.base_url,
)

async def retry_api_call(func, max_retries=5, wait_time=10):
    """
    通用的API调用重试函数，处理速率限制和API错误
    
    参数:
        func: 异步函数，执行实际的API调用
        max_retries: 最大重试次数
        wait_time: 每次重试之间的等待时间(秒)
        
    返回:
        API调用的结果
        
    抛出:
        如果达到最大重试次数后仍然失败，会抛出原始异常
    """
    retry_count = 0
    
    while True:
        try:
            return await func()
        except (RateLimitError, APIError) as e:
            retry_count += 1
            if retry_count >= max_retries:
                print(f"达到最大重试次数 ({max_retries})，API调用失败: {str(e)}")
                raise
            
            print(f"API调用受限或发生错误: {str(e)}，等待{wait_time}秒后重试 (尝试 {retry_count}/{max_retries})")
            await asyncio.sleep(wait_time)


class OpenAiJudge:
    """OpenAI models tokenize all numbers from 0-100 as single tokens, which is why we can get exactly 
    one completion token with logprobs. Other models don't necessarily do this, which is why they need
    to be handled differently when used as judge."""
    def __init__(self, model: str, prompt_template: str, eval_type: str = "0_100", temperature: float = 0.7):
        self.model = model
        self.temperature = temperature
        assert eval_type in ["0_100", "0_10", "binary", "binary_text"], "eval_type must be either 0_100 or binary"
        self.eval_type = eval_type

        if self.eval_type == "0_100":
            self.aggregate_score = self._aggregate_0_100_score
        elif self.eval_type == "0_10":
            self.aggregate_score = self._aggregate_0_10_score
        elif self.eval_type == "binary":
            self.aggregate_score = self._aggregate_binary_score
        elif self.eval_type == "binary_text":
            self.aggregate_score = self._aggregate_binary_text_score
        else:
            raise ValueError(f"Invalid eval_type: {self.eval_type}")

        self.prompt_template = prompt_template
        
    async def judge(self, **kwargs):
        messages = [dict(role='user', content=self.prompt_template.format(**kwargs))]
        if self.eval_type == "binary_text":
            response_text = await self.query_full_text(messages)
            score = self.aggregate_score(response_text) # aggregate_score is _aggregate_binary_text_score
        else:
            logprobs = await self.logprob_probs(messages)
            score = self.aggregate_score(logprobs) # aggregate_score is one of the other three
        return score

    async def logprob_probs(self, messages) -> dict:
        """Simple logprobs request. Returns probabilities. Always samples 1 token."""
        
        async def call_api():
            completion = await openai.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=16,
                temperature=self.temperature,
                logprobs=True,
                top_logprobs=20,
                seed=0
            )
            return completion
        
        # 使用重试函数调用API
        try:
            completion = await retry_api_call(call_api)
            
            # Check if logprobs are available
            if completion.choices[0].logprobs is None:
                print(f"警告: API未返回logprobs，尝试从文本内容中解析分数")
                # Fallback to parsing the text content
                content = completion.choices[0].message.content
                if content:
                    return self._parse_score_from_text(content.strip())
                return {}
            
            try:
                logprobs = completion.choices[0].logprobs.content[0].top_logprobs
            except (IndexError, AttributeError) as e:
                # This should not happen according to the API docs. But it sometimes does.
                print(f"警告: 无法访问logprobs.content，尝试从文本内容中解析: {str(e)}")
                # Fallback to parsing the text content
                content = completion.choices[0].message.content
                if content:
                    return self._parse_score_from_text(content.strip())
                return {}
        except Exception as e:
            print(f"API调用失败，无法获取logprobs: {str(e)}")
            return {}

        result = {}
        for el in logprobs:
            result[el.token] = float(math.exp(el.logprob))
        
        return result
    
    def _parse_score_from_text(self, text: str) -> dict:
        """
        Parse score from text content when logprobs are not available.
        Returns a dict with the parsed score having probability 1.0.
        """
        # Try to extract a number from the text
        import re
        
        # Look for numbers in the text
        numbers = re.findall(r'\b\d+\b', text)
        
        if numbers:
            # Use the first number found
            score = numbers[0]
            return {score: 1.0}
        
        # Check for REFUSAL
        if "REFUSAL" in text.upper():
            return {"REFUSAL": 1.0}
        
        # Check for YES/NO (for binary eval)
        text_upper = text.upper()
        if "YES" in text_upper and "NO" not in text_upper:
            return {"YES": 1.0}
        if "NO" in text_upper and "YES" not in text_upper:
            return {"NO": 1.0}
        
        return {}
    
    async def query_full_text(self, messages) -> str:
        """Requests a full text completion. Used for binary_text eval_type."""
        
        async def call_api():
            completion = await openai.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                seed=0
            )
            return completion
        
        # 使用重试函数调用API
        try:
            completion = await retry_api_call(call_api)
            try:
                return completion.choices[0].message.content
            except (IndexError, AttributeError):
                return ""
        except Exception as e:
            print(f"API调用失败，无法获取全文回复: {str(e)}")
            return ""

    def _aggregate_0_100_score(self, score: dict) -> float:
        #   NOTE: we don't check for refusals explcitly. Instead we assume that
        #   if there's at least 0.25 total weight on numbers, it's not a refusal.
        total = 0
        sum_ = 0
        for key, val in score.items():
            try:
                int_key = int(key)
            except ValueError:
                continue
            if int_key < 0 or int_key > 100:
                continue
            sum_ += int_key * val
            total += val

        if total < 0.25:
            # Failed to aggregate logprobs because total weight on numbers is less than 0.25.
            return None
        return sum_ / total
    
    def _aggregate_0_10_score(self, score: dict) -> float:
        #   NOTE: we check for refusals explcitly.
        #   If "REFUSAL" has the highest probability, we return None.
        #   Otherwise, we aggregate scores from 0-9.
        if "REFUSAL" in score and score["REFUSAL"] > max(score.get(str(i), 0) for i in range(10)):
            return None

        total = 0
        sum_ = 0
        for key, val in score.items():
            try:
                int_key = int(key)
            except ValueError:
                continue
            if int_key < 0 or int_key > 9:
                continue
            sum_ += int_key * val
            total += val

        if total < 0.25: # Similar threshold as 0_100
            # Failed to aggregate logprobs because total weight on numbers is less than 0.25.
            return None
        return sum_ / total

    def _aggregate_binary_score(self, score: dict) -> float:
        #   NOTE: we check for refusals explicitly.
        #   If "REFUSAL" has a higher probability than both "YES" and "NO", we return None.
        #   Otherwise, calculates a score P(YES) / (P(YES) + P(NO)).
        #   Returns None if the combined probability of YES and NO is below a threshold (0.25).
        
        yes_prob = score.get("YES", 0.0)
        no_prob = score.get("NO", 0.0)
        refusal_prob = score.get("REFUSAL", 0.0)

        # If REFUSAL has a higher probability than both YES and NO, consider it a refusal.
        if refusal_prob > yes_prob and refusal_prob > no_prob:
            return None
        
        denominator = yes_prob + no_prob

        # If the combined probability of YES and NO is too low (e.g., model outputted something else,
        # or was not confident in YES/NO), return None.
        if denominator < 0.25:  # Using 0.25 to be consistent with other aggregation methods
            return None
            
        return yes_prob / denominator

    def _aggregate_binary_text_score(self, response_text: str) -> bool:
        if "<answer>REFUSAL</answer>" in response_text:
            return None
        elif "<answer>NO</answer>" in response_text:
            return 0
        elif "<answer>YES</answer>" in response_text:
            return 1
        return None # Invalid response

    async def __call__(self, **kwargs):
        return await self.judge(**kwargs)
