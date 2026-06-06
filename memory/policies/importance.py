from __future__ import annotations

import re
from memory.base import MemoryEntry


IMPORTANT_PATTERNS = [
    (r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", 0.15),  # 日期 (2024-03-15 或 2024年3月15)
    (r"\d{1,2}[月号日]", 0.12),  # 中文日期片段 (3月15日)
    (r"\d+\.?\d*%", 0.08),  # 百分比数字
    (r"(决定|确认|结论|目标|计划|deadline|DDL)", 0.15),  # 决策关键词
    (r"(不要|必须|禁止|一定|关键|重要|记住)", 0.12),  # 强调词
    (r"(最喜欢|最爱|偏好是|首选)", 0.22),  # 强偏好（"最喜欢X"模式）
    (r"(喜欢|偏好|习惯|讨厌|不喜欢|爱好)", 0.15),  # 一般偏好
    (r"(我的|我是|我叫|名字是|我在|我住)", 0.2),  # 自我介绍/个人信息
    (r"(会议|面试|约会|截止|到期|下周|明天)", 0.12),  # 时间事件
    (r"(公司|团队|项目|产品).{0,5}(叫|是|做|用)", 0.15),  # 工作相关事实
    (r"[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", 0.06),  # 英文专有名词（放宽为单词也匹配）
    (r"[一-鿿]{2,4}(?:先生|女士|老师|同学)", 0.1),  # 中文人名
    (r"(密码|账号|地址|电话|邮箱|手机)", 0.18),  # 关键个人数据
    (r"(叫|养了?|有一[只条个]).{0,6}(猫|狗|宠物)", 0.15),  # 宠物信息
]


class ImportancePolicy:
    """重要性驱逐：重要性最低的条目最先被驱逐。"""

    def select_victim(self, entries: list[MemoryEntry]) -> MemoryEntry:
        return min(entries, key=lambda e: e.importance)

    def score(self, entry: MemoryEntry) -> float:
        return entry.importance

    @staticmethod
    def compute_importance_rule_based(content: str) -> float:
        """基于规则的重要性评分（0-1），无需 LLM 调用。"""
        base_score = 0.3
        bonus = 0.0

        for pattern, weight in IMPORTANT_PATTERNS:
            if re.search(pattern, content):
                bonus += weight

        length_bonus = min(len(content) / 500, 0.1)
        bonus += length_bonus

        return min(base_score + bonus, 1.0)

    @staticmethod
    def compute_importance_llm(content: str, llm_client) -> float:
        """调用 LLM 评估重要性（0-1）。成本高但更准确。"""
        response = llm_client.chat(
            messages=[{
                "role": "user",
                "content": (
                    f"请评估以下信息的重要性（0-10 分），"
                    f"重要性标准：是否包含关键决策、个人偏好、重要事实、未来可能需要回忆的内容。\n\n"
                    f"信息：{content}\n\n"
                    f"只返回一个数字（0-10）："
                ),
            }],
        )
        try:
            score = float(response.content.strip()) / 10.0
            return max(0.0, min(1.0, score))
        except (ValueError, TypeError):
            return 0.5
