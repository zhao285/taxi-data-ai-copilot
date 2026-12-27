"""First LLM API test: send one prompt and print the reply.

Before running:
1. Copy .env.example to .env
2. Put your own API key in .env
3. Run: python hello_llm.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

api_key = os.getenv("LLM_API_KEY", "").strip()
base_url = os.getenv("LLM_BASE_URL", "").strip()
model = os.getenv("LLM_MODEL", "").strip()

missing = [
    name
    for name, value in (
        ("LLM_API_KEY", api_key),
        ("LLM_BASE_URL", base_url),
        ("LLM_MODEL", model),
    )
    if not value or value == "your_key_here"
]

if missing:
    raise SystemExit(
        "配置不完整：" + ", ".join(missing) + "。请检查项目文件夹中的 .env 文件。"
    )

client = OpenAI(api_key=api_key, base_url=base_url, timeout=90)

response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "你是一个严谨的数据分析助手，回答要简洁。"},
        {
            "role": "user",
            "content": "请用一句话解释：SQL 里的 GROUP BY 是做什么的？",
        },
    ],
)

print("模型回复：")
print(response.choices[0].message.content)
print("\n实际使用的模型：", response.model)
