"""
项目配置文件
"""
import os

# DeepSeek API 配置 —— 从环境变量读取，避免硬编码密钥
API_KEY = os.environ.get("DEEPSEEK_KEY", "")
BASE_URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-chat"
