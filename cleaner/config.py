#This centralizes application settings so that we do not hardcode API credentials, dataset limits or execution limits across multiple files.
import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# DeepSeek configuration
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
)
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_MOCK_MODE = (
    os.getenv("DEEPSEEK_MOCK_MODE", "true").strip().lower() == "true"
)


# Dataset limits
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLUMNS = 50


# Agent execution limits
MAX_INVESTIGATION_ROUNDS = 3
MAX_TOOL_CALLS = 10
MAX_LLM_REQUESTS = 5
MAX_API_RETRIES = 1
API_TIMEOUT_SECONDS = 60