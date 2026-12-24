from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
OLLAMA_ENV_PATH = CONFIG_DIR / "ollama.env"
GUARDRAILS_POLICY_PATH = CONFIG_DIR / "guardrails_policy.yaml"

# Nạp biến môi trường từ config/ollama.env (ưu tiên cấu hình chống tràn VRAM của dự án)
if OLLAMA_ENV_PATH.exists():
    load_dotenv(OLLAMA_ENV_PATH, override=True)


@dataclass(frozen=True)
class RoleInferenceConfig:
    role_id: str
    name: str
    crew_id: int | None
    thinking: bool
    temperature: float
    top_p: float = 0.80
    top_k: int = 20
    presence_penalty: float = 1.5


def _is_qwen3(model_name: str) -> bool:
    return "qwen3" in model_name.lower()


def get_model_name() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen3:14b")


def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def get_num_ctx() -> int:
    return int(os.getenv("OLLAMA_NUM_CTX", "16384"))


def load_guardrails_policy() -> dict[str, Any]:
    with GUARDRAILS_POLICY_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Ma trận cấu hình suy luận theo vai trò chuẩn Qwen3:
# - thinking=True : temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5
# - thinking=False: temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
# - gatekeeper    : thinking=False, temperature=0.2, top_p=0.80, top_k=20, presence_penalty=1.0
_QWEN3_ROLE_MATRIX: dict[str, RoleInferenceConfig] = {
    "gatekeeper": RoleInferenceConfig("gatekeeper", "Gatekeeper", None, False, 0.2, top_p=0.80, top_k=20, presence_penalty=1.0),
    "chat": RoleInferenceConfig("chat", "Assistant", None, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    # 4 Agent đơn tinh gọn (v3.5)
    "sysadmin": RoleInferenceConfig("sysadmin", "SysAdmin", 1, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "dev": RoleInferenceConfig("dev", "Dev", 2, True, 0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    "research": RoleInferenceConfig("research", "Research", 3, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "study": RoleInferenceConfig("study", "Study", 4, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    # Bí danh tương thích ngược (10 vai trò cũ)
    "1A": RoleInferenceConfig("1A", "SysPlanner", 1, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "1B": RoleInferenceConfig("1B", "SysExecutor", 1, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "2A": RoleInferenceConfig("2A", "TechLead", 2, True, 0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    "2B": RoleInferenceConfig("2B", "Coder", 2, True, 0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    "2C": RoleInferenceConfig("2C", "QA Tester", 2, True, 0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    "3A": RoleInferenceConfig("3A", "Web & Doc Scout", 3, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "3B": RoleInferenceConfig("3B", "Data Analyst", 3, True, 0.6, top_p=0.95, top_k=20, presence_penalty=1.5),
    "3C": RoleInferenceConfig("3C", "Report Writer", 3, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "4A": RoleInferenceConfig("4A", "Study Synthesizer", 4, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
    "4B": RoleInferenceConfig("4B", "Note & Slide Builder", 4, False, 0.7, top_p=0.80, top_k=20, presence_penalty=1.5),
}


def with_thinking_override(
    base: RoleInferenceConfig,
    thinking: bool,
    model_name: str | None = None,
) -> RoleInferenceConfig:
    """Áp dụng ghi đè Thinking cho 1 lượt gọi và tự động đồng bộ bộ sampling chuẩn Qwen3."""
    model = model_name or get_model_name()
    if not _is_qwen3(model):
        fixed_temp = 0.1 if base.role_id == "gatekeeper" else 0.2
        return RoleInferenceConfig(
            role_id=base.role_id,
            name=base.name,
            crew_id=base.crew_id,
            thinking=False,
            temperature=fixed_temp,
            top_p=0.9,
            top_k=20,
            presence_penalty=1.0,
        )
    if base.role_id == "gatekeeper":
        return RoleInferenceConfig(
            role_id=base.role_id,
            name=base.name,
            crew_id=base.crew_id,
            thinking=False,
            temperature=0.2,
            top_p=0.80,
            top_k=20,
            presence_penalty=1.0,
        )
    if thinking:
        return RoleInferenceConfig(
            role_id=base.role_id,
            name=base.name,
            crew_id=base.crew_id,
            thinking=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            presence_penalty=1.5,
        )
    return RoleInferenceConfig(
        role_id=base.role_id,
        name=base.name,
        crew_id=base.crew_id,
        thinking=False,
        temperature=0.7,
        top_p=0.80,
        top_k=20,
        presence_penalty=1.5,
    )


def get_role_config(role_id: str, model_name: str | None = None) -> RoleInferenceConfig:
    """Trả về cấu hình Thinking/Sampling đúng theo vai trò và dòng model.
    Nếu dùng qwen2.5:14b (không có thinking), tự động tắt Thinking và ép temp = 0.1-0.2.
    """
    base = _QWEN3_ROLE_MATRIX[role_id]
    model = model_name or get_model_name()
    if _is_qwen3(model):
        return base
    # qwen2.5 hoặc model không hỗ trợ thinking: giữ cố định temp thấp
    fixed_temp = 0.1 if base.role_id in {"gatekeeper", "1B", "4B", "sysadmin", "study"} else 0.2
    return RoleInferenceConfig(
        role_id=base.role_id,
        name=base.name,
        crew_id=base.crew_id,
        thinking=False,
        temperature=fixed_temp,
        top_p=0.9,
        top_k=20,
        presence_penalty=1.0,
    )


REQUIRED_OLLAMA_ENV_VARS = {
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_NUM_PARALLEL": "1",
    "OLLAMA_MAX_LOADED_MODELS": "1",
}


def verify_ollama_env() -> dict[str, tuple[str | None, bool]]:
    """Kiểm tra 4 biến môi trường bắt buộc chống tràn 16GB VRAM."""
    results: dict[str, tuple[str | None, bool]] = {}
    for key, expected in REQUIRED_OLLAMA_ENV_VARS.items():
        actual = os.getenv(key)
        results[key] = (actual, actual == expected)
    return results
