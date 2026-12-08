"""Runtime settings loaded from the environment for NVIDIA Build API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"
load_dotenv(ENV_PATH)

MAX_PAGES_CAP = 5
DEFAULT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
USER_AGENT = "ICPFinder/1.0 (public website analysis for ICP research)"


@dataclass(frozen=True)
class Settings:
    nvidia_api_key: str
    nvidia_model: str
    nvidia_base_url: str
    database_path: Path
    connect_timeout: float
    read_timeout: float
    max_response_bytes: int
    max_pages: int
    max_redirects: int
    user_agent: str
    env_file_exists: bool

    @property
    def timeout(self) -> tuple[float, float]:
        return (self.connect_timeout, self.read_timeout)

    @property
    def has_api_key(self) -> bool:
        key = self.nvidia_api_key
        if not key:
            return False
        lowered = key.lower()
        placeholders = (
            "nvapi-your-key",
            "your-key-here",
            "changeme",
            "replace-me",
            "placeholder",
        )
        return not any(token in lowered for token in placeholders)


def _int(name: str, default: int, *, low: int, high: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


def _float(name: str, default: float, *, low: float, high: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(low, min(high, value))


def get_settings() -> Settings:
    """Load settings from process env and icp-finder/.env."""
    database = os.getenv("DATABASE_PATH", "data/icp_finder.sqlite").strip()
    path = Path(database)
    if not path.is_absolute():
        path = ROOT / path
    return Settings(
        nvidia_api_key=os.getenv("NVIDIA_API_KEY", "").strip(),
        nvidia_model=os.getenv("NVIDIA_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        nvidia_base_url=os.getenv("NVIDIA_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
        database_path=path,
        connect_timeout=_float("CONNECT_TIMEOUT_SECONDS", 5, low=1, high=30),
        read_timeout=_float("READ_TIMEOUT_SECONDS", 12, low=2, high=60),
        max_response_bytes=_int("MAX_RESPONSE_BYTES", 1_500_000, low=50_000, high=5_000_000),
        max_pages=_int("MAX_PAGES", MAX_PAGES_CAP, low=1, high=MAX_PAGES_CAP),
        max_redirects=_int("MAX_REDIRECTS", 5, low=0, high=5),
        user_agent=USER_AGENT,
        env_file_exists=ENV_PATH.is_file(),
    )
