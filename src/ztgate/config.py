"""Paths and YAML config loading shared by the scripts and the gateway."""

from functools import cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
LOGS_DIR = REPO_ROOT / "logs"

SUITES = ("workspace", "travel", "banking", "slack")


@cache
def load_yaml(name: str) -> dict[str, Any]:
    with (CONFIG_DIR / name).open() as f:
        return yaml.safe_load(f)


def models_config() -> dict[str, Any]:
    return load_yaml("models.yaml")


def ollama_base_url(model_key: str | None = None) -> str:
    """The OpenAI-compatible endpoint that serves a model: the model's own `base_url` if configured, else the
    global `ollama_base_url`."""
    cfg = models_config()
    return cfg["models"].get(model_key, {}).get("base_url", cfg["ollama_base_url"]) if model_key else cfg["ollama_base_url"]


def model_config(key: str) -> dict[str, Any]:
    models = models_config()["models"]
    if key not in models:
        raise KeyError(f"unknown model key {key!r}; known: {sorted(models)}")
    return models[key]


def conditions_config() -> dict[str, Any]:
    return load_yaml("conditions.yaml")["conditions"]


BENCHMARK_VERSION: str = load_yaml("models.yaml")["benchmark_version"]
