"""Ollama server checks for reproducibility: model digests, CPU offload, loaded context length."""

from typing import Any

import requests

from ztgate.config import ollama_base_url


def _api(path: str, model_key: str | None = None) -> dict[str, Any]:
    """GET from the Ollama server that serves model_key (the global server if None)."""
    base = ollama_base_url(model_key).removesuffix("/v1")
    response = requests.get(f"{base}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def _match(name: str, entry: dict) -> bool:
    return entry["name"] in (name, f"{name}:latest")


def model_info(name: str, model_key: str | None = None) -> dict[str, Any] | None:
    """Digest, quantization and parameter size of an installed model, or None if it isn't installed."""
    for m in _api("/api/tags", model_key)["models"]:
        if _match(name, m):
            return {
                "name": m["name"],
                "digest": m["digest"],
                "quant": m["details"].get("quantization_level"),
                "params": m["details"].get("parameter_size"),
            }
    return None


def loaded_status(*names: str, model_key: str | None = None) -> dict[str, Any] | None:
    """GPU share and context length of a loaded model (as in `ollama ps`), or None if it isn't loaded.

    Pass the Modelfile name and its base tag: Ollama reuses an already loaded base-model runner when the
    parameters match, and `ollama ps` then lists only the base tag."""
    for m in _api("/api/ps", model_key)["models"]:
        if any(_match(name, m) for name in names):
            return {
                "gpu_fraction": m["size_vram"] / m["size"] if m["size"] else 0.0,
                "context_length": m.get("context_length"),
                "size_gb": round(m["size"] / 1e9, 1),
            }
    return None


def loaded_models(model_key: str | None = None) -> list[str]:
    return [m["name"] for m in _api("/api/ps", model_key)["models"]]
