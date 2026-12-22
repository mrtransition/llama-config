"""可分享、可复现的声明式配置配方（recipe）。

配方默认脱敏：不包含 API key 与本地绝对路径，模型路径使用 ``model.gguf``
占位；应用配方时由调用方提供本地模型与 llama-server 路径。
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .benchmark import result_to_dict
from .config import HardwareProfile, LaunchConfig, ModelInfo
from .quality import quality_to_dict

RECIPE_SCHEMA_VERSION = 1
MODEL_PLACEHOLDER = "model.gguf"
DEFAULT_SERVER = "llama-server"
_PATH_CONFIG_FIELDS = ("model_draft", "lora", "lora_scaled", "mmproj")
_SECRET_KEYS = {"api_key", "authorization", "x_api_key"}


class RecipeError(ValueError):
    """配方校验或应用失败。"""


def _is_path_like(value: str) -> bool:
    if not value:
        return False
    if os.path.isabs(value):
        return True
    if "/" in value or "\\" in value:
        return True
    return len(value) >= 2 and value[1] == ":"


def _basename(value: str) -> str:
    if not value:
        return value
    return os.path.basename(value.replace("\\", "/"))


def _sanitize_url(value: str) -> str:
    if not value:
        return value
    try:
        parts = urlsplit(value)
    except ValueError:
        return ""
    if not parts.scheme or not parts.netloc:
        return value
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _sanitize_config_fields(
    data: dict[str, Any], *, include_secrets: bool
) -> dict[str, Any]:
    if include_secrets:
        return data
    data["model_path"] = MODEL_PLACEHOLDER
    if _is_path_like(str(data.get("server_path") or "")):
        data["server_path"] = DEFAULT_SERVER
    for key in _PATH_CONFIG_FIELDS:
        value = data.get(key)
        if isinstance(value, str) and _is_path_like(value):
            data[key] = _basename(value)
    grammar = data.get("grammar")
    if isinstance(grammar, str) and _is_path_like(grammar):
        data["grammar"] = _basename(grammar)
    if isinstance(data.get("model_url"), str):
        data["model_url"] = _sanitize_url(data["model_url"])
    data.pop("api_key", None)
    return data


def _sanitize_config(config: LaunchConfig, *, include_secrets: bool) -> dict[str, Any]:
    data = config.to_dict() if include_secrets else config.to_public_dict()
    return _sanitize_config_fields(data, include_secrets=include_secrets)


def _scrub_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if str(key).lower() in _SECRET_KEYS:
                continue
            result[key] = _scrub_secrets(item)
        return result
    if isinstance(value, list):
        return [_scrub_secrets(item) for item in value]
    return value


def _model_payload(model: ModelInfo) -> dict[str, Any]:
    return {
        "filename": _basename(model.path),
        "display_name": model.display_name,
        "sha256": model.sha256,
        "size_bytes": model.size_bytes,
        "arch": model.arch,
        "quant": model.quant,
        "layers": model.layers,
        "ctx_max": model.ctx_max,
        "weight_gb": model.weight_gb,
        "kv_per_1k_gb": model.kv_per_1k_gb,
    }


@dataclass
class Recipe:
    schema_version: int = RECIPE_SCHEMA_VERSION
    name: str = ""
    description: str = ""
    created_at: str = ""
    generator: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    estimate: dict[str, Any] = field(default_factory=dict)
    benchmark: dict[str, Any] = field(default_factory=dict)
    quality: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return recipe_to_dict(self)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def build_recipe(
    config: LaunchConfig,
    *,
    model: ModelInfo | None = None,
    hardware: HardwareProfile | dict[str, Any] | None = None,
    estimate: Any = None,
    benchmark: Any = None,
    quality: Any = None,
    name: str = "",
    description: str = "",
    include_secrets: bool = False,
    generator_version: str = "",
    created_at: str | None = None,
) -> Recipe:
    model = model or ModelInfo(path=config.model_path, name=config.model_name)
    model_payload = _model_payload(model)
    if not model_payload["display_name"]:
        model_payload["display_name"] = config.model_name or "未命名模型"

    if hardware is None:
        hardware_payload: dict[str, Any] = {}
    elif isinstance(hardware, dict):
        hardware_payload = copy.deepcopy(hardware)
    else:
        hardware_payload = dataclasses.asdict(hardware)

    if estimate is None:
        estimate_payload: dict[str, Any] = {}
    elif isinstance(estimate, dict):
        estimate_payload = copy.deepcopy(estimate)
    elif hasattr(estimate, "to_dict"):
        estimate_payload = estimate.to_dict()
    else:
        estimate_payload = {}

    if benchmark is None:
        benchmark_payload: dict[str, Any] = {}
    elif isinstance(benchmark, dict):
        benchmark_payload = copy.deepcopy(benchmark)
    else:
        benchmark_payload = result_to_dict(benchmark)
    if benchmark_payload:
        benchmark_payload = _scrub_secrets(benchmark_payload)
        if not include_secrets:
            summary = benchmark_payload.get("config_summary")
            if isinstance(summary, dict) and isinstance(summary.get("config"), dict):
                _sanitize_config_fields(
                    summary["config"], include_secrets=False
                )

    if quality is None:
        quality_payload: dict[str, Any] = {}
    elif isinstance(quality, dict):
        quality_payload = copy.deepcopy(quality)
    elif hasattr(quality, "to_dict"):
        quality_payload = quality.to_dict()
    else:
        quality_payload = {}
    if quality_payload:
        quality_payload = _scrub_secrets(quality_payload)

    return Recipe(
        name=name.strip(),
        description=description.strip(),
        created_at=created_at or _utc_now(),
        generator={
            "name": "llama-config",
            "version": generator_version,
        },
        model=model_payload,
        hardware=hardware_payload,
        config=_sanitize_config(config, include_secrets=include_secrets),
        estimate=estimate_payload,
        benchmark=benchmark_payload,
        quality=quality_payload,
    )


def recipe_to_dict(recipe: Recipe) -> dict[str, Any]:
    return {
        "schema_version": recipe.schema_version,
        "name": recipe.name,
        "description": recipe.description,
        "created_at": recipe.created_at,
        "generator": copy.deepcopy(recipe.generator),
        "model": copy.deepcopy(recipe.model),
        "hardware": copy.deepcopy(recipe.hardware),
        "config": copy.deepcopy(recipe.config),
        "estimate": copy.deepcopy(recipe.estimate),
        "benchmark": copy.deepcopy(recipe.benchmark),
        "quality": copy.deepcopy(recipe.quality),
    }


def recipe_from_dict(data: Any) -> Recipe:
    if not isinstance(data, dict):
        raise RecipeError("配方必须是 JSON 对象")
    if "recipe" in data and isinstance(data["recipe"], dict):
        data = data["recipe"]
    raw_schema = data.get("schema_version")
    return Recipe(
        schema_version=(
            RECIPE_SCHEMA_VERSION if raw_schema is None else int(raw_schema)
        ),
        name=str(data.get("name") or ""),
        description=str(data.get("description") or ""),
        created_at=str(data.get("created_at") or ""),
        generator=copy.deepcopy(data.get("generator")) if isinstance(data.get("generator"), dict) else {},
        model=copy.deepcopy(data.get("model")) if isinstance(data.get("model"), dict) else {},
        hardware=copy.deepcopy(data.get("hardware")) if isinstance(data.get("hardware"), dict) else {},
        config=copy.deepcopy(data.get("config")) if isinstance(data.get("config"), dict) else {},
        estimate=copy.deepcopy(data.get("estimate")) if isinstance(data.get("estimate"), dict) else {},
        benchmark=copy.deepcopy(data.get("benchmark")) if isinstance(data.get("benchmark"), dict) else {},
        quality=copy.deepcopy(data.get("quality")) if isinstance(data.get("quality"), dict) else {},
    )


def validate_recipe(recipe: Recipe | dict[str, Any]) -> list[str]:
    item = recipe_from_dict(recipe) if isinstance(recipe, dict) else recipe
    issues: list[str] = []
    if item.schema_version != RECIPE_SCHEMA_VERSION:
        issues.append(
            f"不支持的配方 schema_version：{item.schema_version}（期望 {RECIPE_SCHEMA_VERSION}）"
        )
    if not isinstance(item.config, dict) or not item.config:
        issues.append("缺少 config 配置对象")
        return issues
    if not isinstance(item.model, dict):
        issues.append("model 必须是对象")
    if not isinstance(item.hardware, dict):
        issues.append("hardware 必须是对象")
    if not isinstance(item.benchmark, dict):
        issues.append("benchmark 必须是对象")
    if not isinstance(item.quality, dict):
        issues.append("quality 必须是对象")

    known = set(LaunchConfig.__dataclass_fields__)
    clean = {
        key: value for key, value in item.config.items()
        if key in known and key != "api_key"
    }
    model_path = clean.get("model_path", "")
    if not isinstance(model_path, str) or not model_path.strip():
        issues.append("config.model_path 必须是非空字符串")
    for key in ("ctx_size", "ngl", "parallel", "port"):
        if key not in clean:
            continue
        value = clean[key]
        if isinstance(value, bool) or not isinstance(value, int):
            issues.append(f"config.{key} 必须是整数")
            continue
        if key == "ctx_size" and value <= 0:
            issues.append("config.ctx_size 必须大于 0")
        elif key == "ngl" and value < 0:
            issues.append("config.ngl 不能为负")
        elif key == "parallel" and value <= 0:
            issues.append("config.parallel 必须大于 0")
        elif key == "port" and not (1 <= value <= 65535):
            issues.append("config.port 必须在 1–65535 之间")

    if item.benchmark and not isinstance(item.benchmark.get("metrics"), dict):
        issues.append("benchmark.metrics 缺失或格式无效")
    if item.quality:
        quality_tasks = item.quality.get("tasks")
        if not isinstance(quality_tasks, list):
            issues.append("quality.tasks 缺失或格式无效")
    return issues


def load_recipe(path: str | Path) -> Recipe:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RecipeError(f"配方 JSON 解析失败：{exc}") from exc
    recipe = recipe_from_dict(data)
    issues = validate_recipe(recipe)
    if issues:
        raise RecipeError("配方校验失败：" + "；".join(issues))
    return recipe


def save_recipe(recipe: Recipe, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(recipe_to_dict(recipe), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def apply_recipe(
    recipe: Recipe | dict[str, Any],
    *,
    model_path: str | None = None,
    model_name: str | None = None,
    server_path: str | None = None,
    host: str | None = None,
    port: int | None = None,
    api_key: str | None = None,
    alias: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> LaunchConfig:
    item = recipe_from_dict(recipe) if isinstance(recipe, dict) else recipe
    issues = validate_recipe(item)
    if issues:
        raise RecipeError("配方校验失败：" + "；".join(issues))

    known = set(LaunchConfig.__dataclass_fields__)
    data = {
        key: value for key, value in item.config.items()
        if key in known
    }
    if not isinstance(data.get("api_key"), str):
        data.pop("api_key", None)
    config = LaunchConfig.from_dict(data)
    if model_path:
        config.model_path = model_path
        if model_name:
            config.model_name = model_name
    elif not config.model_path or config.model_path == MODEL_PLACEHOLDER:
        raise RecipeError("配方使用占位模型路径，请通过 --model 指定本地 GGUF 文件")
    if model_name and not model_path:
        config.model_name = model_name
    elif not config.model_name and item.model.get("display_name"):
        config.model_name = str(item.model["display_name"])

    if server_path:
        config.server_path = server_path
    if host is not None:
        config.host = host
    if port is not None:
        config.port = int(port)
    if alias is not None:
        config.alias = alias
    if api_key is not None:
        config.api_key = api_key
    for key, value in (overrides or {}).items():
        if key in known:
            setattr(config, key, value)
    return config
