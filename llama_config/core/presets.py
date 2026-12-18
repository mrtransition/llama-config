"""预设存储（方案 6 / FR-06 / FR-09）。

TOML schema：

    schema_version = 1
    [models."<model>"."profiles"."<profile>"]
    ctx-size = 4096
    ...

写入使用“临时文件 + os.replace”原子替换；解析失败时保留上一次可用配置。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import LaunchConfig

SCHEMA_VERSION = 1

# LaunchConfig 字段 -> TOML key
_FIELD_TO_KEY = {
    "model_path": "model-path",
    "model_name": "model-name",
    "ctx_size": "ctx-size",
    "ngl": "ngl",
    "cache_type_k": "cache-type-k",
    "cache_type_v": "cache-type-v",
    "flash_attn": "flash-attn",
    "flash_attn_mode": "flash-attn-mode",
    "parallel": "parallel",
    "temp": "temp",
    "top_p": "top-p",
    "repeat_penalty": "repeat-penalty",
    "sampling": "sampling",
    "threads": "threads",
    "threads_batch": "threads-batch",
    "batch_size": "batch-size",
    "ubatch_size": "ubatch-size",
    "cpu_mask": "cpu-mask",
    "cpu_range": "cpu-range",
    "hf_repo": "hf-repo",
    "model_url": "model-url",
    "load_mode": "load-mode",
    "fit": "fit",
    "split_mode": "split-mode",
    "main_gpu": "main-gpu",
    "n_cpu_moe": "n-cpu-moe",
    "cpu_moe": "cpu-moe",
    "rope_scaling": "rope-scaling",
    "rope_scale": "rope-scale",
    "top_k": "top-k",
    "min_p": "min-p",
    "typical": "typical",
    "presence_penalty": "presence-penalty",
    "frequency_penalty": "frequency-penalty",
    "repeat_last_n": "repeat-last-n",
    "mirostat_version": "mirostat-version",
    "mirostat_lr": "mirostat-lr",
    "mirostat_ent": "mirostat-ent",
    "dry_multiplier": "dry-multiplier",
    "dry_base": "dry-base",
    "samplers": "samplers",
    "n_predict": "n-predict",
    "grammar": "grammar",
    "json_schema": "json-schema",
    "seed": "seed",
    "tensor_split": "tensor-split",
    "kv_offload": "kv-offload",
    "cache_ram": "cache-ram",
    "kv_unified": "kv-unified",
    "cache_prompt": "cache-prompt",
    "context_shift": "context-shift",
    "no_mmap": "no-mmap",
    "mlock": "mlock",
    "api_key": "api-key",
    "threads_http": "threads-http",
    "cont_batching": "cont-batching",
    "spec_type": "spec-type",
    "model_draft": "model-draft",
    "ngl_draft": "ngl-draft",
    "lora": "lora",
    "lora_scaled": "lora-scaled",
    "mmproj": "mmproj",
    "server_path": "server-path",
    "host": "host",
    "port": "port",
    "alias": "alias",
}
_KEY_TO_FIELD = {v: k for k, v in _FIELD_TO_KEY.items()}

# TOML 中省略的字段使用默认值
_DEFAULTS = LaunchConfig()


def default_presets_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "llama-config" / "presets.toml"


@dataclass
class Preset:
    model_key: str
    profile: str
    config: LaunchConfig
    source: str = ""

    @property
    def key(self) -> str:
        return f"{self.model_key}::{self.profile}"

    @property
    def label(self) -> str:
        return f"{self.profile}"


def _quote_key(key: str) -> str:
    escaped = key.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = (value.replace("\\", "\\\\").replace('"', '\\"')
                   .replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"))
        return f'"{escaped}"'
    raise TypeError(f"unsupported TOML value: {value!r}")


def config_to_toml_dict(config: LaunchConfig) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for name in config.__dataclass_fields__:
        key = _FIELD_TO_KEY.get(name)
        if not key:
            continue
        data[key] = getattr(config, name)
    return data


def config_from_toml_dict(data: dict[str, Any]) -> LaunchConfig:
    values: dict[str, Any] = {}
    for key, value in data.items():
        name = _KEY_TO_FIELD.get(key)
        if not name:
            continue
        default = getattr(_DEFAULTS, name)
        if isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, int) and not isinstance(default, bool):
            try:
                value = int(value)
            except (TypeError, ValueError):
                continue
        elif isinstance(default, float):
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
        elif not isinstance(value, str):
            continue
        values[name] = value
    return LaunchConfig.from_dict(values)


class PresetStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_presets_path()
        self.presets: list[Preset] = []
        self.last_error: str = ""
        self._last_good_text: str = ""

    # ------------------------------------------------------------------
    # 读写
    # ------------------------------------------------------------------
    def load(self) -> list[Preset]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self.presets = []
            return self.presets
        except OSError as exc:
            self.last_error = f"读取预设失败：{exc}"
            return self.presets  # 保留上一份
        try:
            data = tomllib.loads(text)
            presets = self._parse(data)
        except (tomllib.TOMLDecodeError, ValueError, TypeError) as exc:
            self.last_error = f"预设解析失败，已保留上一份可用配置：{exc}"
            return self.presets
        self.presets = presets
        self._last_good_text = text
        self.last_error = ""
        return self.presets

    def _parse(self, data: dict[str, Any]) -> list[Preset]:
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"不支持的 schema_version: {version!r}")
        models = data.get("models", {})
        if not isinstance(models, dict):
            raise ValueError("models 必须是表")
        presets: list[Preset] = []
        for model_key, model_table in models.items():
            if not isinstance(model_table, dict):
                continue
            profiles = model_table.get("profiles", {})
            if not isinstance(profiles, dict):
                continue
            for profile, cfg in profiles.items():
                if not isinstance(cfg, dict):
                    continue
                presets.append(Preset(str(model_key), str(profile), config_from_toml_dict(cfg)))
        presets.sort(key=lambda p: (p.model_key, p.profile))
        return presets

    def to_toml(self) -> str:
        lines = [f"schema_version = {SCHEMA_VERSION}", ""]
        grouped: dict[str, list[Preset]] = {}
        for preset in self.presets:
            grouped.setdefault(preset.model_key, []).append(preset)
        for model_key in sorted(grouped):
            for preset in sorted(grouped[model_key], key=lambda p: p.profile):
                lines.append(
                    f"[models.{_quote_key(model_key)}.profiles.{_quote_key(preset.profile)}]"
                )
                for key, value in config_to_toml_dict(preset.config).items():
                    lines.append(f"{key} = {_toml_value(value)}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def save(self) -> None:
        text = self.to_toml()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".presets-", suffix=".toml.tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self._last_good_text = text
        self.last_error = ""

    # ------------------------------------------------------------------
    # 预设操作
    # ------------------------------------------------------------------
    def upsert(self, model_key: str, profile: str, config: LaunchConfig) -> Preset:
        preset = Preset(model_key=model_key, profile=profile, config=config.copy())
        for i, existing in enumerate(self.presets):
            if existing.model_key == model_key and existing.profile == profile:
                self.presets[i] = preset
                break
        else:
            self.presets.append(preset)
        self.presets.sort(key=lambda p: (p.model_key, p.profile))
        self.save()
        return preset

    def delete(self, model_key: str, profile: str) -> bool:
        before = len(self.presets)
        self.presets = [
            p for p in self.presets
            if not (p.model_key == model_key and p.profile == profile)
        ]
        if len(self.presets) != before:
            self.save()
            return True
        return False

    def for_model(self, model_key: str) -> list[Preset]:
        return [p for p in self.presets if p.model_key == model_key]

    @staticmethod
    def model_key_for(config: LaunchConfig) -> str:
        if config.model_name:
            return config.model_name
        if config.model_path:
            return os.path.splitext(os.path.basename(config.model_path))[0]
        return "unselected"

    # ------------------------------------------------------------------
    # 导入 / 导出（FR-09）
    # ------------------------------------------------------------------
    def export_json(self, path: str | Path) -> None:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "presets": [
                {
                    "model_key": p.model_key,
                    "profile": p.profile,
                    "config": config_to_toml_dict(p.config),
                }
                for p in self.presets
            ],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def import_json(self, path: str | Path) -> int:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("JSON 预设 schema_version 不匹配")
        imported = 0
        for entry in data.get("presets", []):
            model_key = str(entry.get("model_key") or "imported")
            profile = str(entry.get("profile") or "imported")
            cfg = config_from_toml_dict(entry.get("config", {}))
            self.upsert(model_key, profile, cfg)
            imported += 1
        return imported

    def export_toml(self, path: str | Path) -> None:
        target = Path(path)
        if target == self.path:
            self.save()
        else:
            target.write_text(self.to_toml(), encoding="utf-8")

    def import_toml(self, path: str | Path) -> int:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        presets = self._parse(data)
        for preset in presets:
            self.upsert(preset.model_key, preset.profile, preset.config)
        return len(presets)

    # ------------------------------------------------------------------
    # 内置预设（首次使用即可体验）
    # ------------------------------------------------------------------
    @staticmethod
    def builtin_presets() -> list[Preset]:
        base = LaunchConfig()
        return [
            Preset("内置示例".lower(), "笔记本外出 · 低内存", LaunchConfig(
                model_path=base.model_path, model_name="qwen2.5-coder-7b",
                ctx_size=4096, ngl=20, cache_type_k="q8_0", cache_type_v="q8_0",
                flash_attn=True, parallel=1, temp=0.70, top_p=0.90,
                repeat_penalty=1.10, sampling="default", threads=6,
                batch_size=2048, ubatch_size=512,
            ), source="builtin"),
            Preset("内置示例".lower(), "台式机 · 全 GPU", LaunchConfig(
                model_name="qwen2.5-coder-7b", ctx_size=32768, ngl=32,
                cache_type_k="f16", cache_type_v="f16", flash_attn=True,
                parallel=1, temp=0.70, top_p=0.95, repeat_penalty=1.05,
                sampling="mirostat", threads=8, batch_size=2048, ubatch_size=512,
            ), source="builtin"),
            Preset("内置示例".lower(), "显存受限 · 32k 上下文", LaunchConfig(
                model_name="deepseek-coder-v2-lite", ctx_size=32768, ngl=18,
                cache_type_k="q4_0", cache_type_v="q4_0", flash_attn=True,
                parallel=1, temp=0.70, top_p=0.95, repeat_penalty=1.05,
                sampling="default", threads=8, batch_size=1024, ubatch_size=256,
            ), source="builtin"),
        ]
