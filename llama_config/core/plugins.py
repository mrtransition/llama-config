"""轻量插件注册表：prompt 集、指标采集器与模型来源。

插件只依赖标准库；可通过 entry point 组 ``llama_config.plugins`` 自动发现，
也可用 ``--plugin path.py`` 显式加载。插件模块需要提供 ``register(registry)``。
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

ENTRY_POINT_GROUP = "llama_config.plugins"


class PluginError(RuntimeError):
    """插件加载或注册失败。"""


@dataclass
class PromptSet:
    name: str
    description: str
    prompts: list[str]
    source: str = "builtin"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "prompt_count": len(self.prompts),
            "source": self.source,
        }


@dataclass
class ModelCandidate:
    id: str
    name: str
    path: str = ""
    url: str = ""
    size_bytes: int = 0
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "path": self.path,
            "url": self.url,
            "size_bytes": self.size_bytes,
            "source": self.source,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class MetricCollector(Protocol):
    name: str

    def collect(self, context: "MetricContext") -> dict[str, Any]:
        ...


@runtime_checkable
class ModelSource(Protocol):
    name: str

    def search(self, query: str = "", limit: int = 20) -> list[ModelCandidate]:
        ...


@dataclass
class MetricContext:
    """传给指标采集器的脱敏上下文。"""

    config: dict[str, Any]
    model: dict[str, Any]
    hardware: dict[str, Any]
    base_url: str
    llama_version: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class _FunctionMetricCollector:
    name: str
    collect_fn: Callable[[MetricContext], dict[str, Any]]
    description: str = ""
    source: str = "plugin"

    def collect(self, context: MetricContext) -> dict[str, Any]:
        return self.collect_fn(context)


@dataclass
class _FunctionModelSource:
    name: str
    search_fn: Callable[..., list[ModelCandidate]]
    description: str = ""
    source: str = "plugin"

    def search(self, query: str = "", limit: int = 20) -> list[ModelCandidate]:
        return list(self.search_fn(query=query, limit=limit))


@dataclass
class LocalModelSource:
    directories: list[str] = field(default_factory=list)
    name: str = "local"
    description: str = "扫描本地模型目录中的 GGUF 文件"
    source: str = "builtin"

    def search(self, query: str = "", limit: int = 20) -> list[ModelCandidate]:
        needle = (query or "").strip().lower()
        candidates: list[ModelCandidate] = []
        seen: set[str] = set()
        for raw_dir in self.directories:
            directory = Path(raw_dir).expanduser()
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.gguf")):
                if not path.is_file():
                    continue
                key = os.path.normcase(str(path.resolve()))
                if key in seen:
                    continue
                if needle and needle not in path.name.lower() and needle not in str(path).lower():
                    continue
                seen.add(key)
                try:
                    size = path.stat().st_size
                except OSError:
                    size = 0
                candidates.append(ModelCandidate(
                    id=f"local:{path}",
                    name=path.name,
                    path=str(path),
                    size_bytes=size,
                    source=self.name,
                ))
                if len(candidates) >= max(1, limit):
                    return candidates
        return candidates


def _require_name(name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned:
        raise PluginError("插件名称不能为空")
    return cleaned


class PluginRegistry:
    def __init__(self) -> None:
        self.prompt_sets: dict[str, PromptSet] = {}
        self.metric_collectors: dict[str, Any] = {}
        self.model_sources: dict[str, Any] = {}
        self.loaded_plugins: list[str] = []
        self.errors: list[str] = []

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def register_prompt_set(
        self,
        prompt_set: PromptSet | str | None = None,
        *,
        prompts: list[str] | None = None,
        description: str = "",
        source: str = "plugin",
    ) -> PromptSet:
        if isinstance(prompt_set, PromptSet):
            item = prompt_set
        else:
            item = PromptSet(
                name=_require_name(prompt_set or ""),
                description=description,
                prompts=[str(p) for p in (prompts or []) if str(p).strip()],
                source=source,
            )
        if not item.prompts:
            raise PluginError(f"prompt 集 {item.name!r} 不能为空")
        if item.name in self.prompt_sets:
            raise PluginError(f"prompt 集已存在：{item.name}")
        self.prompt_sets[item.name] = item
        return item

    def register_metric_collector(
        self,
        collector: MetricCollector | str | None = None,
        collect: Callable[[MetricContext], dict[str, Any]] | None = None,
        *,
        description: str = "",
        source: str = "plugin",
    ) -> Any:
        if isinstance(collector, str) or collector is None:
            if collect is None:
                raise PluginError("注册指标采集器需要可调用对象")
            item = _FunctionMetricCollector(
                name=_require_name(collector or ""),
                collect_fn=collect,
                description=description,
                source=source,
            )
        else:
            item = collector
            if not getattr(item, "name", ""):
                raise PluginError("指标采集器缺少 name")
            if not callable(getattr(item, "collect", None)):
                raise PluginError(f"指标采集器 {item.name!r} 缺少 collect()")
        if item.name in self.metric_collectors:
            raise PluginError(f"指标采集器已存在：{item.name}")
        self.metric_collectors[item.name] = item
        return item

    def register_model_source(
        self,
        source: ModelSource | str | None = None,
        search: Callable[..., list[ModelCandidate]] | None = None,
        *,
        description: str = "",
        source_name: str = "plugin",
    ) -> Any:
        if isinstance(source, str) or source is None:
            if search is None:
                raise PluginError("注册模型来源需要可调用对象")
            item = _FunctionModelSource(
                name=_require_name(source or ""),
                search_fn=search,
                description=description,
                source=source_name,
            )
        else:
            item = source
            if not getattr(item, "name", ""):
                raise PluginError("模型来源缺少 name")
            if not callable(getattr(item, "search", None)):
                raise PluginError(f"模型来源 {item.name!r} 缺少 search()")
        if item.name in self.model_sources:
            raise PluginError(f"模型来源已存在：{item.name}")
        self.model_sources[item.name] = item
        return item

    # ------------------------------------------------------------------
    # 查找
    # ------------------------------------------------------------------
    def prompt_set(self, name: str) -> PromptSet:
        try:
            return self.prompt_sets[name]
        except KeyError:
            available = ", ".join(sorted(self.prompt_sets)) or "(无)"
            raise PluginError(f"未找到 prompt 集：{name}（可用：{available}）")

    def metric_collector(self, name: str) -> Any:
        try:
            return self.metric_collectors[name]
        except KeyError:
            available = ", ".join(sorted(self.metric_collectors)) or "(无)"
            raise PluginError(f"未找到指标采集器：{name}（可用：{available}）")

    def model_source(self, name: str) -> Any:
        try:
            return self.model_sources[name]
        except KeyError:
            available = ", ".join(sorted(self.model_sources)) or "(无)"
            raise PluginError(f"未找到模型来源：{name}（可用：{available}）")

    # ------------------------------------------------------------------
    # 加载
    # ------------------------------------------------------------------
    def _register_module(self, module: Any, label: str) -> None:
        register = getattr(module, "register", None)
        if not callable(register):
            raise PluginError(f"插件 {label} 缺少 register(registry)")
        register(self)
        self.loaded_plugins.append(label)

    def load_plugin_file(self, path: str | Path) -> None:
        plugin_path = Path(path).expanduser()
        if not plugin_path.is_file():
            raise PluginError(f"插件文件不存在：{plugin_path}")
        module_name = f"llama_config_plugin_{plugin_path.stem}_{abs(hash(str(plugin_path.resolve())))}"
        spec = importlib.util.spec_from_file_location(module_name, plugin_path)
        if spec is None or spec.loader is None:
            raise PluginError(f"无法加载插件文件：{plugin_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise PluginError(f"加载插件失败 {plugin_path}: {exc}") from exc
        self._register_module(module, str(plugin_path))

    def load_entry_points(self, group: str = ENTRY_POINT_GROUP) -> None:
        try:
            entry_points = importlib.metadata.entry_points(group=group)
        except TypeError:
            entry_points = importlib.metadata.entry_points().select(group=group)  # type: ignore[attr-defined]
        for entry_point in entry_points:
            label = f"{entry_point.name} ({entry_point.value})"
            try:
                obj = entry_point.load()
                if callable(getattr(obj, "register", None)):
                    self._register_module(obj, label)
                elif callable(obj):
                    obj(self)
                    self.loaded_plugins.append(label)
                else:
                    raise PluginError(f"入口点 {label} 不是可注册对象")
            except Exception as exc:
                self.errors.append(f"{label}: {exc}")

    # ------------------------------------------------------------------
    # 描述 / 采集
    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "prompt_sets": [
                item.to_dict() for item in sorted(
                    self.prompt_sets.values(), key=lambda x: x.name
                )
            ],
            "metric_collectors": [
                {
                    "name": name,
                    "description": getattr(item, "description", ""),
                    "source": getattr(item, "source", "plugin"),
                }
                for name, item in sorted(self.metric_collectors.items())
            ],
            "model_sources": [
                {
                    "name": name,
                    "description": getattr(item, "description", ""),
                    "source": getattr(item, "source", "plugin"),
                }
                for name, item in sorted(self.model_sources.items())
            ],
            "loaded_plugins": list(self.loaded_plugins),
            "errors": list(self.errors),
        }


def collect_metric_values(
    registry: PluginRegistry,
    names: list[str],
    context: MetricContext,
) -> dict[str, Any]:
    """按名称执行指标采集器；单个采集器失败不会中断基准。"""

    values: dict[str, Any] = {}
    for name in names:
        collector = registry.metric_collector(name)
        try:
            data = collector.collect(context)
            if not isinstance(data, dict):
                data = {"value": data}
            values[name] = data
        except Exception as exc:
            values[name] = {"error": str(exc)}
    return values


def local_model_directories() -> list[str]:
    directories: list[str] = []
    env = os.environ.get("LLAMA_CONFIG_MODEL_DIRS", "")
    for item in env.split(os.pathsep):
        cleaned = item.strip()
        if cleaned:
            directories.append(cleaned)
    default = Path.home() / ".llama-config" / "models"
    directories.append(str(default))
    unique: list[str] = []
    seen: set[str] = set()
    for item in directories:
        key = os.path.normcase(os.path.abspath(os.path.expanduser(item)))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def default_registry() -> PluginRegistry:
    registry = PluginRegistry()
    try:
        from .benchmark import DEFAULT_PROMPTS

        registry.register_prompt_set(PromptSet(
            name="default",
            description="默认基准 prompt 集（性能吞吐）",
            prompts=list(DEFAULT_PROMPTS),
            source="builtin",
        ))
    except Exception as exc:
        registry.errors.append(f"builtin prompt set default: {exc}")
    registry.register_model_source(LocalModelSource(
        directories=local_model_directories(),
    ))
    return registry


def load_registry(
    plugin_paths: list[str] | None = None,
    *,
    entry_points: bool = True,
) -> PluginRegistry:
    registry = default_registry()
    for path in plugin_paths or []:
        registry.load_plugin_file(path)
    if entry_points:
        registry.load_entry_points()
    return registry
