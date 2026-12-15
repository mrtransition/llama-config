"""GGUF 元数据读取（方案 5.4）。

优先用纯标准库解析 GGUF header 的关键字段；不依赖可选的 `gguf` 包。
解析失败时返回“估算模式”的 ModelInfo，由 UI 标注元数据未解析。
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from typing import BinaryIO

from .config import ModelInfo

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
(T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32,
 T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64) = range(13)

_FIXED_SIZES = {
    T_UINT8: 1, T_INT8: 1, T_UINT16: 2, T_INT16: 2,
    T_UINT32: 4, T_INT32: 4, T_FLOAT32: 4, T_BOOL: 1,
    T_UINT64: 8, T_INT64: 8, T_FLOAT64: 8,
}

_FIXED_FORMATS = {
    T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h",
    T_UINT32: "<I", T_INT32: "<i", T_FLOAT32: "<f", T_BOOL: "<?",
    T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d",
}

_QUANT_RE = re.compile(
    r"(IQ\d+_[A-Z0-9_]+|Q\d+_K_[A-Z]+|Q\d+_K|Q\d+_[A-Z]\d*|F16|F32|BF16)",
    re.IGNORECASE,
)

# 只保留这些 key，避免把词表等大数组读进内存
_WANTED_SUFFIXES = (
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
)


@dataclass
class _GgufHeader:
    version: int
    tensor_count: int
    metadata: dict[str, object]


class GgufError(Exception):
    pass


class _Reader:
    def __init__(self, fh: BinaryIO):
        self.fh = fh

    def read(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise GgufError("unexpected EOF")
        return data

    def unpack(self, fmt: str, size: int):
        return struct.unpack(fmt, self.read(size))[0]

    def u32(self) -> int:
        return self.unpack("<I", 4)

    def u64(self) -> int:
        return self.unpack("<Q", 8)

    def string(self) -> str:
        n = self.u64()
        if n > 1 << 28:  # 256MB，防御损坏文件
            raise GgufError(f"string too long: {n}")
        return self.read(n).decode("utf-8", errors="replace")

    def value(self, vtype: int, *, materialize: bool = True):
        if vtype in _FIXED_SIZES:
            return self.unpack(_FIXED_FORMATS[vtype], _FIXED_SIZES[vtype])
        if vtype == T_STRING:
            s = self.string()
            return s if materialize else None
        if vtype == T_ARRAY:
            etype = self.u32()
            count = self.u64()
            if etype in _FIXED_SIZES:
                size = _FIXED_SIZES[etype] * count
                if size > 1 << 40:
                    raise GgufError("array too large")
                if materialize and etype != T_BOOL:
                    raw = self.read(size)
                    fmt = _FIXED_FORMATS[etype]
                    # 用 struct.iter_unpack 解析数值数组
                    return [v[0] for v in struct.iter_unpack(fmt, raw)]
                self.fh.seek(size, os.SEEK_CUR)
                return [] if materialize else None
            if etype == T_STRING:
                values = [] if materialize else None
                for _ in range(count):
                    s = self.string()
                    if materialize and values is not None:
                        values.append(s)
                return values
            if etype == T_ARRAY:
                for _ in range(count):
                    self.value(T_ARRAY, materialize=False)
                return None
            raise GgufError(f"unknown array element type {etype}")
        raise GgufError(f"unknown value type {vtype}")


def _read_header(fh: BinaryIO) -> _GgufHeader:
    fh.seek(0)
    if fh.read(4) != GGUF_MAGIC:
        raise GgufError("not a GGUF file")
    reader = _Reader(fh)
    version = reader.u32()
    if version not in (1, 2, 3):
        raise GgufError(f"unsupported GGUF version {version}")
    tensor_count = reader.u64()
    kv_count = reader.u64()
    if kv_count > 1_000_000:
        raise GgufError("too many metadata entries")

    metadata: dict[str, object] = {}
    required: set[str] = {"general.architecture"}
    for _ in range(kv_count):
        key = reader.string()
        vtype = reader.u32()
        wanted = key == "general.architecture" or key == "general.name" or key.endswith(_WANTED_SUFFIXES)
        # 词表等大数组即使匹配也跳过：只对少量标量/短数组物化
        if key.endswith(".tokenizer.chat_template"):
            wanted = False
        metadata[key] = reader.value(vtype, materialize=wanted)
        if key == "general.architecture" and isinstance(metadata[key], str):
            prefix = metadata[key] + "."
            required = {"general.architecture"} | {
                prefix + suffix.lstrip(".") for suffix in _WANTED_SUFFIXES
            }
        if required and required.issubset(metadata):
            # 关键字段都拿到了，跳过词表等剩余元数据以加快加载
            break
    return _GgufHeader(version=version, tensor_count=tensor_count, metadata=metadata)


def detect_quant(path: str) -> str:
    stem = os.path.basename(path)
    match = _QUANT_RE.search(stem)
    if match:
        return match.group(1).upper().replace("-", "_")
    return "未知"


def _as_int(value) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, list) and value:
        return int(sum(v for v in value if isinstance(v, (int, float))))
    return 0


def _head_count_kv(value) -> list[int] | int:
    if isinstance(value, list) and value:
        return [int(v) for v in value]
    return _as_int(value)


def read_gguf(path: str) -> ModelInfo:
    """读取 GGUF 关键元数据；任何失败都退回估算模式。"""

    info = ModelInfo(
        path=path,
        name=os.path.splitext(os.path.basename(path))[0],
        quant=detect_quant(path),
    )
    try:
        info.weight_gb = round(os.path.getsize(path) / 1e9, 2)
    except OSError:
        info.weight_gb = 0.0

    try:
        with open(path, "rb") as fh:
            header = _read_header(fh)
    except (OSError, GgufError, struct.error) as exc:
        info.notes.append(f"GGUF 元数据解析失败：{exc}")
        info.kv_per_1k_gb = _heuristic_kv(info.weight_gb)
        info.ctx_max = 0
        info.layers = 0
        return info

    meta = header.metadata
    arch = meta.get("general.architecture")
    arch = arch if isinstance(arch, str) else ""
    info.arch = arch
    general_name = meta.get("general.name")
    if isinstance(general_name, str) and general_name.strip():
        info.name = general_name.strip()

    prefix = f"{arch}." if arch else ""
    layers = _as_int(meta.get(prefix + "block_count"))
    ctx_max = _as_int(meta.get(prefix + "context_length"))
    embedding = _as_int(meta.get(prefix + "embedding_length"))
    heads = _as_int(meta.get(prefix + "attention.head_count"))
    kv_heads = _head_count_kv(meta.get(prefix + "attention.head_count_kv"))

    info.layers = layers
    info.ctx_max = ctx_max

    if layers and embedding:
        per_layer_heads = kv_heads if isinstance(kv_heads, list) else [kv_heads or heads] * layers
        head_dim = embedding / heads if heads else 128
        bytes_per_token = 0.0
        for h in per_layer_heads:
            bytes_per_token += 2 * (h or 1) * head_dim * 2  # K + V, f16
        # 每 1k token 的 KV 大小（GB，十进制）
        info.kv_per_1k_gb = bytes_per_token * 1024 / 1e9
        info.parsed = True
        info.source = "gguf"
    else:
        info.notes.append("GGUF 缺少 block_count / embedding_length，KV 估算为粗略值。")
        info.kv_per_1k_gb = _heuristic_kv(info.weight_gb)

    if not info.ctx_max:
        info.notes.append("GGUF 缺少 context_length，上下文上限按未知处理。")
    return info


def _heuristic_kv(weight_gb: float) -> float:
    if weight_gb >= 9.5:
        return 0.18
    if weight_gb >= 5.2:
        return 0.14
    return 0.12


def scan_directory(directory: str, limit: int = 200) -> list[str]:
    """列出目录下的 .gguf 文件（不递归）。"""

    paths: list[str] = []
    try:
        with os.scandir(directory) as it:
            for entry in it:
                if entry.is_file() and entry.name.lower().endswith(".gguf"):
                    paths.append(entry.path)
                    if len(paths) >= limit:
                        break
    except OSError:
        return []
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return paths
