from __future__ import annotations

import struct
from pathlib import Path

from llama_config.core.config import HardwareProfile, LaunchConfig, ModelInfo


def write_gguf(
    path: Path,
    *,
    arch: str = "llama",
    layers: int = 32,
    ctx: int = 131072,
    embedding: int = 4096,
    heads: int = 32,
    kv_heads: int = 8,
) -> None:
    entries = [
        ("general.architecture", 8, arch),
        (f"{arch}.block_count", 4, layers),
        (f"{arch}.context_length", 10, ctx),
        (f"{arch}.embedding_length", 4, embedding),
        (f"{arch}.attention.head_count", 4, heads),
        (f"{arch}.attention.head_count_kv", 4, kv_heads),
    ]
    with open(path, "wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<I", 3))
        fh.write(struct.pack("<Q", 0))
        fh.write(struct.pack("<Q", len(entries)))
        for key, vtype, value in entries:
            raw = key.encode("utf-8")
            fh.write(struct.pack("<Q", len(raw)))
            fh.write(raw)
            fh.write(struct.pack("<I", vtype))
            if vtype == 8:
                data = value.encode("utf-8")
                fh.write(struct.pack("<Q", len(data)))
                fh.write(data)
            elif vtype == 4:
                fh.write(struct.pack("<I", value))
            elif vtype == 10:
                fh.write(struct.pack("<Q", value))


def sample_model(**kwargs) -> ModelInfo:
    defaults = dict(
        path="model.gguf",
        name="test",
        arch="llama",
        layers=32,
        quant="Q4_K_M",
        ctx_max=32768,
        weight_gb=4.5,
        kv_per_1k_gb=0.12,
        parsed=True,
    )
    defaults.update(kwargs)
    return ModelInfo(**defaults)


def sample_hw(vram: float = 12.0, ram: float = 32.0) -> HardwareProfile:
    return HardwareProfile(
        gpu_name="Test GPU",
        vram_gb=vram,
        ram_gb=ram,
        cpu_cores=8,
        cpu_name="Test CPU",
        backend="CUDA",
        gpu_count=1,
        detected=True,
    )


def base_config(**kwargs) -> LaunchConfig:
    cfg = LaunchConfig(
        model_path="model.gguf",
        model_name="test",
        ctx_size=32768,
        ngl=32,
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        flash_attn=True,
        parallel=1,
        threads=8,
    )
    for key, value in kwargs.items():
        setattr(cfg, key, value)
    return cfg
