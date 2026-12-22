"""SQLite 历史库（开发计划 2.4）。

记录硬件指纹、模型指纹、启动参数、基准结果、llama.cpp 版本与时间，
支持按模型 / 硬件查询最佳配置，并为估算器提供实测校准样本。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from .config import BenchmarkResult, HardwareProfile, LaunchConfig, ModelInfo

SCHEMA_VERSION = 1


def default_db_path() -> Path:
    return Path.home() / ".llama-config" / "history.sqlite3"


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path or ""))


def hardware_key(hw: HardwareProfile) -> str:
    """稳定硬件指纹：GPU / 显存 / 后端 / CPU / RAM。"""

    payload = "|".join([
        hw.gpu_name.strip().lower(),
        f"{hw.vram_gb:.2f}",
        hw.backend.strip().lower(),
        hw.cpu_name.strip().lower(),
        str(hw.cpu_cores),
        f"{hw.ram_gb:.2f}",
        str(hw.gpu_count),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def model_key(model: ModelInfo) -> str:
    """稳定模型指纹：优先 sha256，其次路径 + 体积。"""

    if model.sha256:
        return "sha256:" + model.sha256
    try:
        size = os.path.getsize(model.path) if model.path else 0
    except OSError:
        size = 0
    payload = f"{_norm(model.path)}|{size}"
    return "path:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclasses.dataclass
class BenchmarkRecord:
    id: int = 0
    created_at: str = ""
    hardware_key: str = ""
    model_key: str = ""
    model_path: str = ""
    model_name: str = ""
    model_sha256: str = ""
    llama_version: str = ""
    objective: str = ""
    config: dict[str, Any] = dataclasses.field(default_factory=dict)
    ctx: int = 0
    ngl: int = 0
    kv: str = ""
    parallel: int = 1
    flash_attn: bool = True
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
    gpu_peak_gb: float = 0.0
    rss_peak_gb: float = 0.0
    startup_seconds: float = 0.0
    estimated_gpu_gb: float = 0.0
    status: str = "success"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


_COLUMNS = (
    "id, created_at, hardware_key, model_key, model_path, model_name, "
    "model_sha256, llama_version, objective, config_json, ctx, ngl, kv, "
    "parallel, flash_attn, ttft_ms, tokens_per_second, gpu_peak_gb, "
    "rss_peak_gb, startup_seconds, estimated_gpu_gb, status, error"
)


def _row_to_record(row: sqlite3.Row) -> BenchmarkRecord:
    try:
        config = json.loads(row["config_json"] or "{}")
    except (TypeError, ValueError):
        config = {}
    return BenchmarkRecord(
        id=row["id"],
        created_at=row["created_at"],
        hardware_key=row["hardware_key"],
        model_key=row["model_key"],
        model_path=row["model_path"] or "",
        model_name=row["model_name"] or "",
        model_sha256=row["model_sha256"] or "",
        llama_version=row["llama_version"] or "",
        objective=row["objective"] or "",
        config=config,
        ctx=row["ctx"] or 0,
        ngl=row["ngl"] or 0,
        kv=row["kv"] or "",
        parallel=row["parallel"] or 1,
        flash_attn=bool(row["flash_attn"]),
        ttft_ms=row["ttft_ms"] or 0.0,
        tokens_per_second=row["tokens_per_second"] or 0.0,
        gpu_peak_gb=row["gpu_peak_gb"] or 0.0,
        rss_peak_gb=row["rss_peak_gb"] or 0.0,
        startup_seconds=row["startup_seconds"] or 0.0,
        estimated_gpu_gb=row["estimated_gpu_gb"] or 0.0,
        status=row["status"] or "",
        error=row["error"] or "",
    )


class HistoryDB:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # 连接 / schema
    # ------------------------------------------------------------------
    def connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        self._conn = conn
        self._init_schema()
        return conn

    def _init_schema(self) -> None:
        conn = self._conn
        assert conn is not None
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            CREATE TABLE IF NOT EXISTS benchmarks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                hardware_key TEXT NOT NULL,
                hardware_json TEXT NOT NULL,
                model_key TEXT NOT NULL,
                model_path TEXT,
                model_name TEXT,
                model_sha256 TEXT,
                llama_version TEXT,
                objective TEXT,
                config_json TEXT NOT NULL,
                ctx INTEGER,
                ngl INTEGER,
                kv TEXT,
                parallel INTEGER,
                flash_attn INTEGER,
                ttft_ms REAL,
                tokens_per_second REAL,
                gpu_peak_gb REAL,
                rss_peak_gb REAL,
                startup_seconds REAL,
                estimated_gpu_gb REAL,
                status TEXT,
                error TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_benchmarks_model
                ON benchmarks(model_key, hardware_key);
            CREATE INDEX IF NOT EXISTS idx_benchmarks_created
                ON benchmarks(created_at);
            """
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.commit()
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "HistoryDB":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def record(
        self,
        *,
        model: ModelInfo,
        hardware: HardwareProfile,
        config: LaunchConfig,
        result: BenchmarkResult | None = None,
        objective: str = "",
        llama_version: str = "",
        estimated_gpu_gb: float = 0.0,
        status: str = "",
        error: str = "",
    ) -> int:
        conn = self.connect()
        metrics = result.metrics if result else None
        if not status:
            status = "failed" if (metrics and metrics.error) else "success"
        if not error and metrics and metrics.error:
            error = metrics.error
        values = (
            time.strftime("%Y-%m-%dT%H:%M:%S"),
            hardware_key(hardware),
            json.dumps(hardware.__dict__, ensure_ascii=False),
            model_key(model),
            model.path,
            model.name,
            model.sha256,
            llama_version,
            objective,
            json.dumps(config.to_public_dict(), ensure_ascii=False),
            int(config.ctx_size),
            int(config.ngl),
            config.cache_type_k,
            int(config.parallel),
            1 if config.flash_attn else 0,
            float(metrics.ttft_ms) if metrics else 0.0,
            float(metrics.tokens_per_second) if metrics else 0.0,
            float(metrics.gpu_peak_gb) if metrics else 0.0,
            float(metrics.rss_peak_gb) if metrics else 0.0,
            float(metrics.startup_seconds) if metrics else 0.0,
            float(estimated_gpu_gb),
            status,
            error,
        )
        cursor = conn.execute(
            """
            INSERT INTO benchmarks (
                created_at, hardware_key, hardware_json, model_key, model_path,
                model_name, model_sha256, llama_version, objective, config_json,
                ctx, ngl, kv, parallel, flash_attn, ttft_ms, tokens_per_second,
                gpu_peak_gb, rss_peak_gb, startup_seconds, estimated_gpu_gb,
                status, error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            values,
        )
        conn.commit()
        return int(cursor.lastrowid or 0)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def list_records(
        self,
        *,
        model_key_value: str | None = None,
        hardware_key_value: str | None = None,
        limit: int = 50,
    ) -> list[BenchmarkRecord]:
        conn = self.connect()
        clauses: list[str] = []
        params: list[Any] = []
        if model_key_value:
            clauses.append("model_key = ?")
            params.append(model_key_value)
        if hardware_key_value:
            clauses.append("hardware_key = ?")
            params.append(hardware_key_value)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(max(1, limit))
        rows = conn.execute(
            f"SELECT {_COLUMNS} FROM benchmarks{where} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
        return [_row_to_record(row) for row in rows]

    def best(
        self,
        *,
        objective: str = "max_tps",
        model_key_value: str | None = None,
        hardware_key_value: str | None = None,
        status: str = "success",
    ) -> BenchmarkRecord | None:
        conn = self.connect()
        clauses = ["status = ?"]
        params: list[Any] = [status]
        if model_key_value:
            clauses.append("model_key = ?")
            params.append(model_key_value)
        if hardware_key_value:
            clauses.append("hardware_key = ?")
            params.append(hardware_key_value)

        if objective in ("max_tps", "max_tokens_per_sec", "throughput"):
            clauses.append("tokens_per_second > 0")
            order = "tokens_per_second DESC, gpu_peak_gb ASC"
        elif objective in ("min_vram", "memory", "min_memory"):
            clauses.append("gpu_peak_gb > 0")
            order = "gpu_peak_gb ASC, tokens_per_second DESC"
        elif objective in ("max_ctx", "max_ctx_under_vram_limit", "context"):
            order = "ctx DESC, gpu_peak_gb ASC"
        elif objective in ("min_ttft", "ttft"):
            clauses.append("ttft_ms > 0")
            order = "ttft_ms ASC"
        else:
            raise ValueError(f"不支持的 objective: {objective}")

        row = conn.execute(
            f"SELECT {_COLUMNS} FROM benchmarks WHERE {' AND '.join(clauses)} "
            f"ORDER BY {order} LIMIT 1",
            params,
        ).fetchone()
        return _row_to_record(row) if row else None

    def calibration(
        self,
        *,
        model_key_value: str,
        hardware_key_value: str,
        limit: int = 20,
    ) -> tuple[float, int]:
        """返回 (校准系数均值, 样本数)，供 VramEstimator 使用。"""

        conn = self.connect()
        rows = conn.execute(
            "SELECT gpu_peak_gb, estimated_gpu_gb FROM benchmarks "
            "WHERE status = 'success' AND model_key = ? AND hardware_key = ? "
            "AND gpu_peak_gb > 0 AND estimated_gpu_gb > 0 "
            "ORDER BY id DESC LIMIT ?",
            (model_key_value, hardware_key_value, max(1, limit)),
        ).fetchall()
        ratios = [row["gpu_peak_gb"] / row["estimated_gpu_gb"] for row in rows]
        if not ratios:
            return 1.0, 0
        factor = sum(ratios) / len(ratios)
        return min(max(factor, 0.6), 1.6), len(ratios)
