"""轻量质量护栏：固定任务集上的确定性选择题评测。

通过 llama-server 的 ``/completion`` 接口以贪心解码运行一组内置任务，
按选项字母评分，适合作为量化 / KV 缓存取舍的回归护栏，而非通用能力榜单。
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

QUALITY_SCHEMA_VERSION = 1
QUALITY_TASK_SET = "builtin-v1"
QUALITY_SEED = 42
DEFAULT_MAX_TOKENS = 8
DEFAULT_MAX_DROP = 0.05

_INSTRUCTION = "只输出一个字母 A、B、C 或 D，不要输出其他内容。"


@dataclass(frozen=True)
class QualityTask:
    id: str
    category: str
    prompt: str
    expected: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "prompt": self.prompt,
            "expected": self.expected,
        }


def _mcq(task_id: str, category: str, question: str, options: list[str], expected: str) -> QualityTask:
    labels = ("A", "B", "C", "D")
    lines = [f"题目：{question}", ""]
    for label, option in zip(labels, options):
        lines.append(f"{label}. {option}")
    lines.append("")
    lines.append(_INSTRUCTION)
    lines.append("答案：")
    return QualityTask(
        id=task_id,
        category=category,
        prompt="\n".join(lines),
        expected=expected,
    )


BUILTIN_TASKS: list[QualityTask] = [
    _mcq(
        "math_ops", "math",
        "2 + 3 * 4 = ?",
        ["20", "14", "24", "10"], "B",
    ),
    _mcq(
        "math_fraction", "math",
        "1/2 + 1/4 = ?",
        ["3/4", "2/6", "1/6", "1/2"], "A",
    ),
    _mcq(
        "logic_syllogism", "logic",
        "所有玫瑰都是花，有些花很快凋谢。以下哪项一定为真？",
        ["所有玫瑰都很快凋谢", "有些玫瑰很快凋谢", "玫瑰是花", "没有花是玫瑰"], "C",
    ),
    _mcq(
        "python_reverse", "code",
        "在 Python 中，list(reversed([1, 2, 3])) 的结果是？",
        ["[3, 2, 1]", "[1, 2, 3]", "[2, 3, 1]", "(3, 2, 1)"], "A",
    ),
    _mcq(
        "python_bool", "code",
        "在 Python 中，bool([]) 的值是？",
        ["True", "False", "None", "抛出异常"], "B",
    ),
    _mcq(
        "fact_capital", "knowledge",
        "法国的首都是哪里？",
        ["里昂", "马赛", "巴黎", "尼斯"], "C",
    ),
    _mcq(
        "chinese_idiom", "chinese",
        "“画蛇添足”的意思最接近哪一项？",
        ["多此一举", "锦上添花", "雪中送炭", "画龙点睛"], "A",
    ),
    _mcq(
        "spelling_count", "instruction",
        "单词 strawberry 共有多少个字母？",
        ["8", "9", "10", "11"], "C",
    ),
    _mcq(
        "context_retrieval", "context",
        "阅读：蓝色钥匙在抽屉里，红色钥匙在桌子上。蓝色钥匙在哪里？",
        ["桌子上", "抽屉里", "盒子里", "架子上"], "B",
    ),
    _mcq(
        "prime_check", "math",
        "下列哪个数不是质数？",
        ["2", "3", "5", "9"], "D",
    ),
    _mcq(
        "sorting", "logic",
        "下列哪个列表按升序排列？",
        ["[3, 1, 2]", "[2, 3, 1]", "[1, 2, 3]", "[3, 2, 1]"], "C",
    ),
    _mcq(
        "chinese_math", "chinese",
        "一个班有 24 名学生，其中一半是女生，女生有多少人？",
        ["6", "8", "12", "24"], "C",
    ),
]


@dataclass
class QualityTaskResult:
    task_id: str = ""
    category: str = ""
    expected: str = ""
    answer: str = ""
    correct: bool = False
    raw: str = ""
    latency_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "expected": self.expected,
            "answer": self.answer,
            "correct": self.correct,
            "raw": self.raw,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


@dataclass
class QualityReport:
    task_set: str = QUALITY_TASK_SET
    label: str = "mine"
    max_tokens: int = DEFAULT_MAX_TOKENS
    total: int = 0
    correct: int = 0
    accuracy: float = 0.0
    tasks: list[QualityTaskResult] = field(default_factory=list)
    guard: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    @property
    def passed_tasks(self) -> int:
        return sum(1 for task in self.tasks if task.correct)

    def to_dict(self) -> dict[str, Any]:
        return quality_to_dict(self)


_CHOICE_RE = re.compile(r"(?:^|[^A-Za-z])([ABCD])(?![A-Za-z])")


def extract_choice(text: str) -> str:
    """从模型输出中提取首个独立选项字母。"""

    if not text:
        return ""
    match = _CHOICE_RE.search(text.upper())
    return match.group(1) if match else ""


def _post_json(url: str, payload: dict[str, Any], timeout: float):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(request, timeout=timeout)


def run_quality(
    base_url: str,
    *,
    tasks: list[QualityTask] | None = None,
    label: str = "mine",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float = 120.0,
    progress: Callable[[str], None] | None = None,
) -> QualityReport:
    tasks = list(tasks if tasks is not None else BUILTIN_TASKS)
    report = QualityReport(
        label=label,
        max_tokens=max(1, int(max_tokens)),
        total=len(tasks),
    )
    last_error = ""
    for index, task in enumerate(tasks):
        if progress:
            progress(f"质量护栏 {index + 1}/{len(tasks)}：{task.category}/{task.id}")
        url = base_url.rstrip("/") + "/completion"
        payload = {
            "prompt": task.prompt,
            "n_predict": report.max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "typical_p": 1.0,
            "seed": QUALITY_SEED,
            "stream": False,
            "cache_prompt": False,
        }
        started = time.perf_counter()
        raw = ""
        try:
            with _post_json(url, payload, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            raw = str(body.get("content") or "")
            if not raw and isinstance(body.get("choices"), list) and body["choices"]:
                raw = str(body["choices"][0].get("text") or "")
        except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            report.tasks.append(QualityTaskResult(
                task_id=task.id,
                category=task.category,
                expected=task.expected,
                latency_ms=round((time.perf_counter() - started) * 1000, 1),
                error=last_error,
            ))
            continue
        answer = extract_choice(raw)
        report.tasks.append(QualityTaskResult(
            task_id=task.id,
            category=task.category,
            expected=task.expected,
            answer=answer,
            correct=answer == task.expected,
            raw=raw.strip(),
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        ))

    report.correct = sum(1 for task in report.tasks if task.correct)
    report.accuracy = round(report.correct / report.total, 4) if report.total else 0.0
    report.error = last_error
    return report


def quality_to_dict(report: QualityReport) -> dict[str, Any]:
    return {
        "schema_version": QUALITY_SCHEMA_VERSION,
        "task_set": report.task_set,
        "label": report.label,
        "max_tokens": report.max_tokens,
        "total": report.total,
        "correct": report.correct,
        "accuracy": report.accuracy,
        "guard": dict(report.guard),
        "error": report.error,
        "tasks": [task.to_dict() for task in report.tasks],
    }


def quality_from_dict(data: Any) -> QualityReport:
    if not isinstance(data, dict):
        raise ValueError("质量报告格式无效")
    tasks_raw = data.get("tasks", [])
    tasks: list[QualityTaskResult] = []
    if isinstance(tasks_raw, list):
        for item in tasks_raw:
            if isinstance(item, dict):
                tasks.append(QualityTaskResult(
                    task_id=str(item.get("task_id") or ""),
                    category=str(item.get("category") or ""),
                    expected=str(item.get("expected") or ""),
                    answer=str(item.get("answer") or ""),
                    correct=bool(item.get("correct")),
                    raw=str(item.get("raw") or ""),
                    latency_ms=float(item.get("latency_ms") or 0.0),
                    error=str(item.get("error") or ""),
                ))
    guard = data.get("guard", {})
    return QualityReport(
        task_set=str(data.get("task_set") or QUALITY_TASK_SET),
        label=str(data.get("label") or "mine"),
        max_tokens=int(data.get("max_tokens") or DEFAULT_MAX_TOKENS),
        total=int(data.get("total") or len(tasks)),
        correct=int(data.get("correct") or sum(1 for task in tasks if task.correct)),
        accuracy=float(data.get("accuracy") or 0.0),
        tasks=tasks,
        guard=dict(guard) if isinstance(guard, dict) else {},
        error=str(data.get("error") or ""),
    )


def save_quality(report: QualityReport, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(quality_to_dict(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_quality_report(path: str | Path) -> QualityReport:
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("quality"), dict):
        data = data["quality"]
    report = quality_from_dict(data)
    if report.total <= 0:
        raise ValueError(f"质量报告没有任务结果：{path}")
    return report


def quality_guard(
    report: QualityReport,
    baseline: QualityReport,
    max_drop: float = DEFAULT_MAX_DROP,
) -> dict[str, Any]:
    """相对基线允许的最大准确率下降幅度。"""

    drop = max(0.0, float(max_drop))
    delta = round(report.accuracy - baseline.accuracy, 4)
    passed = delta >= -drop
    return {
        "baseline_accuracy": baseline.accuracy,
        "delta": delta,
        "max_drop": drop,
        "passed": passed,
        "message": (
            f"准确率变化 {delta:+.2%}，"
            + ("通过" if passed else "低于基线")
            + f"（允许下降 {drop:.0%}）"
        ),
    }
