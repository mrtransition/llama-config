"""llama-config：可视化配置 llama.cpp，显式化省内存杠杆。"""

__version__ = "0.3.0"

from .core.config import (  # noqa: F401
    BenchmarkMetrics,
    BenchmarkResult,
    CheckItem,
    CheckLevel,
    ComparisonReport,
    ComparisonRow,
    EstimateResult,
    FitStatus,
    GuardResult,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
    OllamaBaselineEstimate,
    PolicyRecommendation,
    ProcessState,
    ReleaseReport,
    ResourceSnapshot,
    ValidationResult,
)
from .core.db import BenchmarkRecord, HistoryDB  # noqa: F401
from .core.estimator import VramEstimator  # noqa: F401
from .core.optimizer import (  # noqa: F401
    AutoOptimizer,
    OptimizationResult,
    SearchSpace,
    Trial,
)
from .core.policy import MemoryPolicyEngine  # noqa: F401
from .core.recommendation import (  # noqa: F401
    RecommendationExplanation,
    RecommendationExplainer,
)
from .core.service import AppService, AppState  # noqa: F401
from .core.version import detect_llama_version  # noqa: F401

__all__ = [
    "__version__",
    "AppService",
    "AppState",
    "AutoOptimizer",
    "BenchmarkMetrics",
    "BenchmarkRecord",
    "BenchmarkResult",
    "CheckItem",
    "CheckLevel",
    "ComparisonReport",
    "ComparisonRow",
    "EstimateResult",
    "FitStatus",
    "GuardResult",
    "HardwareProfile",
    "HistoryDB",
    "LaunchConfig",
    "MemoryPolicyEngine",
    "ModelInfo",
    "OllamaBaselineEstimate",
    "OptimizationResult",
    "PolicyRecommendation",
    "ProcessState",
    "RecommendationExplanation",
    "RecommendationExplainer",
    "ReleaseReport",
    "ResourceSnapshot",
    "SearchSpace",
    "Trial",
    "ValidationResult",
    "VramEstimator",
    "detect_llama_version",
]
