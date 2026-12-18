"""llama-config：可视化配置 llama.cpp，显式化省内存杠杆。"""

__version__ = "0.5.0"

from .core.ai_audit import (  # noqa: F401
    AIAuditResult,
    AIFinding,
    OpenAICompatAuditAdapter,
    build_audit_context,
)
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
from .core.upgrade import (  # noqa: F401
    ServerUpgradeStatus,
    UpgradeAdvice,
    UpgradeResult,
    diagnose_unsupported_model,
    server_upgrade_status,
    upgrade_server,
)
from .core.version import detect_llama_version  # noqa: F401

__all__ = [
    "__version__",
    "AIAuditResult",
    "AIFinding",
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
    "OpenAICompatAuditAdapter",
    "OptimizationResult",
    "PolicyRecommendation",
    "ProcessState",
    "RecommendationExplanation",
    "RecommendationExplainer",
    "ReleaseReport",
    "ResourceSnapshot",
    "SearchSpace",
    "ServerUpgradeStatus",
    "Trial",
    "UpgradeAdvice",
    "UpgradeResult",
    "ValidationResult",
    "VramEstimator",
    "build_audit_context",
    "detect_llama_version",
    "diagnose_unsupported_model",
    "server_upgrade_status",
    "upgrade_server",
]
