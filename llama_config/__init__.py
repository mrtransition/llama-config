"""llama-config：可视化配置 llama.cpp，显式化省内存杠杆。"""

__version__ = "1.0.0"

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
    EstimateResult,
    FitStatus,
    GuardResult,
    HardwareProfile,
    LaunchConfig,
    ModelInfo,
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
from .core.plugins import (  # noqa: F401
    MetricContext,
    ModelCandidate,
    PluginError,
    PluginRegistry,
    PromptSet,
    load_registry,
)
from .core.policy import MemoryPolicyEngine  # noqa: F401
from .core.quality import (  # noqa: F401
    QualityReport,
    QualityTask,
    QualityTaskResult,
    quality_guard,
    run_quality,
)
from .core.recommendation import (  # noqa: F401
    RecommendationExplanation,
    RecommendationExplainer,
)
from .core.recipe import (  # noqa: F401
    Recipe,
    RecipeError,
    apply_recipe,
    build_recipe,
    load_recipe,
    save_recipe,
    validate_recipe,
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
    "EstimateResult",
    "FitStatus",
    "GuardResult",
    "HardwareProfile",
    "HistoryDB",
    "LaunchConfig",
    "MemoryPolicyEngine",
    "ModelInfo",
    "OpenAICompatAuditAdapter",
    "OptimizationResult",
    "PolicyRecommendation",
    "MetricContext",
    "ModelCandidate",
    "PluginError",
    "PluginRegistry",
    "ProcessState",
    "PromptSet",
    "QualityReport",
    "QualityTask",
    "QualityTaskResult",
    "Recipe",
    "RecipeError",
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
    "apply_recipe",
    "build_audit_context",
    "build_recipe",
    "detect_llama_version",
    "diagnose_unsupported_model",
    "load_recipe",
    "load_registry",
    "quality_guard",
    "run_quality",
    "save_recipe",
    "server_upgrade_status",
    "upgrade_server",
    "validate_recipe",
]
