"""sdcwatch: find GPUs that compute wrong answers without raising an error."""
__version__ = "0.3.2"

from .inject import Fault, FaultInjector, flip_bit, random_fault, output_sizes  # noqa: E402
from .detectors import (  # noqa: E402
    Event,
    EventLog,
    ABFTMonitor,
    WeightFingerprint,
    CanaryCheck,
    ActivationStats,
)
from .attention import AttentionCheck  # noqa: E402
from .capture import Capture  # noqa: E402

__all__ = [
    "__version__",
    "Fault", "FaultInjector", "flip_bit", "random_fault", "output_sizes",
    "Event", "EventLog", "ABFTMonitor", "WeightFingerprint", "CanaryCheck", "ActivationStats",
    "AttentionCheck", "Capture",
]
