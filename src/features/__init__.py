"""Feature engineering, temperature fusion, heat metrics, and recommendations."""

from src.features.equity import (
    EquityResult,
    EquityWeights,
    compute_heat_equity,
    get_top_priority_wards,
)
from src.features.heat_metrics import (
    FeatureScaleBounds,
    add_heat_features,
    compute_heat_features,
    min_max_scale_0_100,
)
from src.features.recommendations import (
    generate_green_cover_recommendations,
    get_top_alerts,
)
from src.features.temperature import fuse_temperatures
from src.features.trends import (
    MannKendallResult,
    analyze_ward_trends,
    generate_multiyear_lst_panel,
    mann_kendall_test,
)

__all__ = [
    "EquityResult",
    "EquityWeights",
    "FeatureScaleBounds",
    "MannKendallResult",
    "add_heat_features",
    "analyze_ward_trends",
    "compute_heat_equity",
    "compute_heat_features",
    "fuse_temperatures",
    "generate_green_cover_recommendations",
    "generate_multiyear_lst_panel",
    "get_top_alerts",
    "get_top_priority_wards",
    "mann_kendall_test",
    "min_max_scale_0_100",
]
