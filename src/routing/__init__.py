"""Cool-corridor routing, street-graph edge heat weighting, and shelter discovery."""

from src.routing.cool_route import (
    CoolRouteComparison,
    StreetRouteMetrics,
    assign_edge_heat_weights,
    build_weighted_street_graph,
    compute_cool_street_routes,
)
from src.routing.cool_routing import (
    RouteComparison,
    RoutePath,
    ShelterRecommendation,
    find_nearest_cooling_shelters,
    find_shortest_and_coolest_routes,
    haversine_km,
)
from src.routing.refuge_finder import RefugePlace, find_nearest_refuges

__all__ = [
    "CoolRouteComparison",
    "RefugePlace",
    "RouteComparison",
    "RoutePath",
    "ShelterRecommendation",
    "StreetRouteMetrics",
    "assign_edge_heat_weights",
    "build_weighted_street_graph",
    "compute_cool_street_routes",
    "find_nearest_cooling_shelters",
    "find_nearest_refuges",
    "find_shortest_and_coolest_routes",
    "haversine_km",
]
