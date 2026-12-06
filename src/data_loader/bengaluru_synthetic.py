"""Clearly-labelled synthetic fallback generator for Bengaluru wards.

Used automatically whenever local GeoJSON/GeoTIFF/WorldPop files, optional GIS
libraries (rasterio/rasterstats/geopandas/osmnx), or network access to Overpass
are unavailable. Every generated row is tagged ``is_synthetic = True`` and
``data_source = "Synthetic Fallback (Offline Bengaluru Model)"``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Representative Bengaluru localities cycled/numbered across 198 wards.
BENGALURU_LOCALITIES: tuple[str, ...] = (
    "Kempegowda", "Chowdeshwari", "Attur", "Yelahanka Satellite", "Jakkur",
    "Thanisandra", "Byatarayanapura", "Kodigehalli", "Vidyaranyapura", "Dodda Bommasandra",
    "Kuvempu Nagar", "Shettihalli", "Mallasandra", "Bagalakunte", "T Dasarahalli",
    "Jalahalli", "J P Park", "Radhakrishna Temple", "Sanjayanagara", "Ganga Nagar",
    "Hebbal", "Vishwanath Nagenahalli", "Nagavara", "HBR Layout", "Horamavu",
    "Ramamurthy Nagar", "Banaswadi", "Kammanahalli", "Kacharkanahalli", "Kadugondanahalli",
    "Kushal Nagar", "Kavalbyrasandra", "Manorayanapalya", "Gangenahalli", "Aramane Nagara",
    "Mathikere", "Yeshwanthpur", "HMT", "Chokkasandra", "Dodda Bidarakallu",
    "Peenya Industrial Area", "Lakshmi Devi Nagar", "Nandini Layout", "Marappana Palya",
    "Malleshwaram", "Jayachamarajendra Nagar", "Devara Jeevanahalli", "Muneshwara Nagar",
    "Lingarajapuram", "Benniganahalli", "Vijnanapura", "KR Puram", "Basavanapura",
    "Hudi", "Devasandra", "A Narayanapura", "CV Raman Nagar", "New Tippasandra",
    "Maruthi Seva Nagar", "Sagayapuram", "SK Garden", "Ramaswamy Palya", "Jaya Mahal",
    "Rajamahal Guttahalli", "Kadu Malleshwara", "Subramanya Nagar", "Nagapura", "Mahalakshmipuram",
    "Laggere", "Rajagopal Nagar", "Hegganahalli", "Herohalli", "Kottegepalya",
    "Shakthi Ganapathi Nagar", "Shankar Matt", "Gayathri Nagar", "Dattatreya Temple",
    "Pulakeshi Nagar", "Sarvagna Nagar", "Hoysala Nagar", "Vijnana Nagar", "Garudachar Palya",
    "Kadugodi", "Hagadur", "Dodda Nekkundi", "Marathahalli", "HAL Airport",
    "Jeevanbhima Nagar", "Jogupalya", "Halsoor", "Bharathi Nagar", "Shivaji Nagar",
    "Vasanth Nagar", "Gandhinagar", "Subhash Nagar", "Okalipuram", "Dayananda Nagar",
    "Prakash Nagar", "Rajaji Nagar", "Basaveshwara Nagar", "Kamakshipalya", "Vrishabhavathi Nagar",
    "Kaveripura", "Govindaraja Nagar", "Agrahara Dasarahalli", "Dr Rajkumar Ward", "Shivanagar",
    "Sri Rammandira", "Chickpet", "Sampangiram Nagar", "Shantala Nagar", "Domlur",
    "Konena Agrahara", "Agaram", "Vannarpet", "Nilasandra", "Shanthi Nagar",
    "Sudham Nagar", "Dharmaraya Swamy Temple", "Cottonpete", "Binnipete", "Kempapura Agrahara",
    "Vijayanagar", "Hosahalli", "Marenahalli", "Maruthi Mandir", "Mudalapalya",
    "Nagarabhavi", "Jnanabharathi", "Ullalu", "Nayandahalli", "Attiguppe",
    "Hampinagar", "Bapuji Nagar", "Padarayanapura", "Jagajeevanram Nagar", "Rayapuram",
    "Chalavadipalya", "KR Market", "Chamrajpet", "Azad Nagar", "Sunkenahalli",
    "Vishveshwara Puram", "Siddapura", "Hombegowda Nagar", "Lakkasandra", "Adugodi",
    "Ejipura", "Varthur", "Bellandur", "Koramangala", "Suddagunte Palya",
    "Jayanagar", "Basavanagudi", "Hanumanthanagar", "Srinagar", "Gali Anjaneya Temple",
    "Deepanjali Nagar", "Kengeri", "Rajarajeshwari Nagar", "Hosakerehalli", "Giri Nagar",
    "Katriguppe", "Vidyapeeta", "Ganesh Mandir", "Karisandra", "Yediyur",
    "Pattabhiram Nagar", "Byrasandra", "Jayanagar East", "Gurappanapalya", "Madivala",
    "Jakasandra", "HSR Layout", "Bommanahalli", "BTM Layout", "JP Nagar",
    "Sarakki", "Shakambari Nagar", "Banashankari Temple", "Kumaraswamy Layout", "Padmanabhanagar",
    "Chikkalsandra", "Uttarahalli", "Yelachenahalli", "Jaraganahalli", "Puttenahalli",
    "Bilekahalli", "Hongasandra", "Mangammanapalya", "Singasandra", "Begur",
    "Arakere", "Gottigere", "Konanakunte", "Anjanapura", "Vasanthpura", "Hemmigepura",
)

BBMP_ZONES: tuple[str, ...] = (
    "East",
    "West",
    "South",
    "Mahadevapura",
    "Bommanahalli",
    "Yelahanka",
    "RR Nagar",
    "Dasarahalli",
)

# Major Bengaluru parks & lakes (lat, lon) used to compute physically plausible proximities.
BENGALURU_PARKS: tuple[tuple[float, float], ...] = (
    (12.9764, 77.5929),  # Cubbon Park
    (12.9507, 77.5848),  # Lalbagh Botanical Garden
    (13.0094, 77.5734),  # Sankey Tank Park
    (12.9756, 77.6413),  # Indiranagar Tree Park
    (12.9121, 77.6446),  # HSR Agara Park
    (13.0998, 77.5963),  # Yelahanka Puttenahalli Park
)

BENGALURU_LAKES: tuple[tuple[float, float], ...] = (
    (12.9817, 77.6199),  # Ulsoor Lake
    (13.0485, 77.5892),  # Hebbal Lake
    (12.9370, 77.6680),  # Bellandur Lake
    (12.9056, 77.6177),  # Madiwala Lake
    (13.0094, 77.5734),  # Sankey Tank
    (12.9990, 77.7280),  # Whitefield Varthur/Kundalahalli
)


def _approx_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def _square_wkt(lat: float, lon: float, half_lat: float = 0.0062, half_lon: float = 0.0064) -> str:
    c1 = f"{lon - half_lon:.6f} {lat - half_lat:.6f}"
    c2 = f"{lon + half_lon:.6f} {lat - half_lat:.6f}"
    c3 = f"{lon + half_lon:.6f} {lat + half_lat:.6f}"
    c4 = f"{lon - half_lon:.6f} {lat + half_lat:.6f}"
    return f"POLYGON (({c1}, {c2}, {c3}, {c4}, {c1}))"


def _assign_zone(lat_off: float, lon_off: float) -> str:
    if lat_off > 0.055:
        return "Yelahanka" if lon_off >= -0.02 else "Dasarahalli"
    if lon_off > 0.055:
        return "Mahadevapura"
    if lat_off < -0.055:
        return "Bommanahalli" if lon_off >= -0.01 else "RR Nagar"
    if lon_off > 0.01:
        return "East"
    if lon_off < -0.02:
        return "West"
    return "South"


def generate_synthetic_bengaluru_wards(
    num_wards: int = 198,
    seed: int = 42,
    center_lat: float = 12.9716,
    center_lon: float = 77.5946,
) -> pd.DataFrame:
    """Generate a reproducible, clearly-labelled synthetic Bengaluru ward dataset."""
    if num_wards <= 0:
        raise ValueError("num_wards must be positive.")

    rng = np.random.default_rng(seed)
    rows = int(math.ceil(math.sqrt(num_wards)))
    cols = int(math.ceil(num_wards / rows))

    lat_grid = np.linspace(-0.11, 0.11, rows)
    lon_grid = np.linspace(-0.12, 0.12, cols)
    offsets = [(float(la), float(lo)) for la in lat_grid for lo in lon_grid][:num_wards]

    records: list[dict[str, object]] = []
    for idx, (lat_off, lon_off) in enumerate(offsets, start=1):
        lat = round(center_lat + lat_off + float(rng.normal(0, 0.0012)), 6)
        lon = round(center_lon + lon_off + float(rng.normal(0, 0.0012)), 6)

        radial_km = _approx_meters(center_lat, center_lon, lat, lon) / 1000.0
        urban_core = float(np.clip(1.0 - radial_km / 16.5, 0.12, 1.0))

        dist_park_m = min(_approx_meters(lat, lon, p[0], p[1]) for p in BENGALURU_PARKS)
        dist_water_m = min(_approx_meters(lat, lon, w[0], w[1]) for w in BENGALURU_LAKES)
        cooling_proximity = float(np.exp(-dist_park_m / 2200.0) * 0.6 + np.exp(-dist_water_m / 2000.0) * 0.4)

        built_up_pct = float(np.clip(28.0 + 56.0 * urban_core - 12.0 * cooling_proximity + rng.normal(0, 6.5), 10.0, 96.0))
        tree_cover_pct = float(np.clip(44.0 - 0.34 * built_up_pct + 14.0 * cooling_proximity + rng.normal(0, 4.5), 4.0, 65.0))

        ndbi_mean = float(np.clip((built_up_pct - 45.0) / 110.0 + rng.normal(0, 0.04), -0.35, 0.65))
        ndvi_mean = float(np.clip((tree_cover_pct - 10.0) / 85.0 + rng.normal(0, 0.04), -0.15, 0.78))

        lst_day_mean_c = float(
            np.clip(
                31.2
                + 0.085 * built_up_pct
                - 0.075 * tree_cover_pct
                - 1.4 * cooling_proximity
                + rng.normal(0, 0.75),
                29.5,
                44.5,
            )
        )
        lst_day_max_c = float(np.clip(lst_day_mean_c + rng.uniform(1.6, 4.1), lst_day_mean_c + 0.5, 48.0))
        lst_night_mean_c = float(np.clip(lst_day_mean_c - rng.uniform(7.2, 10.5) + 1.8 * urban_core, 20.5, 31.5))

        air_temp_c = float(np.clip(lst_day_mean_c - rng.normal(1.2, 0.45), 28.0, 42.5))
        pop_density = float(np.clip(4500.0 + 19500.0 * urban_core + rng.normal(0, 2200.0), 1800.0, 38000.0))
        road_density = float(np.clip(6.5 + 16.0 * urban_core + rng.normal(0, 2.0), 3.0, 29.0))
        elderly_pct = float(np.clip(7.5 + 7.5 * (1.0 - 0.5 * urban_core) + rng.normal(0, 1.8), 4.0, 22.0))

        park_count = int(np.clip(rng.poisson(2.2 + 3.5 * cooling_proximity), 0, 14))
        hospital_count = int(np.clip(rng.poisson(1.5 + 4.5 * urban_core), 0, 16))
        area_km2 = round(float(np.clip(1.6 + 3.2 * (1.0 - urban_core) + rng.normal(0, 0.35), 0.7, 9.5)), 3)

        base_name = BENGALURU_LOCALITIES[(idx - 1) % len(BENGALURU_LOCALITIES)]
        ward_name = f"{base_name}" if idx <= len(BENGALURU_LOCALITIES) else f"{base_name} ({idx})"

        records.append(
            {
                "ward_id": f"BLR-{idx:03d}",
                "ward_name": ward_name,
                "zone": _assign_zone(lat_off, lon_off),
                "latitude": lat,
                "longitude": lon,
                "area_km2": area_km2,
                "geometry_wkt": _square_wkt(lat, lon),
                "lst_day_mean_c": round(lst_day_mean_c, 2),
                "lst_day_max_c": round(lst_day_max_c, 2),
                "lst_night_mean_c": round(lst_night_mean_c, 2),
                "ndvi_mean": round(ndvi_mean, 4),
                "ndbi_mean": round(ndbi_mean, 4),
                "built_up_pct": round(built_up_pct, 2),
                "tree_cover_pct": round(tree_cover_pct, 2),
                "population_density_per_km2": round(pop_density, 2),
                "road_density_km_per_km2": round(road_density, 2),
                "dist_nearest_park_m": round(float(dist_park_m), 1),
                "dist_nearest_water_m": round(float(dist_water_m), 1),
                "hospital_count": hospital_count,
                "park_count": park_count,
                "air_temp_c": round(air_temp_c, 2),
                "elderly_population_pct": round(elderly_pct, 2),
                "data_source": "Synthetic Fallback (Offline Bengaluru Model)",
                "source_breakdown": '{"all_layers": "synthetic_fallback"}',
                "is_synthetic": True,
            }
        )

    return pd.DataFrame(records)
