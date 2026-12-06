"""Ward dataset loading (Parquet/CSV), validation, and Bengaluru fallback generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pandas as pd

from config import CITY_DEFAULTS, DEFAULT_WARDS_PARQUET
from data.schema import Columns, validate_raw_schema
from src.data_loader.bengaluru_builder import BengaluruSourcePaths, build_bengaluru_ward_dataset

DEFAULT_DATA_PATH = DEFAULT_WARDS_PARQUET


@dataclass(frozen=True)
class DatasetMetadata:
    """Provenance and summary metadata for a loaded ward dataset."""

    origin: str  # "parquet" | "csv" | "generated_synthetic" | "uploaded_csv"
    path: str | None
    row_count: int
    contains_synthetic: bool


def _contains_synthetic(df: pd.DataFrame) -> bool:
    if "is_synthetic" in df.columns:
        return bool(df["is_synthetic"].astype(bool).any())
    if Columns.DATA_SOURCE not in df.columns:
        return True
    return bool(df[Columns.DATA_SOURCE].astype(str).str.lower().str.contains("synthetic|simulated").any())


def load_ward_parquet(path: Path | str = DEFAULT_WARDS_PARQUET) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load and normalize ``data/processed/wards.parquet`` for downstream UHI modules."""
    pq_path = Path(path)
    if not pq_path.exists():
        raise FileNotFoundError(f"Ward Parquet file not found at {pq_path}")

    raw_df = pd.read_parquet(pq_path, engine="pyarrow")
    contains_syn = _contains_synthetic(raw_df)
    validated = validate_raw_schema(raw_df)
    meta = DatasetMetadata(
        origin="parquet",
        path=str(pq_path),
        row_count=len(validated),
        contains_synthetic=contains_syn,
    )
    return validated, meta


def load_ward_csv(path: Path | str) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load and validate an existing ward CSV file."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Ward dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    validated = validate_raw_schema(raw_df)
    meta = DatasetMetadata(
        origin="csv",
        path=str(csv_path),
        row_count=len(validated),
        contains_synthetic=_contains_synthetic(validated),
    )
    return validated, meta


def load_uploaded_ward_data(
    file_obj: IO[bytes] | IO[str],
    filename: str = "uploaded.csv",
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load and validate a user-uploaded ward CSV."""
    raw_df = pd.read_csv(file_obj)
    validated = validate_raw_schema(raw_df)
    meta = DatasetMetadata(
        origin="uploaded_csv",
        path=filename,
        row_count=len(validated),
        contains_synthetic=_contains_synthetic(validated),
    )
    return validated, meta


def load_or_generate_ward_data(
    path: Path | str = DEFAULT_DATA_PATH,
    num_wards: int = CITY_DEFAULTS.default_num_wards,
    seed: int = CITY_DEFAULTS.default_seed,
    persist: bool = True,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load ward data from Parquet/CSV, or build Bengaluru synthetic fallback if missing."""
    target_path = Path(path)
    if target_path.exists():
        if target_path.suffix.lower() == ".parquet":
            return load_ward_parquet(target_path)
        return load_ward_csv(target_path)

    paths = BengaluruSourcePaths(output_parquet=target_path)
    raw_df, _ = build_bengaluru_ward_dataset(
        paths=paths,
        num_wards=num_wards,
        seed=seed,
        save=persist and target_path.suffix.lower() == ".parquet",
    )
    validated = validate_raw_schema(raw_df)
    if persist and target_path.suffix.lower() != ".parquet":
        target_path.parent.mkdir(parents=True, exist_ok=True)
        validated.to_csv(target_path, index=False)
    meta = DatasetMetadata(
        origin="generated_synthetic",
        path=str(target_path) if persist else None,
        row_count=len(validated),
        contains_synthetic=_contains_synthetic(raw_df),
    )
    return validated, meta
