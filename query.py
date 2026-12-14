"""
Sample and feature filters shared by the query and plot endpoints.

A request body carries a SampleFilter ("which samples") and/or a FeatureFilter ("which
metabolites"). Masks and per-feature statistics are cached by the filter's JSON, so the
same selection is computed once.
"""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

import store


class Range(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min: Optional[float] = Field(None, description="Inclusive lower bound")
    max: Optional[float] = Field(None, description="Inclusive upper bound")


class SampleFilter(BaseModel):
    """Which samples to use. Conditions are combined with AND."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "where": {"ATTRIBUTE_Site_type": ["Coastal", "Open ocean"], "ATTRIBUTE_Temperature": {"min": 10, "max": 25}},
        "has_coordinates": True,
    }]})
    samples: Optional[list[str]] = Field(None, description="Only these sample names")
    where: dict[str, Union[Range, list[Union[str, float, int, bool, None]]]] = Field(
        default_factory=dict,
        description="Metadata column -> list of values to keep (null keeps missing values), "
                    "or {min, max} for a numeric range. See GET /datasets/{id}/columns.")
    has_coordinates: bool = Field(False, description="Only samples with latitude and longitude")

    def is_empty(self) -> bool:
        return not self.samples and not self.where and not self.has_coordinates


class FeatureFilter(BaseModel):
    """Which features (metabolites) to use. Conditions are combined with AND."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "annotated_only": True, "search": "acid", "mz": {"min": 100, "max": 500},
        "chemistry": {"compound_class": ["Lipid-like"]}, "min_detected": 5,
    }]})
    feature_ids: Optional[list[int]] = Field(None, description="Only these feature IDs")
    search: Optional[str] = Field(None, description="Case-insensitive substring of the annotation name")
    annotated_only: bool = Field(False, description="Only features with a library match")
    mz: Optional[Range] = None
    rt: Optional[Range] = None
    chemistry: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Chemistry column -> values to keep, e.g. compound_class, np_pathway, np_superclass, "
                    "np_class, classyfire_superclass, classyfire_class. Only features with a formula match.")
    min_detected: Optional[int] = Field(None, ge=1, description="Detected (peak area > 0) in at least this many of the selected samples")

    def is_empty(self) -> bool:
        return not (self.feature_ids or self.search or self.annotated_only or self.mz or self.rt
                    or self.chemistry or self.min_detected)


CHEMISTRY_FILTER_COLUMNS = ["compound_class", "np_pathway", "np_superclass", "np_class",
                            "classyfire_superclass", "classyfire_class", "formula_source"]


# ---------------------------------------------------------------------------
# Sample mask
# ---------------------------------------------------------------------------

def _key(f: Optional[BaseModel]) -> str:
    return f.model_dump_json(exclude_defaults=True) if f is not None else "{}"


def sample_mask(dataset_id: str, f: Optional[SampleFilter]) -> np.ndarray:
    return _sample_mask(dataset_id, _key(f)).copy()


@store.versioned(128)
def _sample_mask(dataset_id: str, key: str) -> np.ndarray:
    f = SampleFilter.model_validate_json(key)
    ab = store.abundance(dataset_id)
    mask = np.ones(len(ab.samples), dtype=bool)
    if f.samples is not None:
        wanted = set(f.samples)
        mask &= np.fromiter((s in wanted for s in ab.samples), dtype=bool, count=len(ab.samples))
    for column, cond in f.where.items():
        if isinstance(cond, Range):
            nums = store.column_number(dataset_id, column)
            m = ~np.isnan(nums)
            if cond.min is not None:
                m &= nums >= cond.min
            if cond.max is not None:
                m &= nums <= cond.max
        else:
            vals = store.column_text(dataset_id, column)
            wanted = {store.text(v) for v in cond}
            m = np.fromiter((v in wanted for v in vals), dtype=bool, count=len(vals))
        mask &= m
    if f.has_coordinates:
        md_cols = store.metadata_columns(dataset_id)
        if "latitude" not in md_cols or "longitude" not in md_cols:
            raise HTTPException(422, f"Dataset '{dataset_id}' has no latitude/longitude columns.")
        mask &= ~np.isnan(store.column_number(dataset_id, "latitude"))
        mask &= ~np.isnan(store.column_number(dataset_id, "longitude"))
    return mask


def require_samples(mask: np.ndarray, at_least: int = 1) -> None:
    if mask.sum() < at_least:
        raise HTTPException(422, f"The sample filter matches {int(mask.sum())} samples"
                                 + (f"; this needs at least {at_least}." if at_least > 1 else "."))


# ---------------------------------------------------------------------------
# Per-feature statistics over a sample selection
# ---------------------------------------------------------------------------

def feature_stats(dataset_id: str, sf: Optional[SampleFilter]) -> tuple[np.ndarray, np.ndarray, int]:
    """(total peak area, number of samples detected in) per matrix row, over the selected samples."""
    return _feature_stats(dataset_id, _key(sf))


@store.versioned(32)
def _feature_stats(dataset_id: str, key: str):
    mask = _sample_mask(dataset_id, key)
    A = store.abundance(dataset_id).matrix
    total = A @ mask.astype(np.float32)
    # detected: per row, how many stored (non-zero) entries fall in selected columns
    hits = np.concatenate([[0], np.cumsum(mask[A.indices], dtype=np.int64)])
    detected = hits[A.indptr[1:]] - hits[A.indptr[:-1]]
    return total.astype(float), detected.astype(np.int64), int(mask.sum())


# ---------------------------------------------------------------------------
# Feature mask
# ---------------------------------------------------------------------------

def feature_mask(dataset_id: str, ff: Optional[FeatureFilter], sf: Optional[SampleFilter] = None) -> np.ndarray:
    """Boolean per matrix row."""
    feats = store.features_by_row(dataset_id)
    n = len(feats)
    mask = np.ones(n, dtype=bool)
    if ff is None or ff.is_empty():
        return mask
    if ff.feature_ids is not None:
        mask &= feats["feature_id"].isin(ff.feature_ids).to_numpy()
    names = feats["name"] if "name" in feats.columns else pd.Series([None] * n)
    if ff.annotated_only:
        mask &= names.notna().to_numpy()
    if ff.search:
        mask &= names.fillna("").str.contains(ff.search, case=False, regex=False).to_numpy()
    for col, rng in (("mz", ff.mz), ("rt", ff.rt)):
        if rng is not None:
            v = pd.to_numeric(feats[col], errors="coerce").to_numpy(dtype=float)
            if rng.min is not None:
                mask &= v >= rng.min
            if rng.max is not None:
                mask &= v <= rng.max
    if ff.chemistry:
        chem = store.chemistry_by_row(dataset_id)
        for col, values in ff.chemistry.items():
            if col not in CHEMISTRY_FILTER_COLUMNS:
                raise HTTPException(422, f"Unknown chemistry column '{col}'. Use one of: {', '.join(CHEMISTRY_FILTER_COLUMNS)}")
            if col not in chem.columns:
                mask &= False
                continue
            mask &= chem[col].isin(values).to_numpy()
    if ff.min_detected:
        _, detected, _ = feature_stats(dataset_id, sf)
        mask &= detected >= ff.min_detected
    return mask


def chem_rows(dataset_id: str, ff: Optional[FeatureFilter], sf: Optional[SampleFilter]) -> np.ndarray:
    """Boolean per chemistry.json row: features with a formula that pass the feature filter."""
    chem = store.load(dataset_id, "chemistry")
    if ff is None or ff.is_empty():
        return np.ones(len(chem), dtype=bool)
    fm = feature_mask(dataset_id, ff, sf)
    keep = set(store.abundance(dataset_id).feature_ids[fm].tolist())
    return chem["feature_id"].isin(keep).to_numpy()
