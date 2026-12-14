"""
Ocean Metabolome API: marine metabolomics data from GNPS2, as an API with no web page.

- Reading is public: datasets, samples, features, and the data behind each plot (map,
  metabolite box plot, Van Krevelen, carbon oxidation state, PCoA), filtered by sample
  metadata and by metabolite. Clients (scripts, notebooks, AI agents, any front end)
  draw their own plots.
- Changing data needs a GNPS2 account on this API's user list (see auth.py): uploaders
  add datasets from a GNPS2 task ID or from uploaded files; admins also manage users.

Run:   uvicorn app:app --reload --port 8001
Docs:  http://localhost:8001/docs   (interactive)
Spec:  http://localhost:8001/openapi.json   (what an AI agent reads to learn the API)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from typing import Literal, Optional

import numpy as np
import pandas as pd
import yaml
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field

import analysis
import auth
import jobs
import store
from auth import User, require_uploader
from importer import DATA_DIR, WORKFLOW_FILES
from query import (CHEMISTRY_FILTER_COLUMNS, FeatureFilter, SampleFilter, _key, chem_rows, feature_mask,
                   feature_stats, require_samples, sample_mask)

DATASETS_YAML = DATA_DIR.parent / "datasets.yaml"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "2048"))
DATASET_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

app = FastAPI(
    title="Ocean Metabolome API",
    version="0.3.0",
    description=(
        "Marine metabolomics data from GNPS2 (FBMN / Everything Bagel). Each dataset has features "
        "(m/z, RT, annotation name), samples (metadata incl. latitude/longitude) and an abundance "
        "matrix (feature x sample peak areas).\n\n"
        "**Reading** is public. `GET /datasets/{id}/columns` lists the metadata columns and their values; "
        "use them in the `samples` filter of the `POST .../query` and `POST .../plots/...` endpoints, "
        "which return the data behind a map, box plot, Van Krevelen diagram, carbon oxidation plot or PCoA "
        "for exactly the samples and metabolites asked for. Clients draw their own plots.\n\n"
        "**Uploading** needs a GNPS2 account on this API's user list: `POST /auth/login` with the GNPS2 "
        "username and password, then send `Authorization: Bearer <token>`. Imports run in the background; "
        "poll `GET /jobs/{job_id}`."
    ),
)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(auth.router)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

@app.get("/", tags=["info"])
def hello():
    """What this API is, where its docs are, and which datasets are loaded."""
    return {"message": "Ocean Metabolome API: marine metabolomics data from GNPS2.",
            "docs": "/docs", "openapi": "/openapi.json",
            "datasets": [d["dataset_id"] for d in store.all_infos()]}


@app.get("/datasets", tags=["datasets"])
def list_datasets():
    """All imported datasets, with feature/sample counts."""
    return store.all_infos()


@app.get("/datasets/{dataset_id}", tags=["datasets"])
def get_dataset(dataset_id: str):
    """Summary of one dataset."""
    return store.info(dataset_id)


@app.get("/datasets/{dataset_id}/columns", tags=["datasets"])
def get_columns(dataset_id: str, max_values: int = Query(500, ge=1, le=10000)):
    """What you can filter on. `samples`: each metadata column, numeric (min/max, use a
    `{min, max}` range) or categorical (values with sample counts, use a list).
    `features`: values of the chemistry columns usable in a FeatureFilter's `chemistry`."""
    cols = []
    for c in store.metadata_columns(dataset_id):
        vals = pd.Series(store.column_text(dataset_id, c))
        present = vals.dropna()
        entry = {"column": c, "n_missing": int(vals.isna().sum())}
        if store.is_numeric(present):
            nums = pd.to_numeric(present, errors="coerce").dropna()
            entry.update(type="numeric", min=float(nums.min()), max=float(nums.max()), n_distinct=int(nums.nunique()))
        else:
            counts = present.value_counts()
            entry.update(type="categorical", n_distinct=len(counts),
                         values=[{"value": k, "n_samples": int(v)} for k, v in counts.head(max_values).items()])
        cols.append(entry)
    chem = store.load(dataset_id, "chemistry")
    feature_values = {c: [{"value": k, "n_features": int(v)} for k, v in chem[c].value_counts().head(max_values).items()]
                      for c in CHEMISTRY_FILTER_COLUMNS if c in chem.columns}
    feats = store.load(dataset_id, "features")
    return {"dataset_id": dataset_id, "n_samples": len(store.abundance(dataset_id).samples), "samples": cols,
            "features": {"mz": {"min": float(feats["mz"].min()), "max": float(feats["mz"].max())},
                         "rt": {"min": float(feats["rt"].min()), "max": float(feats["rt"].max())},
                         "chemistry": feature_values}}


@app.get("/datasets/{dataset_id}/samples", tags=["samples"])
def get_samples(dataset_id: str):
    """Sample metadata (one row per sample), including latitude/longitude when present."""
    return store.records(store.load(dataset_id, "metadata"))


class SampleQuery(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter)
    columns: Optional[list[str]] = Field(None, description="Metadata columns to return (default: all)")
    count_by: Optional[str] = Field(None, description="Also count the selected samples per value of this column")
    limit: int = Field(10000, ge=0, le=100000)
    offset: int = Field(0, ge=0)


@app.post("/datasets/{dataset_id}/samples/query", tags=["samples"])
def query_samples(dataset_id: str, body: SampleQuery):
    """Samples matching a filter, with their metadata."""
    ab = store.abundance(dataset_id)
    mask = sample_mask(dataset_id, body.samples)
    chosen = [s for s, m in zip(ab.samples, mask) if m]
    md = store.load(dataset_id, "metadata").drop_duplicates("sample").set_index("sample")
    if body.columns:
        for c in body.columns:
            store.column_text(dataset_id, c)  # 422 on unknown columns
        md = md[body.columns]
    rows = md.reindex(chosen[body.offset: body.offset + body.limit]).reset_index()
    out = {"dataset_id": dataset_id, "n_samples": len(chosen), "offset": body.offset, "samples": store.records(rows)}
    if body.count_by:
        vals = pd.Series(store.column_text(dataset_id, body.count_by)[mask])
        out["counts"] = [{"value": k, "n_samples": int(v)} for k, v in vals.value_counts(dropna=False).items()]
        out["counts"] = [{**c, "value": None if pd.isna(c["value"]) else c["value"]} for c in out["counts"]]
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

@app.get("/datasets/{dataset_id}/features", tags=["features"])
def get_features(
    dataset_id: str,
    annotated_only: bool = False,
    search: Optional[str] = Query(None, description="Case-insensitive substring of the annotation name"),
    sort: Literal["feature_id", "total_abundance", "mean_abundance"] = Query(
        "feature_id", description="Abundance sorts are highest first"),
    limit: int = Query(100, le=10000),
    offset: int = 0,
):
    """Features (row ID, m/z, RT, annotation name), plus total and mean abundance across all
    samples. For sample filters and more feature filters use POST /datasets/{id}/features/query."""
    df = store.load(dataset_id, "features")
    if sort != "feature_id":
        df = df.sort_values(sort, ascending=False)
    if annotated_only:
        df = df[df["name"].notna()]
    if search:
        df = df[df["name"].fillna("").str.contains(search, case=False, regex=False)]
    return {"total": len(df), "offset": offset, "features": store.records(df.iloc[offset: offset + limit])}


class FeatureQuery(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter, description="Abundance stats are over these samples")
    features: FeatureFilter = Field(default_factory=FeatureFilter)
    sort: Literal["feature_id", "mz", "rt", "total_abundance", "mean_abundance", "n_detected"] = "total_abundance"
    descending: bool = True
    include_chemistry: bool = Field(False, description="Add formula, O/C, H/C, NOSC and compound classes")
    limit: int = Field(100, ge=0, le=10000)
    offset: int = Field(0, ge=0)


@app.post("/datasets/{dataset_id}/features/query", tags=["features"])
def query_features(dataset_id: str, body: FeatureQuery):
    """Features matching a filter, with total/mean abundance and the number of samples each is
    detected in, computed over the selected samples. Sorted and paged."""
    feats = store.features_by_row(dataset_id)
    total, detected, n_sel = feature_stats(dataset_id, body.samples)
    fm = feature_mask(dataset_id, body.features, body.samples)
    df = feats.loc[fm, [c for c in ("feature_id", "name", "mz", "rt") if c in feats.columns]].copy()
    df["total_abundance"] = total[fm]
    df["mean_abundance"] = total[fm] / n_sel if n_sel else np.nan
    df["n_detected"] = detected[fm]
    df = df.sort_values(body.sort, ascending=not body.descending, kind="stable")
    page = df.iloc[body.offset: body.offset + body.limit]
    if body.include_chemistry:
        chem = store.load(dataset_id, "chemistry").drop_duplicates("feature_id")
        extra = [c for c in chem.columns if c not in page.columns or c == "feature_id"]
        extra = [c for c in extra if c != "total_abundance"]
        page = page.merge(chem[extra], on="feature_id", how="left")
    return {"dataset_id": dataset_id, "n_samples": n_sel, "total": len(df), "offset": body.offset,
            "features": store.records(page)}


@app.get("/datasets/{dataset_id}/annotations", tags=["features"])
def get_annotations(dataset_id: str):
    """Best library match per feature (name, score, adduct, SMILES...)."""
    return store.records(store.load(dataset_id, "annotations"))


def _feature_meta(dataset_id: str, feature_id: int) -> dict:
    f = store.load(dataset_id, "features").drop_duplicates("feature_id").set_index("feature_id")
    if feature_id not in f.index:
        raise HTTPException(404, f"Feature {feature_id} not in dataset '{dataset_id}'.")
    row = f.loc[feature_id]
    name = row.get("name")
    return {"feature_id": feature_id, "name": None if pd.isna(name) else name,
            "mz": float(row["mz"]), "rt": float(row["rt"])}


@app.get("/datasets/{dataset_id}/features/{feature_id}/abundance", tags=["features"])
def get_feature_abundance(dataset_id: str, feature_id: int):
    """Abundance of one feature in every sample, joined with that sample's metadata (incl. lat/lon)."""
    meta = _feature_meta(dataset_id, feature_id)
    samples = store.abundance(dataset_id).samples
    values = store.read_abundance(dataset_id, [feature_id])[feature_id]
    row = pd.DataFrame({"sample": samples, "abundance": values})
    md = store.load(dataset_id, "metadata")
    if "sample" in md.columns:
        row = row.merge(md.drop_duplicates("sample"), on="sample", how="left")
    return {**meta, "samples": store.records(row)}


@app.get("/datasets/{dataset_id}/abundance", tags=["features"])
def get_abundance_matrix(
    dataset_id: str,
    feature_ids: str = Query(..., description="Comma-separated feature IDs, e.g. 1,2,3"),
):
    """Abundance matrix for selected features (rows) x all samples (columns)."""
    try:
        ids = [int(x) for x in feature_ids.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(422, "feature_ids must be comma-separated integers, e.g. 1,2,3")
    if len(ids) > 1000:
        raise HTTPException(422, "At most 1000 feature_ids per request.")
    rows = store.read_abundance(dataset_id, ids)
    found = [i for i in ids if i in rows]
    return {"features": found, "samples": store.abundance(dataset_id).samples, "data": [rows[i] for i in found]}


# ---------------------------------------------------------------------------
# Plot data. Each POST /plots/... endpoint takes a sample filter (and where it makes
# sense a feature filter) and returns the data behind one kind of plot. The GET
# endpoints are the older, simpler forms of the same thing.
# ---------------------------------------------------------------------------

def _values_per_sample(dataset_id: str, feature_id: Optional[int], ff: Optional[FeatureFilter],
                       sf: Optional[SampleFilter]) -> tuple[np.ndarray, np.ndarray, dict]:
    """(summed peak area, number of selected features detected) per sample (abundance order)."""
    ab = store.abundance(dataset_id)
    if feature_id is not None:
        meta = _feature_meta(dataset_id, feature_id)
        v = ab.matrix[ab.row[feature_id]].toarray().ravel().astype(float)
        return v, (v > 0).astype(int), {**meta, "n_features": 1}
    fm = feature_mask(dataset_id, ff, sf)
    if not fm.any():
        raise HTTPException(422, "The feature filter matches no features.")
    sub = ab.matrix[np.flatnonzero(fm)]
    n = len(ab.samples)
    sums = np.bincount(sub.indices, weights=sub.data, minlength=n).astype(float)
    det = np.bincount(sub.indices, minlength=n)
    return sums, det, {"n_features": int(fm.sum())}


class MapRequest(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter)
    feature_id: Optional[int] = Field(None, description="Value = this feature's peak area")
    features: Optional[FeatureFilter] = Field(None, description="Value = summed peak area of these features")
    color_by: Optional[str] = Field(None, description="Metadata column returned with each point")
    include_columns: list[str] = Field(default_factory=list, description="More metadata columns per point")


@app.post("/datasets/{dataset_id}/plots/map", tags=["plots"])
def plot_map(dataset_id: str, body: MapRequest):
    """Points for a map: every selected sample with coordinates, with `value` (peak area of
    `feature_id`, or summed over the `features` filter; null if neither is given) and
    `n_detected` (how many of those features it contains)."""
    sf = body.samples.model_copy(update={"has_coordinates": True})
    mask = sample_mask(dataset_id, sf)
    ab = store.abundance(dataset_id)
    out = {"dataset_id": dataset_id, "n_samples": int(mask.sum()), "color_by": body.color_by}
    df = pd.DataFrame({"sample": np.array(ab.samples, dtype=object)[mask],
                       "latitude": store.column_number(dataset_id, "latitude")[mask],
                       "longitude": store.column_number(dataset_id, "longitude")[mask]})
    if body.feature_id is not None or body.features is not None:
        v, det, meta = _values_per_sample(dataset_id, body.feature_id, body.features, body.samples)
        df["value"], df["n_detected"] = v[mask], det[mask]
        out.update(meta)
    for c in ([body.color_by] if body.color_by else []) + body.include_columns:
        df[c] = store.column_text(dataset_id, c)[mask]
    if body.color_by:
        out["color_by_numeric"] = store.is_numeric(df[body.color_by])
        if out["color_by_numeric"]:
            df[body.color_by] = pd.to_numeric(df[body.color_by], errors="coerce")
    out["points"] = store.records(df)
    return out


def _boxplot(dataset_id: str, values: np.ndarray, mask: np.ndarray, group_by: str, max_groups: int,
             include_values: bool, meta: dict) -> dict:
    ab = store.abundance(dataset_id)
    labels = store.column_text(dataset_id, group_by)
    df = pd.DataFrame({"sample": ab.samples, "value": values, "group": labels})[mask].dropna(subset=["group"])
    groups = {k: g for k, g in df.groupby("group")}
    names = sorted(groups, key=lambda k: -len(groups[k]))
    shown = names[:max_groups]
    return {
        "dataset_id": dataset_id, **meta, "group_by": group_by, "n_samples": int(mask.sum()),
        "n_groups": len(names), "groups_shown": len(shown),
        "n_samples_missing_group": int(mask.sum()) - len(df),
        "groups": [
            {"group": k, **analysis.box_stats(groups[k]["value"]),
             **({"values": groups[k]["value"].tolist(), "samples": groups[k]["sample"].tolist()} if include_values else {})}
            for k in shown
        ],
        "test": analysis.compare_groups({k: groups[k]["value"].to_numpy() for k in shown}),
    }


@app.get("/datasets/{dataset_id}/features/{feature_id}/boxplot", tags=["plots"])
def feature_boxplot(
    dataset_id: str,
    feature_id: int,
    group_by: str = Query(..., description="Metadata column whose values form the boxes"),
    max_groups: int = Query(30, ge=2, le=200, description="Largest groups kept; the test uses the same groups"),
    include_values: bool = Query(True, description="Include each sample's value (for drawing points)"),
):
    """Metabolite box plot over all samples (POST /plots/boxplot adds filters)."""
    v, _, meta = _values_per_sample(dataset_id, feature_id, None, None)
    return _boxplot(dataset_id, v, sample_mask(dataset_id, None), group_by, max_groups, include_values, meta)


class BoxplotRequest(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter)
    feature_id: Optional[int] = Field(None, description="One feature (or give `features`)")
    features: Optional[FeatureFilter] = Field(None, description="Sum of these features' peak areas per sample")
    group_by: str = Field(..., description="Metadata column whose values form the boxes")
    max_groups: int = Field(30, ge=2, le=200)
    include_values: bool = True


@app.post("/datasets/{dataset_id}/plots/boxplot", tags=["plots"])
def plot_boxplot(dataset_id: str, body: BoxplotRequest):
    """Metabolite box plot: peak area of one feature (or the sum over a feature filter) per
    group of a metadata column, over the selected samples, with quartiles per group and a
    Kruskal-Wallis test (Mann-Whitney U for two groups)."""
    if (body.feature_id is None) == (body.features is None):
        raise HTTPException(422, "Give exactly one of `feature_id` or `features`.")
    mask = sample_mask(dataset_id, body.samples)
    require_samples(mask)
    v, _, meta = _values_per_sample(dataset_id, body.feature_id, body.features, body.samples)
    return _boxplot(dataset_id, v, mask, body.group_by, body.max_groups, body.include_values, meta)


def _van_krevelen(dataset_id: str, sf: Optional[SampleFilter], ff: Optional[FeatureFilter], meta: dict) -> dict:
    chem = store.load(dataset_id, "chemistry").copy()
    cm = chem_rows(dataset_id, ff, sf)
    if sf is None or sf.is_empty():
        chem["abundance"] = chem["total_abundance"]
        n_samples = len(store.abundance(dataset_id).samples)
    else:
        mask = sample_mask(dataset_id, sf)
        require_samples(mask)
        A = store.chem_abundance(dataset_id)[:, mask]
        chem["abundance"] = A.sum(axis=1).astype(float)
        chem["n_samples_detected"] = (A > 0).sum(axis=1)
        cm &= chem["abundance"].to_numpy() > 0
        n_samples = int(mask.sum())
    chem = chem[cm].drop(columns=["total_abundance"])
    return {
        "dataset_id": dataset_id, **meta, "n_samples": n_samples,
        "n_features": len(chem), "x": "o_c", "y": "h_c", "regions": analysis.VK_REGIONS,
        "class_counts": {k: int(v) for k, v in chem["compound_class"].value_counts().items()},
        "features": store.records(chem),
    }


@app.get("/datasets/{dataset_id}/van-krevelen", tags=["plots"])
def van_krevelen(
    dataset_id: str,
    group_by: Optional[str] = Query(None, description="Metadata column to restrict samples by (with `group`)"),
    group: Optional[str] = Query(None, description="Value of `group_by`: only features detected in these samples"),
):
    """Van Krevelen data: O/C and H/C of every annotated feature with a molecular formula,
    with NOSC, compound class (regions in `regions`) and NPClassifier / ClassyFire classes.
    `abundance` is the total peak area (in the chosen samples, if any)."""
    if group_by and group is None:
        raise HTTPException(422, "Give `group` (a value of the group_by column) together with `group_by`.")
    sf = SampleFilter(where={group_by: [group]}) if group_by else None
    return _van_krevelen(dataset_id, sf, None, {"group_by": group_by, "group": group})


class VanKrevelenRequest(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter)
    features: FeatureFilter = Field(default_factory=FeatureFilter)


@app.post("/datasets/{dataset_id}/plots/van-krevelen", tags=["plots"])
def plot_van_krevelen(dataset_id: str, body: VanKrevelenRequest):
    """Van Krevelen data for the selected samples (features detected there, with their
    abundance there) and metabolites."""
    return _van_krevelen(dataset_id, body.samples, body.features, {})


def _carbon_oxidation(dataset_id: str, sf: Optional[SampleFilter], ff: Optional[FeatureFilter],
                      group_by: Optional[str], max_groups: int) -> dict:
    chem = store.load(dataset_id, "chemistry")
    ab = store.abundance(dataset_id)
    mask = sample_mask(dataset_id, sf)
    require_samples(mask)
    sc = store.load(dataset_id, "sample_chemistry").drop_duplicates("sample").set_index("sample").reindex(ab.samples)
    if ff is not None and not ff.is_empty():
        cm = chem_rows(dataset_id, ff, sf)
        A = store.chem_abundance(dataset_id)[cm].astype(np.float64)
        totals = A.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in ("nosc", "o_c", "h_c"):
                sc[f"{k}_weighted"] = np.where(totals > 0, (chem.loc[cm, k].to_numpy()[:, None] * A).sum(axis=0) / totals, np.nan)
        sc["n_formula_features"] = (A > 0).sum(axis=0)
        chem = chem[cm]
    sc = sc.reset_index().rename(columns={"index": "sample"})[mask]
    out = {
        "dataset_id": dataset_id, "formula": "NOSC = 4 - (4C + H - 3N - 2O + 5P - 2S) / C",
        "n_samples": int(mask.sum()),
        "features": store.records(chem[["feature_id", "name", "formula", "mz", "nosc", "compound_class", "total_abundance"]]),
    }
    if group_by:
        sc[group_by] = store.column_text(dataset_id, group_by)[mask]
        valid = sc.dropna(subset=["nosc_weighted", group_by])
        groups = {k: v["nosc_weighted"].to_numpy() for k, v in valid.groupby(group_by)}
        names = sorted(groups, key=lambda k: -len(groups[k]))
        shown = names[:max_groups]
        out.update({
            "group_by": group_by, "n_groups": len(names), "groups_shown": len(shown),
            "groups": [{"group": k, **analysis.box_stats(groups[k], count_detected=False), "values": groups[k].tolist()} for k in shown],
            "test": analysis.compare_groups({k: groups[k] for k in shown}),
            "n_samples_missing_group": int(sc[group_by].isna().sum()),
        })
    out["samples"] = store.records(sc)
    return out


@app.get("/datasets/{dataset_id}/carbon-oxidation", tags=["plots"])
def carbon_oxidation(
    dataset_id: str,
    group_by: Optional[str] = Query(None, description="Metadata column to compare sample NOSC across"),
    max_groups: int = Query(30, ge=2, le=200),
):
    """Nominal oxidation state of carbon (NOSC = 4 - (4C + H - 3N - 2O + 5P - 2S) / C).

    - `features`: NOSC per annotated feature with a formula.
    - `samples`: per sample, the abundance-weighted mean NOSC (and O/C, H/C) over those features.
    - with `group_by`: box-plot statistics of the per-sample NOSC in each group, plus a
      Kruskal-Wallis test (Mann-Whitney U for two groups)."""
    return _carbon_oxidation(dataset_id, None, None, group_by, max_groups)


class CarbonOxidationRequest(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter)
    features: FeatureFilter = Field(default_factory=FeatureFilter, description="Per-sample NOSC is weighted over these features")
    group_by: Optional[str] = None
    max_groups: int = Field(30, ge=2, le=200)


@app.post("/datasets/{dataset_id}/plots/carbon-oxidation", tags=["plots"])
def plot_carbon_oxidation(dataset_id: str, body: CarbonOxidationRequest):
    """Carbon oxidation state for the selected samples, with per-sample NOSC weighted over
    the selected metabolites."""
    return _carbon_oxidation(dataset_id, body.samples, body.features, body.group_by, body.max_groups)


@store.versioned(32)
def _pcoa_subset(dataset_id: str, key: str) -> dict:
    base = store.pcoa_base(dataset_id)
    sf = SampleFilter.model_validate_json(key)
    if sf.is_empty():
        return {"samples": base["samples"], "coords": np.asarray(base["coords"]),
                "proportion_explained": base["proportion_explained"], "index": np.arange(len(base["samples"]))}
    ab = store.abundance(dataset_id)
    mask = sample_mask(dataset_id, sf)
    idx = np.array([i for i, s in enumerate(base["samples"]) if mask[ab.sample_pos[s]]], dtype=np.int64)
    if len(idx) < 3:
        raise HTTPException(422, f"Only {len(idx)} of the selected samples are in the PCoA; it needs at least 3.")
    D = store.distance(dataset_id)[np.ix_(idx, idx)]
    coords, explained = analysis.pcoa(D, dims=10)
    return {"samples": [base["samples"][i] for i in idx], "coords": coords,
            "proportion_explained": [float(x) for x in explained], "index": idx}


@store.versioned(32)
def _permanova_cached(dataset_id: str, key: str, group_by: str, permutations: int) -> dict:
    sub = _pcoa_subset(dataset_id, key)
    groups = store.sample_values(dataset_id, group_by, sub["samples"])
    ok = groups.notna().to_numpy()
    g = groups[ok]
    counts = g.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        return {"test": "PERMANOVA", "skipped": f"needs 2+ groups of {group_by} with 2+ samples each "
                f"(found {len(counts)} groups, smallest has {int(counts.min()) if len(counts) else 0})"}
    idx = sub["index"][ok]
    res = analysis.permanova(store.distance(dataset_id)[np.ix_(idx, idx)], g.to_numpy(), permutations=permutations)
    res["group_by"] = group_by
    return res


def _pcoa(dataset_id: str, sf: Optional[SampleFilter], color_by: Optional[str], dims: int,
          permutations: int, meta: dict) -> dict:
    key = _key(sf)
    sub = _pcoa_subset(dataset_id, key)
    base = store.pcoa_base(dataset_id)
    axes = [f"PC{i + 1}" for i in range(min(dims, sub["coords"].shape[1]))]
    rows = pd.DataFrame(np.asarray(sub["coords"])[:, :len(axes)], columns=axes)
    rows.insert(0, "sample", sub["samples"])
    out = {
        "dataset_id": dataset_id, "metric": base["metric"], "normalization": base["normalization"], **meta,
        "n_samples": len(rows),
        "axes": [{"axis": a, "proportion_explained": sub["proportion_explained"][i]} for i, a in enumerate(axes)],
        "proportion_explained": sub["proportion_explained"],
        "color_by": color_by, "permanova": None,
    }
    if color_by:
        vals = store.sample_values(dataset_id, color_by, sub["samples"])
        rows[color_by] = vals.to_numpy()
        out["color_by_numeric"] = store.is_numeric(vals)
        if out["color_by_numeric"]:
            rows[color_by] = pd.to_numeric(rows[color_by], errors="coerce")
            out["permanova"] = {"test": "PERMANOVA", "skipped": f"{color_by} is numeric; PERMANOVA compares groups"}
        elif permutations:
            out["permanova"] = _permanova_cached(dataset_id, key, color_by, permutations)
    out["samples"] = store.records(rows)
    return out


@app.get("/datasets/{dataset_id}/pcoa", tags=["plots"])
def pcoa_endpoint(
    dataset_id: str,
    color_by: Optional[str] = Query(None, description="Metadata column to return with each sample (and test with PERMANOVA)"),
    filter_by: Optional[str] = Query(None, description="Metadata column to subset samples by; the PCoA is recomputed on the subset"),
    filter_value: Optional[list[str]] = Query(None, description="Values of `filter_by` to keep (repeat the parameter for several)"),
    dims: int = Query(3, ge=2, le=10, description="Number of axes returned"),
    permutations: int = Query(999, ge=0, le=9999, description="PERMANOVA permutations; 0 skips the test"),
):
    """PCoA of samples on Bray-Curtis dissimilarity (relative abundance, all features),
    computed at import; recomputed on a subset when filtered. With a categorical
    `color_by`, a PERMANOVA tests whether its groups differ."""
    if bool(filter_by) != bool(filter_value):
        raise HTTPException(422, "Give `filter_by` and `filter_value` together.")
    fv = sorted(filter_value) if filter_value else []
    sf = SampleFilter(where={filter_by: fv}) if filter_by else None
    return _pcoa(dataset_id, sf, color_by, dims, permutations, {"filter_by": filter_by, "filter_value": fv or None})


class PcoaRequest(BaseModel):
    samples: SampleFilter = Field(default_factory=SampleFilter, description="PCoA is recomputed on these samples")
    color_by: Optional[str] = None
    dims: int = Field(3, ge=2, le=10)
    permutations: int = Field(999, ge=0, le=9999, description="PERMANOVA permutations; 0 skips the test")


@app.post("/datasets/{dataset_id}/plots/pcoa", tags=["plots"])
def plot_pcoa(dataset_id: str, body: PcoaRequest):
    """PCoA (Bray-Curtis) of the selected samples, colored by a metadata column, with PERMANOVA."""
    return _pcoa(dataset_id, body.samples, body.color_by, body.dims, body.permutations, {})


# ---------------------------------------------------------------------------
# Adding, editing and removing datasets (signed in)
# ---------------------------------------------------------------------------

def _yaml_ids() -> set[str]:
    try:
        entries = yaml.safe_load(DATASETS_YAML.read_text()) or []
        return {str(e.get("dataset_id", "")).strip() for e in entries if isinstance(e, dict)}
    except (OSError, yaml.YAMLError):
        return set()


def _existing_info(dataset_id: str) -> Optional[dict]:
    p = DATA_DIR / dataset_id / "info.json"
    return json.loads(p.read_text()) if p.exists() else None


def _check_can_write(dataset_id: str, user: User, replace: bool) -> None:
    """May this user create (or, with replace, overwrite) this dataset ID?"""
    if not DATASET_ID_RE.fullmatch(dataset_id):
        raise HTTPException(422, "dataset_id: 1-64 letters, digits, _ or -")
    if dataset_id in _yaml_ids():
        raise HTTPException(409, f"'{dataset_id}' is managed in datasets.yaml on the server; choose another dataset_id.")
    existing = _existing_info(dataset_id)
    if existing and not replace:
        raise HTTPException(409, f"Dataset '{dataset_id}' already exists. Send replace=true to overwrite it.")
    if existing and not user.is_admin and existing.get("uploaded_by") != user.username:
        raise HTTPException(403, f"Only admins or {existing.get('uploaded_by') or 'its uploader'} can replace '{dataset_id}'.")
    if jobs.busy(dataset_id):
        raise HTTPException(409, f"An import of '{dataset_id}' is already queued or running.")


def _submit(kind: str, dataset_id: str, params: dict, user: User, job_id: Optional[str] = None) -> dict:
    try:
        return jobs.submit(kind, dataset_id, params, user.username, job_id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None


class ImportRequest(BaseModel):
    dataset_id: str = Field(..., description="Name used in the API URLs (letters, digits, _ and -)")
    task_id: str = Field(..., description="GNPS2 task ID")
    workflow: Literal["fbmn", "eb"] = Field(..., description="fbmn (Feature-Based Molecular Networking) or eb (Everything Bagel)")
    description: Optional[str] = None
    replace: bool = Field(False, description="Overwrite an existing dataset with this ID")


@app.post("/datasets/import", tags=["upload"], status_code=202)
def import_gnps2_task(body: ImportRequest, user: User = Depends(require_uploader)):
    """Import a GNPS2 task in the background. Returns a job; poll GET /jobs/{job_id}.
    Large Everything Bagel tasks take a few minutes."""
    _check_can_write(body.dataset_id, user, body.replace)
    if not re.fullmatch(r"[A-Za-z0-9]{8,64}", body.task_id.strip()):
        raise HTTPException(422, "task_id doesn't look like a GNPS2 task ID.")
    extra = {"uploaded_by": user.username, **({"description": body.description} if body.description else {})}
    return _submit("gnps2_task", body.dataset_id,
                   {"task_id": body.task_id.strip(), "workflow": body.workflow, "extra": extra}, user)


_TABLE_SUFFIXES = (".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz")


def _save_upload(f: UploadFile, folder, name: str) -> str:
    fname = (f.filename or "").lower()
    suffix = next((s for s in sorted(_TABLE_SUFFIXES, key=len, reverse=True) if fname.endswith(s)), None)
    if suffix is None:
        raise HTTPException(422, f"{name}: expected a .csv, .tsv or .txt file (optionally .gz), got '{f.filename}'.")
    dest = folder / f"{name}{suffix}"
    limit, written = MAX_UPLOAD_MB * 1024 * 1024, 0
    with open(dest, "wb") as out:
        while chunk := f.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise HTTPException(413, f"{name} is larger than {MAX_UPLOAD_MB} MB.")
            out.write(chunk)
    if written == 0:
        raise HTTPException(422, f"{name} is empty.")
    return str(dest)


@app.post("/datasets/upload", tags=["upload"], status_code=202)
def upload_files(
    dataset_id: str = Form(..., description="Name used in the API URLs (letters, digits, _ and -)"),
    feature_table: UploadFile = File(..., description="MZmine / FBMN quantification table: 'row ID', 'row m/z', "
                                                       "'row retention time' and '<sample> Peak area' columns"),
    metadata: Optional[UploadFile] = File(None, description="Sample metadata with a 'filename' column matching the sample names"),
    annotations: Optional[UploadFile] = File(None, description="GNPS library matches ('#Scan#', 'Compound_Name', ... "
                                                               "as in FBMN, or Everything Bagel's columns)"),
    description: Optional[str] = Form(None),
    replace: bool = Form(False, description="Overwrite an existing dataset with this ID"),
    user: User = Depends(require_uploader),
):
    """Import a dataset from uploaded tables (CSV if the name ends in .csv, else tab-separated;
    .gz accepted). Runs in the background; poll GET /jobs/{job_id}."""
    _check_can_write(dataset_id, user, replace)
    job_id, folder = jobs.new_upload_dir()
    try:
        files = {"feature_table": _save_upload(feature_table, folder, "feature_table")}
        if metadata is not None and metadata.filename:
            files["metadata"] = _save_upload(metadata, folder, "metadata")
        if annotations is not None and annotations.filename:
            files["annotations"] = _save_upload(annotations, folder, "annotations")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    extra = {"uploaded_by": user.username, **({"description": description} if description else {})}
    try:
        return _submit("upload", dataset_id, {"files": files, "upload_dir": str(folder), "extra": extra}, user, job_id)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def _check_can_change(dataset_id: str, user: User) -> dict:
    existing = _existing_info(dataset_id) if DATASET_ID_RE.fullmatch(dataset_id) else None
    if existing is None:
        raise HTTPException(404, f"Dataset '{dataset_id}' not found.")
    if dataset_id in _yaml_ids():
        raise HTTPException(409, f"'{dataset_id}' is managed in datasets.yaml on the server; change it there.")
    if not user.is_admin and existing.get("uploaded_by") != user.username:
        raise HTTPException(403, f"Only admins or {existing.get('uploaded_by') or 'its uploader'} can change '{dataset_id}'.")
    if jobs.busy(dataset_id):
        raise HTTPException(409, f"An import of '{dataset_id}' is queued or running.")
    return existing


class DatasetPatch(BaseModel):
    description: Optional[str] = None


@app.patch("/datasets/{dataset_id}", tags=["upload"])
def edit_dataset(dataset_id: str, body: DatasetPatch, user: User = Depends(require_uploader)):
    """Change a dataset's description (uploader of the dataset, or an admin)."""
    info = _check_can_change(dataset_id, user)
    if body.description is not None:
        info["description"] = body.description
    info["edited_by"], info["edited_at"] = user.username, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p = DATA_DIR / dataset_id / "info.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(p)
    return info


@app.delete("/datasets/{dataset_id}", tags=["upload"])
def delete_dataset(dataset_id: str, user: User = Depends(require_uploader)):
    """Delete a dataset (uploader of the dataset, or an admin). Can't be undone."""
    _check_can_change(dataset_id, user)
    gone = DATA_DIR / f".deleted-{dataset_id}-{int(time.time())}"
    (DATA_DIR / dataset_id).rename(gone)
    shutil.rmtree(gone, ignore_errors=True)
    return {"deleted": dataset_id}


@app.get("/jobs", tags=["upload"])
def list_jobs(user: User = Depends(require_uploader)):
    """Recent imports (admins see everyone's; uploaders see their own). Forgotten on restart."""
    return [j for j in jobs.all_jobs() if user.is_admin or j["submitted_by"] == user.username]


@app.get("/jobs/{job_id}", tags=["upload"])
def get_job(job_id: str, user: User = Depends(require_uploader)):
    """Status of an import: queued, running (with the current step), done (with the dataset
    summary) or failed (with the error)."""
    job = jobs.get(job_id)
    if job is None or (not user.is_admin and job["submitted_by"] != user.username):
        raise HTTPException(404, "No such job (job records are forgotten when the server restarts).")
    return job
