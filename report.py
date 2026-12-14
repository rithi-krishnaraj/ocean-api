"""
The statistics dashboard's write-up of one analysis: figures, tables, a summary and caveats.

Every number comes from the stats.py result; the sentences are fixed text with those numbers
filled in. Figures are Plotly figures with the data already in them, so the dashboard only
draws them. Box plots use the server's own quartiles (NumPy), not Plotly's.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import stats

ALPHA = 0.05
SMALL_GROUP = 3        # groups with fewer samples than this get a caveat
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
          "#bcbd22", "#17becf", "#393b79", "#ad494a", "#637939", "#8c6d31", "#843c39", "#7b4173",
          "#3182bd", "#e6550d", "#31a354", "#756bb1", "#636363", "#6baed6", "#fd8d3c", "#74c476"]
CLASS_LABELS = {
    "superclass": "CANOPUS superclass", "class": "CANOPUS class", "subclass": "CANOPUS subclass",
    "npclassifier_superclass": "NPClassifier superclass", "npclassifier_class": "NPClassifier class",
    "npclassifier_pathway": "NPClassifier pathway",
}


def build(res: stats.Result) -> dict:
    """{"summary": [paragraphs], "figures": [{"title", "plotly"}], "tables": [{"title", "columns", "rows"}],
    "caveats": [sentences]} for one result."""
    make = {"boxplot": _boxplot, "pcoa": _pcoa, "vankrevelen": _vankrevelen, "nosc": _nosc}[res.test]
    report = make(res)
    report["caveats"] = [*res.warnings, *report["caveats"]]
    return report


# ---- Number formatting ------------------------------------------------------------

def num(v, digits: int = 3) -> str:
    """A number to `digits` significant digits: 1234.5 -> "1,235", 0.012345 -> "0.0123"."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    v = float(v)
    if v == 0:
        return "0"
    if abs(v) >= 1e6 or abs(v) < 1e-3:
        return f"{v:.{digits - 1}e}"
    decimals = max(0, digits - 1 - int(math.floor(math.log10(abs(v)))))
    return f"{v:,.{decimals}f}"


def pval(p) -> str:
    """A p-value to 3 significant digits, without trailing zeros: 0.001, 0.0254, 3.66e-24."""
    if p is None:
        return "n/a"
    text = num(p)
    return text.rstrip("0").rstrip(".") if "." in text and "e" not in text else text


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "n/a"


def plural(n: int, word: str, words: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else (words or word + 's')}"


def color(i: int) -> str:
    return COLORS[i % len(COLORS)]


def rows_of(df: pd.DataFrame) -> list[list]:
    return df.astype(object).where(df.notna(), None).values.tolist()


def box_traces(name: str, i: int, box: dict, values, labels, hover: str) -> list[dict]:
    """A box drawn from the server's quartiles and whisker ends, and each value as a point."""
    c = color(i)
    return [
        {"type": "box", "name": name, "x": [name], "q1": [box["q1"]], "median": [box["median"]],
         "q3": [box["q3"]], "lowerfence": [box["lowerfence"]], "upperfence": [box["upperfence"]],
         "mean": [box["mean"]], "boxpoints": False, "marker": {"color": c}, "line": {"color": c},
         "legendgroup": name, "hoverinfo": "y"},
        {"type": "box", "name": name, "x": [name] * len(values), "y": list(map(float, values)),
         "text": list(map(str, labels)), "boxpoints": "all", "jitter": 0.4, "pointpos": 0,
         "fillcolor": "rgba(0,0,0,0)", "line": {"color": "rgba(0,0,0,0)"},
         "marker": {"color": c, "size": 5, "opacity": 0.6}, "hoveron": "points",
         "hovertemplate": hover, "legendgroup": name, "showlegend": False},
    ]


# ---- Metabolite box plot ----------------------------------------------------------

def _boxplot(res: stats.Result) -> dict:
    s, values, box = res.summary, res.tables["values"], res.tables["box_stats"]
    name = s["annotation"] or s["metabolite"]
    details = [f"feature {s['row_id']}"]
    if s["row_mz"] is not None:
        details.append(f"m/z {s['row_mz']:.4f}")
    if s["row_retention_time"] is not None:
        details.append(f"RT {num(s['row_retention_time'])}")
    summary = [
        f"Intensity of {name} ({', '.join(details)}) in {plural(s['n_samples'], 'sample')}, "
        f"grouped by {s['group_by']} into {plural(s['n_groups'], 'group')}. It was detected "
        f"(intensity above 0) in {s['n_detected']:,} of the {s['n_samples']:,} samples "
        f"({percent(s['n_detected'], s['n_samples'])}).",
    ]
    if len(box) >= 2:
        top, low = box.loc[box["median"].idxmax()], box.loc[box["median"].idxmin()]
        if top["median"] == low["median"]:
            summary.append(f"Every group has the same median intensity ({num(top['median'])}).")
        else:
            summary.append(f"The highest median intensity is in {top['group']} ({num(top['median'])}, "
                           f"n = {top['n']}), and the lowest in {low['group']} ({num(low['median'])}, n = {low['n']}).")

    caveats = []
    if s["test"] is None:
        summary.append(f"No test was run: {s['note']}")
    elif s["note"] == "All values are identical.":
        summary.append(f"All values are identical, so the {s['test']} test can't find a difference "
                       "(statistic 0, p = 1).")
    else:
        tested = s["groups_tested"] or []
        letter = "U" if s["test"] == "Mann-Whitney U" else "H"
        test_name = "Mann-Whitney U test (two-sided)" if letter == "U" else "Kruskal-Wallis test"
        line = (f"{test_name} across {plural(s['n_groups_tested'], 'group')}: {letter} = {num(s['statistic'])}, "
                f"p = {pval(s['p_value'])}; {s['effect_size_name']} = {num(s['effect_size'])}")
        if letter == "U":
            line += (f" (from -1 to 1; positive means {tested[0]} tends to be higher than {tested[1]}, "
                     "negative the reverse).")
        else:
            line += " (from 0 to 1: the share of the variation in ranks explained by the groups)."
        summary.append(line)
        if s["p_value"] < ALPHA:
            summary.append(f"At the {ALPHA} level the intensity differs between the groups."
                           + (" The test says at least one group differs, not which one; no pairwise tests were run."
                              if letter == "H" else ""))
        else:
            summary.append(f"At the {ALPHA} level the test found no difference between the groups. "
                           "That is not evidence that the groups are the same.")
        small = box.loc[(box["n"] >= 2) & (box["n"] < SMALL_GROUP), "group"].tolist()
        if small:
            caveats.append(f"Groups with fewer than {SMALL_GROUP} samples give the test little power: {', '.join(map(str, small))}.")
    if s["n_samples"] and s["n_detected"] / s["n_samples"] < 0.5:
        caveats.append(f"The feature was not detected in {s['n_samples'] - s['n_detected']:,} of the samples. "
                       "They count as 0, so the test mostly compares how often it was detected.")
    caveats.append("This is one test on one feature. If the feature was picked after looking at many, "
                   "the p-value is not corrected for multiple testing.")
    caveats.append("A missing value and a zero both count as 0 (not detected). Peak areas are not "
                   "concentrations, and batch effects can affect them.")
    caveats.append("These are associations between the feature and the groups, not causes.")

    traces = []
    for i, row in enumerate(box.to_dict("records")):
        part = values[values["group"] == row["group"]]
        traces += box_traces(str(row["group"]), i, row, part["intensity"], part["sample_id"],
                             "%{text}<br>intensity %{y}<extra></extra>")
    figure = {"data": traces, "layout": {
        "title": {"text": f"{name} by {s['group_by']}"}, "boxmode": "overlay", "showlegend": False,
        "xaxis": {"title": {"text": s["group_by"]}, "type": "category"},
        "yaxis": {"title": {"text": "Intensity (peak area)"}, "rangemode": "tozero"}}}
    columns = ["group", "n", "n_detected", "mean", "median", "q1", "q3", "min", "max"]
    return {"summary": summary, "figures": [{"title": "Intensity by group", "plotly": figure}],
            "tables": [{"title": "Intensity by group", "columns": columns, "rows": rows_of(box[columns])}],
            "caveats": caveats}


# ---- PCoA with PERMANOVA ----------------------------------------------------------

def _pcoa(res: stats.Result) -> dict:
    s, coords, variance = res.summary, res.tables["coordinates"], res.tables["variance"]
    x, y, by, perm = s["x_axis"], s["y_axis"], s["color_by"], s["permanova"]
    summary = [
        f"PCoA of {plural(s['n_samples'], 'sample')} using {s['distance_metric']} distances between their "
        f"feature intensities. {x} explains {num(s['x_percent_explained'])}% of the variation and "
        f"{y} {num(s['y_percent_explained'])}%, so the plot shows "
        f"{num(s['x_percent_explained'] + s['y_percent_explained'])}% of it.",
    ]
    caveats = []
    if perm:
        smallest_p = 1 / (perm["permutations"] + 1)
        summary.append(
            f"PERMANOVA by {by} ({plural(perm['n_groups'], 'group')}, {plural(perm['n_samples'], 'sample')}, "
            f"{perm['permutations']:,} permutations): pseudo-F = {num(perm['pseudo_F'])}, "
            f"R² = {num(perm['R2'])}, p = {pval(perm['p_value'])}. The groups account for "
            f"{num(100 * perm['R2'])}% of the variation in the distances.")
        if perm["p_value"] < ALPHA:
            summary.append(f"At the {ALPHA} level the samples' composition differs between the {by} groups.")
        else:
            summary.append(f"At the {ALPHA} level PERMANOVA found no difference between the {by} groups. "
                           "That is not evidence that they are the same.")
        if perm["p_value"] <= smallest_p:
            caveats.append(f"p = {pval(smallest_p)} is the smallest p-value {perm['permutations']:,} permutations "
                           "can give; the true p-value may be smaller.")
        caveats.append("PERMANOVA is also sensitive to groups that differ in spread, not only in their centre; "
                       "a test of dispersion (PERMDISP) was not run.")
        sizes = coords.loc[coords[by] != "N/A", by].value_counts()
        small = sizes[sizes < SMALL_GROUP].index.tolist()
        if small:
            caveats.append(f"Groups with fewer than {SMALL_GROUP} samples: {', '.join(map(str, small))}.")
    if s["distance_metric"] == "braycurtis":
        caveats.append("Bray-Curtis on raw peak areas is dominated by the most intense features.")
    caveats.append("The result depends on the distance metric. The plot shows two axes only, so distances "
                   "between points there are approximate.")
    caveats.append("These are associations between composition and the groups, not causes.")

    order = res.groups.get(by, sorted(coords[by].unique()))
    traces = []
    for i, g in enumerate(order):
        part = coords[coords[by] == g]
        if part.empty:
            continue
        traces.append({"type": "scattergl", "mode": "markers", "name": str(g), "x": part[x].tolist(),
                       "y": part[y].tolist(), "text": part["sample_id"].tolist(),
                       "marker": {"color": color(i), "size": 8, "opacity": 0.8},
                       "hovertemplate": "%{text}<br>" + f"{x} %{{x:.4f}}<br>{y} %{{y:.4f}}<extra>{g}</extra>"})
    scatter = {"data": traces, "layout": {
        "title": {"text": f"PCoA ({s['distance_metric']}), coloured by {by}"},
        "xaxis": {"title": {"text": f"{x} ({num(s['x_percent_explained'])}%)"}, "zeroline": False},
        "yaxis": {"title": {"text": f"{y} ({num(s['y_percent_explained'])}%)"}, "zeroline": False},
        "legend": {"title": {"text": by}}}}
    bars = {"data": [{"type": "bar", "x": variance["axis"].tolist(), "y": variance["percent_explained"].tolist(),
                      "marker": {"color": COLORS[0]}, "hovertemplate": "%{x}: %{y:.2f}%<extra></extra>"}],
            "layout": {"title": {"text": "Variation explained per axis"},
                       "yaxis": {"title": {"text": "% of variation"}}, "height": 320}}
    tables = [{"title": "Variation explained", "columns": ["axis", "percent_explained"], "rows": rows_of(variance)}]
    if perm:
        tables.insert(0, {"title": "PERMANOVA", "columns": ["metric", "value"], "rows": rows_of(res.tables["permanova"])})
    return {"summary": summary, "figures": [{"title": "PCoA", "plotly": scatter}, {"title": "Variation explained", "plotly": bars}],
            "tables": tables, "caveats": caveats}


# ---- Van Krevelen and NOSC --------------------------------------------------------

def _formula_summary(s: dict) -> str:
    text = (f"{plural(s['annotated_features'], 'feature')} of {s['total_features']:,} have a molecular formula from a "
            f"library match; the {s['top_features']:,} most intense of them are used, ranked by mean intensity over "
            f"{plural(s['n_bio_samples'] or 0, 'sample')}")
    if s["n_blank_samples"]:
        text += f" (leaving out {plural(s['n_blank_samples'], 'blank, control or QC sample')})"
    return text + f". {plural(s['n_points'], 'feature')} match the class selection and search."


def _formula_caveats(s: dict) -> list[str]:
    caveats = [f"Only features with a molecular formula are included ({s['annotated_features']:,} of "
               f"{s['total_features']:,}). Formulas come from annotations, not confirmed identifications.",
               "Isomers share one formula, so they fall on the same point.",
               "Mean intensity is a peak area, not a concentration: compounds ionize with different efficiency."]
    if s["msbuddy_included"]:
        caveats.append("MSBuddy formulas are predicted from m/z alone and are less certain than library matches.")
    if s["n_blank_samples"]:
        caveats.append("Blank, control and QC samples are found by those words (and 'solvent', 'media') "
                       "in any metadata value.")
    return caveats


def _class_counts(res: stats.Result, by: str) -> dict:
    counts = res.tables["class_counts"]
    return {"title": f"Features per {CLASS_LABELS[by]}", "columns": [by, "n_features"], "rows": rows_of(counts)}


def _sources(res: stats.Result) -> dict:
    return {"title": "Where the formulas come from", "columns": ["source", "n_features"],
            "rows": rows_of(res.tables["formula_sources"])}


def _point_trace(part: pd.DataFrame, name: str, i: int, x, y, size, values: str) -> dict:
    names = part["compound_name"].where(part["compound_name"] != "", part["metabolite"])
    return {"type": "scattergl", "mode": "markers", "name": name, "x": x.tolist(), "y": y.tolist(),
            "customdata": list(zip(names, part["metabolite"], part["formula"])),
            "marker": {"color": color(i), "size": size, "opacity": 0.8,
                       "line": {"color": "rgba(255,255,255,0.4)", "width": 0.5}},
            "hovertemplate": "<b>%{customdata[0]}</b><br>ID: %{customdata[1]}<br>Formula: %{customdata[2]}<br>"
                             + values + "<extra>" + name + "</extra>"}


def _vankrevelen(res: stats.Result) -> dict:
    s, points = res.summary, res.tables["points"]
    by = s["color_by"]
    summary = [_formula_summary(s)]
    if len(points):
        summary.append(f"Median H/C is {num(points['h_c'].median())} and median O/C is {num(points['o_c'].median())} "
                       f"(H/C from {num(points['h_c'].min())} to {num(points['h_c'].max())}, "
                       f"O/C from {num(points['o_c'].min())} to {num(points['o_c'].max())}).")
        top = res.tables["class_counts"].head(3)
        summary.append(f"Largest {CLASS_LABELS[by]} groups: "
                       + ", ".join(f"{r['class']} ({r['n_points']:,})" for r in top.to_dict("records")) + ".")
    counts = res.tables["class_counts"]
    traces = []
    for i, cls in enumerate(counts["class"]):
        part = points[points[by] == cls]
        traces.append(_point_trace(part, str(cls), i, part["o_c"], part["h_c"], part["marker_size"].tolist(),
                                   "O/C %{x:.3f} | H/C %{y:.3f}"))
    figure = {"data": traces, "layout": {
        "title": {"text": f"Van Krevelen plot ({res.dataset})"}, "hovermode": "closest",
        "xaxis": {"title": {"text": "Oxygen-to-carbon ratio (O/C)"}, "range": [-0.05, 1.25]},
        "yaxis": {"title": {"text": "Hydrogen-to-carbon ratio (H/C)"}, "range": [0.1, 2.5]},
        "legend": {"title": {"text": CLASS_LABELS[by]}}}}
    bars = {"data": [{"type": "bar", "orientation": "h", "y": counts["class"].tolist(), "x": counts["n_points"].tolist(),
                      "marker": {"color": COLORS[0]}, "hovertemplate": "%{y}: %{x}<extra></extra>"}],
            "layout": {"title": {"text": f"Features per {CLASS_LABELS[by]}"}, "xaxis": {"title": {"text": "Features"}},
                       "yaxis": {"autorange": "reversed", "automargin": True},
                       "height": max(320, 22 * len(counts) + 120)}}
    caveats = _formula_caveats(s) + ["The regions of a Van Krevelen diagram overlap, so a formula alone doesn't "
                                     "tell a compound's class.",
                                     "Point size grows with the feature's mean intensity (log scale)."]
    return {"summary": summary, "figures": [{"title": "Van Krevelen", "plotly": figure},
                                            {"title": "Features per class", "plotly": bars}],
            "tables": [_class_counts(res, by), _sources(res)], "caveats": caveats}


def _nosc(res: stats.Result) -> dict:
    s, points, by_class = res.summary, res.tables["points"], res.tables["nosc_by_class"]
    by = s["color_by"]
    summary = [_formula_summary(s),
               "NOSC is the nominal oxidation state of carbon, from -4 (most reduced) to +4 (most oxidised): "
               "NOSC = 4 - (4C + H - 3N - 2O + 5P - 2S) / C, for neutral molecules."]
    caveats = _formula_caveats(s)
    if len(points):
        summary.append(f"Median NOSC is {num(s['median_nosc'])} (from {num(points['nosc'].min())} "
                       f"to {num(points['nosc'].max())}).")
        enough = by_class[by_class["n_points"] >= SMALL_GROUP]
        if len(enough) >= 2:
            hi, lo = enough.iloc[0], enough.iloc[-1]
            summary.append(f"Of the {CLASS_LABELS[by]} groups with at least {SMALL_GROUP} features, {hi['class']} has the "
                           f"highest median NOSC ({num(hi['median_nosc'])}, n = {hi['n_points']}) and {lo['class']} the "
                           f"lowest ({num(lo['median_nosc'])}, n = {lo['n_points']}).")
        if (by_class["n_points"] < SMALL_GROUP).any():
            caveats.append(f"Groups with fewer than {SMALL_GROUP} features have unreliable medians.")
    traces = []
    for i, cls in enumerate(res.tables["class_counts"]["class"]):
        part = points[points[by] == cls]
        traces.append(_point_trace(part, str(cls), i, part["nosc"], part["intensity"], 8,
                                   "NOSC %{x:.3f}<br>Mean intensity %{y:.2e}"))
    figure = {"data": traces, "layout": {
        "title": {"text": f"Carbon oxidation state ({res.dataset})"}, "hovermode": "closest",
        "xaxis": {"title": {"text": "Carbon oxidation state (NOSC)"}, "range": [-4, 4]},
        "yaxis": {"title": {"text": "Mean intensity (log scale)"}, "type": "log"},
        "shapes": [{"type": "line", "x0": 0, "x1": 0, "yref": "paper", "y0": 0, "y1": 1,
                    "line": {"color": "grey", "dash": "dot"}}],
        "legend": {"title": {"text": CLASS_LABELS[by]}}}}
    counts, edges = np.histogram(points["nosc"].to_numpy(dtype=float), bins=np.arange(-4, 4.25, 0.25))
    histogram = {"data": [{"type": "bar", "x": ((edges[:-1] + edges[1:]) / 2).tolist(), "y": counts.tolist(),
                           "width": 0.25, "marker": {"color": "#696880"},
                           "customdata": [[float(a), float(b)] for a, b in zip(edges[:-1], edges[1:])],
                           "hovertemplate": "NOSC %{customdata[0]} to %{customdata[1]}: %{y}<extra></extra>"}],
                 "layout": {"title": {"text": "NOSC distribution"}, "bargap": 0.05, "height": 320,
                            "xaxis": {"title": {"text": "NOSC"}, "range": [-4, 4]},
                            "yaxis": {"title": {"text": "Number of features"}}}}
    caveats.append("NOSC ignores halogens and other elements, and assumes the molecule is neutral.")
    table = {"title": f"NOSC per {CLASS_LABELS[by]}", "columns": ["class", "n_points", "median_nosc", "q1_nosc", "q3_nosc"],
             "rows": rows_of(by_class)}
    return {"summary": summary, "figures": [{"title": "NOSC", "plotly": figure},
                                            {"title": "NOSC distribution", "plotly": histogram}],
            "tables": [table, _sources(res)], "caveats": caveats}
