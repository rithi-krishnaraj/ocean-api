# How the statistics dashboard calculates its results

The Ocean Metabolome Portal's statistics panel offers four analyses. Every number is calculated on the server in `stats.py`.
`report.py` then builds the figures, tables, summary and caveats the dashboard shows: the
summary is fixed sentences with the calculated numbers filled in, and the figures already
hold their data. No AI is involved.

    POST /api/stats/<test>                   the result: summary, tables, groups, warnings
    POST /api/stats/<test>?with_report=true  also `report`: figures, tables, summary, caveats

The dashboard runs each analysis as a job instead, so it can show a progress bar:

    POST   /api/stats/<test>/jobs?with_report=true   start it; returns {"job", "state", "progress"}
    GET    /api/stats/jobs/<job>                     `state` (running, done, failed, stopped),
                                                     `progress` {step, fraction, seconds_left, elapsed};
                                                     when done, `result` (as above); when failed, `error`
    DELETE /api/stats/jobs/<job>                     stop it

`progress.py` keeps a job's progress. Each analysis lists its steps with the seconds each is
expected to take (from the speeds measured in `stats.py`), then reports how far each step has
got. The time left starts from those expected times and moves to the speed actually reached
as the job runs. Results are the same as without a job: the Bray-Curtis sums, the other
distances and the PERMANOVA permutations are calculated in parts, in the same order.
A job nobody has asked about for a minute is stopped; a finished one is kept for 10 minutes.

Keep this file in step with `stats.py`.

## The result

```json
{
  "test": "boxplot | pcoa | vankrevelen | nosc",
  "dataset": "Ocean_Publication",
  "params": { "...": "as sent, with defaults filled in" },
  "summary": { "...": "the analysis' single-value results" },
  "warnings": ["..."],
  "groups": { "<column>": ["value", "..."] },
  "tables": { "<name>": { "columns": ["..."], "row_count": 398, "rows": [["..."]] } },
  "report": { "summary": ["..."], "figures": ["..."], "tables": ["..."], "caveats": ["..."] }
}
```

`report` is only there with `?with_report=true`.

Each table has every row; numbers are not rounded.

About samples: a dataset's samples are the metadata rows whose `filename` matches a column
in its feature table. A feature's intensity in a sample is its peak area in that sample.
**A missing value and a zero both count as 0, meaning "not detected".**

---

## Metabolite box plot

Compares one feature's intensity across groups of samples, with one box for each value of a
metadata column.

### Parameters (called "Metabolite Boxplots" in the old panel)

| Parameter | Default | Meaning |
|---|---|---|
| `dataset` | — | The dataset |
| `metabolite` | — (required) | The feature (the `metabolite` field from `/api/metabolites` or `/api/metabolites/search`) |
| `group_by` | — (required) | The metadata column to group by, one box per value. Samples with no value go into a group called `N/A`. |
| `groups` | all | Which values of `group_by` to keep (`""` means samples with no value) |
| `samples` | all | Which sample filenames to keep |

### What the API computes

For each group it reports the number of samples (n), how many of them have the feature
(`n_detected`, intensity above 0), and the mean, minimum and maximum.

It also reports the quartiles ($Q_1$, median, $Q_3$), using NumPy's default linear
interpolation. With the values sorted as $x_{(1)} \le \dots \le x_{(n)}$, the $q$-quantile
sits at position $h = (n-1)q + 1$, between $x_{(\lfloor h \rfloor)}$ and
$x_{(\lceil h \rceil)}$.

The whisker ends follow Tukey's rule, with $IQR = Q_3 - Q_1$:
- `lowerfence` is the smallest value that is at least $Q_1 - 1.5\,IQR$.
- `upperfence` is the largest value that is at most $Q_3 + 1.5\,IQR$.

Then it runs a rank test across the groups that have at least 2 samples. There must be at
least 2 such groups. (The old panel only drew the plot and didn't run a test.)

- **With 2 groups: Mann-Whitney U**, two-sided (SciPy). The groups are sorted by name. If
  $R_1$ is the sum of the first group's ranks when all values are ranked together, then
  $U_1 = R_1 - n_1(n_1+1)/2$.
- **With 3 or more groups: Kruskal-Wallis H** (SciPy). With $N$ values in total, $R_g$ the
  rank sum of group $g$, and $t$ the size of each set of tied values:

  $$H = \frac{\dfrac{12}{N(N+1)}\sum_g \dfrac{R_g^2}{n_g} - 3(N+1)}{1 - \dfrac{\sum_t (t^3 - t)}{N^3 - N}}, \qquad p \text{ from } \chi^2_{k-1}$$

- If all the values are the same, the statistic is 0 and $p = 1$.
- Effect size: for Mann-Whitney the rank-biserial correlation $r = 2U_1/(n_1 n_2) - 1$, from
  −1 to 1 (positive when the first group tends to be higher); for Kruskal-Wallis
  $\varepsilon^2 = H/(N-1)$, from 0 to 1 (Tomczak and Tomczak 2014).

### Result

| Table | Columns |
|---|---|
| `values` | `sample_id`, `group`, `intensity` |
| `box_stats` | `group`, `n`, `n_detected`, `mean`, `median`, `q1`, `q3`, `lowerfence`, `upperfence`, `min`, `max` |

`summary`: `metabolite`, `row_id`, `annotation`, `row_mz`, `row_retention_time`, `group_by`,
`n_samples`, `n_groups`, `n_detected`, `test`, `statistic`, `p_value`, `effect_size_name`,
`effect_size`, `n_groups_tested`, `groups_tested`, `note`. `groups`: `{"group": [...]}`.


---

## PCoA with PERMANOVA

Tests whether the overall metabolite profiles of samples differ between groups.

### Parameters (called "PCoA" in the old panel)

| Parameter | Default | Meaning |
|---|---|---|
| `dataset` | — | The dataset |
| `distance_metric` | `braycurtis` | One of `braycurtis`, `canberra`, `chebyshev`, `cityblock`, `correlation`, `cosine`, `euclidean`, `hamming`, `jaccard`, `matching`, `minkowski`, `seuclidean`, `sqeuclidean` (SciPy's names) |
| `attribute` | the first metadata column, alphabetically | The "Attribute for filtering". Samples with no value for it are left out. It also sets the marker symbol. |
| `categories` | all | Which values of `attribute` to keep |
| `samples` | all | Which sample filenames to keep |
| `color_by` | same as `attribute` | Sets the colors, and the groups that PERMANOVA compares |
| `x_axis`, `y_axis` | `PC1`, `PC2` | Which axes to plot (`PC1` to `PC10`) |

### What the API computes

It works on the raw peak areas of the chosen samples (sorted by name), with missing values
counted as 0.

The Bray-Curtis distance between samples $a$ and $b$ is
$BC_{ab} = \dfrac{\sum_k |x_{ak} - x_{bk}|}{\sum_k (x_{ak} + x_{bk})}$. It is computed as
$1 - 2\sum_k \min(x_{ak}, x_{bk}) / (T_a + T_b)$, where $T$ is each sample's total. The
other metrics use SciPy's `pdist` on the features found in at least one chosen sample.
Jaccard, Hamming and Matching only look at whether each value is above zero.

Classical PCoA of the $n \times n$ distance matrix $D$:

$$A = -\tfrac12\, D \circ D, \quad G = JAJ, \quad J = I - \tfrac1n \mathbf{1}\mathbf{1}^\top, \quad G = \sum_i \lambda_i v_i v_i^\top$$

$$\text{coordinate on } PC_i = v_i \sqrt{\max(\lambda_i, 0)}, \qquad \text{percent explained}_i = 100\,\frac{\lambda_i}{\operatorname{tr}(G)}$$

It keeps up to 10 axes. Distances that aren't Euclidean (Bray-Curtis is one) produce some
negative eigenvalues, so the percentages of all the axes can add up to more than 100%.

PERMANOVA (Anderson 2001) uses the analysed samples that have a `color_by` value: $N$
samples in $k$ groups, with $n_g$ samples in group $g$. It only runs if there are at least 2
groups and every group has at least 2 samples.

$$SS_T = \frac1N \sum_{i<j} d_{ij}^2, \quad SS_W = \sum_g \frac{1}{n_g} \sum_{i<j \in g} d_{ij}^2, \quad F = \frac{(SS_T - SS_W)/(k-1)}{SS_W/(N-k)}, \quad R^2 = 1 - \frac{SS_W}{SS_T}$$

The p-value is $p = (1 + \#\{F^\pi \ge F\}) / (1 + 999)$, from 999 random shuffles of the
group labels (with a fixed seed). This means the smallest p-value it can give is 0.001.

### Result

| Table | Columns |
|---|---|
| `coordinates` | `sample_id`, `PC1` to `PCk`, the `color_by` column, and the `attribute` column (if it's different). Empty values are `N/A`. |
| `variance` | `axis`, `percent_explained` |
| `permanova` | `metric`, `value`: method name, test statistic name, sample size, number of groups, test statistic, p-value, number of permutations, R2 (empty if PERMANOVA didn't run) |

`summary`: `n_samples`, `distance_metric`, `attribute`, `color_by`, `x_axis`, `y_axis`,
`x_percent_explained`, `y_percent_explained`, and `permanova` (`pseudo_F`, `p_value`, `R2`,
`permutations`, `n_samples`, `n_groups`, or null). `groups`: the values of `color_by` and
`attribute`.


---

## Van Krevelen diagram

Shows the elemental makeup of a dataset's most intense annotated features.

### Parameters (called "Van Krevelen" in the old panel)

| Parameter | Default | Meaning |
|---|---|---|
| `dataset` | — | The dataset |
| `show_msbuddy` | `false` | Include formulas from MSBuddy. These are guessed from m/z alone, so they are the least reliable. |
| `color_by` | `superclass` | `superclass`, `class`, `subclass` (from CANOPUS), or `npclassifier_superclass`, `npclassifier_class`, `npclassifier_pathway` |
| `filter_by` | `superclass` | The class column to filter by (same choices) |
| `categories` | all | Which values of `filter_by` to keep |
| `search` | `""` | Text to look for in the feature ID, formula, compound name, or CANOPUS superclass, class or subclass |

### What the API computes

1. **Each feature's molecular formula.** It uses the first annotation row that has a
   formula, looking in this order:
   - the formula part of its InChI (also read when it is in quotes or lacks the `InChI=`
     prefix). This comes first because it is the structure's own formula; library formula
     columns have some mistakes (for example `CH4` for a C24 compound),
   - the annotation table's formula column (`molecular_formula`),
   - its SMILES, but only if RDKit is installed (see `summary.rdkit_available`).

   Rows predicted by MSBuddy (`SpectrumID` starting with `MSB_`, or a name starting with
   `MSBuddy:`) are only used if `show_msbuddy` is on. If a formula has dots in it (a salt or
   hydrate), only the part with the most carbon counts. Formulas with no carbon are dropped.
2. **The mean intensity** of each feature across the biological samples. Samples are left
   out of the mean if any of their metadata contains `blank`, `control`, `qc`, `solvent` or
   `media` (in any column, ignoring case).
3. Of the features that have a formula, it keeps **the 1,000 with the highest mean
   intensity**, and then applies the class filter and the search.
4. It computes $O/C = n_O/n_C$ and $H/C = n_H/n_C$.
5. `marker_size` is $\min(18, \max(5, 1.5 \log_{10} \bar{x}))$ when the mean intensity
   $\bar{x}$ is above 0, and 6 otherwise (the same as the old plot).
6. Features with no class are labeled `Unclassified`.

### Result

| Table | Columns |
|---|---|
| `points` | `metabolite`, `row_id`, `formula`, `formula_source`, `compound_name`, `intensity` (mean), `o_c`, `h_c`, `marker_size`, `superclass`, `class`, `subclass`, `npclassifier_superclass`, `npclassifier_class`, `npclassifier_pathway` |
| `class_counts` | `class` (from `color_by`), `n_points` (largest first) |
| `formula_sources` | `source` (`formula column`, `inchi`, `smiles`, `msbuddy`), `n_features` (counted over every feature that has a formula) |

`summary`: `total_features`, `annotated_features` (features with a formula), `top_features`
(at most 1,000), `n_points` (after the filter and search), `n_color_groups`, `color_by`,
`filter_by`, `msbuddy_included`, `n_bio_samples`, `n_blank_samples`, `rdkit_available`.
`groups`: the values of `color_by` and `filter_by` among the plotted points.


---

## Carbon oxidation state (NOSC)

Shows how oxidized the carbon in the same features is, against their intensity.

### Parameters (called "Carbon Ox State" in the old panel)

The same as the Van Krevelen diagram: `dataset`, `show_msbuddy`, `color_by`, `filter_by`,
`categories` and `search`. It uses the same features (Van Krevelen, steps 1 to 3 and 6).

### What the API computes

The nominal oxidation state of carbon (LaRowe and Van Cappellen 2011) for a neutral
molecule $C_cH_hN_nO_oP_pS_s$:

$$NOSC = 4 - \frac{4c + h - 3n - 2o + 5p - 2s}{c}$$

This treats H as +1, N as −3, O as −2, P as +5 and S as −2. Other elements (halogens,
metals) are ignored, and the charge is assumed to be 0. NOSC ranges from −4 (CH₄) to +4
(CO₂).

(The old portal's README gave $(2O + 3N + 2S - 5P - H + \text{halogens})/C$. That is the
same formula with an extra halogen term, which its code never actually used.)

For each class of `color_by`, it reports the number of points and the median and quartiles
of NOSC (using NumPy's linear interpolation).

### Result

| Table | Columns |
|---|---|
| `points` | `metabolite`, `row_id`, `formula`, `formula_source`, `compound_name`, `intensity` (mean), `nosc`, and the six class columns |
| `class_counts` | `class`, `n_points` |
| `nosc_by_class` | `class`, `n_points`, `median_nosc`, `q1_nosc`, `q3_nosc` (highest median first) |
| `formula_sources` | `source`, `n_features` |

`summary`: the same as the Van Krevelen diagram, plus `median_nosc`.
