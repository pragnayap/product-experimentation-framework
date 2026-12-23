"""CUPED variance reduction (Controlled-experiment Using Pre-Experiment Data).

The covariate X (default: pre_experiment_metric) must be measured BEFORE the
experiment, so treatment cannot affect it. For an outcome Y:

    theta = cov(X, Y) / var(X)        (estimated on both groups pooled)
    Y_adj = Y - theta * (X - mean(X))

Because X is centered on the pooled mean, Y_adj has the same overall mean as
Y but a smaller variance (about rho^2 smaller, where rho = corr(X, Y)), and
the treatment effect is estimated without bias. The adjusted outcome is then
compared between groups with the same Welch t-test used in src/analysis.py,
so the same metric definitions (MetricSpec), thresholds, directions and
significance categories apply.

The original outcome columns are never modified. The p-value and interval
treat theta as known; with a large sample the effect of estimating it is
negligible.

Apply CUPED only to metrics for which the covariate is a genuine pre-period
measurement. For metrics the covariate does not predict (e.g. the latency
guardrail) theta is about 0 and the adjustment does nothing.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import CONTROL, DEFAULT_METRICS, TREATMENT, analyze_experiment

DEFAULT_COVARIATE = "pre_experiment_metric"
TABLE_COLUMNS = [
    "metric", "role", "method", "control_mean", "treatment_mean", "abs_diff", "rel_diff",
    "ci_lower", "ci_upper", "ci_width", "p_value", "significance_category",
    "effect_direction", "theta", "correlation", "variance_reduction_pct",
]


def _validate_covariate(df, covariate):
    if covariate not in df.columns:
        raise ValueError("Missing required columns: ['{}']".format(covariate))
    col = df[covariate]
    if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
        raise ValueError("Covariate '{}' must be numeric".format(covariate))
    if col.isnull().any():
        raise ValueError("Covariate '{}' contains missing values".format(covariate))
    if not np.isfinite(col).all():
        raise ValueError("Covariate '{}' contains infinite values".format(covariate))
    if col.var(ddof=1) == 0:
        raise ValueError("Covariate '{}' is constant and cannot be used".format(covariate))


def cuped_adjust(y, x):
    """Return (y_adjusted, theta, correlation, variance_reduction_pct).

    y and x are array-likes of equal length. x is centered on its own mean,
    so the adjusted outcome keeps the original overall mean.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    var_y = np.var(y, ddof=1)
    corr = float(np.corrcoef(x, y)[0, 1]) if np.var(y) > 0 else 0.0
    reduction = 100.0 * (1.0 - np.var(y_adj, ddof=1) / var_y) if var_y > 0 else 0.0
    return y_adj, float(theta), corr, float(reduction)


def analyze_with_cuped(df, metrics=None, covariate=DEFAULT_COVARIATE, alpha=0.05):
    """Compare unadjusted and CUPED-adjusted results for each metric.

    Returns a dict:
      "metrics":  list of dicts, one per metric, with keys "metric", "role",
                  "unadjusted" and "cuped" (full result dicts from
                  src.analysis), plus theta, correlation, variance_reduction_pct
                  and the adjusted outcome column name.
      "table":    one DataFrame with a row per metric and method.
      "adjusted_outcomes": DataFrame (same index as df) of CUPED-adjusted outcomes.
      "covariate": {"name", "control_mean", "treatment_mean", "balance_p_value",
                  "balanced"}, a check that the covariate does not differ by group.
    """
    metrics = list(DEFAULT_METRICS if metrics is None else metrics)
    _validate_covariate(df, covariate)
    unadjusted = analyze_experiment(df, metrics, alpha)  # also validates df and metrics

    x = df[covariate].to_numpy(dtype=float)
    adj_df = df[["experiment_group"]].copy()
    adjusted_outcomes = pd.DataFrame(index=df.index)
    extras = {}
    for spec in metrics:
        if spec.column in adj_df.columns:
            continue
        y_adj, theta, corr, reduction = cuped_adjust(df[spec.column], x)
        adj_df[spec.column] = y_adj
        adjusted_outcomes[spec.column + "_cuped"] = y_adj
        extras[spec.column] = (theta, corr, reduction)
    cuped = analyze_experiment(adj_df, metrics, alpha)

    metric_results, rows = [], []
    for spec, un, ad in zip(metrics, unadjusted["metrics"], cuped["metrics"]):
        theta, corr, reduction = extras[spec.column]
        metric_results.append({
            "metric": spec.name,
            "role": spec.role,
            "adjusted_column": spec.column + "_cuped",
            "theta": theta,
            "correlation": corr,
            "variance_reduction_pct": reduction,
            "unadjusted": un,
            "cuped": ad,
        })
        for method, r in (("unadjusted", un), ("cuped", ad)):
            rows.append({
                "metric": spec.name,
                "role": spec.role,
                "method": method,
                "control_mean": r["control_mean"],
                "treatment_mean": r["treatment_mean"],
                "abs_diff": r["abs_diff"],
                "rel_diff": r["rel_diff"],
                "ci_lower": r["ci_lower"],
                "ci_upper": r["ci_upper"],
                "ci_width": r["ci_upper"] - r["ci_lower"],
                "p_value": r["p_value"],
                "significance_category": r["significance_category"],
                "effect_direction": r["effect_direction"],
                "theta": theta if method == "cuped" else np.nan,
                "correlation": corr if method == "cuped" else np.nan,
                "variance_reduction_pct": reduction if method == "cuped" else np.nan,
            })

    is_ctrl = (df["experiment_group"] == CONTROL).to_numpy()
    balance = stats.ttest_ind(x[~is_ctrl], x[is_ctrl], equal_var=False)
    return {
        "alpha": alpha,
        "metrics": metric_results,
        "table": pd.DataFrame(rows, columns=TABLE_COLUMNS),
        "adjusted_outcomes": adjusted_outcomes,
        "covariate": {
            "name": covariate,
            "control_mean": float(x[is_ctrl].mean()),
            "treatment_mean": float(x[~is_ctrl].mean()),
            "balance_p_value": float(balance.pvalue),
            "balanced": bool(balance.pvalue >= alpha),
        },
    }


if __name__ == "__main__":
    from src.generate_data import generate_experiment_data

    out = analyze_with_cuped(generate_experiment_data())
    cols = ["metric", "method", "abs_diff", "rel_diff", "ci_lower", "ci_upper", "ci_width",
            "p_value", "significance_category", "theta", "variance_reduction_pct"]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(out["table"][cols].round(4).to_string(index=False))
    print("Covariate balance p-value: {:.4f}".format(out["covariate"]["balance_p_value"]))
