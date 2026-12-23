"""Generate a reproducible synthetic A/B experiment dataset.

One row per user. The pre-experiment metric is measured over a window that
ends before the experiment starts, so it cannot be influenced by treatment.
It is intended to be used only as the CUPED covariate.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_USERS = 20000
EXPERIMENT_START = pd.Timestamp("2024-01-15 00:00:00")
PRE_PERIOD_DAYS = 28  # pre metric window: [start - 28d, start)
ASSIGNMENT_DAYS = 14  # users are assigned during [start, start + 14d)

PRE_PERIOD_END = EXPERIMENT_START
PRE_PERIOD_START = EXPERIMENT_START - pd.Timedelta(days=PRE_PERIOD_DAYS)

METRIC_MEAN = 50.0
METRIC_SD = 12.0
PRE_POST_CORRELATION = 0.6  # makes CUPED worthwhile
TREATMENT_EFFECT = 0.4  # ~0.8% lift, ~0.03 SD: small, needs a proper test
GUARDRAIL_MEAN = 400.0  # e.g. page latency in ms (lower is better)
GUARDRAIL_SD = 60.0
GUARDRAIL_EFFECT = 1.0  # tiny, harmless degradation

GROUPS = ("control", "treatment")
COLUMNS = [
    "user_id",
    "experiment_group",
    "pre_experiment_metric",
    "post_experiment_metric",
    "guardrail_metric",
    "assignment_time",
]
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "experiment_data.csv"


def generate_experiment_data(n_users=N_USERS, seed=SEED):
    """Return a DataFrame with one row per user."""
    rng = np.random.default_rng(seed)

    # Exactly balanced random assignment.
    is_treatment = np.zeros(n_users, dtype=bool)
    is_treatment[rng.permutation(n_users)[: n_users // 2]] = True

    # Shared latent user level gives pre/post their correlation. The treatment
    # effect is added only to the post metric.
    r = PRE_POST_CORRELATION
    level = rng.standard_normal(n_users)
    pre_noise = rng.standard_normal(n_users)
    post_noise = rng.standard_normal(n_users)
    pre = METRIC_MEAN + METRIC_SD * (np.sqrt(r) * level + np.sqrt(1 - r) * pre_noise)
    post = METRIC_MEAN + METRIC_SD * (np.sqrt(r) * level + np.sqrt(1 - r) * post_noise)
    post = post + TREATMENT_EFFECT * is_treatment

    guardrail = GUARDRAIL_MEAN + GUARDRAIL_SD * rng.standard_normal(n_users)
    guardrail = guardrail + GUARDRAIL_EFFECT * is_treatment

    offsets = rng.integers(0, ASSIGNMENT_DAYS * 24 * 3600, size=n_users)
    assignment_time = EXPERIMENT_START + pd.to_timedelta(offsets, unit="s")

    df = pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1),
            "experiment_group": np.where(is_treatment, "treatment", "control"),
            "pre_experiment_metric": np.clip(pre, 0, None).round(4),
            "post_experiment_metric": np.clip(post, 0, None).round(4),
            "guardrail_metric": np.clip(guardrail, 0, None).round(4),
            "assignment_time": assignment_time,
        }
    )
    return df[COLUMNS]


def save_experiment_data(path=DEFAULT_PATH, n_users=N_USERS, seed=SEED):
    df = generate_experiment_data(n_users=n_users, seed=seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    out = save_experiment_data()
    print("Saved {} rows to {}".format(N_USERS, out))
