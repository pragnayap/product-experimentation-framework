import re

import numpy as np
import pandas as pd
import pytest

from src.cuped import analyze_with_cuped
from src.generate_data import generate_experiment_data
from src.memo import generate_memo
from src.randomization_checks import check_randomization

SECTIONS = [
    "# Experiment Decision Memo",
    "## Recommendation:",
    "## Objective",
    "## Primary metric",
    "## Guardrail metrics",
    "## Experiment validity",
    "## Cautions",
    "## Limitations",
]


def make_df(n=3000, effect=0.0, guardrail_effect=0.0, rho=0.6, seed=7):
    rng = np.random.default_rng(seed)
    total = 2 * n
    group = np.array(["control"] * n + ["treatment"] * n)
    treated = group == "treatment"
    level = rng.standard_normal(total)
    pre = 50 + 12 * (np.sqrt(rho) * level + np.sqrt(1 - rho) * rng.standard_normal(total))
    post = 50 + 12 * (np.sqrt(rho) * level + np.sqrt(1 - rho) * rng.standard_normal(total)) + effect * treated
    guardrail = 400 + 60 * rng.standard_normal(total) + guardrail_effect * treated
    times = pd.Timestamp("2024-01-15") + pd.to_timedelta(rng.integers(0, 14 * 86400, total), unit="s")
    return pd.DataFrame(
        {
            "user_id": np.arange(total),
            "experiment_group": group,
            "pre_experiment_metric": pre,
            "post_experiment_metric": post,
            "guardrail_metric": guardrail,
            "assignment_time": times,
        }
    )


def memo_for(df, tmp_path, mde=2.0, **kwargs):
    path = tmp_path / "memo.md"
    text = generate_memo(df, mde=mde, path=path, **kwargs)
    assert path.read_text(encoding="utf-8") == text
    return text


def assert_complete_one_page(text):
    for section in SECTIONS:
        assert section in text
    assert len(text.splitlines()) <= 60  # fits on one page
    assert len(text.split()) <= 700
    assert not re.search(r"\b(nan|None|inf)\b", text)  # no unformatted placeholders


def test_launch_memo(tmp_path):
    df = make_df(effect=3.0)
    text = memo_for(df, tmp_path)
    assert_complete_one_page(text)
    assert "## Recommendation: LAUNCH" in text
    assert "**Statistically significant:** Yes" in text
    assert "**Practically significant:** Yes" in text
    assert "Randomization checks: PASS" in text
    assert "Sufficient: Yes" in text


def test_memo_uses_actual_calculated_values(tmp_path):
    df = make_df(effect=3.0)
    text = memo_for(df, tmp_path)
    cuped = analyze_with_cuped(df)
    primary = cuped["metrics"][0]
    un, ad = primary["unadjusted"], primary["cuped"]
    for value in (
        "{:.2f}".format(un["control_mean"]),
        "{:.2f}".format(un["treatment_mean"]),
        "{:+.2f}".format(un["abs_diff"]),
        "{:+.2f}".format(ad["abs_diff"]),
        "{:+.2%}".format(ad["rel_diff"]),
        "[{:+.2f}, {:+.2f}]".format(ad["ci_lower"], ad["ci_upper"]),
        "{:.1f}%".format(primary["variance_reduction_pct"]),
    ):
        assert value in text
    guardrail = cuped["metrics"][1]["unadjusted"]
    assert "{:.2f}".format(guardrail["control_mean"]) in text
    assert "{:,}".format(check_randomization(df)["group_sizes"]["control"]) in text


def test_hold_memo_for_harmed_guardrail(tmp_path):
    text = memo_for(make_df(effect=3.0, guardrail_effect=30.0), tmp_path)
    assert_complete_one_page(text)
    assert "## Recommendation: HOLD" in text
    assert "do not launch" in text
    assert "Guardrail harmed" in text
    assert "| Harmed |" in text


def test_hold_memo_for_failed_randomization(tmp_path):
    df = make_df(effect=3.0)
    df.loc[df["experiment_group"] == "treatment", "pre_experiment_metric"] += 5
    text = memo_for(df, tmp_path)
    assert "## Recommendation: HOLD" in text
    assert "Randomization checks: WARNING" in text


def test_run_longer_memo_for_insufficient_sample(tmp_path):
    text = memo_for(make_df(n=300, effect=3.0), tmp_path, mde=1.0)
    assert_complete_one_page(text)
    assert "## Recommendation: RUN LONGER" in text
    assert "do not launch yet" in text
    assert "Sufficient: No" in text
    assert "more users per group" in text


def test_objective_and_data_note_are_included(tmp_path):
    text = memo_for(make_df(effect=3.0), tmp_path, objective="Check the new checkout flow.", data_note="Synthetic data.")
    assert "Check the new checkout flow." in text
    assert "- Synthetic data." in text
    default = memo_for(make_df(effect=3.0), tmp_path)
    assert "Decide whether the treatment improves post experiment metric" in default


def test_simulated_experiment_memo(tmp_path):
    text = memo_for(generate_experiment_data(), tmp_path, mde=0.4)
    assert_complete_one_page(text)
    assert "## Recommendation: LAUNCH" in text
    assert "34.9%" in text
    assert "Guardrail \"guardrail metric\" got worse" in text  # latency drift is surfaced


def test_memo_is_reproducible(tmp_path):
    a = memo_for(generate_experiment_data(), tmp_path, mde=0.4)
    b = memo_for(generate_experiment_data(), tmp_path, mde=0.4)
    assert a == b


def test_invalid_inputs_raise(tmp_path):
    df = make_df(n=200, effect=1.0)
    with pytest.raises(ValueError):
        generate_memo(df, mde=0, path=tmp_path / "m.md")
    with pytest.raises(ValueError):
        generate_memo(df.drop(columns=["pre_experiment_metric"]), mde=1.0, path=tmp_path / "m.md")
    assert not (tmp_path / "m.md").exists()
