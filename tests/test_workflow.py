import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src import workflow
from src.generate_data import generate_experiment_data
from src.visualizations import FILENAMES
from src.workflow import STEP_NAMES, WorkflowError, format_summary, main, run_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMO_NAME = "experiment_decision_memo.md"


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("run")
    result = run_workflow(output_dir=base / "reports", data_path=base / "data" / "experiment_data.csv")
    return result, base


def test_complete_successful_run(run):
    result, _ = run
    assert result["steps"] == STEP_NAMES  # all eight steps, in order
    for key in ("data", "power", "randomization", "analysis", "cuped", "decision", "memo_path", "figure_paths"):
        assert key in result
    assert result["config"]["seed"] == 42
    assert result["config"]["n_users"] == 20000


def test_expected_launch_result_on_simulated_data(run):
    result, _ = run
    assert result["recommendation"] == "launch"
    d = result["decision"]
    assert d["checks"]["randomization_passed"] and d["checks"]["sample_sufficient"]
    assert d["checks"]["guardrails_harmed"] == []
    assert d["checks"]["primary_category_cuped"] == "both"
    # Required sample size comes from the power analysis step (not hardcoded).
    assert d["sample_size"]["required_per_group_unadjusted"] == result["power"]["sample_size_per_group"]
    assert d["sample_size"]["actual_per_group"] == 10000


def test_steps_reuse_each_others_results(run):
    result, _ = run
    plain = result["analysis"]["metrics"][0]
    assert result["cuped"]["metrics"][0]["unadjusted"] == plain  # step 4 matches CUPED's unadjusted arm


def test_output_files_are_created(run):
    result, base = run
    assert (base / "data" / "experiment_data.csv").exists()
    assert pd.read_csv(base / "data" / "experiment_data.csv").shape == (20000, 6)
    memo = base / "reports" / MEMO_NAME
    assert memo.exists() and result["memo_path"] == memo
    assert "## Recommendation: LAUNCH" in memo.read_text(encoding="utf-8")
    for name in FILENAMES.values():
        path = base / "reports" / name
        assert path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert set(result["figure_paths"]) == set(FILENAMES)


def test_summary_shows_recommendation_and_values(run):
    result, _ = run
    text = format_summary(result)
    assert "RECOMMENDATION: LAUNCH" in text
    for n in range(1, 9):
        assert "[{}/8]".format(n) in text
    primary = result["cuped"]["metrics"][0]["cuped"]
    assert "p={:.4f}".format(primary["p_value"]) in text
    assert "{:,}".format(result["decision"]["sample_size"]["required_per_group_cuped"]) in text
    assert len(text.splitlines()) <= 25  # concise


def test_results_come_from_the_data_not_hardcoded(tmp_path):
    small = run_workflow(n_users=2000, output_dir=tmp_path / "r", data_path=tmp_path / "d.csv")
    assert small["recommendation"] == "run longer"  # too few users for the planned effect
    assert "## Recommendation: RUN LONGER" in (tmp_path / "r" / MEMO_NAME).read_text(encoding="utf-8")
    other_seed = run_workflow(seed=7, output_dir=tmp_path / "r2", data_path=tmp_path / "d2.csv")
    default = generate_experiment_data()
    assert other_seed["data"]["post_experiment_metric"].iloc[0] != default["post_experiment_metric"].iloc[0]
    assert other_seed["config"]["seed"] == 7


def test_reproducible_with_fixed_seed(run, tmp_path):
    first, base = run
    second = run_workflow(output_dir=tmp_path / "reports", data_path=tmp_path / "experiment_data.csv")
    assert second["recommendation"] == first["recommendation"]
    assert second["decision"] == first["decision"]
    pd.testing.assert_frame_equal(second["cuped"]["table"], first["cuped"]["table"])
    assert (tmp_path / "reports" / MEMO_NAME).read_text(encoding="utf-8") == (
        base / "reports" / MEMO_NAME).read_text(encoding="utf-8")
    assert (tmp_path / "experiment_data.csv").read_bytes() == (base / "data" / "experiment_data.csv").read_bytes()
    for name in FILENAMES.values():
        assert (tmp_path / "reports" / name).read_bytes() == (base / "reports" / name).read_bytes()


# ---- failures ---------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs, step",
    [
        (dict(n_users=0), 1),
        (dict(n_users=-10), 1),
        (dict(n_users=2), 1),
        (dict(n_users="many"), 1),
        (dict(n_users=1000.5), 1),
        (dict(seed=-1), 1),
        (dict(seed=True), 1),
        (dict(mde=0), 2),
        (dict(mde=-0.4), 2),
        (dict(alpha=1.5), 2),
        (dict(power=0), 2),
    ],
)
def test_invalid_configuration_fails_clearly(tmp_path, kwargs, step):
    out = tmp_path / "reports"
    with pytest.raises(WorkflowError) as exc:
        run_workflow(output_dir=out, data_path=tmp_path / "d.csv", **kwargs)
    assert "Step {} ({})".format(step, STEP_NAMES[step - 1]) in str(exc.value)
    assert not (out / MEMO_NAME).exists()  # nothing downstream ran
    assert not list(out.glob("*.png"))


@pytest.mark.parametrize(
    "mutate, step",
    [
        ("drop_outcome", 2),  # the power step needs the primary metric column first
        ("drop_assignment_time", 3),
        ("bad_group", 3),
        ("nan_outcome", 4),  # randomization reads only pre-experiment data, so this passes step 3
    ],
)
def test_invalid_input_data_fails_at_the_right_step(tmp_path, mutate, step):
    df = generate_experiment_data(n_users=500)
    if mutate == "drop_outcome":
        df = df.drop(columns=["post_experiment_metric"])
    elif mutate == "drop_assignment_time":
        df = df.drop(columns=["assignment_time"])
    elif mutate == "bad_group":
        df.loc[0, "experiment_group"] = "holdout"
    elif mutate == "nan_outcome":
        df.loc[0, "post_experiment_metric"] = float("nan")
    out = tmp_path / "reports"
    with pytest.raises(WorkflowError) as exc:
        run_workflow(df=df, output_dir=out, data_path=None)
    assert "Step {} ({})".format(step, STEP_NAMES[step - 1]) in str(exc.value)
    assert not (out / MEMO_NAME).exists()
    assert not list(out.glob("*.png"))


def test_randomization_warning_is_a_result_not_an_error(tmp_path):
    df = generate_experiment_data()
    df.loc[df["experiment_group"] == "treatment", "pre_experiment_metric"] += 5
    result = run_workflow(df=df, output_dir=tmp_path, data_path=None)
    assert result["steps"] == STEP_NAMES
    assert result["recommendation"] == "hold"
    assert "Randomization checks: WARNING" in (tmp_path / MEMO_NAME).read_text(encoding="utf-8")


# ---- command line -----------------------------------------------------------

def test_main_prints_summary_and_returns_zero(tmp_path, capsys):
    code = main(["--output-dir", str(tmp_path / "reports"), "--data-path", str(tmp_path / "data.csv")])
    out = capsys.readouterr().out
    assert code == 0
    assert "RECOMMENDATION: LAUNCH" in out


def test_main_reports_errors_and_returns_one(tmp_path, capsys):
    code = main(["--n-users", "0", "--output-dir", str(tmp_path / "reports"), "--data-path", str(tmp_path / "d.csv")])
    captured = capsys.readouterr()
    assert code == 1
    assert "ERROR: Step 1 (generate data) failed" in captured.err
    assert "RECOMMENDATION" not in captured.out


def test_command_line_entry_point_works_from_project_root(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "src.workflow", "--output-dir", str(tmp_path / "reports"),
         "--data-path", str(tmp_path / "data.csv")],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RECOMMENDATION: LAUNCH" in proc.stdout
    assert (tmp_path / "reports" / MEMO_NAME).exists()
