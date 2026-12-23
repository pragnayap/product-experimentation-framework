"""End-to-end experiment workflow: one entry point that runs the whole project.

    python -m src.workflow

Steps, in order (each uses the existing module; no logic is duplicated here):
  1. Generate the experiment data      (src.generate_data, fixed seed)
  2. Run power analysis                (src.power_analysis)
  3. Run randomization checks          (src.randomization_checks)
  4. Run the basic experiment analysis (src.analysis)
  5. Run the CUPED analysis            (src.cuped)
  6. Make the final decision           (src.decision)
  7. Generate the decision memo        (src.memo)
  8. Generate all visualizations       (src.visualizations)

If a step fails, the workflow stops and raises WorkflowError naming the step,
so later steps never run on bad input. A randomization *warning* is a result,
not an error: it is passed to the decision step, which recommends "hold", and
the memo explains why.
"""
import argparse
import sys
from pathlib import Path

from src.analysis import DEFAULT_METRICS, analyze_experiment
from src.cuped import analyze_with_cuped
from src.decision import make_decision
from src.generate_data import N_USERS, SEED, generate_experiment_data
from src.generate_data import DEFAULT_PATH as DEFAULT_DATA_PATH
from src.memo import DEFAULT_PATH as DEFAULT_MEMO_PATH
from src.memo import build_memo
from src.power_analysis import calculate_sample_size
from src.randomization_checks import check_randomization
from src.visualizations import DEFAULT_DIR as DEFAULT_OUTPUT_DIR
from src.visualizations import create_all_figures

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLANNED_MDE = 0.4  # effect the experiment was planned to detect (primary metric units)
OBJECTIVE = (
    "Test whether the treatment experience increases the primary post-experiment metric "
    "without slowing the product, as measured by the latency guardrail."
)
DATA_NOTE = (
    "This is simulated data from a synthetic experiment, not a real production result. "
    "The recommendation demonstrates the decision process, not an actual launch decision."
)
STEP_NAMES = [
    "generate data",
    "power analysis",
    "randomization checks",
    "basic experiment analysis",
    "CUPED analysis",
    "decision",
    "decision memo",
    "visualizations",
]


class WorkflowError(Exception):
    """A workflow step failed; the message names the step."""


def _step(number, func):
    try:
        return func()
    except WorkflowError:
        raise
    except (ValueError, KeyError, TypeError) as exc:
        raise WorkflowError("Step {} ({}) failed: {}".format(number, STEP_NAMES[number - 1], exc)) from exc


def _validate_config(seed, n_users):
    for name, value in (("seed", seed), ("n_users", n_users)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("{} must be an integer, got {!r}".format(name, value))
    if seed < 0:
        raise ValueError("seed must be >= 0")
    if n_users < 4:
        raise ValueError("n_users must be at least 4 (2 users per group)")


def _primary(results):
    return [m for m in results["metrics"] if m["role"] == "primary"][0]


def run_workflow(
    seed=SEED,
    n_users=N_USERS,
    mde=PLANNED_MDE,
    alpha=0.05,
    power=0.8,
    metrics=None,
    df=None,
    data_path=DEFAULT_DATA_PATH,
    output_dir=DEFAULT_OUTPUT_DIR,
    objective=OBJECTIVE,
    data_note=DATA_NOTE,
):
    """Run all eight steps and return every intermediate result in a dict.

    df: optional DataFrame to analyze instead of generating simulated data.
    Raises WorkflowError (naming the failing step) if any step fails.
    """
    metrics = list(DEFAULT_METRICS if metrics is None else metrics)
    output_dir = Path(output_dir)
    completed = []

    # 1. Data
    def generate():
        if df is None:
            _validate_config(seed, n_users)
            data = generate_experiment_data(n_users=n_users, seed=seed)
        else:
            data = df
        path = None
        if data_path is not None:
            path = Path(data_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(path, index=False)
        return data, path

    data, saved_data_path = _step(1, generate)
    completed.append(STEP_NAMES[0])

    # 2. Power analysis (baseline and spread from the data; the effect size is the plan)
    def plan():
        primary_spec = [m for m in metrics if m.role == "primary"]
        if len(primary_spec) != 1:
            raise ValueError("exactly one primary metric is required, found {}".format(len(primary_spec)))
        column = primary_spec[0].column
        baseline = float(data.loc[data["experiment_group"] == "control", column].mean())
        return calculate_sample_size(
            baseline=baseline, mde=mde, alpha=alpha, power=power,
            metric_type="continuous", std=float(data[column].std(ddof=1)),
        )

    required = _step(2, plan)
    completed.append(STEP_NAMES[1])

    # 3. Randomization checks
    randomization = _step(3, lambda: check_randomization(data))
    completed.append(STEP_NAMES[2])

    # 4. Basic analysis
    analysis = _step(4, lambda: analyze_experiment(data, metrics, alpha))
    completed.append(STEP_NAMES[3])

    # 5. CUPED
    cuped = _step(5, lambda: analyze_with_cuped(data, metrics, alpha=alpha))
    completed.append(STEP_NAMES[4])

    # 6. Decision
    decision = _step(6, lambda: make_decision(randomization, cuped, required["sample_size_per_group"]))
    completed.append(STEP_NAMES[5])

    # 7. Memo
    def write_memo():
        memo = build_memo(randomization, cuped, decision, power=required, objective=objective, data_note=data_note)
        path = output_dir / DEFAULT_MEMO_PATH.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(memo, encoding="utf-8")
        return path

    memo_path = _step(7, write_memo)
    completed.append(STEP_NAMES[6])

    # 8. Figures
    figure_paths = _step(8, lambda: create_all_figures(data, metrics=metrics, alpha=alpha, output_dir=output_dir))
    completed.append(STEP_NAMES[7])

    return {
        "recommendation": decision["recommendation"],
        "config": {"seed": seed, "n_users": len(data), "mde": mde, "alpha": alpha, "power": power},
        "steps": completed,
        "data": data,
        "data_path": saved_data_path,
        "power": required,
        "randomization": randomization,
        "analysis": analysis,
        "cuped": cuped,
        "decision": decision,
        "memo_path": memo_path,
        "figure_paths": figure_paths,
    }


def _show(path):
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def format_summary(result):
    """Concise terminal summary of a run_workflow result."""
    cfg, d = result["config"], result["decision"]
    sample = d["sample_size"]
    un = _primary(result["analysis"])
    cu = _primary(result["cuped"])
    ad = cu["cuped"]
    rand = result["randomization"]
    guard = [g for g in result["cuped"]["metrics"] if g["role"] == "guardrail"]
    lines = [
        "EXPERIMENT WORKFLOW  (seed {}, {:,} users, planned MDE {})".format(
            cfg["seed"], cfg["n_users"], cfg["mde"]),
        "-" * 72,
        "[1/8] Data           {}".format(_show(result["data_path"]) if result["data_path"] else "not saved"),
        "[2/8] Power          {:,} users/group needed ({:,} with CUPED); {:,} collected".format(
            sample["required_per_group_unadjusted"], sample["required_per_group_cuped"],
            sample["actual_per_group"]),
        "[3/8] Randomization  {}".format(rand["status"].upper()),
        "[4/8] Basic analysis {} {:+.2f} ({:+.2%}), 95% CI [{:+.2f}, {:+.2f}], p={:.4f}, {}".format(
            un["metric"], un["abs_diff"], un["rel_diff"], un["ci_lower"], un["ci_upper"], un["p_value"],
            un["significance_category"]),
        "[5/8] CUPED          variance {:+.1f}%; {:+.2f} ({:+.2%}), 95% CI [{:+.2f}, {:+.2f}], p={:.4f}, {}".format(
            -cu["variance_reduction_pct"], ad["abs_diff"], ad["rel_diff"], ad["ci_lower"], ad["ci_upper"],
            ad["p_value"], ad["significance_category"]),
    ]
    for g in guard:
        r = g["unadjusted"]
        lines.append("      guardrail      {} {:+.2%}, p={:.4f}, {}{}".format(
            g["metric"], r["rel_diff"], r["p_value"], r["significance_category"],
            " (HARMED)" if r["harmed"] or g["cuped"]["harmed"] else ""))
    lines += [
        "[6/8] Decision       {}".format(d["recommendation"].upper()),
        "[7/8] Memo           {}".format(_show(result["memo_path"])),
        "[8/8] Figures        {} saved in {}".format(
            len(result["figure_paths"]), _show(next(iter(result["figure_paths"].values())).parent)),
        "-" * 72,
        "RECOMMENDATION: {}".format(d["recommendation"].upper()),
    ]
    lines += ["  - {}".format(r) for r in d["reasons"]]
    lines += ["  ! {}".format(n) for n in d["notes"]]
    return "\n".join(lines)


def main(argv=None):
    """Command-line entry point. Returns 0 on success, 1 on a workflow error."""
    import matplotlib

    matplotlib.use("Agg")  # figures are saved to files; no display needed
    parser = argparse.ArgumentParser(description="Run the full product experimentation workflow.")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed (default: %(default)s)")
    parser.add_argument("--n-users", type=int, default=N_USERS, help="users to simulate (default: %(default)s)")
    parser.add_argument("--mde", type=float, default=PLANNED_MDE, help="planned minimum detectable effect")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="where the memo and figures go")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH), help="where the generated CSV goes")
    args = parser.parse_args(argv)
    try:
        result = run_workflow(
            seed=args.seed, n_users=args.n_users, mde=args.mde,
            output_dir=args.output_dir, data_path=args.data_path,
        )
    except WorkflowError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 1
    print(format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
