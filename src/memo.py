"""Generate a one-page experiment decision memo in Markdown.

Every number in the memo comes from the actual outputs of the workflow:
check_randomization, analyze_with_cuped, calculate_sample_size and
make_decision. Nothing is estimated or filled in by the memo itself.

- build_memo(...) formats results you already have into Markdown.
- generate_memo(df, mde, ...) runs the whole workflow on a dataset, builds the
  memo and writes it to reports/experiment_decision_memo.md.
"""
from pathlib import Path

from src.analysis import DEFAULT_METRICS
from src.cuped import analyze_with_cuped
from src.decision import HOLD, LAUNCH, RUN_LONGER, make_decision
from src.power_analysis import calculate_sample_size
from src.randomization_checks import check_randomization

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "reports" / "experiment_decision_memo.md"


def _label(name):
    return name.replace("_", " ")


def _num(x, digits=2):
    return "{:,.{d}f}".format(x, d=digits)


def _signed(x, digits=2):
    return "{:+,.{d}f}".format(x, d=digits)


def _pct(x, digits=2):
    return "{:+.{d}%}".format(x, d=digits)


def _p(p):
    return "<0.0001" if p < 0.0001 else "{:.4f}".format(p)


def _yes_no(flag):
    return "Yes" if flag else "No"


def _headline(rec, decision, primary):
    ad = primary["cuped"]
    metric = _label(primary["metric"])
    sample = decision["sample_size"]
    if rec == LAUNCH:
        return (
            "**Launch.** The treatment raised the primary metric ({m}) by {rel} versus control. That is above the {thr:.1%} "
            "improvement we consider worth shipping. No guardrail was harmed, and the test was set up and "
            "sized properly."
        ).format(m=metric, rel=_pct(ad["rel_diff"]), thr=ad["practical_threshold"])
    if rec == HOLD:
        return "**Hold - do not launch.** " + " ".join(decision["reasons"])
    more = sample["required_per_group_cuped"] - sample["actual_per_group"]
    text = "**Run longer - do not launch yet.** " + " ".join(decision["reasons"])
    if more > 0:
        text += " Collect roughly {:,} more users per group, then re-run this analysis.".format(more)
    return text


def build_memo(randomization, cuped_results, decision, power=None, objective=None, data_note=None):
    """Return the memo as a Markdown string.

    randomization: result of check_randomization
    cuped_results: result of analyze_with_cuped
    decision:      result of make_decision
    power:         optional result of calculate_sample_size (for the plan details)
    objective:     optional text; a generic objective is used if omitted
    data_note:     optional text shown as the first caution (e.g. "simulated data")
    """
    primary = [m for m in cuped_results["metrics"] if m["role"] == "primary"][0]
    guardrails = [m for m in cuped_results["metrics"] if m["role"] == "guardrail"]
    un, ad = primary["unadjusted"], primary["cuped"]
    conf = "{:.0%}".format(ad["confidence_level"])
    rec = decision["recommendation"]
    sample = decision["sample_size"]
    metric = _label(primary["metric"])
    harmed = decision["checks"]["guardrails_harmed"]

    if objective is None:
        names = ", ".join(_label(g["metric"]) for g in guardrails)
        objective = "Decide whether the treatment improves {} without harming {}.".format(
            metric, names if names else "other metrics"
        )

    L = []
    L.append("# Experiment Decision Memo")
    L.append("")
    L.append("## Recommendation: {}".format(rec.upper()))
    L.append(_headline(rec, decision, primary))
    L.append("")
    L.append("## Objective")
    L.append(objective)
    L.append("")
    L.append("## Primary metric: {}".format(metric))
    L.append("| | Unadjusted | CUPED-adjusted (basis for decision) |")
    L.append("|---|---|---|")
    L.append("| Control mean | {} | {} |".format(_num(un["control_mean"]), _num(ad["control_mean"])))
    L.append("| Treatment mean | {} | {} |".format(_num(un["treatment_mean"]), _num(ad["treatment_mean"])))
    L.append("| Estimated effect | {} ({}) | {} ({}) |".format(
        _signed(un["abs_diff"]), _pct(un["rel_diff"]), _signed(ad["abs_diff"]), _pct(ad["rel_diff"])))
    L.append("| {} confidence interval | [{}, {}] | [{}, {}] |".format(
        conf, _signed(un["ci_lower"]), _signed(un["ci_upper"]), _signed(ad["ci_lower"]), _signed(ad["ci_upper"])))
    L.append("| p-value | {} | {} |".format(_p(un["p_value"]), _p(ad["p_value"])))
    L.append("")
    L.append("- **Statistically significant:** {} (p {} {}). The difference is {} than chance alone would usually produce.".format(
        _yes_no(ad["statistically_significant"]), "<" if ad["statistically_significant"] else ">=",
        ad["alpha"], "larger" if ad["statistically_significant"] else "not larger"))
    L.append("- **Practically significant:** {} (the effect is {} against a {:.1%} minimum worth acting on).".format(
        _yes_no(ad["practically_significant"]), _pct(ad["rel_diff"]), ad["practical_threshold"]))
    L.append("- **CUPED:** using each user's pre-experiment behavior removed {:.1f}% of the noise in the outcome, "
             "narrowing the confidence interval from {} to {} wide.".format(
                 primary["variance_reduction_pct"],
                 _num(un["ci_upper"] - un["ci_lower"], 3), _num(ad["ci_upper"] - ad["ci_lower"], 3)))
    L.append("- *CUPED-adjusted means are re-centered on each user's pre-experiment level so the groups are compared like for like; the effect is their difference.*")
    L.append("")
    L.append("## Guardrail metrics (must not get worse)")
    L.append("| Metric | Control | Treatment | Change | p-value | Status |")
    L.append("|---|---|---|---|---|---|")
    for g in guardrails:
        r = g["unadjusted"]
        if g["metric"] in harmed:
            status = "Harmed"
        elif r["effect_direction"] == "worsened" and (r["statistically_significant"] or r["practically_significant"]):
            status = "Worse, below harm threshold - watch"
        else:
            status = "OK"
        L.append("| {} ({}) | {} | {} | {} | {} | {} |".format(
            _label(g["metric"]), "lower is better" if r["direction"] == "lower_is_better" else "higher is better", _num(r["control_mean"]), _num(r["treatment_mean"]),
            _pct(r["rel_diff"]), _p(r["p_value"]), status))
    L.append("")
    L.append("## Experiment validity")
    rt = randomization["table"]
    L.append("- **Randomization checks: {}.** Groups of {:,} and {:,} users; checks use only pre-experiment information "
             "(pre-metric p = {}, assignment timing p = {}).".format(
                 randomization["status"].upper(),
                 randomization["group_sizes"]["control"], randomization["group_sizes"]["treatment"],
                 _p(rt.iloc[1]["p_value"]), _p(rt.iloc[2]["p_value"])))
    L.append("- **Sample size:** {:,} users per group collected; {:,} required for the raw metric and {:,} required "
             "once CUPED is used. Sufficient: {}.".format(
                 sample["actual_per_group"], sample["required_per_group_unadjusted"],
                 sample["required_per_group_cuped"], _yes_no(decision["checks"]["sample_sufficient"])))
    if power is not None:
        a = power["assumptions"]
        L.append("  - Planned to detect an effect of {} at {:.0%} confidence and {:.0%} power.".format(
            _num(a["mde"]), 1 - a["alpha"], a["power"]))
    L.append("")
    L.append("## Cautions")
    cautions = []
    if data_note:
        cautions.append(data_note)
    for g in guardrails:
        r = g["unadjusted"]
        if (g["metric"] not in harmed and r["effect_direction"] == "worsened"
                and (r["statistically_significant"] or r["practically_significant"])):
            cautions.append(
                "Guardrail \"{}\" got worse by {:.2%} (p = {}). That is {} but below the {:.1%} level we treat as harm, "
                "so it does not block this recommendation; review it before shipping.".format(
                    _label(g["metric"]), abs(r["rel_diff"]), _p(r["p_value"]),
                    "statistically detectable" if r["statistically_significant"] else "not statistically certain",
                    r["practical_threshold"]))
    if (decision["checks"]["sample_sufficient"]
            and sample["actual_per_group"] < sample["required_per_group_unadjusted"]):
        cautions.append(
            "The sample is large enough only because CUPED reduced the noise; without it, the test would have been underpowered."
        )
    if rec == LAUNCH:
        cautions.append("Keep monitoring the guardrails after launch.")
    for c in cautions or ["No additional cautions beyond the limitations below."]:
        L.append("- {}".format(c))
    L.append("")
    L.append("## Limitations")
    L.append("- One experiment, one primary metric and the guardrails listed; other metrics, user segments and costs were not assessed.")
    L.append("- Results cover the experiment window only; long-term effects and novelty effects are unknown.")
    L.append("- Thresholds for \"worth acting on\" and \"harm\" are set in advance and are judgment calls; no correction was made for testing several metrics.")
    L.append("- This memo is produced by decision rules and supports, but does not replace, human review.")
    return "\n".join(L) + "\n"


def generate_memo(df, mde, objective=None, data_note=None, metrics=None, alpha=0.05, power=0.8, path=DEFAULT_PATH):
    """Run the full workflow on df, write the memo to `path`, and return the memo text."""
    metrics = list(DEFAULT_METRICS if metrics is None else metrics)
    randomization = check_randomization(df)
    cuped = analyze_with_cuped(df, metrics, alpha=alpha)
    primary_specs = [m for m in metrics if m.role == "primary"]
    if len(primary_specs) != 1:
        raise ValueError("Exactly one primary metric is required, found {}".format(len(primary_specs)))
    primary = [m for m in cuped["metrics"] if m["role"] == "primary"][0]
    required = calculate_sample_size(
        baseline=primary["unadjusted"]["control_mean"], mde=mde, alpha=alpha, power=power,
        metric_type="continuous", std=float(df[primary_specs[0].column].std(ddof=1)),
    )
    decision = make_decision(randomization, cuped, required["sample_size_per_group"])
    memo = build_memo(randomization, cuped, decision, power=required, objective=objective, data_note=data_note)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(memo, encoding="utf-8")
    return memo


if __name__ == "__main__":
    from src.generate_data import generate_experiment_data

    generate_memo(
        generate_experiment_data(),
        mde=0.4,
        objective=(
            "Test whether the treatment experience increases the primary post-experiment metric "
            "without slowing the product, as measured by the latency guardrail."
        ),
        data_note=(
            "This is simulated data from a synthetic experiment, not a real production result. "
            "The recommendation demonstrates the decision process, not an actual launch decision."
        ),
    )
    print("Wrote {}".format(DEFAULT_PATH))
