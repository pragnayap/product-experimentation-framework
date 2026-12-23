# Experiment Decision Memo

## Recommendation: LAUNCH
**Launch.** The treatment raised the primary metric (post experiment metric) by +1.05% versus control. That is above the 0.5% improvement we consider worth shipping. No guardrail was harmed, and the test was set up and sized properly.

## Objective
Test whether the treatment experience increases the primary post-experiment metric without slowing the product, as measured by the latency guardrail.

## Primary metric: post experiment metric
| | Unadjusted | CUPED-adjusted (basis for decision) |
|---|---|---|
| Control mean | 50.15 | 50.11 |
| Treatment mean | 50.59 | 50.63 |
| Estimated effect | +0.43 (+0.86%) | +0.53 (+1.05%) |
| 95% confidence interval | [+0.10, +0.76] | [+0.26, +0.80] |
| p-value | 0.0106 | 0.0001 |

- **Statistically significant:** Yes (p < 0.05). The difference is larger than chance alone would usually produce.
- **Practically significant:** Yes (the effect is +1.05% against a 0.5% minimum worth acting on).
- **CUPED:** using each user's pre-experiment behavior removed 34.9% of the noise in the outcome, narrowing the confidence interval from 0.663 to 0.535 wide.
- *CUPED-adjusted means are re-centered on each user's pre-experiment level so the groups are compared like for like; the effect is their difference.*

## Guardrail metrics (must not get worse)
| Metric | Control | Treatment | Change | p-value | Status |
|---|---|---|---|---|---|
| guardrail metric (lower is better) | 399.03 | 400.93 | +0.48% | 0.0254 | Worse, below harm threshold - watch |

## Experiment validity
- **Randomization checks: PASS.** Groups of 10,000 and 10,000 users; checks use only pre-experiment information (pre-metric p = 0.3389, assignment timing p = 0.9431).
- **Sample size:** 10,000 users per group collected; 14,050 required for the raw metric and 9,154 required once CUPED is used. Sufficient: Yes.
  - Planned to detect an effect of 0.40 at 95% confidence and 80% power.

## Cautions
- This is simulated data from a synthetic experiment, not a real production result. The recommendation demonstrates the decision process, not an actual launch decision.
- Guardrail "guardrail metric" got worse by 0.48% (p = 0.0254). That is statistically detectable but below the 1.0% level we treat as harm, so it does not block this recommendation; review it before shipping.
- The sample is large enough only because CUPED reduced the noise; without it, the test would have been underpowered.
- Keep monitoring the guardrails after launch.

## Limitations
- One experiment, one primary metric and the guardrails listed; other metrics, user segments and costs were not assessed.
- Results cover the experiment window only; long-term effects and novelty effects are unknown.
- Thresholds for "worth acting on" and "harm" are set in advance and are judgment calls; no correction was made for testing several metrics.
- This memo is produced by decision rules and supports, but does not replace, human review.
