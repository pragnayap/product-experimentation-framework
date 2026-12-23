import pytest

from src.power_analysis import calculate_sample_size


def test_valid_output_structure():
    r = calculate_sample_size(baseline=50, mde=1.0, std=10, metric_type="continuous")
    assert isinstance(r["sample_size_per_group"], int)
    assert r["sample_size_per_group"] > 0
    assert r["total_sample_size"] == 2 * r["sample_size_per_group"]
    a = r["assumptions"]
    for key in ("metric_type", "baseline", "mde", "std", "alpha", "power", "effect_size", "method"):
        assert key in a
    assert a["alpha"] == 0.05 and a["power"] == 0.8


def test_known_continuous_value():
    # Cohen's d = 0.5 at alpha=0.05, power=0.8 needs ~64 per group.
    r = calculate_sample_size(baseline=100, mde=5, std=10, metric_type="continuous")
    assert r["sample_size_per_group"] == 64


def test_known_proportion_value():
    # 10% -> 12% at alpha=0.05, power=0.8 needs ~3,840 per group.
    r = calculate_sample_size(baseline=0.10, mde=0.02, metric_type="proportion")
    assert 3800 <= r["sample_size_per_group"] <= 3880


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(baseline=50, std=12, metric_type="continuous"),
        dict(baseline=0.10, metric_type="proportion"),
    ],
)
def test_smaller_mde_needs_larger_sample(kwargs):
    small = calculate_sample_size(mde=0.01 if kwargs["metric_type"] == "proportion" else 0.5, **kwargs)
    large = calculate_sample_size(mde=0.03 if kwargs["metric_type"] == "proportion" else 2.0, **kwargs)
    assert small["sample_size_per_group"] > large["sample_size_per_group"]


def test_higher_power_needs_larger_sample():
    kwargs = dict(baseline=50, mde=1.0, std=10, metric_type="continuous")
    n80 = calculate_sample_size(power=0.8, **kwargs)["sample_size_per_group"]
    n90 = calculate_sample_size(power=0.9, **kwargs)["sample_size_per_group"]
    n95 = calculate_sample_size(power=0.95, **kwargs)["sample_size_per_group"]
    assert n80 < n90 < n95


def test_stricter_alpha_needs_larger_sample():
    kwargs = dict(baseline=50, mde=1.0, std=10, metric_type="continuous")
    assert (
        calculate_sample_size(alpha=0.01, **kwargs)["sample_size_per_group"]
        > calculate_sample_size(alpha=0.05, **kwargs)["sample_size_per_group"]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(baseline=50, mde=1, std=10, metric_type="mean"),  # unknown type
        dict(baseline=50, mde=1, std=10, alpha=0),
        dict(baseline=50, mde=1, std=10, alpha=1),
        dict(baseline=50, mde=1, std=10, power=0),
        dict(baseline=50, mde=1, std=10, power=1.2),
        dict(baseline=50, mde=0, std=10),
        dict(baseline=50, mde=-1, std=10),
        dict(baseline=50, mde=1, metric_type="continuous"),  # std missing
        dict(baseline=50, mde=1, std=0),
        dict(baseline=1.2, mde=0.01, metric_type="proportion"),
        dict(baseline=0, mde=0.01, metric_type="proportion"),
        dict(baseline=0.99, mde=0.02, metric_type="proportion"),  # baseline + mde >= 1
    ],
)
def test_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        calculate_sample_size(**kwargs)


def test_reproducible_results():
    kwargs = dict(baseline=50, mde=0.4, std=12, metric_type="continuous")
    assert calculate_sample_size(**kwargs) == calculate_sample_size(**kwargs)
