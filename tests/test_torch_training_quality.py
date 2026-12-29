"""The PyTorch classifiers must learn, not merely run."""

import numpy as np
import pytest

pytest.importorskip("torch")

from openeo_core.model.torch import build_lighttae_estimator, build_tempcnn_estimator



def _small_tempcnn(**kwargs):
    """TempCNN reduced in size to keep the tests fast."""
    return build_tempcnn_estimator(
        cnn_layers=[32, 32],
        cnn_kernels=[5, 5],
        cnn_dropout_rates=[0.1, 0.1],
        dense_layer_nodes=32,
        **kwargs,
    )


BUILDERS = [_small_tempcnn, build_lighttae_estimator]


def _samples(n, noise, seed=0):
    """Three classes that differ only in their per-feature signature."""
    signatures = np.random.default_rng(seed).uniform(0.05, 0.5, (3, 14))
    rng = np.random.default_rng(seed + n)
    y = rng.integers(0, 3, n)
    return signatures[y] + rng.normal(0, noise, (n, 14)), y


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_non_finite_rows_do_not_break_training(build, bad_value):
    X, y = _samples(90, noise=0.01)
    clean = X.copy()
    X[::15, 3] = bad_value
    estimator = build(epochs=60, batch_size=16, seed=0)
    with pytest.warns(UserWarning, match="6 of 90"):
        estimator.fit(X, y)
    assert (estimator.predict(clean) == y).mean() > 0.9


@pytest.mark.parametrize("build", BUILDERS)
def test_only_non_finite_rows_raises(build):
    with pytest.raises(ValueError, match="finite"):
        build(epochs=1).fit(np.full((4, 3), np.nan), np.array([0, 1, 0, 1]))


def test_lighttae_learns_feature_positions_from_noisy_data():
    """Fails (about 0.5) when the positional encoding starts out too weak."""
    X, y = _samples(90, noise=0.15)
    X_test, y_test = _samples(300, noise=0.15)
    scores = []
    for seed in range(3):
        estimator = build_lighttae_estimator(epochs=100, seed=seed)
        estimator.fit(X, y)
        scores.append((estimator.predict(X_test) == y_test).mean())
    assert min(scores) > 0.75, scores
