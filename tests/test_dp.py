import numpy as np

from secure_context.dp import differencing_attack, laplace_mean, utility_error

VALUES = np.random.default_rng(0).uniform(0, 100, size=50)


def test_exact_means_let_the_differencing_attack_recover_a_member():
    assert differencing_attack(VALUES, None, trials=50) < 1e-9


def test_noise_hides_a_member_and_more_noise_hides_it_better():
    loose = differencing_attack(VALUES, 10.0, trials=300)
    strict = differencing_attack(VALUES, 0.1, trials=300)
    assert loose > 0
    assert strict > loose


def test_laplace_mean_clips_values_to_the_range():
    values = np.array([-50.0, 150.0, 50.0])
    est = laplace_mean(values, epsilon=1e9, rng=np.random.default_rng(1))
    assert abs(est - 50.0) < 1e-3  # clipped to [0, 100, 50]


def test_laplace_mean_is_reproducible_with_a_seeded_rng():
    a = laplace_mean(VALUES, 1.0, rng=np.random.default_rng(3))
    b = laplace_mean(VALUES, 1.0, rng=np.random.default_rng(3))
    assert a == b


def test_utility_error_shrinks_as_epsilon_grows():
    assert utility_error(VALUES, 10.0, trials=200) < utility_error(VALUES, 0.1, trials=200)
