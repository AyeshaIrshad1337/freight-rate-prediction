from freight.tune import keep_tuned


def test_keeps_tuned_params_only_when_every_fold_agrees():
    default = [44.0, 37.5, 33.0, 35.7]
    # better by about $1 in every fold: a real gain
    assert keep_tuned([43.0, 36.4, 32.1, 34.6], default)


def test_rejects_a_lucky_mean():
    default = [44.0, 37.5, 33.0, 35.7]
    # lower on average only because one fold dropped; the others got worse
    assert not keep_tuned([40.0, 38.0, 33.6, 36.1], default)


def test_rejects_a_tiny_noisy_gain():
    default = [43.89, 37.46, 32.83, 35.71]
    # the $0.12 mean gain seen in the first trials, split unevenly across folds
    assert not keep_tuned([43.60, 37.70, 32.90, 35.21], default)


def test_rejects_worse_params():
    default = [44.0, 37.5, 33.0, 35.7]
    assert not keep_tuned([45.0, 38.5, 34.0, 36.7], default)
