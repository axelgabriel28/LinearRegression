from linear_regression import fit_linear_regression


def test_exact_line():
    assert fit_linear_regression([[1, 0], [1, 1], [1, 2]], [1, 3, 5]) == [1.0, 2.0]


def test_dependent_features_raise():
    # Realistic scale on purpose: rounding leftovers here are far above a fixed 1e-12.
    x = [101.5, 87.2, 93.0, 120.3, 78.9, 110.4]
    features = [[1.0, value, value * 3.7] for value in x]
    try:
        fit_linear_regression(features, [151.0, 75.0, 141.0, 206.0, 135.0, 97.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError for dependent features")


if __name__ == "__main__":
    test_exact_line()
    test_dependent_features_raise()
    print("ok")
