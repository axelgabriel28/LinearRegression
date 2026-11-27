import csv
import math
import random
from pathlib import Path


DATA_FILE = Path(__file__).with_name("diabetes_regression.csv")
TARGET = "disease_progression"


def main() -> None:
    with DATA_FILE.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or TARGET not in rows[0]:
        raise ValueError(f"Missing target column: {TARGET}")

    feature_names = [name for name in rows[0] if name != TARGET]
    random.Random(42).shuffle(rows)
    split = int(len(rows) * 0.8)
    train, test = rows[:split], rows[split:]
    x_train = [[1.0] + [float(row[name]) for name in feature_names] for row in train]
    y_train = [float(row[TARGET]) for row in train]
    x_test = [[1.0] + [float(row[name]) for name in feature_names] for row in test]
    y_test = [float(row[TARGET]) for row in test]

    coefficients = fit_linear_regression(x_train, y_train)
    predictions = [sum(weight * value for weight, value in zip(coefficients, row)) for row in x_test]
    errors = [actual - predicted for actual, predicted in zip(y_test, predictions)]
    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    mean_target = sum(y_test) / len(y_test)
    r2 = 1 - sum(error * error for error in errors) / sum(
        (actual - mean_target) ** 2 for actual in y_test
    )

    print(f"Rows: {len(rows)}")
    print(f"Features: {', '.join(feature_names)}")
    print(f"Mean absolute error: {mae:.2f}")
    print(f"Root mean squared error: {rmse:.2f}")
    print(f"R2 score: {r2:.3f}")


def fit_linear_regression(features: list[list[float]], target: list[float]) -> list[float]:
    """Fit coefficients with the normal equation: (XᵀX)β = Xᵀy."""
    size = len(features[0])
    matrix = [[0.0] * (size + 1) for _ in range(size)]
    for row, value in zip(features, target):
        for i in range(size):
            for j in range(size):
                matrix[i][j] += row[i] * row[j]
            matrix[i][-1] += row[i] * value

    # Relative cutoff: XᵀX entries scale with the data, so a fixed one misses rounding leftovers.
    tolerance = 1e-10 * max(abs(matrix[i][i]) for i in range(size))
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(matrix[row][column]))
        if abs(matrix[pivot][column]) <= tolerance:
            raise ValueError("Features are linearly dependent")
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        divisor = matrix[column][column]
        matrix[column] = [value / divisor for value in matrix[column]]
        for row in range(size):
            if row == column:
                continue
            factor = matrix[row][column]
            matrix[row] = [
                left - factor * right for left, right in zip(matrix[row], matrix[column])
            ]
    return [matrix[row][-1] for row in range(size)]


if __name__ == "__main__":
    main()
