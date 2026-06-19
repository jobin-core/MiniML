import pytest

from miniml import LinearRegression, mean_squared_error, r2_score


X_TRAIN = [
    [1, 2, 3, 4, 5, 6, 7, 8],
    [2, 1, 4, 3, 6, 5, 8, 7],
    [1, 0, 2, 1, 3, 2, 4, 3],
]
Y_TRAIN = [12, 12, 21, 21, 30, 30, 39, 39]


def test_linear_regression_learns_training_data():
    model = LinearRegression(random_state=42)
    model.fit(
        X_TRAIN,
        Y_TRAIN,
        epochs=5_000,
        learning_rate=0.01,
        patience=100,
    )

    predictions = model.predict(X_TRAIN)

    assert mean_squared_error(Y_TRAIN, predictions) < 0.01
    assert r2_score(Y_TRAIN, predictions) > 0.999
    assert len(model.coefficients_) == 3
    assert model.history_["loss"]


def test_predict_requires_fitted_model():
    with pytest.raises(RuntimeError, match="fitted"):
        LinearRegression().predict([[1, 2]])


def test_training_data_shape_is_validated():
    with pytest.raises(ValueError, match="targets"):
        LinearRegression().fit([[1, 2]], [1])


def test_prediction_feature_count_is_validated():
    model = LinearRegression(random_state=42).fit(
        [[1, 2], [2, 4]],
        [3, 6],
        epochs=10,
        patience=None,
    )

    with pytest.raises(ValueError, match="expected 2 features"):
        model.predict([[3]])
