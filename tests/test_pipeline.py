import numpy as np

from train import prepare_data, load_pipeline


def test_preprocessing(sample_data, fitted_pipeline):
    _, _, X_test, _, _, _ = prepare_data(sample_data)

    transformed = fitted_pipeline.named_steps["prepare"].transform(X_test)

    assert transformed.shape[0] == len(X_test)
    assert np.isfinite(transformed).all()


def test_predictions(sample_data, fitted_pipeline):
    _, _, X_test, _, _, _ = prepare_data(sample_data)

    predictions = fitted_pipeline.predict(X_test)

    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()


def test_no_refit(sample_data, fitted_pipeline):
    _, _, X_test, _, _, _ = prepare_data(sample_data)

    scaler = (
        fitted_pipeline.named_steps["prepare"]
        .named_transformers_["numbers"]
        .named_steps["scale"]
    )

    mean_before = scaler.mean_.copy()

    fitted_pipeline.predict(X_test)

    np.testing.assert_array_equal(mean_before, scaler.mean_)


def test_saved_pipeline(sample_data, fitted_pipeline, model_path):
    _, _, X_test, _, _, _ = prepare_data(sample_data)

    loaded_model = load_pipeline(model_path)

    pred_before = fitted_pipeline.predict(X_test)
    pred_after = loaded_model.predict(X_test)

    np.testing.assert_allclose(pred_before, pred_after)