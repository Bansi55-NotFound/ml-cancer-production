import pandas as pd

LABEL_MAP = {0: "malignant", 1: "benign"}


def _convert_keys(payload: dict) -> dict:
    """
    Convert API input keys (snake_case) to dataset feature names (with spaces).
    Example: area_error -> area error
    """
    return {k.replace("_", " "): v for k, v in payload.items()}


def predict_single(model, payload: dict) -> dict:
    """
    Predict breast cancer diagnosis for one input payload.
    """
    payload_fixed = _convert_keys(payload)

    input_df = pd.DataFrame([payload_fixed])

    prediction = int(model.predict(input_df)[0])

    probabilities = model.predict_proba(input_df)[0]
    probability = float(probabilities[prediction])

    return {
        "prediction_code": prediction,
        "prediction": LABEL_MAP[prediction],
        "probability": round(probability, 4),
    }
