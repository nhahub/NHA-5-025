# Pure-Python predictor for a LightGBM multiclass model exported to model.json.
# No numpy / lightgbm needed, so the Vercel bundle stays tiny.
import json
import math

# missing_type codes stored in model.json: 0 = None, 1 = Zero, 2 = NaN
_ZERO_THRESHOLD = 1e-35


def load_model(path):
    with open(path, "r", encoding="utf-8") as model_file:
        return json.load(model_file)


def _goes_left(value, threshold, default_left, missing_type):
    is_nan = value != value
    if is_nan and missing_type != 2:
        value = 0.0
    if (missing_type == 1 and abs(value) <= _ZERO_THRESHOLD) or (missing_type == 2 and is_nan):
        return default_left
    return value <= threshold


def _tree_value(tree, values):
    node = 0
    while True:
        feature_index = tree["feat"][node]
        if feature_index < 0:
            return tree["leaf"][node]
        if _goes_left(values[feature_index], tree["thr"][node],
                      tree["dl"][node], tree["mt"][node]):
            node = tree["left"][node]
        else:
            node = tree["right"][node]


def predict_proba(model, values):
    # values: list of floats in the same order as model["features"]
    num_class = model["num_class"]
    scores = [0.0] * num_class
    for tree_number, tree in enumerate(model["trees"]):
        scores[tree_number % num_class] += _tree_value(tree, values)
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def values_from_dict(model, feature_dict):
    missing = [name for name in model["features"] if name not in feature_dict]
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        raise ValueError(f"{len(missing)} feature(s) missing: {shown}")
    values = []
    for name in model["features"]:
        raw = feature_dict[name]
        try:
            values.append(float(raw))
        except (TypeError, ValueError):
            raise ValueError(f"feature '{name}' is not a number: {raw!r}")
    return values


def predict_named(model, values):
    probabilities = predict_proba(model, values)
    best = max(range(len(probabilities)), key=lambda i: probabilities[i])
    return {
        "predicted": model["classes"][best],
        "confidence": probabilities[best],
        "probabilities": {name: probabilities[i] for i, name in enumerate(model["classes"])},
    }