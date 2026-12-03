import csv
import io
import json
import os

from flask import Flask, jsonify, request, send_from_directory

import predictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = predictor.load_model(os.path.join(BASE_DIR, "model", "model.json"))
with open(os.path.join(BASE_DIR, "model", "samples.json"), "r", encoding="utf-8") as samples_file:
    SAMPLES = json.load(samples_file)

MAX_CSV_ROWS = 200

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify(error="File is too large (limit is 2 MB)."), 413


@app.errorhandler(404)
def not_found(_error):
    return jsonify(error="Not found."), 404


@app.route("/")
def home():
    return send_from_directory(os.path.join(BASE_DIR, "public"), "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/api/info")
def info():
    return jsonify(
        classes=MODEL["classes"],
        feature_count=len(MODEL["features"]),
        features=MODEL["features"],
        metrics=MODEL.get("metrics", {}),
        trained_at=MODEL.get("trained_at"),
        max_csv_rows=MAX_CSV_ROWS,
    )


@app.get("/api/samples")
def samples():
    return jsonify([
        {"id": s["id"], "vehicle_id": s.get("vehicle_id"), "ts": s.get("ts")}
        for s in SAMPLES
    ])


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    try:
        if "sample_id" in body:
            sample = next((s for s in SAMPLES if s["id"] == body["sample_id"]), None)
            if sample is None:
                return jsonify(error="Unknown sample id."), 400
            values = predictor.values_from_dict(MODEL, sample["features"])
            result = predictor.predict_named(MODEL, values)
            result["actual"] = sample.get("true_label")
            return jsonify(result)
        if "features" in body and isinstance(body["features"], dict):
            values = predictor.values_from_dict(MODEL, body["features"])
            return jsonify(predictor.predict_named(MODEL, values))
    except ValueError as error:
        return jsonify(error=str(error)), 400
    return jsonify(error="Send either 'sample_id' or a 'features' object."), 400


@app.post("/api/predict-csv")
def predict_csv():
    upload = request.files.get("file")
    if upload is None:
        return jsonify(error="Attach a CSV file in the 'file' field."), 400
    try:
        text = upload.read().decode("utf-8-sig")
    except UnicodeDecodeError:
        return jsonify(error="The file must be UTF-8 text."), 400

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return jsonify(error="The CSV has no header row."), 400
    missing = [name for name in MODEL["features"] if name not in reader.fieldnames]
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        return jsonify(error=f"{len(missing)} feature column(s) missing: {shown}"), 400

    results = []
    for row_number, row in enumerate(reader, start=1):
        if row_number > MAX_CSV_ROWS:
            return jsonify(error=f"Too many rows (limit is {MAX_CSV_ROWS})."), 400
        try:
            values = predictor.values_from_dict(MODEL, row)
        except ValueError as error:
            return jsonify(error=f"Row {row_number}: {error}"), 400
        result = predictor.predict_named(MODEL, values)
        result["row"] = row_number
        results.append(result)
    if not results:
        return jsonify(error="The CSV has no data rows."), 400
    return jsonify(results=results)


@app.get("/api/example.csv")
def example_csv():
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(MODEL["features"])
    for sample in SAMPLES[:5]:
        writer.writerow([sample["features"][name] for name in MODEL["features"]])
    return app.response_class(
        output.getvalue(), mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=example_features.csv"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
