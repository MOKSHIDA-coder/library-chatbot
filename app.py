# app.py
from flask import Flask, request, jsonify, render_template
import pandas as pd
import os

app = Flask(__name__, template_folder="templates")

CSV_PATH = "data.csv"

def load_df():
    # safe load: if missing or empty, return empty dataframe with expected columns
    if not os.path.exists(CSV_PATH):
        df = pd.DataFrame(columns=["Title","Author","Available"])
        return df
    try:
        df = pd.read_csv(CSV_PATH)
    except pd.errors.EmptyDataError:
        # empty file -> return empty df with columns
        df = pd.DataFrame(columns=["Title","Author","Available"])
    # normalize column names if needed (strip whitespace)
    df.columns = [c.strip() for c in df.columns]
    # ensure required columns exist
    for c in ["Title","Author","Available"]:
        if c not in df.columns:
            df[c] = ""
    return df

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/inventory")
def api_inventory():
    df = load_df()
    return jsonify(df.to_dict(orient="records"))

@app.route("/api/search")
def api_search():
    q = request.args.get("q","").strip()
    if q == "":
        return jsonify([])
    df = load_df()
    q_low = q.lower()
    mask = df["Title"].astype(str).str.lower().str.contains(q_low, na=False) | \
           df["Author"].astype(str).str.lower().str.contains(q_low, na=False)
    results = df[mask]
    return jsonify(results.to_dict(orient="records"))

# This is the endpoint the frontend calls when user clicks a card
@app.route("/api/is_available")
def api_is_available():
    title_q = request.args.get("title", "").strip()
    if not title_q:
        return jsonify({"found": False, "error": "missing title parameter"}), 400

    df = load_df()
    q_lower = title_q.lower()

    # 1) Try exact title match (case-insensitive)
    exact_mask = df["Title"].astype(str).str.strip().str.lower() == q_lower
    if exact_mask.any():
        row = df[exact_mask].iloc[0]
        return jsonify({"found": True, "title": row["Title"], "available": row["Available"]})

    # 2) Partial match on Title or Author
    mask = df["Title"].astype(str).str.lower().str.contains(q_lower, na=False) | \
           df["Author"].astype(str).str.lower().str.contains(q_lower, na=False)
    if mask.any():
        row = df[mask].iloc[0]
        return jsonify({"found": True, "title": row["Title"], "available": row["Available"]})

    return jsonify({"found": False})

if __name__ == "__main__":
    # Run with debug off if you prefer; debug=True restarts on save which is convenient
    app.run(debug=True, host="127.0.0.1", port=5000)
