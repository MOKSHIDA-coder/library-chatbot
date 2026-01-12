from flask import Flask, render_template, request, jsonify
import pandas as pd

app = Flask(__name__)

# Load CSV
df = pd.read_csv("data.csv")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "").lower()

    for _, row in df.iterrows():
        if row["Title"].lower() in user_msg:
            available = row["Total"] - row["Issued"]
            return jsonify({
                "reply": f"""
<b>{row['Title']}</b><br>
Author: {row['Author']}<br>
Total copies: {row['Total']}<br>
Issued: {row['Issued']}<br>
<b>Available: {available}</b>
"""
            })

    if "who is" in user_msg or "abdul kalam" in user_msg:
        return jsonify({
            "reply": "A.P.J. Abdul Kalam was an Indian aerospace scientist and the 11th President of India."
        })

    return jsonify({"reply": "Sorry, I couldn’t find that book."})

if __name__ == "__main__":
    app.run(debug=True)
