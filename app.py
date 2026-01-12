from flask import Flask, request, jsonify, render_template
import pandas as pd
import os
from openai import OpenAI

app = Flask(__name__, template_folder="templates")

# Load OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CSV_PATH = "data.csv"

def load_books():
    return pd.read_csv(CSV_PATH)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "").lower()

    df = load_books()

    # 🔍 Check if user is asking about a book
    for _, row in df.iterrows():
        title = row["Title"].lower()
        if title in user_msg:
            total = int(row["Total"])
            issued = int(row["Issued"])
            available = total - issued

            return jsonify({
                "type": "book",
                "title": row["Title"],
                "author": row["Author"],
                "total": total,
                "issued": issued,
                "available": available
            })

    # 🤖 Otherwise → AI response
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful library assistant."},
                {"role": "user", "content": user_msg}
            ]
        )

        return jsonify({
            "type": "ai",
            "reply": response.choices[0].message.content
        })

    except Exception as e:
        return jsonify({
            "type": "ai",
            "reply": "Sorry, I could not answer that right now."
        })

if __name__ == "__main__":
    app.run(debug=True)
