from io import BytesIO
from flask import Flask, jsonify, render_template, request
from rag import DocuMind

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
bot = None


def get_bot():
    global bot
    if bot is None:
        bot = DocuMind()
    return bot


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/upload")
def upload():
    file = request.files.get("pdf")
    if not file or not file.filename.lower().endswith(".pdf"):
        return jsonify(error="Choose a .pdf file."), 400
    try:
        count = get_bot().ingest(BytesIO(file.read()))
    except Exception as e:
        return jsonify(error=f"Couldn't read the PDF: {e}"), 400
    return jsonify(chunks=count, name=file.filename)


@app.post("/ask")
def ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify(error="Type a question."), 400
    try:
        return jsonify(get_bot().ask(question))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        return jsonify(error=f"Model error: {e}. Is Ollama running?"), 500


if __name__ == "__main__":
    app.run(debug=False)
