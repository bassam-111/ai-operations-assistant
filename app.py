"""Flask web UI + JSON API for the local ops RAG assistant."""
from flask import Flask, jsonify, render_template, request

from rag import OpsAssistant

app = Flask(__name__)
assistant = OpsAssistant()


@app.route("/")
def index():
    return render_template("index.html", docs=sorted({c.doc for c in assistant.chunks}),
                           chunks=len(assistant.chunks))


@app.route("/api/ask", methods=["POST"])
def ask():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "question" not in payload:
        return jsonify({"status": "invalid", "message": "Send JSON with a 'question' field."}), 400
    result = assistant.answer(payload.get("question"))
    code = 400 if result["status"] == "invalid" else 200
    return jsonify(result), code


@app.route("/api/docs")
def docs():
    return jsonify({"documents": sorted({c.doc for c in assistant.chunks}),
                    "chunks": len(assistant.chunks),
                    "note": "All corpus documents are fictional SOPs written for this demo."})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "chunks": len(assistant.chunks)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
