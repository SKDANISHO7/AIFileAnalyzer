# app.py
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os, traceback, math, re

# text extraction
import fitz  # PyMuPDF
from docx import Document

# TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np

# ---------- CONFIG ----------
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
ALLOWED = {"pdf", "docx", "txt"}

# Load embedding model once (will download on first run)
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# ---------- HELPERS ----------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED

def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    text = ""
    try:
        if ext == ".pdf":
            with fitz.open(path) as doc:
                pages = [p.get_text("text") for p in doc]
                text = "\n".join(pages)
        elif ext == ".docx":
            doc = Document(path)
            text = "\n".join([p.text for p in doc.paragraphs if p.text])
        elif ext == ".txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
    except Exception:
        traceback.print_exc()
    return text.strip()

def split_sentences(text):
    # simple sentence splitter (keeps short chunks)
    # first replace newlines with space
    s = re.sub(r"\s+", " ", text).strip()
    # split on ., ?, !
    parts = re.split(r'(?<=[\.\?\!])\s+', s)
    # further split long parts into chunks ~ <800 chars
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= 800:
            chunks.append(p)
        else:
            # split by comma-like breaks
            sub = re.split(r'(?<=,)\s+', p)
            cur = ""
            for item in sub:
                if len(cur) + len(item) + 1 <= 800:
                    cur = (cur + " " + item).strip()
                else:
                    if cur:
                        chunks.append(cur)
                    cur = item
            if cur:
                chunks.append(cur)
    return chunks

# ---------- ROUTES ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file"}), 400
    filename = secure_filename(file.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(path)
    return jsonify({"file_name": filename})

# ---------- TF-IDF endpoint (fast) ----------
@app.route("/ask_tfidf", methods=["POST"])
def ask_tfidf():
    try:
        data = request.get_json(force=True)
        question = (data.get("question") or "").strip()
        file_name = (data.get("file_name") or "").strip()
        if not question or not file_name:
            return jsonify({"error": "Missing question or file_name"}), 400

        path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file_name))
        if not os.path.exists(path):
            return jsonify({"error": "File not found"}), 404

        text = extract_text(path)
        if not text:
            return jsonify({"answer": "File is empty or unreadable"}), 200

        # split into chunks/sentences
        chunks = split_sentences(text)
        if not chunks:
            return jsonify({"answer": "No text extracted"}), 200

        # vectorize chunks + question
        vectorizer = TfidfVectorizer(stop_words="english").fit(chunks + [question])
        doc_vecs = vectorizer.transform(chunks)
        q_vec = vectorizer.transform([question])
        sims = cosine_similarity(doc_vecs, q_vec).flatten()

        top_idx = sims.argsort()[::-1][:3]
        top = []
        for i in top_idx:
            if sims[i] > 0:
                top.append({"text": chunks[i], "score": float(sims[i])})

        if not top:
            return jsonify({"answer": "Not found in file."}), 200

        # Build answer: return top chunk(s)
        answer_text = "\n\n".join([t["text"] for t in top])
        return jsonify({
            "answer": answer_text,
            "method": "tfidf",
            "top": top
        })
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Server error"}), 500

# ---------- Embeddings endpoint (more accurate) ----------
@app.route("/ask_embed", methods=["POST"])
def ask_embed():
    try:
        data = request.get_json(force=True)
        question = (data.get("question") or "").strip()
        file_name = (data.get("file_name") or "").strip()
        if not question or not file_name:
            return jsonify({"error": "Missing question or file_name"}), 400

        path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file_name))
        if not os.path.exists(path):
            return jsonify({"error": "File not found"}), 404

        text = extract_text(path)
        if not text:
            return jsonify({"answer": "File is empty or unreadable"}), 200

        chunks = split_sentences(text)
        if not chunks:
            return jsonify({"answer": "No text extracted"}), 200

        # embed chunks in batches (to save memory)
        chunk_embeddings = embed_model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
        q_emb = embed_model.encode([question], show_progress_bar=False, convert_to_numpy=True)[0]

        # cosine similarity
        def cos_sim(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

        sims = [cos_sim(q_emb, emb) for emb in chunk_embeddings]
        top_idx = np.argsort(sims)[::-1][:4]
        top = []
        for i in top_idx:
            if sims[i] > 0.15:  # threshold, tuneable
                top.append({"text": chunks[i], "score": float(sims[i])})

        if not top:
            return jsonify({"answer": "Not found in file."}), 200

        answer_text = "\n\n".join([t["text"] for t in top])
        return jsonify({
            "answer": answer_text,
            "method": "embed",
            "top": top
        })

    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Server error"}), 500

if __name__ == "__main__":
    app.run(debug=True)
