"""Interface locale de consultation des RFC."""
from secrets import token_hex
from threading import Lock

from flask import Flask, redirect, render_template, request, send_from_directory, session

from generation import Qwen, repondre
from rag import ROOT, Index, extraire

app = Flask(__name__)
app.secret_key = token_hex(32)
index = Index()
llm = Qwen()
verrou = Lock()
historiques = {}


@app.route("/", methods=["GET", "POST"])
def accueil():
    identifiant = session.setdefault("id", token_hex(16))
    historique = historiques.setdefault(identifiant, [])
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if "effacer" in request.form:
            historique.clear()
        elif 0 < len(question) <= 400:
            with verrou:
                historique.insert(0, repondre(question, index, llm))
        return redirect("/")
    return render_template("index.html", historique=historique, index=index,
                           extrait=extraire(index.docs["rfc6585.pdf"].pages[2])[:400],
                           pages=sum(len(pdf.pages) for pdf in index.docs.values()))


@app.get("/corpus/<nom>")
def document(nom):
    return send_from_directory(ROOT / "corpus", nom)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
