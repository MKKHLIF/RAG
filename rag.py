"""Lecture des RFC, index vectoriel et recherche de passages."""
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pypdf import PdfReader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
SIZE, OVERLAP, K = 64, 12, 2
REFUS = "Le corpus ne contient pas assez d’informations pour répondre."


def charger():
    return {p.name: PdfReader(p) for p in sorted((ROOT / "corpus").glob("*.pdf"))}


def extraire(page):
    texte = page.extract_text()
    texte = re.sub(r"(?m)^RFC \d{4} +.*$|^.*\[Page \d+\]\s*$", "", texte)
    texte = re.sub(r"(?m)^.*(?:\. *){4,}.*$", "", texte)
    texte = re.sub(r"<html>.*?</html>", "", texte, flags=re.S | re.I)
    texte = re.sub(r"(?m)^(\d+\.)+\s{2,}", "\n", texte)
    return "\n".join(" ".join(s.split()) for s in texte.split("\n\n") if s.strip())


def decouper(docs):
    chunks = []
    for nom, pdf in docs.items():
        for page, feuille in enumerate(pdf.pages, 1):
            for section in extraire(feuille).splitlines():
                mots = section.split()
                for i in range(0, len(mots), SIZE - OVERLAP):
                    chunks.append(dict(id=len(chunks) + 1, source=nom, page=page,
                                       texte=" ".join(mots[i:i + SIZE])))
                    if i + SIZE >= len(mots):
                        break
    return chunks


def session(nom):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(MODELS / nom), options, providers=["CPUExecutionProvider"])


class Encodeur:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        self.tok.enable_truncation(max_length=256)
        self.modele = session("model_quantized.onnx")

    def encoder(self, textes):
        lots = []
        for i in range(0, len(textes), 16):
            tokens = self.tok.encode_batch(textes[i:i + 16])
            ids = np.array([t.ids for t in tokens], dtype=np.int64)
            masque = np.array([t.attention_mask for t in tokens], dtype=np.int64)
            sortie = self.modele.run(None, dict(input_ids=ids, attention_mask=masque,
                                                 token_type_ids=np.zeros_like(ids)))[0]
            # Moyenne des tokens utiles, puis normalisation pour le cosinus.
            v = (sortie * masque[:, :, None]).sum(1) / masque.sum(1, keepdims=True)
            lots.append(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9))
        return np.vstack(lots).astype("float32")


class Index:
    def __init__(self):
        self.docs = charger()
        self.chunks = decouper(self.docs)
        self.encodeur = Encodeur()
        self.vecteurs = self.indexer()

    def indexer(self):
        chemin = ROOT / "index.npz"
        textes = [c["texte"] for c in self.chunks]
        if chemin.exists():
            with np.load(chemin, allow_pickle=False) as fichier:
                if fichier["textes"].tolist() == textes:
                    return fichier["vecteurs"]
        vecteurs = self.encodeur.encoder(textes)
        np.savez(chemin, textes=textes, vecteurs=vecteurs)
        return vecteurs

    def rechercher(self, question):
        scores = self.vecteurs @ self.encodeur.encoder([question])[0]
        codes = list(dict.fromkeys(re.findall(r"\b[1-5]\d\d\b", question)))
        rang = scores.copy()
        for i, c in enumerate(self.chunks):
            if any(re.search(rf"\b{code}\b", c["texte"]) for code in codes):
                rang[i] += 0.2
            titre = re.match(r"^(\d{3}) .{1,55}?status code indicates", c["texte"], re.I)
            if titre and (not codes or titre[1] in codes):
                rang[i] += 0.2 if codes else 0.05
        ordre = np.argsort(-rang, kind="stable").tolist()
        choix = []
        # Donner une place à chaque code cité, même dans une comparaison.
        for code in codes:
            candidats = [i for i in ordre if re.search(rf"\b{code}\b", self.chunks[i]["texte"])]
            if candidats:
                choix.append(candidats[0])
        top = list(dict.fromkeys(choix + ordre))[:K]
        return [dict(self.chunks[i], score=round(float(scores[i]), 3)) for i in top]


def prompt(question, passages):
    contexte = "\n".join(p["texte"] for p in passages)
    return f"Context:\n{contexte}\nQuestion: {question}\nShort answer:"
