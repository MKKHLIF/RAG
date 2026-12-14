"""Décodage glouton de Qwen avec réutilisation du cache d'attention."""
import re

import numpy as np
from tokenizers import Tokenizer

from rag import MODELS, REFUS, prompt, session

SEUIL = 0.34
CONSIGNE = (
    "Answer the question in one short sentence using only the context. "
    "If the answer is missing, say UNKNOWN."
)


class Qwen:
    def __init__(self):
        self.tok = Tokenizer.from_file(str(MODELS / "qwen.json"))
        self.modele = session("qwen4.onnx")

    def generer(self, demande):
        message = (f"<|im_start|>system\n{CONSIGNE}<|im_end|>\n"
                   f"<|im_start|>user\n{demande}<|im_end|>\n<|im_start|>assistant\n")
        ids = self.tok.encode(message).ids
        cache = {x.name: np.empty((1, x.shape[1], 0, x.shape[3]), dtype=np.float32)
                 for x in self.modele.get_inputs() if x.name.startswith("past_key_values")}
        resultat = []
        pos = 0
        for _ in range(80):
            fin = pos + len(ids)
            entrees = dict(input_ids=np.array([ids], dtype=np.int64),
                           attention_mask=np.ones((1, fin), dtype=np.int64),
                           position_ids=np.arange(pos, fin, dtype=np.int64)[None, :])
            logits, *sorties = self.modele.run(None, {**entrees, **cache})
            token = int(logits[0, -1].argmax())
            if token in (151643, 151645):
                break
            resultat.append(token)
            cache = dict(zip(cache, sorties, strict=True))
            pos, ids = fin, [token]
        return self.tok.decode(resultat).strip()


def repondre(question, index, llm):
    passages = index.rechercher(question)
    codes = set(re.findall(r"\b[1-5]\d\d\b", question))
    present = " ".join(p["texte"] for p in passages)
    refus = dict(question=question, reponse=REFUS, sources=[], passages=passages)
    if max(p["score"] for p in passages) < SEUIL or any(c not in present for c in codes):
        return refus
    texte = llm.generer(prompt(question, passages))
    if not texte or "UNKNOWN" in texte.upper():
        return refus
    # Rattacher chaque code de la réponse à son passage le mieux classé.
    sources = []
    for code in dict.fromkeys(re.findall(r"\b[1-5]\d\d\b", texte)):
        p = next((p for p in passages if re.search(rf"\b{code}\b", p["texte"])), None)
        if p is None:
            return refus
        if p not in sources:
            sources.append(p)
    if not sources:
        sources = passages
    sources = [dict(numero=n, **p) for n, p in enumerate(sources, 1)]
    return dict(question=question, reponse=texte, sources=sources, passages=passages)
