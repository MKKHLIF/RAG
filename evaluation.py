"""Rejouer les cinq cas de la fiche sur le corpus local."""
from generation import Qwen, repondre
from rag import Index, REFUS

QUESTIONS = [
    "What does HTTP 429 mean?",
    "What does HTTP 451 mean?",
    "What do HTTP 429 and 431 mean?",
    "Which redirect code means a page has moved to a new address for good?",
    "How tall is the Eiffel Tower?",
]


if __name__ == "__main__":
    index, llm = Index(), Qwen()
    print(index.vecteurs.shape, "— vecteurs et dimensions")
    brut = " ".join(page.extract_text() for pdf in index.docs.values() for page in pdf.pages)
    assert "eiffel" not in brut.lower()
    for i, q in enumerate(QUESTIONS, 1):
        tour = repondre(q, index, llm)
        print(f"\nT{i} · {q}")
        print(tour["reponse"])
        print("Top 2", [(p["id"], p["score"]) for p in tour["passages"]])
        print("Sources", [(p["source"], p["page"]) for p in tour["sources"]], flush=True)
        if i == 5:
            assert tour["reponse"] == REFUS and not tour["sources"]
        else:
            assert tour["sources"] and tour["reponse"] != REFUS
        if i == 3:
            assert {p["page"] for p in tour["passages"]} == {3, 4}
