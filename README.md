# Codes HTTP

Un assistant local pour comprendre les codes HTTP de trois RFC. Posez une question en anglais, puis ouvrez la page citée ou les deux passages retrouvés.

## Lancer le projet

Avec Python 3.12, dans le dossier du dépôt, sous Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python modeles.py
.\.venv\Scripts\python app.py
```

Sous Linux ou macOS, remplacez `.\.venv\Scripts\python` par `.venv/bin/python` et utilisez `python3.12` pour créer l’environnement.

Ouvrez [localhost:5000](http://127.0.0.1:5000). Essayez *What do HTTP 429 and 431 mean?* Le premier lancement crée `index.npz`. La session garde les échanges jusqu’à leur effacement ou l’arrêt du serveur.

Le téléchargement initial des modèles représente environ 930 Mo. Le script vérifie leurs empreintes SHA-256. Ensuite, tout fonctionne sur CPU, hors ligne et sans clé API.

## Corpus

Les PDF reprennent le texte intégral et les sauts de page des fichiers du RFC Editor. Les numéros de page correspondent aux originaux.

| Document | Sujet | Pages |
| --- | --- | ---: |
| [RFC 6585](https://www.rfc-editor.org/rfc/rfc6585.txt) | Codes 428, 429, 431 et 511 | 10 |
| [RFC 7538](https://www.rfc-editor.org/rfc/rfc7538.txt) | Redirection permanente, 308 | 6 |
| [RFC 7725](https://www.rfc-editor.org/rfc/rfc7725.txt) | Accès refusé pour raisons légales, 451 | 5 |

## Fonctionnement

- Dans `rag.py`, `charger` et `extraire` utilisent pypdf pour conserver les pages. `decouper` découpe chaque section par page en blocs de 64 mots avec 12 mots communs.
- `Encodeur.encoder` utilise [MiniLM multilingue](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2) pour comparer les formulations. `Index.indexer` stocke 95 vecteurs de 384 dimensions et leurs textes dans NumPy. À cette échelle, la comparaison exhaustive suffit.
- `Index.rechercher` classe les passages par cosinus et favorise les codes cités et leurs définitions. Pour une comparaison, il réserve une place par code dans le Top 2. Le diagnostic affiche les cosinus avant bonus.
- `rag.prompt` joint les deux passages et la question. Dans `generation.py`, `Qwen.generer` exécute [Qwen2.5-0.5B-Instruct](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct) avec le même moteur ONNX que MiniLM. `repondre` relie les codes de la réponse aux pages retrouvées.
- Flask (`app.py`, `accueil`) permet de consulter le corpus, les étapes intermédiaires et l’historique dans le navigateur.

## Rejouer les cinq tests

```powershell
.\.venv\Scripts\python evaluation.py
```

Le script affiche les réponses, scores et pages. Il vérifie aussi que le mot « Eiffel » est absent des PDF et que le refus ne cite aucune source. Le seuil de cosinus de 0,34 est empirique. Une question proche du sujet peut le dépasser sans que la réponse figure dans les textes. Vérifiez la page citée.
