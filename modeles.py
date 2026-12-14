"""Téléchargement vérifié des deux modèles publics, sans clé."""
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

BASE = Path(__file__).resolve().parent / "models"
MINILM = "Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/2c4055b12046f11709e9df2c122e59ffbdc2f900"
QWEN = "onnx-community/Qwen2.5-0.5B-Instruct/resolve/22942cb7d7ba4cc81bb4673549ca4d4614469b5e"
FICHIERS = {
    "tokenizer.json": (MINILM + "/tokenizer.json", "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441"),
    "model_quantized.onnx": (MINILM + "/onnx/model_quantized.onnx", "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc"),
    "qwen.json": (QWEN + "/tokenizer.json", "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf"),
    "qwen4.onnx": (QWEN + "/onnx/model_q4.onnx", "09235a3b1c135cd04ef570e5053b5c079e028078a2cc5f76ba6a251e91bf3296"),
}


def valide(fichier, empreinte):
    if not fichier.is_file():
        return False
    with fichier.open("rb") as flux:
        return file_digest(flux, "sha256").hexdigest() == empreinte


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True)
    for nom, (url, empreinte) in FICHIERS.items():
        cible = BASE / nom
        if not valide(cible, empreinte):
            print("Téléchargement de", nom, flush=True)
            temp = BASE / (nom + ".part")
            with urlopen("https://huggingface.co/" + url, timeout=600) as src, temp.open("wb") as dst:
                copyfileobj(src, dst, length=1024 * 1024)
            if not valide(temp, empreinte):
                raise ValueError(f"Fichier incomplet ou modifié : {nom}")
            temp.replace(cible)
        print(nom, "OK")
