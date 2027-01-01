"""Turns texts into vectors, on this computer or with OpenAI."""
import hashlib
import io
import tarfile
import urllib.request
from collections.abc import Callable

import numpy as np

from assistant.config import DATA

Embed = Callable[[list[str]], np.ndarray]

BATCH = 32
# all-MiniLM-L6-v2, the same file that ChromaDB downloads.
MODEL_ADDRESS = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MODEL_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"


def _normalized(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def local() -> Embed:
    import onnxruntime
    from tokenizers import Tokenizer

    folder = DATA / "model"
    if not (folder / "onnx" / "model.onnx").exists():
        print("Downloading the embedding model (80 MB)...")
        with urllib.request.urlopen(MODEL_ADDRESS) as response:
            packed = response.read()
        if hashlib.sha256(packed).hexdigest() != MODEL_SHA256:
            raise RuntimeError("The embedding model was damaged on the way. Try again.")
        with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
            archive.extractall(folder, filter="data")

    tokenizer = Tokenizer.from_file(str(folder / "onnx" / "tokenizer.json"))
    tokenizer.enable_truncation(256)
    tokenizer.enable_padding()
    session = onnxruntime.InferenceSession(str(folder / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"])

    def embed(texts: list[str]) -> np.ndarray:
        parts = []
        for start in range(0, len(texts), BATCH):
            encoded = tokenizer.encode_batch(texts[start:start + BATCH])
            ids = np.array([e.ids for e in encoded], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
            hidden = session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            parts.append((hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True))
        return _normalized(np.concatenate(parts))

    return embed


def openai() -> Embed:
    from openai import OpenAI

    client = OpenAI()

    def embed(texts: list[str]) -> np.ndarray:
        parts = []
        for start in range(0, len(texts), BATCH):
            batch = [text[:8000] for text in texts[start:start + BATCH]]
            parts += [item.embedding for item in client.embeddings.create(model="text-embedding-3-small", input=batch).data]
        return _normalized(np.array(parts))

    return embed


def get(name: str) -> Embed:
    return {"local": local, "openai": openai}[name]()
