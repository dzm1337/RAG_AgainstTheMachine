import json
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.models import Chunk, MinimalSource

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

Array: TypeAlias = npt.NDArray[np.float32]


class VectorIndex(NamedTuple):
    embeddings: Array
    sources: list[MinimalSource]
    dim: int
    model_name: str


class Index(NamedTuple):
    vocab: dict[str, int]  # every different term in the corpus
    idxptr: Array  # where each term's postings start and end
    doc_ids: Array
    tfs: Array  # frequency of a term appears in one document
    idf: Array  # how much a term is worth (rare = high)
    doc_len: Array  # accumulate the length of each chunk
    avgdl: float  # average document length
    sources: list[MinimalSource]

    @property
    def n_chunks(self) -> int:
        """Number of indexed chunks"""
        return len(self.doc_len)

    def postings(self, term_id: int) -> tuple[Array, Array]:
        """
        Documents containing 'term' and their term frequencies
        Term X occurs in document Y, tf times.
        """
        start, end = self.idxptr[term_id], self.idxptr[term_id + 1]
        return self.doc_ids[start:end], self.tfs[start:end]


def split_identifier(word: str) -> list[str]:
    return PARTS.findall(word)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in WORD_RE.findall(text):
        tokens.append(word.lower())
        parts = split_identifier(word)
        if len(parts) > 1:
            tokens.extend(part.lower() for part in parts)
    return tokens


def build_index(
    chunks: list[Chunk], tokenizer: Callable[[str], list[str]] = tokenize
) -> Index:
    """build the inverted index over the chunks"""
    vocab: dict[str, int] = {}
    term_ids: list[int] = []
    doc_ids: list[int] = []
    tfs: list[int] = []
    doc_len = np.zeros(len(chunks), dtype=np.int32)
    sources: list[MinimalSource] = []

    for doc_id, chunk in enumerate(tqdm(chunks, desc="indexing")):
        tokens = tokenizer(chunk.index_text)
        doc_len[doc_id] = len(tokens)
        sources.append(
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
        )
        for term, tf in Counter(tokens).items():
            term_ids.append(vocab.setdefault(term, len(vocab)))
            doc_ids.append(doc_id)
            tfs.append(tf)

    return pack_postings(vocab, term_ids, doc_ids, tfs, doc_len, sources)


def pack_postings(
    vocab: dict[str, int],
    term_ids: list[int],
    doc_ids: list[int],
    tfs: list[int],
    doc_len: Array,
    sources: list[MinimalSource],
) -> Index:
    """
    Group (term, document, tf) into CSR (Compressed Sparse Row) arrays

    sort them by term id puts each term's postings together, so idxptr
    only has to remember where each block starts. Using stable sort
    we keep doc_ids ascending inside a block

    df: with one posting per term-document pair, counting term ids counts
    documents. idf is derived from it here.
    """
    n_terms = len(vocab)
    n_docs = len(doc_len)
    terms = np.asarray(term_ids, dtype=np.int32)
    order = np.argsort(terms, kind="stable")

    df = np.bincount(terms, minlength=n_terms)
    idxptr = np.zeros(n_terms + 1, dtype=np.int64)
    np.cumsum(df, out=idxptr[1:])

    return Index(
        vocab=vocab,
        idxptr=idxptr,
        doc_ids=np.asarray(doc_ids, np.int32)[order],
        tfs=np.asarray(tfs, np.int32)[order],
        idf=np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)),
        doc_len=doc_len,
        avgdl=float(doc_len.mean()) if n_docs else 0.0,
        sources=sources,
    )


def save_index(index: Index, directory: str | Path) -> None:
    """
    Save index in directory as files

    Numeric arrays go to 'postings.npz' the terms to 'vocab.json'
    in term-id order, the document locations to 'sources.json'

    .npz is a zip archive holding one .npy per array each .npy
    """
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    np.savez(
        path / "postings.npz",
        idxptr=index.idxptr,
        doc_ids=index.doc_ids,
        tfs=index.tfs,
        idf=index.idf,
        doc_len=index.doc_len,
    )   # type: ignore[no-untyped-call]
    terms = list(index.vocab)
    (path / "vocab.json").write_text(json.dumps(terms), encoding="utf-8")
    (path / "sources.json").write_text(
        json.dumps([src.model_dump() for src in index.sources]),
        encoding="utf-8",
    )


def load_index(directory: str | Path) -> Index:
    """Load an index written by save_index"""

    path = Path(directory)
    with np.load(
        path / "postings.npz"
    ) as arrays:   # type: ignore[no-untyped-call]
        idxptr = arrays["idxptr"]
        doc_ids = arrays["doc_ids"]
        tfs = arrays["tfs"]
        idf = arrays["idf"]
        doc_len = arrays["doc_len"]
    terms = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
    raw = json.loads((path / "sources.json").read_text(encoding="utf-8"))
    return Index(
        vocab={term: i for i, term in enumerate(terms)},
        idxptr=idxptr,
        doc_ids=doc_ids,
        tfs=tfs,
        idf=idf,
        doc_len=doc_len,
        avgdl=float(doc_len.mean()) if len(doc_len) else 0.0,
        sources=[MinimalSource(**item) for item in raw],
    )


def _bm25_scored(
    index: Index,
    query: str,
    k1: float = 1.2,
    b: float = 0.75,
    tokenizer: Callable[[str], list[str]] = tokenize,
) -> list[tuple[int, float]]:
    scores = np.zeros(index.n_chunks, np.float32)
    for term in tokenizer(query):
        term_id = index.vocab.get(term, None)
        if term_id is None:
            continue
        docs, tf = index.postings(term_id)
        dl = index.doc_len[docs]
        denom = tf + k1 * (1 - b + b * dl / index.avgdl)
        scores[docs] += index.idf[term_id] * tf * (k1 + 1) / denom
    order = np.argsort(scores)[::-1]
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


@lru_cache(maxsize=1)
def load_embedding() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


def bm25(
    index: Index,
    query: str,
    k1: float = 1.2,
    b: float = 0.75,
    top_k: int = 10,
    tokenizer: Callable[[str], list[str]] = tokenize,
) -> list[MinimalSource]:
    scored = _bm25_scored(index, query, k1, b, tokenizer)
    return [index.sources[i] for i, _ in scored[:top_k]]


def rrf(
    rankings: list[list[tuple[int, float]]], c: int = 60
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion"""
    fused: dict[int, float] = {
        doc_id: 0.0 for ranking in rankings for doc_id, score in ranking
    }
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking):
            fused[doc_id] += 1 / (c + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


def save_index_vector(v_index: VectorIndex, directory: str | Path) -> None:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    np.save(
        path / "embeddings.npy", v_index.embeddings
    )   # type: ignore[no-untyped-call]
    model_name_and_dim = {
        "dim": v_index.dim,
        "model_name": v_index.model_name,
    }
    (path / "embed.json").write_text(
        json.dumps(model_name_and_dim), encoding="utf-8"
    )


def load_index_vector(directory: str | Path) -> VectorIndex:
    path = Path(directory)
    embeddings = np.load(
        path / "embeddings.npy"
    )  # type: ignore[no-untyped-call]
    model_name_and_dim = json.loads(
        (path / "embed.json").read_text(encoding="utf-8")
    )
    raw = json.loads((path / "sources.json").read_text(encoding="utf-8"))

    return VectorIndex(
        embeddings=embeddings,
        dim=model_name_and_dim["dim"],
        model_name=model_name_and_dim["model_name"],
        sources=[MinimalSource(**item) for item in raw],
    )


def build_index_vector(
    chunks: list[Chunk], model: SentenceTransformer
) -> VectorIndex:
    chunk_text = [c.index_text for c in chunks]
    embeddings = model.encode(
        chunk_text,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=True,
    )
    sources = []
    for chunk in tqdm(chunks, desc="Indexing Vector"):
        sources.append(
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first_character_index,
                last_character_index=chunk.last_character_index,
            )
        )
    return VectorIndex(
        embeddings=embeddings,
        sources=sources,
        dim=model.get_embedding_dimension(),
        model_name=EMBED_MODEL,
    )


def _semantic_scored(
    v_index: VectorIndex, query: str, model: SentenceTransformer
) -> list[tuple[int, float]]:
    q = model.encode([query], normalize_embeddings=True)[0]
    scores = v_index.embeddings @ q
    order = np.argsort(scores)[::-1]
    return [(int(i), float(scores[i])) for i in order]


def hybrid_search(
    index: Index,
    v_index: VectorIndex,
    model: SentenceTransformer,
    query: str,
    top_k: int = 10,
) -> list[MinimalSource]:
    reciprocal_rank_fusion = rrf(
        [_bm25_scored(index, query), _semantic_scored(v_index, query, model)]
    )
    return [
        index.sources[doc_id] for doc_id, _ in reciprocal_rank_fusion[:top_k]
    ]


if __name__ == "__main__":
    index = load_index("data/processed")
    v_index = load_index_vector("data/processed")

    print(index.n_chunks, "chunks")
    print(v_index.embeddings.shape, v_index.dim, v_index.model_name)
    assert index.n_chunks == v_index.embeddings.shape[0]

    q = "how to serve a lora adapter"
    lex = _bm25_scored(index, q)
    sem = _semantic_scored(v_index, q, load_embedding())
    print(lex[:5])
    print(sem[:5])
