from pathlib import Path

from pydantic import ValidationError
from tqdm import tqdm

from src.chunking import chunk_corpus
from src.evaluation import recall_at_k
from src.generation import generate
from src.indexing import (
    Index,
    bm25,
    build_index,
    build_index_vector,
    load_embedding,
    load_index,
    save_index,
    save_index_vector,
)
from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def _open_index(directory: str) -> Index | None:
    """Load an index, or explain why it is not there"""
    try:
        return load_index(directory)
    except FileNotFoundError:
        print(f"no index in {directory}")
        print("Build one first: make index")
        return None


def index(
    max_chunk_size: int = 2000,
    corpus_root: str = "data/raw",
    save_directory: str = "data/processed",
    semantic: bool = False,
) -> None:
    """Chunk the corpus and continues the BM25 index"""
    if not Path(corpus_root).is_dir():
        print(f"Corpus not found: {corpus_root}")
        return
    chunks = chunk_corpus(corpus_root, max_chunk_size)
    if not chunks:
        print(f"No indexable files under {corpus_root}")
        return
    if semantic:
        save_index_vector(
            build_index_vector(chunks, load_embedding()), save_directory
        )
    save_index(build_index(chunks), save_directory)
    print(f"Ingestion complete! saved in {save_directory}")


def search(query: str, k: int = 10, index_dir: str = "data/processed") -> None:
    """Print the top-k sources for a single query"""
    opened = _open_index(index_dir)
    if opened is None:
        return
    sources = bm25(opened, str(query), top_k=k)
    if not sources:
        print(f"Nothing matched found for query: {query}")
        return
    for rank, source in enumerate(sources, start=1):
        print(
            f"{rank}: {source.file_path} "
            f"[{source.first_character_index}:"
            f"{source.last_character_index}]"
        )


def search_dataset(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
    index_dir: str = "data/processed",
) -> None:
    """retrieve the top-k sources for every question in a dataset"""
    try:
        raw = Path(dataset_path).read_text(encoding="utf-8")
        dataset = RagDataset.model_validate_json(raw)
    except FileNotFoundError:
        print(f"Dataset not found: {dataset_path}")
        return
    except ValidationError as e:
        print(f"Malformed dataset {dataset_path}: {e}")
        return
    opened = _open_index(index_dir)
    if opened is None:
        return

    results = [
        MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=bm25(opened, question.question, top_k=k),
        )
        for question in tqdm(dataset.rag_questions, desc="Searching")
    ]

    output = Path(save_directory) / Path(dataset_path).name
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = StudentSearchResults(search_results=results, k=k)
    output.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved student_search_results to {output}")


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Report recall@k against a ground-truth dataset."""
    try:
        results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(encoding="utf-8")
        )
        dataset = RagDataset.model_validate_json(
            Path(dataset_path).read_text(encoding="utf-8")
        )
    except FileNotFoundError as error:
        print(f"File not found: {error.filename}")
        return
    except ValidationError as error:
        print(f"Malformed input: {error}")
        return

    for k in (1, 3, 5, 10):
        if k > results.k:
            continue
        print(f"Recall@{k}: {recall_at_k(results, dataset, k):.3f}")


def answer(query: str, k: int = 10, index_dir: str = "data/processed") -> None:
    """Answer a single query from the retrieved sources"""
    opened = _open_index(index_dir)
    if opened is None:
        return
    sources = bm25(opened, str(query), top_k=k)
    if not sources:
        print(f"Nothing matched found for query: {query}")
        return
    answer = generate(str(query), sources)
    print(answer)


def answer_dataset(
    student_search_results_path: str,
    save_directory: str = "data/output/search_results_and_answer",
) -> None:
    """Generate an answer for every question of a search results file"""
    try:
        results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        print(f"Search results not found: {student_search_results_path}")
        return
    except ValidationError as e:
        print(f"Malformed search results: {e}")
        return
    print(
        f"Loaded {len(results.search_results)} questions from "
        f"{student_search_results_path}"
    )
    answers = []
    for result in tqdm(results.search_results, desc="Answering"):
        question = result.question
        answer = generate(question, result.retrieved_sources)
        print(f"Question: {result.question}\nAnswer: {answer}")
        answers.append(
            MinimalAnswer(
                question=question,
                question_id=result.question_id,
                retrieved_sources=result.retrieved_sources,
                answer=answer,
            )
        )
    output = Path(save_directory) / Path(student_search_results_path).name
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=results.k,
    )
    output.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved student_search_results_and_answer to {output}")
