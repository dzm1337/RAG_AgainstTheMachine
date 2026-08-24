from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

IOU_THRESHOLD = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection over union of two character spans."""
    start = max(a.first_character_index, b.first_character_index)
    end = min(a.last_character_index, b.last_character_index)
    intersection = max(0, end - start)
    union = (
        (a.last_character_index - a.first_character_index)
        + (b.last_character_index - b.first_character_index)
        - intersection
    )
    return intersection / union if union else 0.0


def is_found(reference: MinimalSource, retrieved: list[MinimalSource]) -> bool:
    """Whether any retrieved source covers the reference span."""
    return any(
        source.file_path == reference.file_path
        and iou(source, reference) >= IOU_THRESHOLD
        for source in retrieved
    )


def recall_at_k(
    results: StudentSearchResults, dataset: RagDataset, k: int
) -> float:
    """Mean share of reference sources retrieved within the top k."""
    truth = {
        question.question_id: question.sources
        for question in dataset.rag_questions
        if isinstance(question, AnsweredQuestion)
    }
    scores: list[float] = []
    for result in results.search_results:
        references = truth.get(result.question_id)
        if not references:
            continue
        retrieved = result.retrieved_sources[:k]
        hits = sum(is_found(ref, retrieved) for ref in references)
        scores.append(hits / len(references))
    return sum(scores) / len(scores) if scores else 0.0
