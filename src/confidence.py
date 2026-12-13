from src.schemas import InsightConfidence


def confidence_for_count(n_postings: int) -> InsightConfidence:
    if n_postings >= 20:
        return InsightConfidence.HIGH
    if n_postings >= 5:
        return InsightConfidence.MEDIUM
    return InsightConfidence.LOW
