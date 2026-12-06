from pydantic import BaseModel, Field

from researchpilot_rl.retrieval.hybrid import title_similarity, titles_in_question

ABSTAIN = "INSUFFICIENT_EVIDENCE"


class Citation(BaseModel):
    chunk_id: str
    source: str
    quote: str


class Answer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    answerer: str = "metadata_extractive_v1"


def requested_field(question):
    question = question.casefold()
    if "year" in question:
        return "year"
    if "author" in question or "researcher" in question:
        return "first_author"
    if "doi" in question:
        return "doi"
    if "venue" in question or "journal" in question:
        return "venue"
    return None


def coverage(question, documents):
    titles = titles_in_question(question)
    if not titles:
        return 0.0
    return sum(
        any(title_similarity(title, doc["title"]) >= 0.9 for doc in documents)
        for title in titles
    ) / len(titles)


def answer_from_evidence(question, documents):
    """Only read chunks supplied here are visible. Gold QA records are never used."""
    field, titles = requested_field(question), titles_in_question(question)
    if field is None or not titles:
        return Answer(answer=ABSTAIN)
    values, citations = [], []
    for title in titles:
        matches = sorted(
            documents, key=lambda doc: -title_similarity(title, doc["title"])
        )
        if not matches or title_similarity(title, matches[0]["title"]) < 0.9:
            return Answer(answer=ABSTAIN)
        doc = matches[0]
        value = doc.get(field, "unknown")
        if value == "unknown":
            return Answer(answer=ABSTAIN)
        values.append(value)
        citations.append(
            Citation(chunk_id=doc["id"], source=doc["source"], quote=doc["text"])
        )
    return Answer(answer="; ".join(values), citations=citations)
