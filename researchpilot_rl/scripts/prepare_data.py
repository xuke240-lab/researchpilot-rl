"""Public CC0 research metadata; no copyrighted abstracts or paper full text.

Questions are programmatically generated bibliography QA, NOT expert paper-reading
QA. Splits group on work ID. Held-out questions/answers never enter retrieval.
"""

import argparse
import json
import random
from pathlib import Path

import requests
from researchpilot_rl.retrieval.bm25 import tokenize

from researchpilot_rl.io import DATA, sha256, write_json, write_jsonl


def prepare(raw_path="data/openalex_raw.json"):
    raw_path = Path(raw_path)
    if not raw_path.exists():
        response = requests.get(
            "https://api.openalex.org/works",
            params={
                "search": "machine learning",
                "per-page": 150,
                "sort": "cited_by_count:desc",
                "select": "id,doi,title,publication_year,authorships,primary_location",
            },
            timeout=60,
        )
        response.raise_for_status()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(response.content)
    records = json.loads(raw_path.read_text(encoding="utf-8"))["results"]
    documents = []
    for work in records:
        if (
            not work.get("title")
            or not work.get("authorships")
            or not work.get("publication_year")
        ):
            continue
        author = work["authorships"][0]["author"]["display_name"]
        source = (work.get("primary_location") or {}).get("source") or {}
        documents.append(
            dict(
                id=work["id"].rsplit("/", 1)[-1],
                title=work["title"].replace('"', "'"),
                year=str(work["publication_year"]),
                first_author=author,
                venue=source.get("display_name") or "unknown",
                doi=work.get("doi") or "unknown",
                source=work["id"],
                license="CC0",
                text="",
            )
        )
    # A work can have multiple OpenAlex IDs/editions with the same title. Grouping
    # on ID alone would leak duplicate questions across splits and create ambiguous
    # author/year labels. Deduplicate normalized titles BEFORE constructing splits.
    unique_titles = {}
    for doc in sorted(documents, key=lambda doc: doc["id"]):
        unique_titles.setdefault(" ".join(tokenize(doc["title"])), doc)
    documents = list(unique_titles.values())
    random.Random(31415).shuffle(documents)
    if len(documents) < 130:
        raise ValueError("Need at least 130 distinct works for the fixed split")
    for doc in documents:
        doc["text"] = (
            f"Title: {doc['title']}\nPublication year: {doc['year']}\nFirst author: {doc['first_author']}\nVenue: {doc['venue']}\nDOI: {doc['doi']}"
        )
    groups = {
        "train": documents[:60],
        "validation": documents[60:80],
        "test": documents[80:130],
    }
    qa = []
    for split, docs in groups.items():
        # Each document appears in exactly one QA split, including multihop pairs.
        for index, doc in enumerate(docs):
            title = doc["title"]
            first = dict(
                id=f"{split}-{index:03}-year",
                split=split,
                difficulty="singlehop",
                question=f'What is the publication year of "{title}"?',
                answer=doc["year"],
                evidence_ids=[doc["id"]],
                group_ids=[doc["id"]],
            )
            if index % 5 == 0:
                other = docs[(index + 1) % len(docs)]
                second = dict(
                    id=f"{split}-{index:03}-pair",
                    split=split,
                    difficulty="multihop",
                    question=f'Who are the first authors of "{title}" and "{other["title"]}"?',
                    answer=f"{doc['first_author']}; {other['first_author']}",
                    evidence_ids=[doc["id"], other["id"]],
                    group_ids=[doc["id"], other["id"]],
                )
            elif index % 5 == 1:
                second = dict(
                    id=f"{split}-{index:03}-unknown",
                    split=split,
                    difficulty="no_answer",
                    question=f'What is the DOI of "Uncatalogued ResearchPilot Study {split} {index}"?',
                    answer="INSUFFICIENT_EVIDENCE",
                    evidence_ids=[],
                    group_ids=[doc["id"]],
                )
            else:
                second = dict(
                    id=f"{split}-{index:03}-author",
                    split=split,
                    difficulty="singlehop",
                    question=f'Identify the lead researcher for "{title}".',
                    answer=doc["first_author"],
                    evidence_ids=[doc["id"]],
                    group_ids=[doc["id"]],
                )
            qa.extend((first, second))
    write_jsonl(DATA / "corpus.jsonl", documents)
    write_jsonl(DATA / "qa.jsonl", qa)
    write_jsonl(
        DATA.parent / "eval/benchmark.jsonl",
        [row for row in qa if row["split"] == "test"],
    )
    split_groups = {
        split: sorted(doc["id"] for doc in docs) for split, docs in groups.items()
    }
    write_json(
        DATA / "manifest.json",
        dict(
            source="https://api.openalex.org/works?search=machine%20learning",
            license="CC0",
            license_url="https://github.com/ourresearch/openalex-docs/blob/main/license.md",
            raw_sha256=sha256(raw_path),
            corpus_sha256=sha256(DATA / "corpus.jsonl"),
            qa_sha256=sha256(DATA / "qa.jsonl"),
            split_seed=31415,
            groups=split_groups,
            counts={
                split: sum(row["split"] == split for row in qa) for split in groups
            },
            limitation="Templated bibliographic QA on public research metadata; not reading comprehension or an external benchmark.",
        ),
    )
    # Train-only SFT instructions; evaluation groups are entirely separate.
    examples = []
    actions = ["Search", "ReadChunk", "RewriteQuery", "Rerank", "Finish"]
    for index in range(300):
        doc = groups["train"][index % 60]
        action = actions[index // 60]
        arguments = (
            {"query": doc["title"]}
            if action in ("Search", "RewriteQuery")
            else ({"chunk_id": doc["id"]} if action == "ReadChunk" else {})
        )
        context = f'Question: What is the publication year of "{doc["title"]}"?\n'
        if action == "Search":
            context += "State: no search has been performed. Search for the paper."
        if action == "ReadChunk":
            context += f"State: candidate chunk {doc['id']} has not been read. Read it."
        if action == "RewriteQuery":
            context += "State: search failed. Rewrite using only the paper title."
        if action == "Rerank":
            context += "State: several retrieved candidates. Rerank the candidates."
        if action == "Finish":
            context += "State: all required evidence read. Finish the answer."
        examples.append(
            dict(
                id=f"tool-{index:03}",
                group_id=doc["id"],
                prompt=context,
                response=json.dumps(
                    {"name": action, "arguments": arguments}, ensure_ascii=False
                ),
                split="validation" if index % 60 >= 50 else "train",
            )
        )
    # This split is by work ID, not random rows, and has 50 held-out examples.
    write_jsonl(DATA / "tool_sft.jsonl", examples)
    return dict(documents=len(documents), qa=len(qa), sft=len(examples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/openalex_raw.json")
    print(prepare(parser.parse_args().raw))
