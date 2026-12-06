import copy

from researchpilot_rl.agent.answer import answer_from_evidence


def replay(index, question, events):
    """Reconstruct read evidence and answer from recorded successful tool outputs.

    No live reruns, gold answers, or benchmark access. Detect forged read records.
    """
    evidence, calls = [], 0
    for event in events:
        calls += event["attempts"]
        if calls > 8 or calls != event["calls"]:
            raise ValueError("Invalid trace budget")
        if event["ok"] and event["name"] == "ReadChunk":
            doc = event["observation"]
            if doc != index.by_id.get(doc["id"]):
                raise ValueError("Trace chunk differs from indexed source")
            if doc["id"] not in {row["id"] for row in evidence}:
                evidence.append(copy.deepcopy(doc))
    return answer_from_evidence(question, evidence)
