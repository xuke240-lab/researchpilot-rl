import argparse
import json

from researchpilot_rl.retrieval.hybrid import default_index
from researchpilot_rl.rl.baselines import Baseline, run_episode
from researchpilot_rl.rl.env import ToolEnv
from researchpilot_rl.rl.networks import LearnedPolicy


def ask(question, checkpoint=None):
    env = ToolEnv(default_index())
    policy = LearnedPolicy.load(checkpoint) if checkpoint else Baseline("heuristic")
    answer, state = run_episode(env, {"question": question}, policy)
    return dict(
        **answer.model_dump(),
        calls=state.calls,
        trace=[
            dict(
                tool=row["name"],
                arguments=row["arguments"],
                ok=row["ok"],
                error=row["error"],
            )
            for row in state.history
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    if args.question:
        print(
            json.dumps(
                ask(args.question, args.checkpoint), indent=2, ensure_ascii=False
            )
        )
    else:
        print(
            'Enter a metadata question, e.g. What is the publication year of "Machine learning"? Type quit to exit.'
        )
        while True:
            try:
                question = input("> ").strip()
            except EOFError:
                break
            if question.casefold() in ("quit", "exit"):
                break
            if question:
                print(
                    json.dumps(
                        ask(question, args.checkpoint), indent=2, ensure_ascii=False
                    )
                )
