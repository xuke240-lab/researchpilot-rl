import copy
import json
from pathlib import Path

import yaml

from researchpilot_rl.eval.run_eval import run as evaluate
from researchpilot_rl.io import write_json
from researchpilot_rl.rl.train import train


if __name__ == "__main__":
    base = yaml.safe_load(Path("configs/ppo.yaml").read_text(encoding="utf-8"))
    matrix = json.loads(Path("reports/rl_matrix.json").read_text(encoding="utf-8"))
    for name in ["budget_embedding", "history3"]:
        config = copy.deepcopy(base)
        if name == "budget_embedding":
            config["budget_embedding"] = True
        else:
            config["include_history"] = "last3_counts"
        train(config, f"experiments/{name}")
        scores = evaluate(f"reports/{name}", f"experiments/{name}/best.pt")
        matrix = [row for row in matrix if row["name"] != name]
        matrix.append(dict(name=name, config=config, scores=scores))
        write_json("reports/rl_matrix.json", matrix)
