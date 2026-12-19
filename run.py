import argparse
import json
from pathlib import Path

from core.search import search
from experiments.common import MODELS, LocalModel, TokenUsage, summarize_outputs, validation_first, write_json
from experiments.hotpot import INITIAL_PROGRAM, HotpotAdapter, StageCache

METHODS = (
    "initial",
    "gepa",
    "gepa-merge",
    "skillopt",
    "regain",
    "regain-no-reference",
    "regain-no-coverage",
)
SEARCH_SEEDS = {
    "llama": (17, 43),
    "qwen": (43, 297),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("dataset.json"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--method", choices=METHODS, default="regain")
    parser.add_argument(
        "--seed", type=int, help="Run a single search with this seed. Omit to run both seeds for the model."
    )
    parser.add_argument("--budget", type=int, default=16384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.method == "initial" or args.seed is not None:
        run_once(args, data, args.seed, args.output)
        return

    for seed in SEARCH_SEEDS[args.model]:
        run_once(args, data, seed, args.output / f"{args.model}-{seed}")


def run_once(args, data, seed, output):
    output.mkdir(parents=True, exist_ok=True)
    if args.method != "initial":
        print(f"Running {args.method} with {args.model}, seed {seed} -> {output}", flush=True)
    usage = TokenUsage()
    task = LocalModel(args.model, usage)
    result = {"method": args.method, "model": args.model}
    if args.method == "initial":
        candidate = dict(INITIAL_PROGRAM)
    else:
        reflector = task if args.model == "qwen" else LocalModel("qwen", usage)
        search_data = {split: data[split] for split in ("train", "validation")}
        if args.method == "skillopt":
            from baselines.skillopt_search import search_skillopt

            programs, rollouts = search_skillopt(
                args.model, seed, task, reflector, search_data, args.budget, output, usage
            )
        else:
            programs, rollouts = search(args.method, seed, task, reflector, search_data, args.budget, usage)
        del reflector
        best = validation_first(programs)
        candidate = best["candidate"]
        result.update(seed=seed, rollouts=rollouts, validation_f1=best["val"], search_tokens=usage.snapshot())
        write_json(output / "programs.json", programs)

    with usage.in_phase("test"):
        adapter = HotpotAdapter(StageCache(task.generate), lambda count: None)
        outputs = adapter.evaluate(data["test"], candidate).outputs
    result.update(candidate=candidate, test=summarize_outputs(outputs))
    write_json(output / "predictions.json", outputs)
    write_json(output / "results.json", result)


if __name__ == "__main__":
    main()
