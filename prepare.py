import argparse
import json
import random
from pathlib import Path

from experiments.common import MODELS, write_json
from experiments.hotpot import INITIAL_PROGRAM, MAX_CONTEXT_TOKENS, model_message, paragraph_input

TRAIN_FILE = "hotpot_train_v1.1.json"
DEV_FILE = "hotpot_dev_distractor_v1.json"


def prepare(data_dir, data_seed, tokenizers, excluded_dev_ids):
    rng = random.Random(data_seed)

    def eligible(example):
        if len(example["context"]) < 2:
            return False
        text = model_message("paragraph", INITIAL_PROGRAM["paragraph"], paragraph_input(example))
        return all(
            len(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                )
            )
            <= MAX_CONTEXT_TOKENS
            for tokenizer in tokenizers
        )

    train = json.loads((data_dir / TRAIN_FILE).read_text(encoding="utf-8"))
    groups = {}
    for index, row in enumerate(train):
        groups.setdefault(row["type"], []).append(index)
    for group in groups.values():
        rng.shuffle(group)
    result = {}
    for split, count in (("train", 2048), ("validation", 256)):
        accepted = []
        types = sorted(groups)
        while len(accepted) < count:
            group = groups[types[len(accepted) % len(types)]]
            if not group:
                raise ValueError(f"Too few {split} examples in {TRAIN_FILE}")
            example = train[group.pop()]
            if eligible(example):
                accepted.append(example)
        result[split] = accepted

    dev = json.loads((data_dir / DEV_FILE).read_text(encoding="utf-8"))
    result["test"] = [row for row in dev if row["_id"] not in excluded_dev_ids and eligible(row)]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--data-seed", type=int, required=True, metavar="DATA_SEED")
    parser.add_argument("--exclude", type=Path, help="JSON array of development question IDs to exclude")
    parser.add_argument("--output", type=Path, default=Path("dataset.json"))
    args = parser.parse_args()

    from transformers import AutoTokenizer

    excluded = set(json.loads(args.exclude.read_text(encoding="utf-8"))) if args.exclude else set()
    tokenizers = [AutoTokenizer.from_pretrained(model, local_files_only=True) for model in MODELS.values()]
    write_json(args.output, prepare(args.data_dir, args.data_seed, tokenizers, excluded))


if __name__ == "__main__":
    main()
