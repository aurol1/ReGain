from math import ceil
from pathlib import Path
from unittest.mock import patch

from skillopt.datasets.base import SplitDataLoader
from skillopt.engine.trainer import ReflACTTrainer
from skillopt.envs.base import EnvAdapter
from skillopt.model import qwen_backend
from skillopt.optimizer.skill import SLOW_UPDATE_END, SLOW_UPDATE_START

from baselines.gepa import REFLECTION_TOKENS
from experiments.common import BatchExceedsBudget, StrictRolloutCounter, write_json
from experiments.hotpot import INITIAL_PROGRAM, MAX_INPUT, HotpotAdapter, StageCache

INITIAL_SKILL = (
    "\n\n".join(f"## {key}\n{text}" for key, text in INITIAL_PROGRAM.items()) + "\n\n## shared\n"
)


def configure(data, budget):
    sizes = {name: len(data[name]) for name in ("train", "validation")}
    return {
        "env": "hotpotqa",
        "model_backend": "qwen_chat",
        "optimizer_model": "qwen",
        "optimizer_backend": "qwen_chat",
        "target_backend": "qwen_chat",
        "train_size": sizes["train"],
        "batch_size": 40,
        "accumulation": 1,
        "num_epochs": ceil(budget / sizes["train"]),
        "minibatch_size": 8,
        "merge_batch_size": 8,
        "analyst_workers": 1,
        "failure_only": False,
        "edit_budget": 4,
        "min_edit_budget": 2,
        "lr_scheduler": "cosine",
        "skill_update_mode": "patch",
        "use_meta_skill": True,
        "use_slow_update": True,
        "slow_update_samples": 20,
        "slow_update_gate_with_selection": False,
        "use_gate": True,
        "gate_metric": "soft",
        "sel_env_num": sizes["validation"],
        "eval_test": False,
        "test_env_num": 0,
    }


def compile_skill(markdown):
    sections = {name: [] for name in (*INITIAL_PROGRAM, "shared")}
    active = "shared"
    for line in markdown.replace(SLOW_UPDATE_START, "## shared").replace(SLOW_UPDATE_END, "").splitlines():
        heading = line.strip().lower()
        if heading.startswith("## ") and heading[3:] in sections:
            active = heading[3:]
        else:
            sections[active].append(line)
    shared = "\n".join(sections["shared"]).strip()
    return {
        key: (("\n".join(sections[key]).strip() or initial) + "\n" + shared).strip()
        for key, initial in INITIAL_PROGRAM.items()
    }


class SkillOptHotpot(EnvAdapter):
    def __init__(self, data, stages, counter):
        self.loader = SplitDataLoader()
        self.loader._splits = {
            "train": [dict(row, id=row["_id"]) for row in data["train"]],
            "val": data["validation"],
        }
        self.task = HotpotAdapter(stages, counter.charge)
        self.counter = counter

        self.programs = []

    def setup(self, cfg):
        super().setup(cfg)
        self.analyst_workers = cfg["analyst_workers"]
        self.failure_only = cfg["failure_only"]
        self.minibatch_size = cfg["minibatch_size"]
        self.edit_budget = cfg["edit_budget"]

    def get_task_types(self):
        return sorted({row["type"] for row in self.loader.train_items})

    def get_dataloader(self):
        return self.loader

    def build_env_from_batch(self, batch, **kwargs):
        if batch.phase == "train":
            return batch.payload
        return self.build_eval_env(batch.batch_size, batch.split, batch.seed)

    def build_train_env(self, batch_size, seed, **kwargs):
        return self.loader.build_train_batch(batch_size, seed).payload

    def build_eval_env(self, env_num, split, seed, **kwargs):
        if split != "valid_seen" or env_num != len(self.loader.val_items):
            raise ValueError("SkillOpt may only use the complete validation split for gating")
        return self.loader.val_items

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        validating = env_manager is self.loader.val_items
        candidate = compile_skill(skill_content)
        batch = self.task.evaluate(env_manager, candidate, capture_traces=not validating)

        if validating:
            if not any(row["candidate"] == candidate for row in self.programs):
                kappa = self.counter.rollouts

                self.programs.append(
                    {
                        "idx": len(self.programs),
                        "kappa": kappa,
                        "candidate": candidate,
                        "val": sum(batch.scores) / len(batch.scores),
                    }
                )
        else:
            for ex, trace in zip(env_manager, batch.trajectories, strict=True):
                conversation = [
                    {"step": i, "action": stage, "env_feedback": feedback}
                    for i, (stage, feedback) in enumerate(trace["feedback"].items(), 1)
                ]
                write_json(Path(out_dir) / "predictions" / ex["_id"] / "conversation.json", conversation)
        return [
            {
                "id": ex["_id"],
                "hard": out["em"],
                "soft": out["f1"],
                "n_turns": 3,
                "task_description": ex["question"],
                "task_type": ex["type"],
            }
            for ex, out in zip(env_manager, batch.outputs, strict=True)
        ]


def optimizer_prompt(tokenizer, system, user, limit):
    prefix = system + "\n\nPreserve the headings ## paragraph, ## evidence, ## answer and ## shared. "
    prefix += (
        "Append only general guidance. Never copy examples or answers. "
        f"Return concise valid JSON within {limit} tokens.\n\n"
    )
    room = MAX_INPUT - 64 - len(tokenizer.encode(prefix, add_special_tokens=False))
    ids = tokenizer.encode(user, add_special_tokens=False)
    if len(ids) > room:
        if room < 512:
            raise ValueError("SkillOpt system prompt exceeds the input window")
        head = min(768, room // 3)
        user = tokenizer.decode(ids[:head]) + "\n[...]\n" + tokenizer.decode(ids[-(room - head) :])
    return prefix + user


def search_skillopt(model, seed, task, reflector, data, budget, run_dir, usage):
    counter = StrictRolloutCounter(budget)
    adapter = SkillOptHotpot(data, StageCache(task.generate), counter)
    initial = run_dir / "initial_skill.md"
    initial.write_text(INITIAL_SKILL, encoding="utf-8")
    cfg = {
        **configure(data, budget),
        "seed": seed,
        "target_model": model,
        "skill_init": str(initial),
        "out_root": str(run_dir / "skillopt"),
    }
    failures = []

    def local_chat(system, user, stage, **kwargs):
        try:
            prompt = optimizer_prompt(reflector.tokenizer, system, user, REFLECTION_TOKENS)
            with usage.in_phase("search_reflection"):
                text = reflector.generate([prompt], REFLECTION_TOKENS)[0]
            return text, {}
        except Exception as exc:
            failures.append(exc)
            raise

    with patch.object(qwen_backend, "chat_optimizer", local_chat):
        try:
            ReflACTTrainer(cfg, adapter).train()
        except BatchExceedsBudget:
            pass
    if failures:
        raise RuntimeError("Local SkillOpt inference failed") from failures[0]
    return adapter.programs, counter.rollouts
