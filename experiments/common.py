import json
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

from experiments.hotpot import MAX_INPUT

MODELS = {
    "qwen": "Qwen/Qwen2.5-3B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def completion_tokens(sequences, eos_token_id):
    stops = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or ())
    return sum(next((i for i, token in enumerate(row, 1) if token in stops), len(row)) for row in sequences)


def counts(inputs, outputs):
    return {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs}


class TokenUsage:
    def __init__(self):
        self.by_phase = {}
        self.phase = "search_task"

    @contextmanager
    def in_phase(self, phase):
        previous, self.phase = self.phase, phase
        try:
            yield
        finally:
            self.phase = previous

    def record(self, model, inputs, sequences, eos_token_id):
        outputs = completion_tokens(sequences, eos_token_id)
        phase = self.by_phase.setdefault(self.phase, {})
        old = phase.get(model, counts(0, 0))
        phase[model] = counts(old["input_tokens"] + inputs, old["output_tokens"] + outputs)

    def snapshot(self):
        rows = [row for phase in self.by_phase.values() for row in phase.values()]
        observed = counts(sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows))

        return {**observed, "by_phase": {phase: dict(models) for phase, models in self.by_phase.items()}}


class LocalModel:
    def __init__(self, name, token_meter, batch_size=4):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.torch = torch
        self.token_meter = token_meter
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(MODELS[name], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODELS[name],
            local_files_only=True,
            dtype=torch.float16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "right"

    def _generate(self, messages, max_tokens):
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": message}], tokenize=False, add_generation_prompt=True
            )
            for message in messages
        ]
        inputs = self.tokenizer(
            prompts,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            max_length=MAX_INPUT,
            return_tensors="pt",
        ).to("cuda:0")
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        generated = output[:, inputs["input_ids"].size(1) :]

        sequences = generated.tolist()
        texts = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)
        self.token_meter.record(
            self.name,
            int(inputs["attention_mask"].sum().item()),
            sequences,
            self.model.generation_config.eos_token_id,
        )
        return texts

    def generate(self, messages, max_tokens):
        results, start = [], 0
        while start < len(messages):
            chunk = messages[start : start + self.batch_size]
            try:
                results.extend(self._generate(chunk, max_tokens))
            except self.torch.cuda.OutOfMemoryError:
                if self.batch_size == 1:
                    raise
                self.torch.cuda.empty_cache()
                self.batch_size = max(1, self.batch_size // 2)

                continue
            start += len(chunk)

        return results


class BatchExceedsBudget(BaseException):
    pass


class StrictRolloutCounter:
    def __init__(self, budget):
        self.budget = budget
        self.rollouts = 0

    def charge(self, count):
        if self.rollouts + count > self.budget:
            raise BatchExceedsBudget(count)
        self.rollouts += count


def summarize_outputs(outputs):
    return {
        "f1": mean(o["f1"] for o in outputs),
        "em": mean(o["em"] for o in outputs),
        "support_f1": mean(o["support_f1"] for o in outputs),
        "paragraph_fallback": mean(o["paragraph_fallback"] for o in outputs),
        "evidence_fallback": mean(o["evidence_fallback"] for o in outputs),
        "n": len(outputs),
    }


def validation_first(programs):
    return min(programs, key=lambda p: (-p["val"], p["kappa"], p["idx"]))
