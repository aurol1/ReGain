import re
import string
from collections import Counter
from dataclasses import dataclass

MAX_INPUT = 4096
MAX_CONTEXT_TOKENS = 3584

INITIAL_PROGRAM = {
    "paragraph": "Select two paragraphs that together contain the evidence needed to answer the question.",
    "evidence": "Choose up to three sentences that directly support the answer, including intermediate links.",
    "answer": "Answer the question using the supplied evidence. For a yes/no question, answer yes or no.",
}
FORMATS = {
    "paragraph": "Output exactly two paragraph IDs separated by a comma, for example 2,7.",
    "evidence": "Output one to three sentence IDs separated by commas, for example 2,5,7.",
    "answer": "Output only the shortest answer, with no rationale or prefix.",
}
TOKEN_LIMITS = {"paragraph": 16, "evidence": 32, "answer": 32}
NO_WORDS = {
    "a",
    "an",
    "the",
    "what",
    "is",
    "was",
    "were",
    "who",
    "does",
    "do",
    "which",
    "of",
    "and",
    "in",
    "to",
}


def normalize_answer(value):
    value = value.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def f1_score(prediction, answer):
    a, b = normalize_answer(prediction), normalize_answer(answer)
    special = {"yes", "no", "noanswer"}
    if (a in special or b in special) and a != b:
        return 0.0
    x, y = a.split(), b.split()
    overlap = sum((Counter(x) & Counter(y)).values())
    return 2 * overlap / (len(x) + len(y)) if overlap else 0.0


def supporting_f1(prediction, answer):
    return 2 * len(prediction & answer) / (len(prediction) + len(answer)) if prediction or answer else 0.0


def paragraph_input(example):
    entries = [
        f"[{index}] {title}: {' '.join(sentences)}"
        for index, (title, sentences) in enumerate(example["context"], 1)
    ]
    return "\n".join([f"Question: {example['question']}", "Paragraphs:", *entries])


def model_message(component, prompt, text):
    return f"{prompt}\n{FORMATS[component]}\n\n{text}"


def select_ids(raw, texts, question, count, minimum):
    valid = []
    for number in map(int, re.findall(r"\b\d{1,3}\b", raw)):
        if 1 <= number <= len(texts) and number not in valid:
            valid.append(number)
            if len(valid) == count:
                break
    if len(valid) >= minimum:
        return valid, False
    terms = set(re.findall(r"\w+", question.lower())) - NO_WORDS
    ranks = sorted(
        range(1, len(texts) + 1),
        key=lambda number: (-len(terms & set(re.findall(r"\w+", texts[number - 1].lower()))), number),
    )
    valid.extend(number for number in ranks if number not in valid)
    return valid[:count], True


class StageCache:
    def __init__(self, generate):
        self.generate = generate
        self.entries = {}

    def __call__(self, stage, messages, max_tokens):
        keys = [(stage, max_tokens, message) for message in messages]
        pending = {key: key[-1] for key in keys if key not in self.entries}
        if pending:
            outputs = self.generate(list(pending.values()), max_tokens)
            self.entries.update(zip(pending, outputs, strict=True))
        return [self.entries[key] for key in keys]


@dataclass
class EvaluationBatch:
    outputs: list[dict]
    scores: list[float]
    trajectories: list[dict] | None


class HotpotAdapter:
    def __init__(self, generate, charge):
        self.generate = generate
        self.charge = charge

    def evaluate(self, batch, candidate, capture_traces=False):
        self.charge(len(batch))
        paragraphs = self.generate(
            "paragraph",
            [model_message("paragraph", candidate["paragraph"], paragraph_input(ex)) for ex in batch],
            TOKEN_LIMITS["paragraph"],
        )
        inventories, paragraph_ids, fallback_p, evidence_prompts = [], [], [], []
        for ex, raw in zip(batch, paragraphs, strict=True):
            selected, fallback = select_ids(
                raw,
                [f"{title} {' '.join(sentences)}" for title, sentences in ex["context"]],
                ex["question"],
                2,
                2,
            )
            inventory = [
                (title, index, sentence)
                for paragraph in selected
                for title, sentences in [ex["context"][paragraph - 1]]
                for index, sentence in enumerate(sentences)
            ]
            inventories.append(inventory)
            paragraph_ids.append(selected)
            fallback_p.append(fallback)
            evidence_text = "\n".join(
                f"[{idx}] {title}: {sentence}" for idx, (title, _, sentence) in enumerate(inventory, 1)
            )
            evidence_prompts.append(
                model_message(
                    "evidence",
                    candidate["evidence"],
                    f"Question: {ex['question']}\nSentences:\n{evidence_text}",
                )
            )
        evidence_outputs = self.generate("evidence", evidence_prompts, TOKEN_LIMITS["evidence"])
        evidence_ids, fallback_e, answer_prompts = [], [], []
        for ex, inventory, raw in zip(batch, inventories, evidence_outputs, strict=True):
            selected, fallback = select_ids(raw, [row[2] for row in inventory], ex["question"], 3, 1)
            evidence_ids.append(selected)
            fallback_e.append(fallback)
            evidence_text = "\n".join(
                f"{inventory[index-1][0]}: {inventory[index-1][2]}" for index in selected
            )
            answer_prompts.append(
                model_message(
                    "answer", candidate["answer"], f"Question: {ex['question']}\nEvidence:\n{evidence_text}"
                )
            )
        answers = self.generate("answer", answer_prompts, TOKEN_LIMITS["answer"])
        outputs, trajectories = [], []
        for i, (ex, raw) in enumerate(zip(batch, answers, strict=True)):
            answer = re.sub(r"^(?:final answer|answer)\s*:\s*", "", raw.strip(), flags=re.I).split("\n", 1)[
                0
            ]
            predicted = {
                (inventories[i][idx - 1][0], inventories[i][idx - 1][1]) for idx in evidence_ids[i]
            }
            gold = {tuple(fact) for fact in ex["supporting_facts"]}
            gold_titles = {title for title, _ in gold}
            selected_titles = [ex["context"][idx - 1][0] for idx in paragraph_ids[i]]
            scored = {
                "id": ex["_id"],
                "answer": answer,
                "f1": f1_score(answer, ex["answer"]),
                "em": float(normalize_answer(answer) == normalize_answer(ex["answer"])),
                "support_f1": supporting_f1(predicted, gold),
                "paragraph_fallback": fallback_p[i],
                "evidence_fallback": fallback_e[i],
                "paragraph_ids": list(paragraph_ids[i]),
                "evidence_ids": list(evidence_ids[i]),
            }
            outputs.append(scored)
            if capture_traces:
                gold_ids = [
                    idx for idx, (title, line, _) in enumerate(inventories[i], 1) if (title, line) in gold
                ]
                trajectories.append(
                    {
                        "question": ex["question"],
                        "feedback": {
                            "paragraph": f"Selected titles: {selected_titles}. Missing gold titles: "
                            f"{sorted(gold_titles - set(selected_titles))}. Fallback: {fallback_p[i]}.",
                            "evidence": f"Predicted sentence IDs: {evidence_ids[i]}. Correct IDs among selected paragraphs: "
                            f"{gold_ids}. Support F1: {scored['support_f1']:.2f}. Fallback: {fallback_e[i]}.",
                            "answer": f"Predicted answer: {answer}. Gold answer: {ex['answer']}. "
                            f"Answer F1: {scored['f1']:.2f}.",
                        },
                        "answer_f1": scored["f1"],
                    }
                )
        return EvaluationBatch(
            outputs, [row["f1"] for row in outputs], trajectories if capture_traces else None
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {
            name: [
                {
                    "question": row["question"],
                    "feedback": row["feedback"][name],
                    "answer_f1": row["answer_f1"],
                }
                for row in eval_batch.trajectories
            ]
            for name in components_to_update
        }
