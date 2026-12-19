import random
from math import ceil

from baselines.gepa import (
    EpochShuffledBatchSampler,
    MergeProposer,
    REFLECTION_TOKENS,
    parse_instruction,
    reflection_prompt,
    select_program_candidate_from_pareto_front,
)
from core.regain import ReGainProposer
from experiments.common import BatchExceedsBudget, StrictRolloutCounter
from experiments.hotpot import INITIAL_PROGRAM, HotpotAdapter, StageCache


class SearchState:
    def __init__(self, validation, adapter, counter):
        self.validation = validation
        self.adapter = adapter
        self.counter = counter
        self.slots = tuple(sorted(INITIAL_PROGRAM))
        self.validation_cache = {}
        self.program_candidates = []
        self.prog_candidate_val_subscores = []
        self.parent_program_for_candidate = []
        self.val_scores = []
        self.fronts = {}
        self.best_scores = {}
        self.next_slot = []
        self.programs = []

    def versions(self, candidate):
        return tuple(candidate[name] for name in self.slots)

    def validate(self, candidate, ids):
        cache = self.validation_cache.setdefault(self.versions(candidate), {})
        missing = [i for i in ids if i not in cache]
        scores = {i: cache[i][0] for i in ids if i in cache}
        if missing:
            batch = self.adapter.evaluate([self.validation[i] for i in missing], candidate)
            for i, output in zip(missing, batch.outputs, strict=True):
                cache[i] = (output["f1"], bool(output["em"]))
                scores[i] = output["f1"]
        return scores

    def add(self, candidate, parents, reference=None):
        scores = self.validate(candidate, range(len(self.validation)))
        idx = len(self.program_candidates)
        self.program_candidates.append(candidate)
        self.parent_program_for_candidate.append(parents)
        self.prog_candidate_val_subscores.append(scores)
        self.val_scores.append(sum(scores.values()) / len(scores))
        self.next_slot.append(max((self.next_slot[p] for p in parents), default=0))
        for i, score in scores.items():
            if score > self.best_scores.get(i, float("-inf")):
                self.best_scores[i] = score
                self.fronts[i] = {idx}
            elif score == self.best_scores[i]:
                self.fronts[i].add(idx)
        self.programs.append(
            {
                "idx": idx,
                "candidate": candidate,
                "parents": parents,
                "reference": reference,
                "val": self.val_scores[idx],
                "kappa": self.counter.rollouts,
            }
        )

    def screen(self, proposer, proposal):
        x, y = proposal.parents
        first, second = self.prog_candidate_val_subscores[x], self.prog_candidate_val_subscores[y]
        ids = proposer.select_eval_subsample_for_merged_program(first, second)
        scores = self.validate(proposal.candidate, ids)
        threshold = max(sum(first[i] for i in ids), sum(second[i] for i in ids))
        if sum(scores[i] for i in ids) < threshold:
            return False
        self.add(proposal.candidate, proposal.parents, proposal.reference)
        return True

    def revise(self, parent, batch, reflect):
        candidate = self.program_candidates[parent]
        before = self.adapter.evaluate(batch, candidate, capture_traces=True)
        if all(score >= 1.0 for score in before.scores):
            return False
        slots = tuple(INITIAL_PROGRAM)
        name = slots[self.next_slot[parent]]
        self.next_slot[parent] = (self.next_slot[parent] + 1) % len(slots)
        feedback = self.adapter.make_reflective_dataset(candidate, before, [name])[name]
        instruction = parse_instruction(reflect(reflection_prompt(candidate[name], feedback)))
        if not instruction:
            return False
        child = {**candidate, name: instruction}
        after = self.adapter.evaluate(batch, child, capture_traces=True)
        if sum(after.scores) <= sum(before.scores):
            return False
        self.add(child, [parent])
        return True


def search(method, seed, task, reflector, data, budget, usage):
    rng = random.Random(seed)
    counter = StrictRolloutCounter(budget)
    adapter = HotpotAdapter(StageCache(task.generate), counter.charge)
    state = SearchState(data["validation"], adapter, counter)
    sampler = EpochShuffledBatchSampler(rng)
    if method == "gepa":
        proposer = None
    elif method == "gepa-merge":
        proposer = MergeProposer(rng)
    else:
        proposer = ReGainProposer(
            rng,
            reference_guidance=method != "regain-no-reference",
            greedy_coverage=method != "regain-no-coverage",
        )

    reflections = 0

    def reflect(prompt):
        nonlocal reflections
        reflections += 1
        with usage.in_phase("search_reflection"):
            return reflector.generate([prompt], REFLECTION_TOKENS)[0]

    state.add(dict(INITIAL_PROGRAM), [])
    iteration = -1
    merges_due = accepted_merges = 0
    just_revised = False
    try:
        while counter.rollouts < budget and reflections < ceil(budget / 6):
            iteration += 1
            if proposer and just_revised and merges_due:
                just_revised = False
                proposal = proposer.propose(state)
                if proposal is not None:
                    if state.screen(proposer, proposal):
                        merges_due -= 1
                        accepted_merges += 1
                    continue
            parent = select_program_candidate_from_pareto_front(state.fronts, state.val_scores, rng)
            batch = sampler.sample(data["train"], iteration)
            just_revised = state.revise(parent, batch, reflect)
            if proposer and just_revised and accepted_merges < 64:
                merges_due += 1
    except BatchExceedsBudget:
        pass
    return state.programs, counter.rollouts
