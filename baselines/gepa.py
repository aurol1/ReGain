import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

Candidate = dict[str, str]
ProgramIdx = int
DataId = int
AncestorLog = tuple[int, int, int]
MergeDescription = tuple[int, int, tuple[int, ...]]
MergeAttempt = tuple[Candidate, ProgramIdx, ProgramIdx, ProgramIdx] | None


@dataclass
class CandidateProposal:
    candidate: Candidate
    parents: list[int]
    reference: int


def remove_dominated_programs(program_at_pareto_front_valset, scores=None):
    program_fronts = {}
    remaining_counts = {}
    for key, front in program_at_pareto_front_valset.items():
        remaining_counts[key] = len(front)
        for p in front:
            program_fronts.setdefault(p, []).append(key)

    dominated = set()
    programs = list(program_fronts)

    if scores is None:
        scores = dict.fromkeys(programs, 1)

    programs = sorted(programs, key=lambda x: scores[x], reverse=False)

    for y in programs:
        fronts = program_fronts[y]
        if all(remaining_counts[key] > 1 for key in fronts):
            dominated.add(y)
            for key in fronts:
                remaining_counts[key] -= 1

    dominators = {p for p in programs if p not in dominated}
    for front in program_at_pareto_front_valset.values():
        if not front:
            continue
        assert any(p in front for p in dominators)

    new_program_at_pareto_front_valset = {
        val_id: {prog_idx for prog_idx in front if prog_idx in dominators}
        for val_id, front in program_at_pareto_front_valset.items()
    }
    for val_id, front_new in new_program_at_pareto_front_valset.items():
        assert front_new.issubset(program_at_pareto_front_valset[val_id])

    return new_program_at_pareto_front_valset


def find_dominator_programs(pareto_front_programs, train_val_weighted_agg_scores_for_all_programs):
    train_val_pareto_front_programs = pareto_front_programs
    new_program_at_pareto_front_valset = remove_dominated_programs(
        train_val_pareto_front_programs, scores=train_val_weighted_agg_scores_for_all_programs
    )
    uniq_progs = []
    for front in new_program_at_pareto_front_valset.values():
        uniq_progs.extend(front)
    uniq_progs = set(uniq_progs)
    return list(uniq_progs)


def select_program_candidate_from_pareto_front(
    pareto_front_programs: Mapping[Any, set[int]],
    train_val_weighted_agg_scores_for_all_programs: list[float],
    rng: random.Random,
) -> int:
    train_val_pareto_front_programs = pareto_front_programs
    new_program_at_pareto_front_valset = remove_dominated_programs(
        train_val_pareto_front_programs, scores=train_val_weighted_agg_scores_for_all_programs
    )
    program_frequency_in_validation_pareto_front = {}
    for testcase_pareto_front in new_program_at_pareto_front_valset.values():
        for prog_idx in testcase_pareto_front:
            if prog_idx not in program_frequency_in_validation_pareto_front:
                program_frequency_in_validation_pareto_front[prog_idx] = 0
            program_frequency_in_validation_pareto_front[prog_idx] += 1

    sampling_list = [
        prog_idx
        for prog_idx, freq in program_frequency_in_validation_pareto_front.items()
        for _ in range(freq)
    ]

    assert len(sampling_list) > 0

    curr_prog_id = rng.choice(sampling_list)
    return curr_prog_id


def does_triplet_have_desirable_predictors(
    program_candidates: Sequence[Candidate],
    ancestor: ProgramIdx,
    id1: ProgramIdx,
    id2: ProgramIdx,
) -> bool:
    found_predictors: list[tuple[int, int]] = []
    pred_names = list(program_candidates[ancestor].keys())
    for pred_idx, pred_name in enumerate(pred_names):
        pred_anc = program_candidates[ancestor][pred_name]
        pred_id1 = program_candidates[id1][pred_name]
        pred_id2 = program_candidates[id2][pred_name]
        if (pred_anc == pred_id1 or pred_anc == pred_id2) and pred_id1 != pred_id2:
            same_as_ancestor_id = 1 if pred_anc == pred_id1 else 2
            found_predictors.append((pred_idx, same_as_ancestor_id))

    return len(found_predictors) > 0


def filter_ancestors(
    i: ProgramIdx,
    j: ProgramIdx,
    common_ancestors: Iterable[ProgramIdx],
    merges_performed: tuple[list[AncestorLog], list[MergeDescription]],
    agg_scores: Sequence[float],
    program_candidates: Sequence[Candidate],
) -> list[ProgramIdx]:
    filtered_ancestors: list[ProgramIdx] = []
    for ancestor in common_ancestors:
        if (i, j, ancestor) in merges_performed[0]:
            continue

        if agg_scores[ancestor] > agg_scores[i] or agg_scores[ancestor] > agg_scores[j]:
            continue

        if not does_triplet_have_desirable_predictors(program_candidates, ancestor, i, j):
            continue

        filtered_ancestors.append(ancestor)
    return filtered_ancestors


def find_common_ancestor_pair(
    rng: random.Random,
    parent_list: Sequence[Sequence[int | None]],
    program_indexes: Sequence[int],
    merges_performed: tuple[list[AncestorLog], list[MergeDescription]],
    agg_scores: Sequence[float],
    program_candidates: Sequence[Candidate],
    max_attempts: int = 10,
) -> tuple[int, int, int] | None:
    def get_ancestors(node: int, ancestors_found: set[int]) -> list[int]:
        pending = list(reversed(parent_list[node]))
        while pending:
            parent = pending.pop()
            if parent is not None and parent not in ancestors_found:
                ancestors_found.add(parent)
                pending.extend(reversed(parent_list[parent]))

        return list(ancestors_found)

    for _ in range(max_attempts):
        if len(program_indexes) < 2:
            return None
        i, j = rng.sample(list(program_indexes), 2)
        if i == j:
            continue

        if j < i:
            i, j = j, i

        ancestors_i = get_ancestors(i, set())
        ancestors_j = get_ancestors(j, set())

        if j in ancestors_i or i in ancestors_j:
            continue

        common_ancestors = set(ancestors_i) & set(ancestors_j)
        common_ancestors = filter_ancestors(
            i, j, common_ancestors, merges_performed, agg_scores, program_candidates
        )
        if common_ancestors:
            weights = [agg_scores[ancestor] for ancestor in common_ancestors]

            use_weights = any(weights) and all(weight >= 0 for weight in weights)
            common_ancestor = rng.choices(
                list(common_ancestors),
                k=1,
                weights=weights if use_weights else None,
            )[0]
            return (i, j, common_ancestor)

    return None


def sample_and_attempt_merge_programs_by_common_predictors(
    agg_scores: Sequence[float],
    rng: random.Random,
    merge_candidates: Sequence[int],
    merges_performed: tuple[list[AncestorLog], list[MergeDescription]],
    program_candidates: Sequence[Candidate],
    parent_program_for_candidate: Sequence[Sequence[int | None]],
    has_val_support_overlap: Callable[[ProgramIdx, ProgramIdx], bool] | None = None,
    max_attempts: int = 10,
    already_screened: Callable[[Candidate], bool] | None = None,
) -> MergeAttempt:
    if len(merge_candidates) < 2:
        return None
    if len(parent_program_for_candidate) < 3:
        return None

    for _ in range(max_attempts):
        ids_to_merge = find_common_ancestor_pair(
            rng,
            parent_program_for_candidate,
            list(merge_candidates),
            merges_performed=merges_performed,
            agg_scores=agg_scores,
            program_candidates=program_candidates,
            max_attempts=max_attempts,
        )
        if ids_to_merge is None:
            continue
        id1, id2, ancestor = ids_to_merge

        if (id1, id2, ancestor) in merges_performed[0]:
            continue
        assert agg_scores[ancestor] <= agg_scores[id1], "Ancestor should not be better than its descendants"
        assert agg_scores[ancestor] <= agg_scores[id2], "Ancestor should not be better than its descendants"
        assert id1 != id2, "Cannot merge the same program"

        new_program: Candidate = deepcopy(program_candidates[ancestor])

        new_prog_desc: tuple[ProgramIdx, ...] = ()

        pred_names = set(program_candidates[ancestor].keys())
        assert (
            pred_names == set(program_candidates[id1].keys()) == set(program_candidates[id2].keys())
        ), "Predictors should be the same across all programs"
        for pred_name in pred_names:
            pred_anc = program_candidates[ancestor][pred_name]
            pred_id1 = program_candidates[id1][pred_name]
            pred_id2 = program_candidates[id2][pred_name]
            if (pred_anc == pred_id1 or pred_anc == pred_id2) and pred_id1 != pred_id2:
                same_as_ancestor_id = 1 if pred_anc == pred_id1 else 2
                new_value_idx = id2 if same_as_ancestor_id == 1 else id1
                new_program[pred_name] = program_candidates[new_value_idx][pred_name]
                new_prog_desc = (*new_prog_desc, new_value_idx)
            elif pred_anc != pred_id1 and pred_anc != pred_id2:
                prog_to_get_instruction_from = (
                    id1
                    if agg_scores[id1] > agg_scores[id2]
                    else (id2 if agg_scores[id2] > agg_scores[id1] else rng.choice([id1, id2]))
                )
                new_program[pred_name] = program_candidates[prog_to_get_instruction_from][pred_name]
                new_prog_desc = (*new_prog_desc, prog_to_get_instruction_from)
            elif pred_id1 == pred_id2:
                new_program[pred_name] = program_candidates[id1][pred_name]
                new_prog_desc = (*new_prog_desc, id1)
            else:
                raise AssertionError("Unexpected case in predictor merging logic")

        if (id1, id2, new_prog_desc) in merges_performed[1]:
            continue

        if has_val_support_overlap and not has_val_support_overlap(id1, id2):
            continue

        merges_performed[1].append((id1, id2, new_prog_desc))
        if any(new_program == candidate for candidate in program_candidates):
            continue
        if already_screened is not None and already_screened(new_program):
            continue

        return new_program, id1, id2, ancestor

    return None


class MergeProposer:
    def __init__(self, rng, val_overlap_floor=5):
        self.rng = rng
        self.val_overlap_floor = val_overlap_floor
        self.merges_performed = ([], [])

    def propose(self, state):
        return self.lineage_merge(state)

    def lineage_merge(self, state, already_screened=None):
        merge_candidates = find_dominator_programs(state.fronts, state.val_scores)

        def has_val_support_overlap(id1: ProgramIdx, id2: ProgramIdx) -> bool:
            common_ids = set(state.prog_candidate_val_subscores[id1].keys()) & set(
                state.prog_candidate_val_subscores[id2].keys()
            )
            return len(common_ids) >= self.val_overlap_floor

        merge_output = sample_and_attempt_merge_programs_by_common_predictors(
            agg_scores=state.val_scores,
            rng=self.rng,
            merge_candidates=merge_candidates,
            merges_performed=self.merges_performed,
            program_candidates=state.program_candidates,
            parent_program_for_candidate=state.parent_program_for_candidate,
            has_val_support_overlap=has_val_support_overlap,
            already_screened=already_screened,
        )

        if merge_output is None:
            return None

        new_program, id1, id2, ancestor = merge_output
        self.merges_performed[0].append((id1, id2, ancestor))

        return CandidateProposal(new_program, [id1, id2], ancestor)

    def select_eval_subsample_for_merged_program(
        self,
        scores1: dict[DataId, float],
        scores2: dict[DataId, float],
        num_subsample_ids: int = 64,
    ) -> list[DataId]:
        common_ids = list(set(scores1.keys()) & set(scores2.keys()))

        p1 = [idx for idx in common_ids if scores1[idx] > scores2[idx]]
        p2 = [idx for idx in common_ids if scores2[idx] > scores1[idx]]
        p3 = [idx for idx in common_ids if idx not in p1 and idx not in p2]

        n_each = max(1, math.ceil(num_subsample_ids / 3))
        selected: list[DataId] = []
        for bucket in (p1, p2, p3):
            if len(selected) >= num_subsample_ids:
                break
            available = [idx for idx in bucket if idx not in selected]
            take = min(len(available), n_each, num_subsample_ids - len(selected))
            if take > 0:
                selected += self.rng.sample(available, k=take)

        remaining = num_subsample_ids - len(selected)
        if remaining > 0:
            unused = [idx for idx in common_ids if idx not in selected]
            if len(unused) >= remaining:
                selected += self.rng.sample(unused, k=remaining)
            elif common_ids:
                selected += self.rng.choices(common_ids, k=remaining)

        return selected[:num_subsample_ids]


class EpochShuffledBatchSampler:
    def __init__(self, rng, minibatch_size=3):
        self.minibatch_size = minibatch_size
        self.rng = rng
        self.shuffled_ids = []
        self.epoch = -1

    def sample(self, train, iteration):
        offset = iteration * self.minibatch_size
        epoch = offset // len(self.shuffled_ids) if self.shuffled_ids else 0
        if epoch > self.epoch:
            self.epoch = epoch
            self.shuffled_ids = list(range(len(train)))
            self.rng.shuffle(self.shuffled_ids)
            counts = Counter(self.shuffled_ids)
            while len(self.shuffled_ids) % self.minibatch_size:
                item = counts.most_common()[-1][0]
                self.shuffled_ids.append(item)
                counts[item] += 1
        start = offset % len(self.shuffled_ids)
        return [train[i] for i in self.shuffled_ids[start : start + self.minibatch_size]]


REFLECTION_TOKENS = 384
REFLECTION_PROMPT = (
    "Rewrite this instruction for one component of a short-answer question answering pipeline. "
    "Keep the same task and interface. Use feedback to propose general changes. "
    "Do not copy answers or examples. Return only the new instruction in a code block. "
    "Keep the instruction under 160 English words.\n\n"
    "Current instruction:\n<curr_param>\n\nFeedback:\n<side_info>"
)
_FENCE_INFO_LINE = re.compile(r"\S*(?:[ \t]+(?:[\w-]+=(?:\"[^\"\n]*\"|'[^'\n]*')|\{[^}\n]*\}))*[ \t]*\r?\n")

_TILDE_BLOCK = re.compile(r"(~{3,})[^\n]*\n(?:(.*)\n)?\1~*", re.DOTALL)


def reflection_prompt(instruction, feedback):
    examples = []
    for i, row in enumerate(feedback, 1):
        example = f"# Example {i}\n"
        for key, value in row.items():
            example += f"## {key}\n{str(value).strip()}\n\n"
        examples.append(example)
    return REFLECTION_PROMPT.replace("<curr_param>", instruction).replace(
        "<side_info>", "\n\n".join(examples)
    )


def parse_instruction(text):
    lm_out = text.strip()
    start = lm_out.find("```")
    end = lm_out.rfind("```")
    if start >= 0 and start + 3 < end:
        fence = len(lm_out) - start - len(lm_out[start:].lstrip("`"))
        if fence > 3 and lm_out.rfind("`" * fence) > start + fence:
            end = lm_out.rfind("`" * fence)
        else:
            fence = 3
        content = lm_out[start + fence : end]
        match = _FENCE_INFO_LINE.match(content)
        if match:
            content = content[match.end() :]
        value = content.strip()
    elif lm_out.startswith("<think>") and lm_out.count("<think>") > lm_out.count("</think>"):
        return None
    else:
        value = lm_out.strip()
        tilde = _TILDE_BLOCK.fullmatch(value)
        if tilde:
            value = (tilde.group(2) or "").strip()
        elif value.startswith("```"):
            match = re.match(r"^```\S*\n?", value)
            if match:
                value = value[match.end() :].strip()
        elif value.endswith("```"):
            value = value[:-3].strip()

    return value or None
