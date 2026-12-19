from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
from math import fsum

from baselines.gepa import CandidateProposal, MergeProposer

Versions = tuple[str, ...]
Outcomes = dict[int, tuple[float, bool]]


@dataclass(frozen=True)
class Forecast:
    gains: float
    losses: float
    net_rate: float
    score_gain: float
    backgrounds: int


def _forecast(
    ids: set[int],
    target: Outcomes,
    backgrounds: list[tuple[Outcomes, Outcomes]],
    best_parent_score: float,
) -> Forecast:
    totals = {item: [0.0, 0.0, 0.0, 0.0] for item in ids}
    used = 0
    for old, new in backgrounds:
        overlap = ids.intersection(old, new)
        if not overlap:
            continue
        used += 1
        for item in overlap:
            score, correct = target[item]
            old_score, old_correct = old[item]
            new_score, new_correct = new[item]
            sums = totals[item]
            sums[0] += not correct and not old_correct and new_correct
            sums[1] += correct and old_correct and not new_correct
            sums[2] += min(1.0, max(0.0, score + (new_score - old_score)))
            sums[3] += 1

    gains = fsum(g / count for g, _, _, count in totals.values())
    losses = fsum(loss / count for _, loss, _, count in totals.values())
    score = fsum(s / count for _, _, s, count in totals.values()) / len(ids)
    return Forecast(gains, losses, (gains - losses) / len(ids), score - best_parent_score, used)


def _branch_gains(state, overlap_floor: int) -> list[float]:
    memberships: list[set[int]] = []
    gains: dict[int, float] = {}
    scores = state.prog_candidate_val_subscores
    for child, parents in enumerate(state.parent_program_for_candidate):
        roots = {root for parent in parents if parent is not None for root in memberships[parent]}

        for root in roots:
            family = [root, *(p for p in state.parent_program_for_candidate[root] if p is not None)]
            ids = set(scores[child]).intersection(*(scores[p] for p in family))
            if len(ids) >= overlap_floor:
                benchmark = max(fsum(scores[p][i] for i in ids) for p in family)
                gain = (fsum(scores[child][i] for i in ids) - benchmark) / len(ids)
                gains[root] = max(gains.get(root, 0.0), gain)
        if len({p for p in parents if p is not None}) == 2:
            roots.add(child)
        memberships.append(roots)
    return [max((gains.get(root, 0.0) for root in roots), default=0.0) for roots in memberships]


@dataclass(frozen=True)
class _Option:
    child: Versions
    reference: int
    target: int
    donor: int
    forecast: Forecast
    branch_gain: float

    def rank(self, coverage: bool) -> tuple:
        forecast = self.forecast

        return (
            round(forecast.net_rate, 12) if coverage else 0,
            round(forecast.score_gain, 12),
            round(self.branch_gain, 12),
            -self.reference,
            -self.target,
            -self.donor,
        )


def _reference_options(
    keys: list[Versions],
    parents: list[Outcomes],
    observed: dict[Versions, Outcomes],
    branch_gains: list[float],
    overlap_floor: int,
    *,
    coverage: bool,
) -> list[_Option]:
    groups: dict[tuple[int, Versions], list[Versions]] = defaultdict(list)
    for key in observed:
        for slot in range(len(key)):
            groups[slot, key[:slot] + key[slot + 1 :]].append(key)
    program_ids: dict[Versions, list[int]] = defaultdict(list)
    for idx, key in enumerate(keys):
        program_ids[key].append(idx)
    neighbours: dict[int, list[tuple[int, int]]] = defaultdict(list)
    evidence: dict[tuple[int, str, str], list[tuple[Versions, Versions]]] = defaultdict(list)
    for (slot, _), versions in groups.items():
        for old, new in permutations(versions, 2):
            evidence[slot, old[slot], new[slot]].append((old, new))
            for ref in program_ids.get(old, ()):
                neighbours[ref].extend((end, slot) for end in program_ids.get(new, ()))

    options = []
    for ref, endpoints in neighbours.items():
        for (x, slot_x), (y, slot_y) in combinations(endpoints, 2):
            if slot_x == slot_y:
                continue
            child = keys[x][:slot_y] + (keys[y][slot_y],) + keys[x][slot_y + 1 :]
            if child in observed:
                continue
            ids = parents[ref].keys() & parents[x].keys() & parents[y].keys()
            if len(ids) < overlap_floor:
                continue
            ref_sum, x_sum, y_sum = (fsum(parents[p][i][0] for i in ids) for p in (ref, x, y))
            if min(x_sum, y_sum) <= ref_sum:
                continue
            x_correct = sum(parents[x][i][1] for i in ids) if coverage else 0
            y_correct = sum(parents[y][i][1] for i in ids) if coverage else 0
            if (x_correct, x_sum, -x) >= (y_correct, y_sum, -y):
                target, donor, slot = x, y, slot_y
            else:
                target, donor, slot = y, x, slot_x
            best_score = max(x_sum, y_sum) / len(ids)
            backgrounds = [(parents[ref], parents[donor])]

            for old, new in evidence.get((slot, keys[ref][slot], keys[donor][slot]), ()):
                if old != keys[ref]:
                    backgrounds.append((observed[old], observed[new]))

            forecast = _forecast(ids, parents[target], backgrounds, best_score)
            options.append(
                _Option(child, ref, target, donor, forecast, max(branch_gains[target], branch_gains[donor]))
            )
    return options


class ReGainProposer(MergeProposer):
    def __init__(self, rng, *, reference_guidance=True, greedy_coverage=True):
        super().__init__(rng)
        self.reference_guidance = reference_guidance
        self.greedy_coverage = greedy_coverage

    def propose(self, state):
        observed = state.validation_cache
        proposal = self.lineage_merge(state, lambda child: state.versions(child) in observed)
        if proposal is not None or not self.reference_guidance:
            return proposal

        keys = [state.versions(candidate) for candidate in state.program_candidates]
        options = _reference_options(
            keys,
            [observed[key] for key in keys],
            observed,
            _branch_gains(state, self.val_overlap_floor),
            self.val_overlap_floor,
            coverage=self.greedy_coverage,
        )
        winner = max(options, key=lambda option: option.rank(self.greedy_coverage), default=None)
        if winner is None or winner.rank(self.greedy_coverage)[0] < 0:
            return None
        return CandidateProposal(
            dict(zip(state.slots, winner.child, strict=True)),
            [winner.target, winner.donor],
            winner.reference,
        )
