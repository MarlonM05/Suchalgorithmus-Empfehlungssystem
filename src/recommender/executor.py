"""Run a recommended strategy on real data (automatic execution of the search).

The executor performs exactly the steps of a strategy (rules/strategies.py):

1. sortedness check, if the strategy needs sorted data and the user did not
   guarantee it; if the check fails, the search is not run,
2. preprocessing (sorting, building the hash table, copying the list),
3. the search for the given key with the counting variant (index and
   operation counts),
4. the runtime per query with the timing variant, measured like the
   experiments (benchmark/timing.py): blocks of fresh keys drawn according
   to the workload, several repetitions, median with a 95 % bootstrap
   confidence interval [chen2016]. Timing the same key over and over would
   let the CPU learn it and favour single algorithms (A17, A36).

Sortedness check and preprocessing are timed several times as well; their
spread (minimum to maximum) and the confidence interval of the query time
give a range for the total cost. Two strategies whose ranges overlap cannot
be told apart by this measurement (``indistinguishable``).

All indices refer to the data as the user provided it: after sorting, a
stable argsort maps the position in the sorted copy back to the original
position. Because the sort is stable, the first occurrence in the sorted copy
is the first occurrence in the original data.
"""

import time
from dataclasses import dataclass

import numpy as np

from .algorithms import ALGORITHMS, LIST_ALGORITHMS, new_counter
from .algorithms.hashing import build_hash_table
from .benchmark.statistics import bootstrap_median_ci
from .benchmark.timing import TimingSettings, time_search
from .data import LinkedList, QueryConfig, generate_queries, linked_list_to_array
from .features import verify_sorted
from .rules.strategies import STRATEGIES, Strategy, Workload

# Shorter than the experiments (the app must answer within seconds), same method.
QUERY_TIMING = TimingSettings(repetitions=15, warmup=1, min_block_ns=200_000, max_block_queries=20_000)
QUERY_POOL = 1_024  # keys drawn from the workload, every block takes a fresh random selection
FIXED_REPETITIONS = 5  # check and preprocessing, if one run is cheap
SLOW_FIXED_NS = 50_000_000  # above 50 ms per run: only 2 repetitions


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of running one strategy for one key.

    Times are in nanoseconds (medians). ``total_ns`` estimates the cost of
    q queries with the linear cost model (preprocessing + q * time per
    query), ``total_range`` gives the uncertainty of that estimate.
    """

    strategy: str
    index: int
    check_ns: int
    preprocessing_ns: int
    query_ns: float
    comparisons: int
    accesses: int
    check_failed: bool = False
    query_ci: tuple[float, float] = (float("nan"), float("nan"))
    fixed_range: tuple[float, float] = (float("nan"), float("nan"))

    def total_ns(self, queries: int) -> float:
        return self.check_ns + self.preprocessing_ns + queries * self.query_ns

    def total_range(self, queries: int) -> tuple[float, float]:
        """Range of the total cost: spread of check + preprocessing, CI of the query time."""
        fixed_low, fixed_high = self.fixed_range
        if np.isnan(fixed_low):
            fixed_low = fixed_high = self.check_ns + self.preprocessing_ns
        low, high = self.query_ci
        if np.isnan(low):
            low = high = self.query_ns
        return fixed_low + queries * low, fixed_high + queries * high


def indistinguishable(a: ExecutionResult, b: ExecutionResult, queries: int) -> bool:
    """True if the measured cost ranges of ``a`` and ``b`` overlap for ``queries`` queries."""
    a_low, a_high = a.total_range(queries)
    b_low, b_high = b.total_range(queries)
    return a_low <= b_high and b_low <= a_high


def applicable_strategies(data: np.ndarray | LinkedList, is_sorted: bool) -> list[Strategy]:
    """Strategies that can answer correctly on this data."""
    structure = "linked_list" if isinstance(data, LinkedList) else "array"
    return [s for s in STRATEGIES.values() if s.structure == structure and (is_sorted or not s.requires_sorted)]


def _repeat(function) -> tuple[object, np.ndarray]:
    """Run ``function`` several times; returns its last value and all durations in ns."""
    samples = []
    value = None
    for repetition in range(FIXED_REPETITIONS):
        start = time.perf_counter_ns()
        value = function()
        samples.append(time.perf_counter_ns() - start)
        if repetition == 1 and min(samples) > SLOW_FIXED_NS:
            break  # slow step: two runs are enough, the spread is small against the duration
    return value, np.array(samples, dtype=np.float64)


def _sort_with_order(data: np.ndarray):
    order = np.argsort(data, kind="stable")  # sorted position -> original position
    return np.ascontiguousarray(data[order]), order


def _prepare(strategy: Strategy, data: np.ndarray | LinkedList):
    """Run the preprocessing; returns (prepared data, mapping to original indices or None, durations in ns)."""
    if strategy.preprocessing == "sort":
        (sorted_data, order), samples = _repeat(lambda: _sort_with_order(data))
        return sorted_data, order, samples
    if strategy.preprocessing == "hash_build":
        table, samples = _repeat(lambda: build_hash_table(data))
        return table, None, samples
    if strategy.preprocessing == "list_hash_build":
        table, samples = _repeat(lambda: build_hash_table(linked_list_to_array(data)))
        return table, None, samples
    prepared = data.as_tuple() if isinstance(data, LinkedList) else data
    return prepared, None, np.zeros(1)


def timed_sortedness_check(data: np.ndarray | LinkedList) -> tuple[bool, np.ndarray]:
    """Full sortedness check, timed several times; returns (sorted?, durations in ns)."""
    results = [verify_sorted(data)]
    while len(results) < FIXED_REPETITIONS and not (len(results) >= 2 and min(r.time_ns for r in results) > SLOW_FIXED_NS):
        results.append(verify_sorted(data))
    return results[0].is_sorted, np.array([r.time_ns for r in results], dtype=np.float64)


def query_pool(data: np.ndarray | LinkedList, key: int, workload: Workload | None) -> np.ndarray:
    """Keys for timing: drawn according to the workload (hits, misses, positions), plus ``key``."""
    workload = workload or Workload(queries=1)
    config = QueryConfig(count=QUERY_POOL - 1, hit_ratio=workload.hit_ratio, position=workload.position, front_mean=workload.front_mean, seed=0)
    return np.concatenate([[key], generate_queries(data, config)]).astype(np.int64)


def execute(
    strategy_key: str,
    data: np.ndarray | LinkedList,
    key: int,
    sorted_known: bool = False,
    workload: Workload | None = None,
    check: tuple[bool, np.ndarray] | None = None,
) -> ExecutionResult:
    """Run ``strategy_key`` on ``data`` for ``key`` and measure it.

    ``workload`` decides which keys are used for timing (default: hits at
    uniform positions). ``check`` lets several strategies share one timed
    sortedness check (comparison mode).
    """
    strategy = STRATEGIES[strategy_key]
    check_samples = np.zeros(1)
    if strategy.requires_sorted and not sorted_known:
        is_sorted, check_samples = check if check is not None else timed_sortedness_check(data)
        if not is_sorted:
            return ExecutionResult(strategy_key, -1, int(np.median(check_samples)), 0, float("nan"), 0, 0, check_failed=True)

    prepared, original_index, preprocessing_samples = _prepare(strategy, data)
    algorithm = (LIST_ALGORITHMS | ALGORITHMS)[strategy.search]

    counted = algorithm.find_counted(prepared, key)
    index = counted.index
    if original_index is not None and index >= 0:
        index = int(original_index[index])

    samples, _ = time_search(algorithm, prepared, query_pool(data, key, workload), QUERY_TIMING, np.random.default_rng(0))
    return ExecutionResult(
        strategy=strategy_key,
        index=index,
        check_ns=int(np.median(check_samples)),
        preprocessing_ns=int(np.median(preprocessing_samples)),
        query_ns=float(np.median(samples)),
        comparisons=counted.comparisons,
        accesses=counted.accesses,
        query_ci=bootstrap_median_ci(samples),
        fixed_range=(float(check_samples.min() + preprocessing_samples.min()), float(check_samples.max() + preprocessing_samples.max())),
    )


def expected_index(data: np.ndarray | LinkedList, key: int) -> int:
    """Reference answer: index of the first occurrence of ``key`` or -1.

    Computed independently of all search algorithms with one vectorised NumPy
    comparison over the data in logical order (for lists: list position). The
    user interface uses it to mark every result as correct or wrong. A wrong
    result is possible only if the user guaranteed sortedness for data that
    is not sorted: then the check is skipped and binary search may miss.
    """
    keys = linked_list_to_array(data) if isinstance(data, LinkedList) else np.asarray(data)
    matches = np.flatnonzero(keys == key)
    return int(matches[0]) if matches.size else -1


def compare_all(
    data: np.ndarray | LinkedList,
    key: int,
    sorted_known: bool = False,
    workload: Workload | None = None,
    known: dict[str, ExecutionResult] | None = None,
    check: tuple[bool, np.ndarray] | None = None,
) -> list[ExecutionResult]:
    """Run every applicable strategy on the same data (comparison mode).

    All strategies share one timed sortedness check (``check``, measured here
    if not given). Results in ``known`` (e.g. the recommendation measured just
    before with the same ``check``) are reused, so the same strategy never
    shows two different times on one page.
    """
    known = known or {}
    if sorted_known:
        check = None
    elif check is None:
        check = timed_sortedness_check(data)
    is_sorted = sorted_known or check[0]
    return [
        known[s.key] if s.key in known else execute(s.key, data, key, sorted_known, workload, check)
        for s in applicable_strategies(data, is_sorted)
    ]


def warm_up() -> None:
    """Compile all search functions once on tiny inputs (Numba compiles on first use)."""
    from .data import build_linked_list

    tiny = np.arange(4, dtype=np.int64)
    linked = build_linked_list(tiny, np.random.default_rng(0))
    for data in (tiny, linked):
        compare_all(data, 2, sorted_known=False)
