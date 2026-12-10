from bisect import bisect_left
from collections import Counter, defaultdict, deque
from heapq import heappop, heappush, nsmallest
from math import log1p, sqrt


class ActiveRooms:
    """Advance through canonical, non-overlapping half-open live intervals."""

    def __init__(self, intervals):
        self.starts = sorted(intervals)
        self.ends = sorted((end, live) for start, end, live, streamer in self.starts)
        self.start_index = self.end_index = 0
        self.active = {}
        self.by_streamer = defaultdict(set)
        self.active_heap = []

    def advance(self, timestamp):
        while self.start_index < len(self.starts) or self.end_index < len(self.ends):
            start = self.starts[self.start_index] if self.start_index < len(self.starts) else None
            end = self.ends[self.end_index] if self.end_index < len(self.ends) else None
            if end is not None and (start is None or end[0] <= start[0]):
                event_time, live = end
                if event_time > timestamp:
                    break
                streamer, _ = self.active.pop(live)
                self.by_streamer[streamer].remove(live)
                if not self.by_streamer[streamer]:
                    del self.by_streamer[streamer]
                self.end_index += 1
                continue
            event_time, _, live, streamer = start
            if event_time > timestamp:
                break
            self.active[live] = (streamer, self.start_index)
            self.by_streamer[streamer].add(live)
            heappush(self.active_heap, (live, self.start_index))
            self.start_index += 1

    def smallest_unscored(self, counts, size):
        keep = []
        fill = []
        while len(fill) < size and self.active_heap:
            live, version = heappop(self.active_heap)
            current = self.active.get(live)
            if current is None or current[1] != version:
                continue
            keep.append((live, version))
            if live not in counts:
                fill.append(live)
        for entry in keep:
            heappush(self.active_heap, entry)
        return fill


def fit_itemcf(clicks, limit=24, max_gap=30 * 60 * 1000):
    """Learn a symmetric streamer transition graph from the training prefix."""
    previous = {}
    occurrences = Counter()
    neighbors = defaultdict(Counter)
    for time, user, _, streamer, eligible in clicks:
        if not eligible:
            continue
        old = previous.get(user)
        if old is not None:
            old_time, old_streamer = old
            if 0 < time - old_time <= max_gap and old_streamer != streamer:
                neighbors[old_streamer][streamer] += 1
                neighbors[streamer][old_streamer] += 1
        previous[user] = (time, streamer)
        occurrences[streamer] += 1
    graph = {}
    for streamer, edges in neighbors.items():
        weights = (
            (other, count / sqrt(occurrences[streamer] * occurrences[other]))
            for other, count in edges.items()
        )
        graph[streamer] = tuple(nsmallest(limit, weights, key=lambda edge: (-edge[1], edge[0])))
    return graph


def preference_scores(history, graph):
    direct = Counter()
    collaborative = Counter()
    for index, streamer in enumerate(reversed(history)):
        direct[streamer] += 1 / (1 + index)
        if index < 5:
            for other, similarity in graph.get(streamer, ()):
                collaborative[other] += similarity / (1 + index)
    return direct, collaborative


class Replay:
    def __init__(self, intervals, clicks, graph, max_k, window_ms, latent=None):
        self.rooms = ActiveRooms(intervals)
        self.history = defaultdict(lambda: deque(maxlen=20))
        self.history_counts = Counter()
        self.recent = deque()
        self.counts = Counter()
        self.clicks = clicks
        self.click_index = 0
        self.graph = graph
        self.latent = latent
        self.max_k = max_k
        self.window_ms = window_ms
        self.now = None

    def advance(self, timestamp):
        if timestamp == self.now:
            return
        if self.now is not None and timestamp < self.now:
            raise ValueError("Queries must be in non-decreasing timestamp order")
        cutoff = timestamp - self.window_ms
        while self.recent and self.recent[0][0] < cutoff:
            _, live = self.recent.popleft()
            self.counts[live] -= 1
            if self.counts[live] == 0:
                del self.counts[live]
        stop = bisect_left(self.clicks[:, 0], timestamp, lo=self.click_index)
        for time, user, live, streamer, eligible in self.clicks[self.click_index:stop].tolist():
            if not eligible:
                continue
            self.history[user].append(streamer)
            self.history_counts[user] += 1
            if time >= cutoff:
                self.recent.append((time, live))
                self.counts[live] += 1
        self.click_index = stop
        self.rooms.advance(timestamp)
        self.now = timestamp

    def popular(self, active_only=True):
        candidates = self.counts
        if active_only:
            candidates = (live for live in candidates if live in self.rooms.active)
        top = nsmallest(self.max_k, candidates, key=lambda live: (-self.counts[live], live))
        if active_only and len(top) < self.max_k:
            top.extend(self.rooms.smallest_unscored(self.counts, self.max_k - len(top)))
        return top

    def recommend(self, user, popular, models):
        direct, collaborative = preference_scores(self.history.get(user, ()), self.graph)
        results = {}
        active = self.rooms.active
        for name, (direct_weight, cf_weight) in models.items():
            if not direct_weight and not cf_weight:
                results[name] = popular
                continue
            boosts = Counter()
            if direct_weight:
                for streamer, score in direct.items():
                    boosts[streamer] += direct_weight * score
            if cf_weight:
                for streamer, score in collaborative.items():
                    boosts[streamer] += cf_weight * score
            candidates = set(popular)
            for streamer in boosts:
                candidates.update(self.rooms.by_streamer.get(streamer, ()))
            results[name] = nsmallest(
                self.max_k,
                candidates,
                key=lambda live: (-(log1p(self.counts[live]) + boosts[active[live][0]]), live),
            )
        if self.latent is not None and "hybrid" in results:
            results["latent_rerank"] = self.latent.rerank(user, results["hybrid"], active)
        return results
