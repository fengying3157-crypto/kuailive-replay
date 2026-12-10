import unittest

import numpy as np
import pandas as pd

from experiment import CLICK_COLUMNS, ROOM_COLUMNS, evaluate, partition, prepare
from latent import LatentReranker
from replay import ActiveRooms, Replay, fit_itemcf


class ReplayTests(unittest.TestCase):
    def test_lifecycle_half_open_same_tick_and_reentry(self):
        rooms = ActiveRooms([(0, 2, 1, 10), (2, 4, 2, 20), (4, 8, 1, 10)])
        for timestamp, expected in ((0, {1}), (2, {2}), (4, {1}), (8, set())):
            rooms.advance(timestamp)
            self.assertEqual(set(rooms.active), expected)
            self.assertEqual(rooms.smallest_unscored({}, 10), sorted(expected))

    def test_same_tick_clicks_are_excluded_and_old_counts_expire(self):
        intervals = [(0, 200, 1, 10), (0, 200, 2, 20)]
        clicks = np.array([(1, 100, 2, 20, 1), (5, 100, 1, 10, 1), (6, 100, 2, 20, 0)])
        replay = Replay(intervals, clicks, {}, max_k=2, window_ms=4)
        replay.advance(5)
        self.assertEqual(replay.counts, {2: 1})
        self.assertEqual(replay.history_counts[100], 1)
        self.assertEqual(replay.popular(), [2, 1])
        replay.advance(5)
        self.assertEqual(replay.history_counts[100], 1)
        replay.advance(10)
        self.assertEqual(replay.counts, {})
        self.assertEqual(list(replay.history[100]), [20, 10])

    def test_canonicalization_and_asof_boundary(self):
        rooms = pd.DataFrame(
            [(1, 1, 0, 10), (1, 1, 3, 20), (1, 1, 20, 30), (1, 1, 40, 50),
             (2, 2, 0, 100), (2, 3, 0, 100), (3, 3, 3, 3)],
            columns=ROOM_COLUMNS,
        )
        clicks = pd.DataFrame(
            [(20, 7, 1, 1), (20, 7, 1, 1), (30, 7, 1, 1), (40, 7, 1, 1),
             (41, 7, 1, 2), (42, 7, 2, 2), (43, 7, 3, 3)],
            columns=CLICK_COLUMNS,
        )
        intervals, events, stats = prepare(rooms, clicks)
        self.assertEqual(intervals.tolist(), [[0, 30, 1, 1], [40, 50, 1, 1]])
        self.assertEqual(events[:, 4].tolist(), [1, 0, 1, 0, 0, 0])
        self.assertEqual(stats["conflicting_streamer_room_ids"], 1)
        self.assertEqual(stats["asof_exclusion_counts"]["closed_room"], 1)

    def test_topk_boost_can_promote_active_room_but_never_closed_room(self):
        replay = Replay([(0, 10, 1, 1), (0, 20, 2, 2), (0, 20, 3, 1)],
                        np.array([(1, 7, 1, 1, 1), (2, 8, 2, 2, 1)]),
                        {}, max_k=1, window_ms=20)
        replay.advance(10)
        self.assertEqual(replay.popular(active_only=False), [1])
        self.assertEqual(replay.popular(), [2])
        self.assertEqual(replay.recommend(7, [2], {"history": (2, 0)}), {"history": [3]})

    def test_time_split_and_funnel_reconcile(self):
        clicks = np.array([(t, 7, 1 if t < 18 else 2, 10, int(t < 18)) for t in range(20)])
        train, queries, (val_index, test_index, val_time, test_time) = partition(clicks, 0, 0, 42)
        self.assertLess(train[-1, 0], val_time)
        self.assertEqual((val_index, test_index), (14, 17))
        self.assertEqual(queries["test"][0, 0], test_time)
        result, _ = evaluate(
            np.array([(0, 40, 1, 10)]), clicks, fit_itemcf(train.tolist()),
            queries["test"], {"popular": (0, 0)}, 20,
        )
        self.assertEqual(result["eligible"], 1)
        self.assertEqual(sum(result["funnel_at_20"]["popular"].values()), 3)
        self.assertAlmostEqual(result["slices"]["all"]["models"]["popular"]["recall@20"], 1 / 3)
        self.assertEqual(result["slices"]["eligible"]["models"]["popular"]["recall@20"], 1)

    def test_reranking_preserves_membership_and_falls_back_for_unknown_user(self):
        latent = LatentReranker(
            np.array([7]), np.array([10, 20, 30]),
            np.array([[1.0]]), np.array([[0.0], [10.0], [5.0]]), weight=0.7,
        )
        active = {1: (10, 0), 2: (20, 1), 3: (99, 2), 4: (30, 3)}
        original = [1, 2, 3, 4]
        self.assertEqual(latent.rerank(7, original, active), [2, 4, 3, 1])
        self.assertEqual(latent.rerank(77, original, active), original)


if __name__ == "__main__":
    unittest.main()
