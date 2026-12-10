import argparse
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import duckdb
import numpy as np
import pandas as pd

from replay import Replay, fit_itemcf
from latent import LatentReranker


ROOM_COLUMNS = ["live_id", "streamer_id", "start_timestamp", "end_timestamp"]
CLICK_COLUMNS = ["timestamp", "user_id", "live_id", "streamer_id"]
MODELS = {"popular": (0, 0), "history": (2, 0), "itemcf": (0, 12), "hybrid": (2, 12)}
KS = (5, 20, 50)
ARCHIVE_MD5 = "9f0f13950f677a0d9d2224c3e7abb553"


def read_inputs(archive, data_dir):
    if archive:
        with ZipFile(archive) as bundle:
            tables = {}
            for name, columns in (("room.csv", ROOM_COLUMNS), ("click.csv", CLICK_COLUMNS)):
                matches = [key for key in bundle.namelist() if Path(key).name == name]
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one {name} in the archive")
                with bundle.open(matches[0]) as source:
                    tables[name] = pd.read_csv(source, usecols=columns, dtype="Int64")
        return tables["room.csv"], tables["click.csv"]
    return tuple(
        pd.read_csv(data_dir / name, usecols=columns, dtype="Int64")
        for name, columns in (("room.csv", ROOM_COLUMNS), ("click.csv", CLICK_COLUMNS))
    )


def prepare(rooms, clicks):
    """Canonicalize live intervals and independently assess every click's eligibility."""
    with duckdb.connect() as db:
        db.register("room_input", rooms)
        db.register("click_input", clicks)
        db.execute("""
            CREATE TEMP TABLE valid_rooms AS
            SELECT DISTINCT * FROM room_input
            WHERE live_id IS NOT NULL AND streamer_id IS NOT NULL
              AND start_timestamp < end_timestamp;
            CREATE TEMP TABLE conflict AS
            SELECT live_id FROM valid_rooms
            GROUP BY live_id HAVING COUNT(DISTINCT streamer_id) > 1;
            CREATE TEMP TABLE intervals AS
            WITH previous AS (
                SELECT *, MAX(end_timestamp) OVER (
                    PARTITION BY live_id ORDER BY start_timestamp, end_timestamp
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS previous_end
                FROM valid_rooms ANTI JOIN conflict USING (live_id)
            ), segments AS (
                SELECT *, SUM(CASE WHEN previous_end IS NULL OR start_timestamp > previous_end
                                  THEN 1 ELSE 0 END) OVER (
                    PARTITION BY live_id ORDER BY start_timestamp, end_timestamp
                    ROWS UNBOUNDED PRECEDING
                ) AS segment
                FROM previous
            )
            SELECT live_id, streamer_id, MIN(start_timestamp) AS start_timestamp,
                   MAX(end_timestamp) AS end_timestamp
            FROM segments GROUP BY live_id, streamer_id, segment;
            CREATE TEMP TABLE valid_clicks AS
            SELECT DISTINCT timestamp, user_id, live_id, streamer_id
            FROM click_input WHERE timestamp IS NOT NULL AND user_id IS NOT NULL
              AND live_id IS NOT NULL AND streamer_id IS NOT NULL;
        """)
        counts = db.execute("""
            SELECT (SELECT COUNT(*) FROM valid_rooms),
                   (SELECT COUNT(*) FROM conflict),
                   (SELECT COUNT(*) FROM intervals)
        """).fetchone()
        intervals = db.execute("""
            SELECT start_timestamp, end_timestamp, live_id, streamer_id FROM intervals
            ORDER BY start_timestamp, end_timestamp, live_id, streamer_id
        """).fetchnumpy()
        logs = db.execute("""
            SELECT c.timestamp, c.user_id, c.live_id, c.streamer_id,
              CASE WHEN i.live_id IS NULL THEN 1
                   WHEN c.timestamp >= i.end_timestamp THEN 2
                   WHEN c.streamer_id <> i.streamer_id THEN 3 ELSE 0 END AS exclusion
            FROM valid_clicks c ASOF LEFT JOIN intervals i
              ON c.live_id = i.live_id AND c.timestamp >= i.start_timestamp
            ORDER BY c.timestamp, c.user_id, c.live_id, c.streamer_id
        """).fetchnumpy()
    intervals = np.column_stack(list(intervals.values()))
    click_array = np.column_stack([logs[column] for column in CLICK_COLUMNS] + [logs["exclusion"] == 0])
    exclusions = Counter(logs["exclusion"].tolist())
    stats = {
        "raw_room_rows": len(rooms), "distinct_valid_room_rows": counts[0],
        "conflicting_streamer_room_ids": counts[1], "canonical_intervals": counts[2],
        "live_ids": int(np.unique(intervals[:, 2]).size),
        "raw_click_rows": len(clicks), "clean_click_rows": len(click_array),
        "asof_exclusion_counts": dict(zip(
            ("eligible", "no_prior_room_interval", "closed_room", "streamer_mismatch"),
            (exclusions.get(code, 0) for code in range(4)),
        )),
    }
    return intervals, click_array, stats


def partition(clicks, validation_size, test_size, seed):
    times = clicks[:, 0]
    if len(times) < 10:
        raise ValueError("The dataset must contain enough click rows for all three time splits")
    val_time, test_time = time_cuts(times)
    val_index = int(np.searchsorted(times, val_time))
    test_index = int(np.searchsorted(times, test_time))
    rng = np.random.default_rng(seed)
    queries = {}
    for name, low, high, limit in (
        ("validation", val_index, test_index, validation_size),
        ("test", test_index, len(clicks), test_size),
    ):
        if low == high or not val_index:
            raise ValueError("Click timestamps do not permit three non-empty splits")
        indexes = np.arange(low, high) if limit == 0 or high - low <= limit else (
            np.sort(rng.choice(high - low, size=limit, replace=False)) + low
        )
        queries[name] = clicks[indexes]
    return clicks[:val_index], queries, (val_index, test_index, val_time, test_time)


def time_cuts(times):
    return int(times[len(times) * 70 // 100]), int(times[len(times) * 85 // 100])


def scores(ranks, mask):
    subset = ranks[mask]
    if not len(subset):
        return None
    values = {}
    for k in KS:
        hits = (subset <= k) & (subset != 0)
        discounted = 1 / np.log2(subset[hits] + 1)
        values[f"recall@{k}"] = float(hits.mean())
        values[f"ndcg@{k}"] = float(discounted.sum() / len(subset))
    return values


def evaluate(intervals, clicks, graph, queries, models, window, latent=None):
    if latent is not None and "hybrid" not in models:
        raise ValueError("Latent reranking requires the fixed hybrid shortlist")
    replay = Replay(intervals.tolist(), clicks, graph, max(KS), window, latent)
    n = len(queries)
    ranks = {key: np.zeros(n, dtype=np.int16) for key in models}
    if latent is not None:
        ranks["latent_rerank"] = np.zeros(n, dtype=np.int16)
    candidate_sizes = np.zeros(n, dtype=np.int32)
    prior_counts = np.zeros(n, dtype=np.int32)
    recent_target = np.zeros(n, dtype=bool)
    timings = np.zeros(n, dtype=float)
    covered = queries[:, 4].astype(bool)
    stale = total_slots = overlap = static_hits = verified = 0
    verify_stride = max(1, n // 40)
    for i, (timestamp, user, target, _, eligible) in enumerate(queries.tolist()):
        replay.advance(timestamp)
        active = replay.rooms.active
        if eligible and target not in active:
            raise AssertionError("Interval join and active set disagree on an eligible click")
        if i % verify_stride == 0:
            expected = intervals[(intervals[:, 0] <= timestamp) & (timestamp < intervals[:, 1]), 2]
            if set(expected.tolist()) != active.keys():
                raise AssertionError("Live event replay does not match direct interval filtering")
            verified += 1

        first = perf_counter_ns()
        popular = replay.popular()
        recommendations = replay.recommend(user, popular, models)
        timings[i] = (perf_counter_ns() - first) / 1_000_000
        static = replay.popular(active_only=False)[:20]
        stale += sum(room not in active for room in static)
        total_slots += len(static)
        static_hits += int(eligible and target in static)
        overlap += int(len(popular) >= 20)
        candidate_sizes[i] = len(active)
        prior_counts[i] = replay.history_counts[user]
        recent_target[i] = target in replay.counts
        if not eligible:
            continue
        for key, items in recommendations.items():
            if target in items:
                ranks[key][i] = items.index(target) + 1

    masks = {
        "all": np.ones(n, dtype=bool), "eligible": covered,
        "user_no_prior_clicks": covered & (prior_counts == 0),
        "user_1_to_4_prior_clicks": covered & (prior_counts > 0) & (prior_counts < 5),
        "user_5_plus_prior_clicks": covered & (prior_counts >= 5),
        "target_no_recent_clicks": covered & ~recent_target,
        "target_has_recent_clicks": covered & recent_target,
    }
    report = {
        "queries": n, "eligible": int(covered.sum()), "eligible_rate": float(covered.mean()),
        "direct_compare_checks": verified,
        "candidate_count": percentiles(candidate_sizes),
        "ranking_ms_all_listed_models": percentiles(timings),
        "queries_with_20_dynamic_candidates": overlap,
        "static_recent_popular_top20": {
            "slots": total_slots, "out_of_lifecycle_slots": stale,
            "out_of_lifecycle_fraction": stale / total_slots if total_slots else None,
            "eligible_recall_at_20": static_hits / int(covered.sum()) if covered.any() else None,
        },
        "slices": {
            name: {"queries": int(mask.sum()), "models": {key: scores(r, mask) for key, r in ranks.items()}}
            for name, mask in masks.items()
        },
        "funnel_at_20": {
            key: {
                "unavailable": int((~covered).sum()),
                "available_not_retrieved_in_top50": int((covered & (rank == 0)).sum()),
                "retrieved_21_to_50": int((rank > 20).sum()),
                "hit_at_20": int(((rank != 0) & (rank <= 20)).sum()),
            }
            for key, rank in ranks.items()
        },
    }
    return report, ranks


def percentiles(values):
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)}


def paired_user_bootstrap(queries, first, second, seed):
    eligible = queries[:, 4] == 1
    if not eligible.any():
        return None
    _, users = np.unique(queries[eligible, 1], return_inverse=True)
    counts = np.bincount(users)
    differences = ((first[eligible] > 0) & (first[eligible] <= 20)).astype(np.int8)
    differences -= (second[eligible] > 0) & (second[eligible] <= 20)
    totals = np.bincount(users, weights=differences)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(600):
        chosen = rng.integers(len(counts), size=len(counts))
        samples.append(totals[chosen].sum() / counts[chosen].sum())
    return {
        "delta_recall_at_20": float(differences.mean()),
        "interval_95": np.percentile(samples, [2.5, 97.5]).tolist(),
        "user_clusters": len(counts), "replicates": len(samples),
    }


def date(timestamp):
    return datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description="Time-causal KuaiLive retrieval evaluation")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-queries", type=int, default=8000)
    parser.add_argument("--test-queries", type=int, default=24000)
    parser.add_argument("--window-minutes", type=int, default=60)
    args = parser.parse_args()
    if min(args.validation_queries, args.test_queries) < 0 or args.window_minutes <= 0:
        parser.error("query limits must be nonnegative and window-minutes must be positive")

    provenance = {"type": "csv_directory"}
    if args.archive:
        with args.archive.open("rb") as raw:
            checksum = hashlib.file_digest(raw, "md5").hexdigest()
        provenance = {"type": "archive", "md5": checksum, "official_v1": checksum == ARCHIVE_MD5}
    else:
        provenance["table_sha256"] = {}
        for name in ("room.csv", "click.csv"):
            with (args.data_dir / name).open("rb") as raw:
                provenance["table_sha256"][name] = hashlib.file_digest(raw, "sha256").hexdigest()
    print("Reading room and click data", flush=True)
    rooms, raw_clicks = read_inputs(args.archive, args.data_dir)
    intervals, clicks, stats = prepare(rooms, raw_clicks)
    del rooms, raw_clicks
    print(json.dumps(stats), flush=True)
    train, queries, splits = partition(clicks, args.validation_queries, args.test_queries, args.seed)
    val_index, test_index, val_start, test_start = splits
    print("Fitting streamer ItemCF from the training prefix", flush=True)
    graph = fit_itemcf(train.tolist())
    print("Fitting sparse user-streamer latent factors from the same prefix", flush=True)
    latent = LatentReranker.fit(train, args.seed)
    window = args.window_minutes * 60 * 1000
    print(f"Evaluating {len(queries['validation'])} validation queries", flush=True)
    validation, _ = evaluate(intervals, clicks, graph, queries["validation"], MODELS, window, latent)
    available = validation["slices"]["eligible"]["models"]
    if not validation["eligible"]:
        raise ValueError("No eligible validation queries. Verify room and click coverage")
    selected = max((name for name in available if name != "popular"),
                   key=lambda name: available[name]["ndcg@20"])
    print(f"Evaluating {len(queries['test'])} held-out queries ({selected} vs popular)", flush=True)
    test_models = {name: MODELS[name] for name in ("popular", "hybrid", selected) if name in MODELS}
    test, rank = evaluate(intervals, clicks, graph, queries["test"], test_models, window, latent)
    report = {
        "data": provenance, "input_quality": stats, "seed": args.seed, "ks": KS,
        "window_minutes": args.window_minutes, "environment": {
            "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "duckdb": duckdb.__version__,
            "scipy": version("scipy"), "scikit_learn": version("scikit-learn"),
            "processor": platform.processor(),
        },
        "split": {
            "train_rows": val_index, "validation_rows": test_index - val_index,
            "test_rows": len(clicks) - test_index, "first_click_utc": date(int(clicks[0, 0])),
            "validation_start_utc": date(val_start), "test_start_utc": date(test_start),
            "last_click_utc": date(int(clicks[-1, 0])),
        },
        "itemcf_streamers_with_neighbors": len(graph),
        "latent_factors": latent.dimensions, "latent_rank_blend_weight": latent.weight,
        "validation_variants": MODELS, "selected_personalized": selected,
        "validation": validation, "test": test,
        "test_paired_vs_popular": paired_user_bootstrap(
            queries["test"], rank[selected], rank["popular"], args.seed
        ),
        "test_paired_rerank_vs_hybrid": paired_user_bootstrap(
            queries["test"], rank["latent_rerank"], rank["hybrid"], args.seed
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Results written to {args.out}", flush=True)


if __name__ == "__main__":
    main()
