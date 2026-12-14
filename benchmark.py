import os
import random
import tempfile
import time
import tracemalloc

from database import get_connection, init_db
from models import Topic
from similarity_engine import SimilarityEngine

SIZES = [1_000, 5_000, 10_000, 50_000, 100_000]

VOCAB = [
    "design", "implementation", "web", "based", "student", "project", "topic",
    "recommendation", "similarity", "detection", "system", "machine", "learning",
    "data", "mining", "network", "security", "cloud", "computing", "mobile",
    "application", "automated", "attendance", "management", "hospital", "record",
    "inventory", "control", "library", "information", "portal", "university",
    "department", "computer", "science", "analysis", "prediction", "model",
]


def generate_synthetic_titles(count: int):
    rng = random.Random(42)
    titles = []
    for i in range(count):
        words = rng.sample(VOCAB, k=7)
        title = f"{' '.join(words).title()} {i}"
        titles.append((title, "2024/2025"))
    return titles


def run_benchmark():
    print(
        f"{'Stored titles':>14} | {'SQLite (MB)':>11} | {'Read (s)':>8} | "
        f"{'Cold Check (s)':>14} | {'Warm Cache (s)':>14} | {'Peak Mem (MB)':>13}"
    )
    print("-" * 88)

    engine = SimilarityEngine(threshold=0.5)
    query_title = "Design and Implementation of a Web Based Project Topic Recommendation System"

    for size in SIZES:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, f"bench_{size}.db")
            init_db(db_path=db_path)

            # Replace seeded 50 rows with exact synthetic size
            conn = get_connection(db_path)
            conn.execute("DELETE FROM topics;")
            conn.commit()
            conn.close()

            Topic.bulk_add(generate_synthetic_titles(size), db_path=db_path)
            db_size_mb = os.path.getsize(db_path) / (1024 * 1024)

            t0 = time.perf_counter()
            topics = Topic.get_all(db_path=db_path)
            read_time = time.perf_counter() - t0

            tracemalloc.start()
            t_cold = time.perf_counter()
            engine.checkSimilarity(query_title, topics)
            cold_time = time.perf_counter() - t_cold

            t_warm = time.perf_counter()
            engine.checkSimilarity(query_title, topics)
            warm_time = time.perf_counter() - t_warm

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            peak_mb = peak_bytes / (1024 * 1024)
            print(
                f"{size:>14,} | {db_size_mb:>11.2f} | {read_time:>8.3f} | "
                f"{cold_time:>14.3f} | {warm_time:>14.3f} | {peak_mb:>13.1f}"
            )


if __name__ == "__main__":
    run_benchmark()