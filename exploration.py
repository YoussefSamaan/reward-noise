"""Paired evaluation with a common interaction budget for coverage."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from reward_noise import train


def measure(args):
    algorithm, seed, sigma = args
    visits = []
    score = train(seed, algorithm, sigma, 200, visits=visits)
    assert len(visits) >= 3000
    return (
        *args,
        score,
        len(visits),
        len(set(visits)),
        *(len(set(visits[:k])) for k in (1000, 2000, 3000)),
        len({s for s, a in visits[:3000]}),
    )


if __name__ == "__main__":
    tasks = [
        (a, i, s)
        for a in ("q-learning", "expected-sarsa")
        for i in range(30)
        for s in (0, 1, 5, 10)
    ]
    with ProcessPoolExecutor(4) as pool, Path("results/coverage.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "algorithm",
                "seed",
                "sigma",
                "return",
                "steps",
                "pairs",
                "pairs1000",
                "pairs2000",
                "pairs3000",
                "states3000",
            ]
        )
        writer.writerows(pool.map(measure, tasks))
