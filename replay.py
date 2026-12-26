"""Seeded replay of the 2024 CartPole experiment, retaining terminal bootstrapping."""

import csv
import random
from concurrent.futures import ProcessPoolExecutor

import gymnasium as gym
import numpy as np

import course_agents as course
from reward_noise import encode

conditions = {
    "clean": course.reward_no_change,
    "normal1": course.reward_normal_mean_0_std_1,
    "normal5": course.reward_normal_mean_0_std_5,
    "normal10": course.reward_normal_mean_0_std_10,
    "positive": course.reward_uniform_low_0_high_1,
    "uniform1": course.reward_uniform_low_n1_high_1,
    "uniform5": course.reward_uniform_low_n5_high_5,
}


def replay(args):
    name, seed, condition = args
    random.seed(seed)
    np.random.seed(seed)
    agent_type = course.Q_Learning_Agent if name == "Q" else course.Expected_Sarsa_Agent
    with gym.make("CartPole-v1") as env:
        env.observation_space.high[[1, 3]] = 4
        env.observation_space.low[[1, 3]] = -4
        agent = agent_type(
            env,
            course.CartPole_get_actions,
            course.CartPole_update_weights,
            0.1,
            bins=(5,) * 4,
            num_of_tilings=2,
            gamma=1,
            epsilon=0.1,
            eps_min=0.001,
            eps_dec=1e-5,
        )
        seen = set()
        returns = []
        steps = 0
        for episode in range(1000):
            obs, _ = env.reset(seed=seed)
            seed = (
                None  # Seed only the first reset as the RNG persists across episodes.
            )
            score = 0
            while True:
                action = agent.choose_action(obs)
                if steps < 3000:
                    seen.add((encode(obs), action))
                obs2, r, end, limit, _ = env.step(action)
                agent.learn(obs, action, conditions[condition](r), obs2)
                obs = obs2
                score += r
                steps += 1
                if end or limit:
                    break
            returns.append(score)
        assert steps >= 3000
        return (
            *args,
            len(seen),
            steps,
            np.mean(returns),
            np.mean(returns[-100:]),
        ), returns


if __name__ == "__main__":
    tasks = [(a, i, c) for i in range(10) for a in ("Q", "ES") for c in conditions]
    with ProcessPoolExecutor(5) as pool, open("results/replay.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["agent", "seed", "condition", "pairs3000", "total", "mean", "last100"]
        )
        with open("results/episodes.csv", "w") as f:
            curves = csv.writer(f, lineterminator="\n")
            curves.writerow(["agent", "seed", "condition", *range(1, 1001)])
            for row, scores in pool.map(replay, tasks):
                writer.writerow(row)
                agent, seed, condition = row[:3]
                if condition in ("clean", "normal10" if agent == "Q" else "normal1"):
                    curves.writerow([agent, seed, condition, *scores])
