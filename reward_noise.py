"""Paired CartPole experiment. Only the training update sees noisy rewards."""

import argparse
import csv
import sys

import gymnasium as gym
import numpy as np

EDGES = [np.linspace(-limit, limit, 11) for limit in (2.4, 3, 0.21, 3.5)]


def encode(obs):
    return tuple(np.searchsorted(edges, x) for edges, x in zip(EDGES, obs, strict=True))


def target(reward, future, terminated, algorithm, epsilon, gamma=0.99):
    if terminated:
        return reward
    value = future.max()
    if algorithm == "expected-sarsa":
        value = (1 - epsilon) * value + epsilon * future.mean()
    return reward + gamma * value


def train(seed, algorithm, sigma, episodes, eval_episodes=20, *, visits=None):
    env = gym.make("CartPole-v1")
    policy, noise = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    q = np.zeros((12, 12, 12, 12, 2))
    scores = []
    try:
        for episode in range(episodes + eval_episodes):
            training = episode < episodes
            epsilon = max(0.05, 1 - episode / episodes) if training else 0
            state = encode(env.reset(seed=seed * 100000 + episode)[0])
            score = 0
            while True:
                action = (
                    policy.integers(2)
                    if training and policy.random() < epsilon
                    else q[state].argmax()
                )
                if training and visits is not None:
                    visits.append((state, int(action)))
                obs, r, end, limit, _ = env.step(int(action))
                score += r
                nxt = encode(obs)
                if training:
                    y = target(
                        r + noise.normal(0, sigma), q[nxt], end, algorithm, epsilon
                    )
                    q[state][action] += 0.1 * (y - q[state][action])
                state = nxt
                if end or limit:
                    break
            if not training:
                scores.append(score)
        return float(np.mean(scores))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if min(args.episodes, args.seeds) < 1:
        parser.error("Use positive counts")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["algorithm", "seed", "sigma", "mean_clean_return"])
    for algo in ("q-learning", "expected-sarsa"):
        for seed in range(args.seeds):
            for sigma in (0, 1, 5, 10):
                out.writerow(
                    [algo, seed, sigma, train(seed, algo, sigma, args.episodes)]
                )
