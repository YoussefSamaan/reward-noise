"""Tabular agents from cells 19, 21, 23, 25 and 29 of our original notebook (zero-based)."""

import random

import numpy as np


class Tiling:
    def __init__(self, env, bins, num_of_tiles):
        self.bins = bins
        self.num_of_tiles = num_of_tiles
        self.tilings = self.create_tilings(env, bins, num_of_tiles)

    def create_tilings(self, env, bins, num_of_tiles):
        low = env.observation_space.low
        high = env.observation_space.high
        displacement = np.arange(1, len(bins) + 1)
        tilings = []
        for i in range(num_of_tiles):
            tiling = []
            low_i = low - random.random() * 0.3 * low
            high_i = high + random.random() * 0.3 * high
            segments_size = (high_i - low_i) / bins
            displacement_i = displacement * i % num_of_tiles
            displacement_i = displacement_i * segments_size
            low_i = low_i + displacement_i
            high_i = high_i + displacement_i
            tiling = [np.linspace(i, j, k - 1) for i, j, k in zip(low_i, high_i, bins)]
            tilings.append(tiling)
        return tilings

    def get_tiling_ids(self, observation):
        tiling_ids = []
        for tiling in self.tilings:
            current_tiling = []
            for i in range(len(tiling)):
                current_tiling.append(np.digitize(observation[i], tiling[i]))
            tiling_ids.append(current_tiling)
        return tiling_ids


class Expected_Sarsa_Agent:
    def __init__(
        self,
        env,
        get_actions_fn,
        update_weight_fn,
        learning_rate,
        gamma=0.99,
        epsilon=1.0,
        eps_dec=1e-5,
        eps_min=0.01,
        bins=(5),
        num_of_tilings=4,
    ):
        if len(bins) != env.observation_space.shape[0]:
            raise ValueError(
                "the bins value should match the shape of the observation space in the environment"
            )
        self.learning_rate = learning_rate
        self.num_of_actions = env.action_space.n
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_dec = eps_dec
        self.eps_min = eps_min
        self.get_actions = get_actions_fn
        self.update_weight = update_weight_fn
        self.num_of_tilings = num_of_tilings
        self.tiling_object = Tiling(env, bins, num_of_tilings)
        self.weights = np.random.uniform(
            -0.001, 0.001, (num_of_tilings, *bins, env.action_space.n)
        )

    def choose_action(self, observation):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.num_of_actions)
        else:
            observation_state_tiling_ids = self.tiling_object.get_tiling_ids(
                observation
            )
            action_values = []
            for i, state_tiling_id in enumerate(observation_state_tiling_ids):
                action_values.append(self.get_actions(self.weights[i], state_tiling_id))
            action_values = np.mean(action_values, axis=0)
            return np.random.choice(
                np.flatnonzero(action_values == action_values.max())
            )

    def decrement_epsilon(self):
        self.epsilon = (
            self.epsilon - self.eps_dec if self.epsilon > self.eps_min else self.eps_min
        )

    def learn(self, state, action, reward, next_state):
        state_ids = self.tiling_object.get_tiling_ids(state)
        next_state_ids = self.tiling_object.get_tiling_ids(next_state)
        for i in range(self.num_of_tilings):
            next_state = next_state_ids[i]
            state = state_ids[i]
            expected_value = 0
            Q_s_prime = self.get_actions(self.weights[i], next_state)

            expected_value = np.sum(Q_s_prime * self.epsilon / Q_s_prime.size) + (
                1 - self.epsilon
            ) * np.max(Q_s_prime)

            # state_action_values = Q_s_prime
            # value_sum = np.sum(state_action_values)
            # max_value = np.max(state_action_values)
            # max_count = len(state_action_values[state_action_values == max_value])
            # k = self.num_of_actions # total number of actions

            # expected_value_for_max = max_value * ((1 - self.epsilon) / max_count + self.epsilon / k) * max_count
            # expected_value_for_non_max = (value_sum - max_value * max_count) * (self.epsilon / k)

            # expected_value = expected_value_for_max + expected_value_for_non_max

            target = reward + self.gamma * expected_value
            self.update_weight(
                self.weights[i],
                state,
                action,
                self.get_actions(self.weights[i], state)[action]
                + self.learning_rate
                * (target - self.get_actions(self.weights[i], state)[action]),
            )

        self.decrement_epsilon()


class Q_Learning_Agent:
    def __init__(
        self,
        env,
        get_actions_fn,
        update_weight_fn,
        learning_rate,
        gamma=0.99,
        epsilon=1.0,
        eps_dec=1e-5,
        eps_min=0.01,
        bins=(5),
        num_of_tilings=4,
    ):
        if len(bins) != env.observation_space.shape[0]:
            raise ValueError(
                "the bins value should match the shape of the observation space in the environment"
            )
        self.learning_rate = learning_rate
        self.num_of_actions = env.action_space.n
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_dec = eps_dec
        self.eps_min = eps_min
        self.get_actions = get_actions_fn
        self.update_weight = update_weight_fn
        self.num_of_tilings = num_of_tilings
        self.tiling_object = Tiling(env, bins, num_of_tilings)
        self.weights = np.random.uniform(
            -0.001, 0.001, (num_of_tilings, *bins, env.action_space.n)
        )

    def choose_action(self, observation):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.num_of_actions)
        else:
            observation_state_tiling_ids = self.tiling_object.get_tiling_ids(
                observation
            )
            action_values = []
            for i, state_tiling_id in enumerate(observation_state_tiling_ids):
                action_values.append(self.get_actions(self.weights[i], state_tiling_id))
            action_values = np.mean(action_values, axis=0)
            return np.random.choice(
                np.flatnonzero(action_values == action_values.max())
            )

    def decrement_epsilon(self):
        self.epsilon = (
            self.epsilon - self.eps_dec if self.epsilon > self.eps_min else self.eps_min
        )

    def learn(self, state, action, reward, next_state):
        state_ids = self.tiling_object.get_tiling_ids(state)
        next_state_ids = self.tiling_object.get_tiling_ids(next_state)
        for i in range(self.num_of_tilings):
            next_state = next_state_ids[i]
            state = state_ids[i]
            expected_value = 0
            Q_s_prime = self.get_actions(self.weights[i], next_state)

            expected_value = np.max(Q_s_prime)

            target = reward + self.gamma * expected_value
            self.update_weight(
                self.weights[i],
                state,
                action,
                self.get_actions(self.weights[i], state)[action]
                + self.learning_rate
                * (target - self.get_actions(self.weights[i], state)[action]),
            )

        self.decrement_epsilon()


def reward_no_change(reward):
    return reward


def reward_normal_mean_0_std_1(reward):
    return reward + np.random.normal(0, 1)


def reward_normal_mean_0_std_5(reward):
    return reward + np.random.normal(0, 5)


def reward_normal_mean_0_std_10(reward):
    return reward + np.random.normal(0, 10)


def reward_uniform_low_0_high_1(reward):
    return reward + np.random.uniform(0, 1)


def reward_uniform_low_n1_high_1(reward):
    return reward + np.random.uniform(-1, 1)


def reward_uniform_low_n5_high_5(reward):
    return reward + np.random.uniform(-5, 5)


def CartPole_get_actions(weights, state):
    return weights[state[0]][state[1]][state[2]][state[3]]


def CartPole_update_weights(weights, state, action, value):
    weights[state[0]][state[1]][state[2]][state[3]][action] = value
