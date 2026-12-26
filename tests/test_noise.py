import numpy as np
from reward_noise import encode, target, train


def test_targets():
    q = np.array([2, 6])
    assert target(1, q, True, "q-learning", 0.5) == 1
    assert target(1, q, False, "expected-sarsa", 0.5, 1) == 6
    assert target(1, q, False, "q-learning", 0.5, 1) == 7


def test_seed():
    assert train(1, "q-learning", 1, 4, 2) == train(1, "q-learning", 1, 4, 2)
    assert encode([-99, 99, -99, 99]) == (0, 11, 0, 11)
