# Does reward noise help a CartPole agent?

**McGill University · COMP 579 group course project · April 2024**

[Original course report](research/writeup.pdf) · [Team notebook](research/original.ipynb)

Our class project compared Q-learning, Expected SARSA, DQN and Double DQN on CartPole and Acrobot. This revisit isolates one question. If a tabular agent receives noisy feedback during training, how well does it balance the pole once the noise disappears?

![Clean evaluation returns across four noise levels with all five seeds for each agent](results/returns.svg)

[Python](reward_noise.py) · [All 40 runs](results/cartpole.csv)

| Mean clean return | σ = 0 | σ = 1 | σ = 5 | σ = 10 |
|---|---:|---:|---:|---:|
| Q-learning | 50.03 | 77.66 | 45.70 | 52.63 |
| Expected SARSA | 45.36 | 60.12 | 43.65 | 40.21 |

Both averages peaked at σ = 1. Relative to clean training, Q-learning improved in all five matched seeds and Expected SARSA improved in four. At σ = 5, one Expected SARSA run reached 103.6 steps while the group mean fell below the clean baseline. That spread is why the figure shows each seed. Five seeds leave considerable uncertainty. Higher return alone cannot tell us whether agents explored more. A useful follow-up would track distinct state bins visited per fixed number of training steps.

Each condition trains for 200 episodes of CartPole-v1 and evaluates greedily for 20 more without updates. Only the training target receives zero-mean Gaussian noise. Matched reset seeds and separate random streams for actions and noise keep comparisons paired. Both agents use 12 bins per dimension, a learning rate of 0.1 and discount of 0.99. Time limits allow bootstrapping, while terminal states stop it.

The dots show the follow-up experiment. The class report measured training returns under a different protocol, so the two sets of numbers should be read separately.

## Reproduce with Python 3.12

Run from the project root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python reward_noise.py --episodes 200 --seeds 5 > results/cartpole.csv
python plot.py
```
