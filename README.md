# Does reward noise help a CartPole agent?

**McGill University · COMP 579 group course project · April 2024**

[Original course report](research/writeup.pdf) · [Team notebook](research/original.ipynb)

Our McGill project compared Q-learning, Expected SARSA, DQN and Double DQN on CartPole and Acrobot. In a separate CartPole experiment, I measured how many distinct state–action pairs the two tabular agents explored with and without reward noise.

## Early exploration in the coursework replay

![Both agents visited more distinct state–action pairs with reward noise across all ten matched seeds](results/exploration.svg)

Across 10 seeds, zero-mean Gaussian reward noise (σ = 10) raised average coverage from **105.6 to 244.9** distinct state–action pairs for Q-learning and **106.7 to 238.7** for Expected SARSA. Each run lasted 1,000 episodes. I counted only the first 3,000 steps so that longer episodes wouldn't give one agent more chances to visit new states.

Adding noise cannot inflate this count directly. An agent has to try a new action in a state or reach a new state. CartPole gives feedback every step, so this comparison doesn't establish an effect in sparse-reward tasks.

[Replay data](results/replay.csv) · [Rebuild the figure](plot_exploration.py)

## Follow-up with 30 seeds and different training settings

![Paired differences in state-action coverage and clean return at three noise levels](results/coverage.svg)

We can count distinct state–action pairs visited in the first 3,000 training steps, giving every run the same budget. Each state is a bin in the four-dimensional observation space. A new pair could represent a useful balancing strategy or a new way to fall.

| Noise σ | Q-learning pairs | Clean steps | Expected SARSA pairs | Clean steps |
|---|---:|---:|---:|---:|
| 0 | 294.6 | 57.7 | 300.6 | 59.3 |
| 1 | 305.8 | 70.4 | 318.5 | 65.3 |
| 5 | 311.0 | 47.9 | 325.7 | 41.4 |
| 10 | 316.8 | 37.6 | 319.0 | 37.8 |

The 30-seed averages peaked at different noise levels for coverage and score. At σ = 1, Q-learning gained 12.7 clean steps on average (paired 95% interval +1.6 to +23.8). Expected SARSA gained 6.1 (−5.7 to +17.8). The intervals are exploratory, with no correction for multiple comparisons. The original five seeds are included in the 30.

Noise changes estimated action values, so it can change which action looks best even when the explicit random-action schedule stays fixed by episode. Expected SARSA averages over next actions, but the immediate noisy reward still enters the update. With σ = 1 its between-seed score SD barely changed (26.7 to 26.9). Q-learning’s rose from 20.7 to 28.0. Different episode lengths also change how many steps agents spend at each exploration rate. Coverage alone cannot establish why scores changed.

[All 240 runs](results/coverage.csv) · [Measurement code](exploration.py)

## How did training change over time?

![Average CartPole training return with and without Gaussian noise](results/learning.png)

For the two Gaussian settings highlighted in our course report, Q-learning shows a larger gap than Expected SARSA. Each line averages ten seeded runs from the replay. We score each episode using the environment’s original reward, so a noise draw cannot directly inflate the score.

![Learning curves with one sample standard deviation above and below the mean](results/spread.png)

The shaded bands show how much the runs differ. We first average the last 50 episodes within each run, then calculate the sample standard deviation across ten seeds. At episode 1,000 the Q-learning averages were **17.4 ± 5.7 steps** with noise and **11.7 ± 3.5** without. Expected SARSA averaged **13.5 ± 4.5** with noise and **11.6 ± 3.4** without. The spread describes variability between runs, not uncertainty in the mean.

![Last 100 episodes of each noisy run divided by the same seed’s baseline](results/seeds.png)

Each row compares ten runs with their matched baselines. Only two of the 120 comparisons exceeded 3×. Each agent reuses the same ten baselines across six noise settings, so these comparisons are related. The large outliers help explain why judging an algorithm by its best run can be misleading.

[Episode data for the four curves](results/episodes.csv) · [Build the charts](training_charts.py)

## Replaying the course experiment

The [original agents](course_agents.py) use two overlapping tilings, step-based exploration decay, γ = 1 and a bootstrap term even on terminal transitions. I preserved those choices for a separate [seeded replay](replay.py) of seven conditions, 10 seeds and 1,000 episodes each. Coverage uses the same observer bins as above, independent of the agents’ internal tilings.

| Mean training return | Clean | σ = 1 | σ = 5 | σ = 10 |
|---|---:|---:|---:|---:|
| Q-learning | 11.40 | 15.07 | 12.72 | 16.34 |
| Expected SARSA | 11.51 | 12.61 | 13.18 | 15.54 |

At σ = 10, coverage rose from 105.6 to 244.9 pairs for Q-learning and 106.7 to 238.7 for Expected SARSA. Neither agent doubled its mean return. The original notebook did not specify the random seeds. Its action and reward draws share a random stream, so adding noise also shifts subsequent action draws. The replay cannot isolate that effect. [All 140 runs, including uniform noise](results/replay.csv).

## Five-seed pilot and follow-up settings

![Clean evaluation returns across four noise levels with all five seeds for each agent](results/returns.svg)

[Python](reward_noise.py) · [All 40 runs](results/cartpole.csv)

| Mean clean return | σ = 0 | σ = 1 | σ = 5 | σ = 10 |
|---|---:|---:|---:|---:|
| Q-learning | 50.03 | 77.66 | 45.70 | 52.63 |
| Expected SARSA | 45.36 | 60.12 | 43.65 | 40.21 |

Both averages peaked at σ = 1. Relative to clean training, Q-learning improved in all five matched seeds and Expected SARSA improved in four. At σ = 5, one Expected SARSA run reached 103.6 steps while the group mean fell below the clean baseline. That spread is why the figure shows each seed. Five seeds leave considerable uncertainty. Higher return alone cannot tell us whether agents explored more.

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
python exploration.py
python replay.py
python plot.py
python training_charts.py
```
