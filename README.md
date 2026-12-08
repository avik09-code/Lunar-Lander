# 🚀 LunarLander-v3 with PPO

Training a reinforcement learning agent to land a spacecraft safely on the Moon using **Proximal Policy Optimization (PPO)**, built with Gymnasium, Stable-Baselines3 and PyTorch.

![Agent landing demo](images/demo.gif)

*The trained agent landing between the flags.*

---

## 📖 Table of Contents

- [About the Project](#-about-the-project)
- [Before vs After Training](#-before-vs-after-training)
- [The Environment](#-the-environment)
- [How PPO Works (Short Version)](#-how-ppo-works-short-version)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Training Setup](#-training-setup)
- [Results](#-results)
- [What I Learned](#-what-i-learned)
- [Future Improvements](#-future-improvements)
- [Tech Stack](#-tech-stack)

---

## 🎯 About the Project

This project trains an AI agent to play **LunarLander-v3**, a classic reinforcement learning benchmark. The agent starts with no knowledge of the game and learns, purely from trial and error, how to fire its engines to land between the two flags.

The project has three scripts:

| Script | Purpose |
|---|---|
| `train.py` | Trains the PPO agent (and resumes training if a saved model exists) |
| `evaluate.py` | Tests the trained agent over 200 episodes and prints statistics |
| `play.py` | Watches the trained agent play live in a window |

---

## 🔄 Before vs After Training

- **Before training:** the lander fell and drifted, and when it did touch down it landed far away from the real landing pad.
- **After about 500,000 training steps:** it flies toward the pad between the two flags and lands there reliably.

---

## 🌙 The Environment

[LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) is a Box2D physics environment from Gymnasium.

![LunarLander environment](images/environment.png)

| Property | Value |
|---|---|
| **Goal** | Land softly on the landing pad between the flags |
| **Observation** | 8 numbers: x/y position, x/y velocity, angle, angular velocity, and two flags for whether each leg touches the ground |
| **Actions (4, discrete)** | `0` do nothing, `1` fire left engine, `2` fire main engine, `3` fire right engine |
| **Rewards** | Reward for moving toward the pad and for leg contact; penalty for fuel use and for crashing; **+100** for landing, **-100** for crashing |
| **"Solved" score** | An average reward of **200+** |

---

## 🧠 How PPO Works (Short Version)

PPO is a policy-gradient reinforcement learning algorithm. In simple terms:

1. **Collect experience.** The agent plays the game using its current policy (a neural network) and records what happened.
2. **Estimate what was good.** It works out which actions led to better-than-expected outcomes.
3. **Update carefully.** It improves the policy, but PPO *clips* each update so the policy can't change too much at once. This keeps training stable.
4. **Repeat.**

This project uses Stable-Baselines3's `MlpPolicy`, a multilayer perceptron (fully connected neural network) that maps the 8 observation values to action probabilities.

---

## 📁 Project Structure

```
Lunar-Lander/
├── train.py            # Train (or continue training) the agent
├── evaluate.py         # Evaluate the saved model over 200 episodes
├── play.py             # Watch the agent play in a live window
├── requirements.txt    # Python dependencies
├── .gitignore
├── LICENSE             # (optional) add if you want to set a license
├── models/             # Saved models and checkpoints (created by train.py)
├── logs/               # Training logs and TensorBoard data (created by train.py)
└── images/             # Screenshots, GIFs and plots used in this README
```

---

## ⚙️ Installation

**1. Clone the repository**

```bash
git clone https://github.com/avik09-code/Lunar-Lander.git
cd Lunar-Lander
```

**2. (Recommended) Create a virtual environment**

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

Or install just the essentials manually:

```bash
pip install "gymnasium[box2d]" stable-baselines3 torch tensorboard
```

> ⚠️ **Box2D note:** if installing Box2D fails on Windows, install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) or `pip install swig` first, then retry.

---

## ▶️ Usage

### 1. Train the agent

```bash
python train.py
```

- Trains for **500,000 timesteps** per run.
- Saves the final model to `models/lunar_lander_ppo.zip`.
- Saves a checkpoint every **25,000 steps** in `models/`.
- If a saved model already exists, training **continues from where it stopped**.

### 2. Evaluate the trained agent

```bash
python evaluate.py
```

Runs 200 test episodes with deterministic actions and prints:

```
--- EVALUATION RESULTS ---
Episodes tested: 200
Mean reward: ...
Reward standard deviation: ...
Best reward: ...
Worst reward: ...
Mean episode length: ...
Episodes with positive reward: ... /200
Episodes scoring 200 or higher: ... /200
```

### 3. Watch the agent play

```bash
python play.py
```

Opens a window and plays 50 episodes, printing the reward for each.

### 4. View training curves (optional)

```bash
tensorboard --logdir logs
```

Then open the link shown in the terminal (usually `http://localhost:6006`).

---

## 🛠️ Training Setup

| Setting | Value |
|---|---|
| Algorithm | PPO (Stable-Baselines3) |
| Policy | `MlpPolicy` |
| Environment | `LunarLander-v3` |
| Timesteps per run | 500,000 |
| `n_steps` | 2048 |
| `batch_size` | 64 |
| `gamma` (discount factor) | 0.99 |
| `learning_rate` | 0.0003 |
| Checkpoint frequency | every 25,000 steps |
| Logging | `Monitor` wrapper + TensorBoard |

---

## 📊 Results

### Training progress

| Training steps | Mean reward |
|---|---|
| 10,000 | about -155 |
| 296,960 | about +49.3 |
| ~500,000 (final) | **+251.95** (200-episode evaluation) |

### Final evaluation (200 episodes)

![Evaluation results](images/evaluation_results.png)

| Metric | Value |
|---|---|
| Mean reward | **251.95** |
| Standard deviation | 25.46 |
| Best episode | 304.40 |
| Worst episode | 116.00 |
| Mean episode length | 367.2 steps |
| Episodes with positive reward | **200 / 200** |
| Episodes scoring 200+ | **193 / 200** |

### Interpretation

LunarLander is considered "solved" at an average reward of 200. The final agent averages **251.95**, well above that, and every one of the 200 test episodes had a positive reward. 193 of 200 episodes (96.5%) scored 200 or more, and even the worst episode (116.00) was a decent landing. The low standard deviation (25.46) shows the agent is consistent, not just lucky.

---

## 💡 What I Learned

- How the **agent, environment, reward and policy** loop works in reinforcement learning
- How PPO keeps training stable by limiting how far each update can move the policy
- Why a single reward number is not enough, and why evaluating over many episodes matters
- How hyperparameters such as the learning rate and the number of training steps affect results
- How to save, resume and evaluate models using checkpoints

---

## 🔮 Future Improvements

- [ ] Train for more timesteps and compare against the current model
- [ ] Tune hyperparameters (learning rate, `n_steps`, `ent_coef`, network size)
- [ ] Use multiple parallel environments (`make_vec_env`) for faster training
- [ ] Compare PPO with other algorithms such as DQN or A2C
- [ ] Try the continuous-action version of LunarLander
- [ ] Add a `plot_training.py` script that plots reward vs. steps with Matplotlib and include the training curve in this README

---

## 🤖 Development Note

The code in this project was written with the help of AI. My goal was to understand how reinforcement learning and PPO work by training, evaluating and improving the agent myself.

---

## 🧰 Tech Stack

- **Python 3**
- [Gymnasium](https://gymnasium.farama.org/) (Box2D)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [PyTorch](https://pytorch.org/)
- [TensorBoard](https://www.tensorflow.org/tensorboard)

---

## 🙏 Acknowledgements

- [Farama Foundation](https://farama.org/) for Gymnasium
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) contributors
- Schulman et al., *[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)* (2017)

---

## 📄 License

This project is licensed under the MIT License. Add a `LICENSE` file if you want to include it.
