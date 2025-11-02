# 🐍🎲 Snakes & Ladders using Reinforcement Learning

---

## 📌 Overview

This project implements the classic Snakes & Ladders board game as a Reinforcement Learning (RL) problem.
The goal is to design, train, and evaluate agents that learn to play the game optimally through trial and error — without any hardcoded logic.

The project progresses through multiple phases, starting from environment design and culminating in advanced RL extensions and performance comparison.

---

## 🧱 Project Phases

### 🪜Phase 1 — Environment & Problem Formulation

**Goal:** Build a modular RL-compatible environment representing the Snakes & Ladders board.

**Key Components:**

- `environment/snake_ladders_env.py`: Implements the board as a Markov Decision Process (MDP).
  - **State Space:** Each board position (1–100).
  - **Action Space:** Dice rolls (1–6).
  - **Transitions:** Agent moves, with snakes sending the player backward and ladders boosting progress.
  - **Reward Scheme:**
    - `+100` → reaching the goal (win)
    - `-10` → landing on a snake
    - `+10` → landing on a ladder
    - `-1` → each move (encourages shorter games)

**Deliverable:**
✅ Fully functional environment simulating the game and compatible with RL algorithms.

### 🪜Phase 2 — Q-Learning Agent (Off-Policy RL)

**Goal:** Train a baseline agent using tabular *Q-Learning* to learn the optimal path to victory.

**Key Components:**

- `agents/q_learning_agent.py`: Implements the Q-learning algorithm.
- `training/train_agent.py`: Trains the agent through multiple self-play episodes.
- `results/q_table.pkl`: Stores the learned Q-values.

**Core Logic:**
```
Q[s,a] = Q[s,a] + α * (r + γ * max(Q[s’, :]) - Q[s,a])
```

**Hyperparameters:**

| Parameter | Description | Value |
|---|---|---|
| α (alpha) | Learning rate | 0.1 |
| γ (gamma) | Discount factor | 0.9 |
| ε (epsilon) | Exploration rate | 1.0 (decays) |
| Episodes | Training iterations | 5000 |

**Deliverables:**
✅ Trained Q-learning agent
✅ Reward plots (`results/learning_curve.png`)
✅ Saved Q-table for reuse

### 🪜Phase 3 — Training Visualization & Logging

**Goal:** Enhance interpretability and experiment tracking.

**Key Components:**

- `utils/plotting.py`: Generates learning curves and comparison graphs.
- `results/logs/`: Stores reward history, episodes, and performance data.
- `demo.ipynb`: Notebook for running visual demos, plotting reward progression, and evaluating convergence.

**Deliverables:**
✅ Clear plots showing improvement in rewards over episodes
✅ CSV logs and saved figures in `/results/`

### 🪜Phase 4 — SARSA Implementation (On-Policy RL Extension)

**Goal:** Extend the framework to include *SARSA* (State-Action-Reward-State-Action), an on-policy RL algorithm.

**Why SARSA?**
SARSA improves realism by learning the value of the policy being followed — rather than the optimal one assumed by Q-learning.
This gives a deeper understanding of on-policy vs. off-policy behavior and how exploration affects learning stability.

**Key Components:**

- `agents/sarsa_agent.py`: SARSA implementation.
- `training/train_sarsa.py`: Training script using the SARSA update rule.
- `results/sarsa_q_table.pkl`: Trained Q-table for SARSA.
- `results/sarsa_learning_curve.png`: Training curve visualization.
- `results/learning_curve_comparison.png`: Side-by-side comparison with Q-learning.

**Core Logic:**
```
Q[s,a] = Q[s,a] + α * (r + γ * Q[s’,a’] - Q[s,a])
```

**Results Comparison:**

| Metric | Q-Learning | SARSA |
|---|---|---|
| Learning Type | Off-Policy | On-Policy |
| Convergence Speed | Faster | Slightly Slower |
| Policy Behavior | Greedy | Safer/Exploratory |
| Stability | Less stable | More consistent |

**Deliverables:**
✅ SARSA agent and trainer
✅ Comparative plots
✅ README section documenting theory & results

---

## 🧩 Project Architecture

```
snakes_and_ladders_RL/
├── agents/
│   ├── q_learning_agent.py
│   └── sarsa_agent.py
├── environment/
│   └── snake_ladders_env.py
├── training/
│   ├── train_agent.py
│   ├── train_sarsa.py
│   └── evaluate_agent.py
├── utils/
│   └── plotting.py
├── visualization/
│   └── matplotlib_visualizer.py
├── results/
│   ├── q_learning_curve.png
│   ├── sarsa_learning_curve.png
│   ├── learning_curve_comparison.png
│   ├── gameplay_animation.gif
│   ├── q_table.pkl
│   ├── sarsa_q_table.pkl
│   └── logs/
│       └── evaluation_metrics.txt
├── main.py
├── demo.ipynb
├── requirements.txt
└── README.md
```

---

## 📊 Example Results

| Algorithm | Average Reward | Avg. Steps to Win | Notes |
|---|---|---|---|
| Q-Learning | ↑ Higher variance | 40–60 | Faster but more unstable |
| SARSA | ↑ Stable improvement | 50–70 | Slower but consistent |

**📈 Learning Curves:**

- **Q-learning:** Rapid early convergence, fluctuating reward trend.
- **SARSA:** Gradual improvement with smoother convergence.

---

## 🎬 Gameplay Visualization

Here is an example of the trained SARSA agent playing the game:

![Gameplay Animation](results/gameplay_animation.gif)

---

## 🧠 Key Learnings

- MDP formulation for discrete environments.
- Implementation of *Q-Learning* and *SARSA* from scratch.
- Reward shaping and exploration-exploitation balance.
- Visualization and analysis of RL performance metrics.
- Modular and reproducible project structure.

---

## ⚙️ Setup & Usage

1️⃣ **Clone the Repository**
```bash
git clone https://github.com/sanskruti048/snakes-and-ladders-RL.git
cd snakes-and-ladders-RL
```

2️⃣ **Install Dependencies**
```bash
pip install -r requirements.txt
```

3️⃣ **Train Agents**

To train the Q-learning and SARSA agents, run the `demo.ipynb` notebook.

4️⃣ **Visualize Gameplay**

To generate an animated GIF of the trained SARSA agent playing the game, run:
```bash
python -m visualization.matplotlib_visualizer
```

---

## 💡 Future Enhancements

- Integrate DQN (Deep Q-Network) using PyTorch for continuous state representations.
- Add a multi-agent version (2+ players learning simultaneously).
- Build a CLI or GUI visualization for live board playback.
- Integrate with OpenAI Gym API for broader RL compatibility.
- Experiment with distributed training for faster convergence.

---

## 🧾 License

This project is open-source under the MIT License.

---

## 👩‍💻 Author

**Sanskruti Sugandhi**
*AI & Data Science Engineer*

📫 **Connect:**

- **GitHub:** [sanskruti048](https://github.com/sanskruti048)
- **LinkedIn:** [Sanskruti Sugandhi](https://www.linkedin.com/in/sanskruti-sugandhi/)
- **Blog:** [dev.to/sanskruti_sugandhi](https://dev.to/sanskruti_sugandhi)

---

## 🌟 Closing Note

This project demonstrates how a simple board game can evolve into a complete RL pipeline — from environment engineering to algorithmic comparison.
It’s not just a game of chance anymore — it’s a data-driven journey to intelligent decision-making.