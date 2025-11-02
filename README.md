# 🐍🪜 Snakes & Ladders with Reinforcement Learning

This project implements a Q-learning agent that learns to play the classic game of Snakes and Ladders. The goal is to demonstrate a simple application of reinforcement learning in a discrete and deterministic environment.

## 🔎Project Overview

The Snakes and Ladders game is modeled as a Markov Decision Process (MDP):

*   **States:** The positions on the board, from 1 to 100.
*   **Actions:** The possible dice rolls, from 1 to 6.
*   **Rewards:**
    *   +100 for reaching the final state (100).
    *   -1 for each step taken.
    *   +5 for landing on a ladder.
    *   -5 for landing on a snake.

The Q-learning agent learns an optimal policy by interacting with the environment and updating its Q-table, which represents the expected future rewards for taking a certain action in a certain state.

## 📁Folder Structure

```
snakes_and_ladders_RL/
├── agents/
│   └── q_learning_agent.py
├── environment/
│   └── snake_ladders_env.py
├── training/
│   ├── train_agent.py
│   └── evaluate_agent.py
├── utils/
│   └── plotting.py
├── results/
│   ├── training_progress.png
│   ├── learning_curve.png
│   ├── success_rate.png
│   ├── q_table.pkl
│   └── logs/
│       └── evaluation_metrics.txt
├── main.py
├── demo.ipynb
├── requirements.txt
└── README.md
```

## ⚙️How to Run Training and Evaluation

1.  **Installation**

    Clone the repository and install the required dependencies:
    ```bash
    git clone <your-repository-url>
    cd snakes-and-ladders-rl
    pip install -r requirements.txt
    ```

2.  **Training**

    To train the agent, run the `main.py` script:
    ```bash
    python main.py
    ```
    This will start the training process, save the trained Q-table to `results/q_table.pkl`, and generate the training plots in the `results/` directory.

3.  **Evaluation**

    To evaluate the trained agent, run the `evaluate_agent.py` script:
    ```bash
    python training/evaluate_agent.py
    ```
    This will run a number of test episodes and save the evaluation metrics to `results/logs/evaluation_metrics.txt`.

## Tech Stack

*   Python
*   NumPy
*   Matplotlib

## RL Algorithm

*   **Q-learning:** A model-free reinforcement learning algorithm that learns a policy by estimating the quality of actions in given states.