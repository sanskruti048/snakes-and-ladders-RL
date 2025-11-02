
# Snakes & Ladders with Reinforcement Learning

This project implements a Q-learning agent that learns to play the classic game of Snakes and Ladders. The goal is to demonstrate a simple application of reinforcement learning in a discrete and deterministic environment.

## Project Overview

The Snakes and Ladders game is modeled as a Markov Decision Process (MDP):

*   **States:** The positions on the board, from 1 to 100.
*   **Actions:** The possible dice rolls, from 1 to 6.
*   **Rewards:**
    *   +100 for reaching the final state (100).
    *   -1 for each step taken.
    *   +5 for landing on a ladder.
    *   -5 for landing on a snake.
*   **Transitions:** The agent moves from one state to another based on the dice roll and the presence of snakes or ladders.

The Q-learning agent learns an optimal policy by interacting with the environment and updating its Q-table, which represents the expected future rewards for taking a certain action in a certain state.

## Installation

1.  Clone the repository:
    ```bash
    git clone <your-repository-url>
    ```
2.  Navigate to the project directory:
    ```bash
    cd snakes-and-ladders-rl
    ```
3.  Create and activate a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```
4.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: We will create the `requirements.txt` file in a later step.)*

## How to Train and Test

To train the agent, run the `train.py` script:

```bash
python train.py
```

This will start the training process and save the learning curve plots to the `results/` directory.

## Example Graphs and Results

After training, the `results/` directory will contain the following plots:

**Learning Curve: Moving Average of Rewards**

![Moving Average of Rewards](results/learning_curve.png)

This plot shows the moving average of the rewards per episode. An upward trend indicates that the agent is learning to play the game more efficiently.

**Learning Curve: Moving Average of Moves**

![Moving Average of Moves](results/learning_curve.png)

This plot shows the moving average of the number of moves per episode. A downward trend indicates that the agent is learning to reach the final state in fewer moves.
