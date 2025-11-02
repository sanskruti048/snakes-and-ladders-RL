"""SARSA (State-Action-Reward-State-Action) Agent.

This module defines the SARSA agent for the Snakes and Ladders environment.
SARSA is an on-policy reinforcement learning algorithm.
"""

import pickle
import numpy as np

class SARSAAgent:
    """Implements the SARSA algorithm.

    Attributes:
        state_size (int): The size of the state space.
        action_size (int): The size of the action space.
        q_table (np.ndarray): The Q-table for storing state-action values.
        alpha (float): The learning rate.
        gamma (float): The discount factor.
        epsilon (float): The exploration rate.
        epsilon_decay (float): The decay rate for epsilon.
        epsilon_min (float): The minimum value for epsilon.
    """

    def __init__(self, state_size: int, action_size: int, alpha: float = 0.1, gamma: float = 0.9, epsilon: float = 1.0, epsilon_decay: float = 0.995, epsilon_min: float = 0.1) -> None:
        """Initializes the SARSAAgent.

        Args:
            state_size (int): The size of the state space.
            action_size (int): The size of the action space.
            alpha (float): The learning rate.
            gamma (float): The discount factor.
            epsilon (float): The initial exploration rate.
            epsilon_decay (float): The decay rate for epsilon.
            epsilon_min (float): The minimum value for epsilon.
        """
        self.state_size = state_size
        self.action_size = action_size
        self.q_table = np.zeros((state_size, action_size))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

    def choose_action(self, state: int) -> int:
        """Selects an action using an epsilon-greedy policy.

        Args:
            state (int): The current state.

        Returns:
            int: The chosen action.
        """
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_size)
        else:
            return np.argmax(self.q_table[state, :])

    def update_q_value(self, state: int, action: int, reward: int, next_state: int, next_action: int) -> None:
        """Updates the Q-value using the SARSA update rule.

        Args:
            state (int): The current state.
            action (int): The current action.
            reward (int): The reward received.
            next_state (int): The next state.
            next_action (int): The next action.
        """
        # SARSA update rule
        predict = self.q_table[state, action]
        target = reward + self.gamma * self.q_table[next_state, next_action]
        self.q_table[state, action] += self.alpha * (target - predict)

    def decay_epsilon(self) -> None:
        """Decays the exploration rate (epsilon)."""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_q_table(self, filename: str) -> None:
        """Saves the Q-table to a file.

        Args:
            filename (str): The name of the file to save the Q-table to.
        """
        with open(filename, 'wb') as f:
            pickle.dump(self.q_table, f)
