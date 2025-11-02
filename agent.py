
import numpy as np

class QLearningAgent:
    """
    This class implements the Q-learning agent for the Snakes and Ladders game.
    """
    def __init__(self, state_space_size, action_space_size, alpha=0.1, gamma=0.9, epsilon=0.1):
        """
        Initializes the Q-learning agent.

        Args:
            state_space_size (int): The size of the state space.
            action_space_size (int): The size of the action space.
            alpha (float): The learning rate.
            gamma (float): The discount factor.
            epsilon (float): The exploration rate.
        """
        self.q_table = np.zeros((state_space_size, action_space_size))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def choose_action(self, state):
        """
        Chooses an action using an epsilon-greedy policy.

        Args:
            state (int): The current state.

        Returns:
            int: The chosen action (as an index, 0-5).
        """
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.q_table.shape[1])  # Explore
        else:
            return np.argmax(self.q_table[state, :])  # Exploit

    def update_q(self, state, action, reward, next_state):
        """
        Updates the Q-table using the Q-learning formula.

        Args:
            state (int): The current state.
            action (int): The action taken (as an index, 0-5).
            reward (int): The reward received.
            next_state (int): The next state.
        """
        best_next_action = np.argmax(self.q_table[next_state, :])
        td_target = reward + self.gamma * self.q_table[next_state, best_next_action]
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error

    def get_q_table(self):
        """
        Returns the Q-table.
        """
        return self.q_table
