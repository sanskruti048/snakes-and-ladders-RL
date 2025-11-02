
import numpy as np

class Agent:
    """
    This class implements the Q-learning agent for the Snakes and Ladders game.
    """
    def __init__(self, state_space_size, action_space_size, learning_rate=0.1, discount_factor=0.9, exploration_rate=1.0, exploration_decay=0.995, min_exploration_rate=0.01):
        """
        Initializes the Q-learning agent.

        Args:
            state_space_size (int): The size of the state space.
            action_space_size (int): The size of the action space.
            learning_rate (float): The learning rate (alpha).
            discount_factor (float): The discount factor (gamma).
            exploration_rate (float): The initial exploration rate (epsilon).
            exploration_decay (float): The decay rate for exploration.
            min_exploration_rate (float): The minimum exploration rate.
        """
        self.q_table = np.zeros((state_space_size, action_space_size))
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate

    def choose_action(self, state):
        """
        Chooses an action using an epsilon-greedy policy.

        Args:
            state (int): The current state.

        Returns:
            int: The chosen action.
        """
        if np.random.rand() < self.exploration_rate:
            return np.random.randint(self.q_table.shape[1])  # Explore
        else:
            return np.argmax(self.q_table[state, :])  # Exploit

    def update_q_table(self, state, action, reward, next_state):
        """
        Updates the Q-table using the Q-learning formula.

        Args:
            state (int): The current state.
            action (int): The action taken.
            reward (int): The reward received.
            next_state (int): The next state.
        """
        best_next_action = np.argmax(self.q_table[next_state, :])
        td_target = reward + self.discount_factor * self.q_table[next_state, best_next_action]
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.learning_rate * td_error

    def decay_exploration(self):
        """
        Decays the exploration rate.
        """
        self.exploration_rate = max(self.min_exploration_rate, self.exploration_rate * self.exploration_decay)

    def get_q_table(self):
        """
        Returns the Q-table.
        """
        return self.q_table
