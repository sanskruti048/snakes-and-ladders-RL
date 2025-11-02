
import numpy as np

class QLearningAgent:
    """
    Implements a Q-learning agent for a discrete state and action space.

    This agent learns an optimal policy by interacting with an environment
    and updating its Q-table based on the rewards received. The Q-table
    stores the expected future rewards for taking a certain action in a
    certain state.

    Attributes:
        q_table (np.ndarray): The Q-table, a 2D array of size
                              (state_space_size, action_space_size).
        alpha (float): The learning rate, determining how much to update the
                       Q-value from the new information.
        gamma (float): The discount factor, determining the importance of
                       future rewards.
        epsilon (float): The exploration rate, determining the probability
                         of choosing a random action.
    """
    def __init__(self, state_space_size: int, action_space_size: int, alpha: float = 0.1, gamma: float = 0.9, epsilon: float = 0.1) -> None:
        """
        Initializes the QLearningAgent.

        Args:
            state_space_size (int): The number of possible states in the environment.
            action_space_size (int): The number of possible actions in the environment.
            alpha (float): The learning rate (0 < alpha <= 1).
            gamma (float): The discount factor (0 <= gamma <= 1).
            epsilon (float): The exploration rate (0 <= epsilon <= 1).
        """
        self.q_table = np.zeros((state_space_size, action_space_size))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def choose_action(self, state: int) -> int:
        """
        Selects an action for the given state using an epsilon-greedy policy.

        With probability epsilon, a random action is chosen (exploration).
        With probability 1-epsilon, the action with the highest Q-value is
        chosen (exploitation).

        Args:
            state (int): The current state of the environment.

        Returns:
            int: The index of the chosen action.
        """
        if np.random.rand() < self.epsilon:
            # Explore: choose a random action
            return np.random.randint(self.q_table.shape[1])
        else:
            # Exploit: choose the best known action
            return np.argmax(self.q_table[state, :])

    def update_q(self, state: int, action: int, reward: int, next_state: int) -> None:
        """
        Updates the Q-value for a given state-action pair using the Q-learning rule.

        The Q-value is updated based on the reward received and the maximum
        Q-value of the next state.

        Args:
            state (int): The state before the action was taken.
            action (int): The action that was taken.
            reward (int): The reward received for taking the action.
            next_state (int): The state after the action was taken.
        """
        # Q-learning formula
        best_next_action = np.argmax(self.q_table[next_state, :])
        td_target = reward + self.gamma * self.q_table[next_state, best_next_action]
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error

    def get_q_table(self) -> np.ndarray:
        """
        Returns the current Q-table of the agent.

        Returns:
            np.ndarray: The Q-table.
        """
        return self.q_table
