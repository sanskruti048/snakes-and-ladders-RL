
import numpy as np
import random

class SnakesAndLaddersEnv:
    """
    Represents the Snakes and Ladders game as a Reinforcement Learning environment.

    This environment models the game board, player movement, and rewards
    associated with snakes, ladders, and winning the game. It is designed to be
    used with a reinforcement learning agent.

    Attributes:
        board_size (int): The total number of squares on the game board.
        snakes (dict): A dictionary mapping the start of a snake to its end.
        ladders (dict): A dictionary mapping the start of a ladder to its end.
        player_position (int): The current position of the player on the board.
    """
    def __init__(self, board_size: int = 100) -> None:
        """
        Initializes the Snakes and Ladders environment.

        Args:
            board_size (int): The size of the board (e.g., 100 for a 10x10 board).
                              The states are numbered from 1 to board_size.
        """
        self.board_size = board_size
        self.snakes = {16: 6, 47: 26, 49: 11, 56: 53, 62: 19, 64: 60, 87: 24, 93: 73, 95: 75, 98: 78}
        self.ladders = {1: 38, 4: 14, 9: 31, 21: 42, 28: 84, 36: 44, 51: 67, 71: 91, 80: 100}
        self.player_position = 1

    def reset(self) -> int:
        """
        Resets the environment to the starting state.

        The player is moved back to the starting position (square 1).

        Returns:
            int: The starting position of the player (1).
        """
        self.player_position = 1
        return self.player_position

    def step(self, action: int) -> tuple[int, int, bool, dict]:
        """
        Executes a single step in the environment based on the given action.

        The player moves forward by the number of squares specified by the action (dice roll).
        The position is updated, and rewards are calculated based on whether the player
        lands on a snake, a ladder, or wins the game.

        Args:
            action (int): The dice roll, an integer from 1 to 6.

        Returns:
            tuple: A tuple containing:
                - next_state (int): The player's new position after the step.
                - reward (int): The reward obtained from the step.
                - done (bool): True if the player has reached the final square, False otherwise.
                - info (dict): A dictionary containing additional information about the step,
                               such as whether a snake or ladder was encountered.
        """
        # Ensure action is a valid dice roll
        action = int(action)
        if not 1 <= action <= 6:
            raise ValueError("Action must be a dice roll between 1 and 6.")

        # Store current position
        current_pos = self.player_position

        # Calculate next position, preventing overshooting
        if current_pos + action <= self.board_size:
            next_pos = current_pos + action
        else:
            next_pos = current_pos # Stay in the same position if overshoot

        # Check for snakes or ladders
        reward = -1  # Default reward for a step
        info = {'event': 'move'}

        if next_pos in self.snakes:
            final_pos = self.snakes[next_pos]
            reward -= 5  # Penalty for snakes
            info['event'] = 'snake'
        elif next_pos in self.ladders:
            final_pos = self.ladders[next_pos]
            reward += 5  # Reward for ladders
            info['event'] = 'ladder'
        else:
            final_pos = next_pos

        self.player_position = final_pos

        # Check for win condition
        done = self.player_position == self.board_size
        if done:
            reward = 100  # High reward for winning

        return self.player_position, reward, done, info

    def render(self, action: int, old_pos: int, new_pos: int, reward: int, info: dict) -> None:
        """
        Prints a human-readable representation of the last step taken.

        Args:
            action (int): The dice roll.
            old_pos (int): The player's position before the step.
            new_pos (int): The player's position after the step.
            reward (int): The reward received for the step.
            info (dict): Information about the event (move, snake, or ladder).
        """
        event_str = ""
        if info['event'] == 'snake':
            event_str = f"→ slid on a snake to {new_pos}"
        elif info['event'] == 'ladder':
            event_str = f"→ climbed a ladder to {new_pos}"

        print(f"Rolled {action} → moved from {old_pos} to {new_pos} {event_str}. Reward: {reward}")


if __name__ == "__main__":
    # This block allows for testing the environment by running the script directly.
    # It simulates a single game with random actions and prints the progress.
    env = SnakesAndLaddersEnv()
    state = env.reset()
    done = False
    total_reward = 0
    steps = 0

    print("--- Testing Snakes and Ladders Environment ---")
    print("Starting a new game with random actions.")
    while not done:
        action = random.randint(1, 6)
        old_state = env.player_position
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1
        env.render(action, old_state, next_state, reward, info)

    print(f"\nGame Over in {steps} steps!")
    print(f"Final Position: {env.player_position}")
    print(f"Total Reward: {total_reward}")
    print("--- Environment Test Complete ---")
