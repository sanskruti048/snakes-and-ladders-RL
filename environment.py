
import numpy as np
import random

class SnakesAndLaddersEnv:
    """
    This class implements the Snakes and Ladders game as a Reinforcement Learning environment.
    """
    def __init__(self, board_size=100):
        """
        Initializes the Snakes and Ladders environment.

        Args:
            board_size (int): The size of the board (e.g., 100 for a 10x10 board).
        """
        self.board_size = board_size
        self.snakes = {16: 6, 47: 26, 49: 11, 56: 53, 62: 19, 64: 60, 87: 24, 93: 73, 95: 75, 98: 78}
        self.ladders = {1: 38, 4: 14, 9: 31, 21: 42, 28: 84, 36: 44, 51: 67, 71: 91, 80: 100}
        self.player_position = 1

    def reset(self):
        """
        Resets the environment to the starting state.
        """
        self.player_position = 1
        return self.player_position

    def step(self, action):
        """
        Performs a step in the environment.

        Args:
            action (int): The dice roll (1-6).

        Returns:
            tuple: A tuple containing (next_state, reward, done, info).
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

    def render(self, action, old_pos, new_pos, reward, info):
        """
        Prints the progress of the game.
        """
        event_str = ""
        if info['event'] == 'snake':
            event_str = f"→ slid on a snake to {new_pos}"
        elif info['event'] == 'ladder':
            event_str = f"→ climbed a ladder to {new_pos}"

        print(f"Rolled {action} → moved from {old_pos} to {new_pos} {event_str}. Reward: {reward}")


if __name__ == "__main__":
    env = SnakesAndLaddersEnv()
    state = env.reset()
    done = False
    total_reward = 0
    steps = 0

    print("Starting Snakes and Ladders Game!")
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
