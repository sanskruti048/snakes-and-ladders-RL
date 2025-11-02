"""Pygame-based GUI visualizer for the Snakes and Ladders RL project.

This module provides a graphical interface to visualize a trained agent playing the
Snakes and Ladders game.
"""

import pygame
import sys
import pickle
import numpy as np
import os

# Adjust the path to import from the parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from environment.snake_ladders_env import SnakesAndLaddersEnv

# --- Constants ---
WINDOW_SIZE = 600
GRID_SIZE = 10
SQUARE_SIZE = WINDOW_SIZE // GRID_SIZE

# Colors
BEIGE = (245, 245, 220)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
GOLD = (255, 215, 0)


def get_pos(square: int) -> tuple[int, int]:
    """Converts a board square number to pixel coordinates.

    Args:
        square (int): The square number (1-100).

    Returns:
        tuple[int, int]: The (x, y) coordinates of the center of the square.
    """
    row = (square - 1) // GRID_SIZE
    col = (square - 1) % GRID_SIZE
    if row % 2 != 0:
        col = GRID_SIZE - 1 - col
    x = col * SQUARE_SIZE + SQUARE_SIZE // 2
    y = (GRID_SIZE - 1 - row) * SQUARE_SIZE + SQUARE_SIZE // 2
    return x, y

def draw_board(screen: pygame.Surface, snakes: dict, ladders: dict) -> None:
    """Draws the Snakes and Ladders board.

    Args:
        screen (pygame.Surface): The Pygame screen surface.
        snakes (dict): A dictionary of snake positions.
        ladders (dict): A dictionary of ladder positions.
    """
    font = pygame.font.SysFont(None, 24)
    for i in range(1, 101):
        x, y = get_pos(i)
        rect = pygame.Rect(x - SQUARE_SIZE // 2, y - SQUARE_SIZE // 2, SQUARE_SIZE, SQUARE_SIZE)
        pygame.draw.rect(screen, BEIGE, rect)
        pygame.draw.rect(screen, BLACK, rect, 1)
        text = font.render(str(i), True, BLACK)
        text_rect = text.get_rect(center=(x, y))
        screen.blit(text, text_rect)

    # Draw snakes
    for start, end in snakes.items():
        pygame.draw.line(screen, RED, get_pos(start), get_pos(end), 5)

    # Draw ladders
    for start, end in ladders.items():
        pygame.draw.line(screen, GREEN, get_pos(start), get_pos(end), 5)

    # Highlight goal
    goal_pos = get_pos(100)
    goal_rect = pygame.Rect(goal_pos[0] - SQUARE_SIZE // 2, goal_pos[1] - SQUARE_SIZE // 2, SQUARE_SIZE, SQUARE_SIZE)
    pygame.draw.rect(screen, GOLD, goal_rect, 5)

def draw_agent(screen: pygame.Surface, position: int) -> None:
    """Draws the agent on the board.

    Args:
        screen (pygame.Surface): The Pygame screen surface.
        position (int): The current position of the agent.
    """
    x, y = get_pos(position)
    pygame.draw.circle(screen, BLUE, (x, y), SQUARE_SIZE // 4)

def animate_move(screen: pygame.Surface, start_square: int, end_square: int, snakes: dict, ladders: dict) -> None:
    """Animates the agent's movement from one square to another.

    Args:
        screen (pygame.Surface): The Pygame screen surface.
        start_square (int): The starting square.
        end_square (int): The ending square.
        snakes (dict): A dictionary of snake positions.
        ladders (dict): A dictionary of ladder positions.
    """
    start_pos = get_pos(start_square)
    end_pos = get_pos(end_square)
    steps = 10
    for i in range(steps + 1):
        x = start_pos[0] + (end_pos[0] - start_pos[0]) * i / steps
        y = start_pos[1] + (end_pos[1] - start_pos[1]) * i / steps
        draw_board(screen, snakes, ladders)
        pygame.draw.circle(screen, BLUE, (int(x), int(y)), SQUARE_SIZE // 4)
        pygame.display.flip()
        pygame.time.wait(20)

def run_visualization() -> None:
    """Runs the Pygame visualization.

    Initializes Pygame, loads the trained agent, and runs the game loop to
    visualize the agent playing the game.
    """
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Snakes & Ladders - SARSA Agent")
    font = pygame.font.SysFont(None, 36)

    # Load the trained Q-table
    try:
        with open("results/sarsa_q_table.pkl", 'rb') as f:
            q_table = pickle.load(f)
    except FileNotFoundError:
        print("Error: sarsa_q_table.pkl not found. Please train the SARSA agent first.")
        sys.exit()

    env = SnakesAndLaddersEnv()
    state = env.reset()
    done = False
    steps = 0

    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

        # Get action from agent
        action_idx = np.argmax(q_table[state, :])
        action_roll = action_idx + 1

        # Take a step in the environment
        old_state = state
        next_state, reward, done, info = env.step(action_roll)
        steps += 1

        # Draw the board and agent
        draw_board(screen, env.snakes, env.ladders)
        draw_agent(screen, old_state)
        pygame.display.flip()
        pygame.time.wait(500)

        # Animate the move
        animate_move(screen, old_state, next_state, env.snakes, env.ladders)

        # Display messages
        message = f"Dice Roll: {action_roll} | Position: {next_state} | Steps: {steps}"
        if 'event' in info:
            if info['event'] == 'snake':
                message += " | 🐍 Oops! Bitten by a snake!"
            elif info['event'] == 'ladder':
                message += " | 🪜 Climbed a ladder!"
        
        text = font.render(message, True, BLACK, BEIGE)
        screen.blit(text, (10, 10))
        pygame.display.flip()

        state = next_state

    # Game over message
    win_message = font.render("🏁 Agent reached goal!", True, BLACK, GOLD)
    win_rect = win_message.get_rect(center=(WINDOW_SIZE // 2, WINDOW_SIZE // 2))
    screen.blit(win_message, win_rect)
    pygame.display.flip()
    pygame.time.wait(3000)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    run_visualization()
