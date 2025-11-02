"""Matplotlib-based visualizer for the Snakes and Ladders RL project.

This module provides an animated plot to visualize a trained agent playing the
Snakes and Ladders game.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import sys

# Adjust the path to import from the parent directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from environment.snake_ladders_env import SnakesAndLaddersEnv

def get_pos(square: int) -> tuple[float, float]:
    """Converts a board square number to plot coordinates."""
    row = (square - 1) // 10
    col = (square - 1) % 10
    if row % 2 != 0:
        col = 9 - col
    return col + 0.5, 9 - row + 0.5

def draw_board(ax: plt.Axes, snakes: dict, ladders: dict) -> None:
    """Draws the Snakes and Ladders board on the given axes."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xticks(np.arange(10) + 0.5)
    ax.set_yticks(np.arange(10) + 0.5)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True)

    for i in range(1, 101):
        x, y = get_pos(i)
        ax.text(x, y, str(i), ha='center', va='center', fontsize=8)

    for start, end in snakes.items():
        start_pos = get_pos(start)
        end_pos = get_pos(end)
        ax.arrow(start_pos[0], start_pos[1], end_pos[0] - start_pos[0], end_pos[1] - start_pos[1],
                 color='r', head_width=0.3, head_length=0.3, length_includes_head=True)

    for start, end in ladders.items():
        start_pos = get_pos(start)
        end_pos = get_pos(end)
        ax.arrow(start_pos[0], start_pos[1], end_pos[0] - start_pos[0], end_pos[1] - start_pos[1],
                 color='g', head_width=0.3, head_length=0.3, length_includes_head=True)

def run_and_get_history(q_table_path: str) -> list:
    """Runs a game episode and returns the history of states and events."""
    try:
        with open(q_table_path, 'rb') as f:
            q_table = pickle.load(f)
    except FileNotFoundError:
        print(f"Error: {q_table_path} not found. Please train the agent first.")
        sys.exit()

    env = SnakesAndLaddersEnv()
    state = env.reset()
    done = False
    history = []

    while not done:
        action_idx = np.argmax(q_table[state, :])
        action_roll = action_idx + 1
        old_state = state
        next_state, _, done, info = env.step(action_roll)
        history.append({
            'state': old_state,
            'action': action_roll,
            'next_state': next_state,
            'event': info.get('event')
        })
        state = next_state
    return history

def update(frame: int, ax: plt.Axes, history: list, snakes: dict, ladders: dict) -> None:
    """Updates the animation for each frame."""
    ax.clear()
    draw_board(ax, snakes, ladders)
    
    item = history[frame]
    state = item['state']
    action = item['action']
    next_state = item['next_state']
    event = item['event']

    # Draw agent
    agent_pos = get_pos(state)
    ax.plot(agent_pos[0], agent_pos[1], 'bo', markersize=15, label='Agent')

    # Display info
    info_text = f"Step: {frame + 1} | Dice Roll: {action} | Position: {state}"
    if event == 'snake':
        info_text += " | 🐍 Oops! Bitten by a snake!"
    elif event == 'ladder':
        info_text += " | 🪜 Climbed a ladder!"
    
    ax.set_title(info_text, fontsize=10)

    if frame == len(history) - 1:
        ax.set_title(f"🏁 Agent reached goal in {len(history)} steps!", fontsize=12, color='blue')

def create_visualization(q_table_path: str, output_path: str) -> None:
    """Creates and saves the gameplay animation."""
    history = run_and_get_history(q_table_path)
    env = SnakesAndLaddersEnv()

    fig, ax = plt.subplots(figsize=(8, 8))

    ani = animation.FuncAnimation(
        fig, update, frames=len(history), 
        fargs=(ax, history, env.snakes, env.ladders), blit=False, interval=1000
    )

    # Save the animation
    writer = animation.PillowWriter(fps=1)
    ani.save(output_path, writer=writer)
    print(f"Animation saved to {output_path}")

if __name__ == "__main__":
    create_visualization("results/sarsa_q_table.pkl", "results/gameplay_animation.gif")
