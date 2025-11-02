import os
import numpy as np
import matplotlib.pyplot as plt

def plot_training_progress(metrics: dict, output_path: str = "results/training_progress.png") -> None:
    """
    Generates and saves plots of the agent's learning progress.

    This function creates two plots:
    1. A moving average of the rewards per episode.
    2. A moving average of the moves per episode.
    The plots are saved to the specified path.

    Args:
        metrics (dict): A dictionary containing the training metrics.
        output_path (str): Path to save the plot.
    """
    episodes = len(metrics['moves_per_episode'])
    if episodes < 100:
        print("Not enough episodes to generate a moving average plot.")
        return

    moving_avg_rewards = np.convolve(metrics['rewards_per_episode'], np.ones(100)/100, mode='valid')
    moving_avg_moves = np.convolve(metrics['moves_per_episode'], np.ones(100)/100, mode='valid')

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(range(100, len(moving_avg_rewards) + 100), moving_avg_rewards)
    plt.title('Training Progress: Moving Average of Rewards')
    plt.xlabel('Episodes')
    plt.ylabel('Average Reward (100-episode MA)')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(100, len(moving_avg_moves) + 100), moving_avg_moves)
    plt.title('Training Progress: Moving Average of Moves')
    plt.xlabel('Episodes')
    plt.ylabel('Average Moves (100-episode MA)')
    plt.grid(True)

    plt.tight_layout()
    
    results_dir = os.path.dirname(output_path)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    plt.savefig(output_path)
    print(f"Training progress plot saved to '{output_path}'")

def plot_learning_curve(rewards: list, output_path: str = "results/learning_curve.png") -> None:
    """
    Plots episode rewards over time.
    Saves the curve and shows the figure.

    Args:
        rewards (list): A list of rewards for each episode.
        output_path (str): Path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(rewards)
    plt.title('Episode Rewards Over Time')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.grid(True)
    
    results_dir = os.path.dirname(output_path)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    plt.savefig(output_path)
    print(f"Learning curve plot saved to '{output_path}'")

def plot_success_rate(wins: list, output_path: str = "results/success_rate.png") -> None:
    """
    Plots how often the agent wins over episodes.

    Args:
        wins (list): A list of booleans indicating if the agent won each episode.
        output_path (str): Path to save the plot.
    """
    episodes = len(wins)
    if episodes < 100:
        print("Not enough episodes to generate a success rate plot.")
        return

    success_rates = np.convolve(wins, np.ones(100)/100, mode='valid') * 100

    plt.figure(figsize=(10, 6))
    plt.plot(range(100, len(success_rates) + 100), success_rates)
    plt.title('Success Rate Over Time (100-episode MA)')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate (%)')
    plt.grid(True)
    
    results_dir = os.path.dirname(output_path)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    plt.savefig(output_path)
    print(f"Success rate plot saved to '{output_path}'")

def plot_learning_curve_comparison(q_learning_rewards: list, sarsa_rewards: list, output_path: str = "results/learning_curve_comparison.png") -> None:
    """
    Plots the learning curves of Q-learning and SARSA on the same graph.

    Args:
        q_learning_rewards (list): A list of rewards for each episode for Q-learning.
        sarsa_rewards (list): A list of rewards for each episode for SARSA.
        output_path (str): Path to save the plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(q_learning_rewards, label='Q-learning')
    plt.plot(sarsa_rewards, label='SARSA')
    plt.title('Q-Learning vs SARSA: Performance Comparison on Snakes & Ladders')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True)
    
    results_dir = os.path.dirname(output_path)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    plt.savefig(output_path)
    print(f"Learning curve comparison plot saved to '{output_path}'")