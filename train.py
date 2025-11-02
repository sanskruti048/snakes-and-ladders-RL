
import numpy as np
import matplotlib.pyplot as plt
from environment import SnakesAndLaddersEnv
from agent import QLearningAgent

def train(episodes=5000):
    """
    Trains the Q-learning agent.

    Args:
        episodes (int): The number of episodes to train for.
    """
    env = SnakesAndLaddersEnv()
    agent = QLearningAgent(state_space_size=env.board_size + 1, action_space_size=6)

    metrics = {
        'moves_per_episode': [],
        'rewards_per_episode': [],
        'win_count': 0
    }

    print("Starting training...")
    try:
        for episode in range(episodes):
            state = env.reset()
            done = False
            total_reward = 0
            moves = 0

            while not done:
                action_idx = agent.choose_action(state)
                action_roll = action_idx + 1

                next_state, reward, done, _ = env.step(action_roll)
                agent.update_q(state, action_idx, reward, next_state)

                state = next_state
                total_reward += reward
                moves += 1

            metrics['moves_per_episode'].append(moves)
            metrics['rewards_per_episode'].append(total_reward)
            if env.player_position == env.board_size:
                metrics['win_count'] += 1

            if (episode + 1) % 500 == 0:
                avg_moves = np.mean(metrics['moves_per_episode'][-500:])
                avg_reward = np.mean(metrics['rewards_per_episode'][-500:])
                print(f"Episode {episode + 1}/{episodes} | Avg Moves: {avg_moves:.2f} | Avg Reward: {avg_reward:.2f}")

    except Exception as e:
        print(f"An error occurred during training: {e}")

    print("\nTraining finished.")
    plot_learning_curves(metrics)
    return agent, metrics

def plot_learning_curves(metrics):
    """
    Plots the learning curves for the agent.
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
    plt.title('Learning Curve: Moving Average of Rewards')
    plt.xlabel('Episodes')
    plt.ylabel('Average Reward (100-episode MA)')

    plt.subplot(1, 2, 2)
    plt.plot(range(100, len(moving_avg_moves) + 100), moving_avg_moves)
    plt.title('Learning Curve: Moving Average of Moves')
    plt.xlabel('Episodes')
    plt.ylabel('Average Moves (100-episode MA)')

    plt.tight_layout()
    plt.savefig('results/learning_curve.png')
    print("Learning curve plots saved to 'results/learning_curve.png'")

if __name__ == "__main__":
    trained_agent, training_metrics = train()
    if trained_agent:
        print(f"\nTotal Wins: {training_metrics['win_count']} out of {len(training_metrics['moves_per_episode'])} episodes.")
        print("Q-table shape:", trained_agent.get_q_table().shape)
