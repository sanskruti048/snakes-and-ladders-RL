"""Main script to train the Q-learning agent.

This script imports the train function, runs the training process, and saves the
trained agent's Q-table to a file.
"""

import pickle
from training.train_agent import train

if __name__ == "__main__":
    # Train the agent
    trained_agent, training_metrics = train(episodes=5000)

    # Save the trained agent's Q-table
    with open('results/q_table.pkl', 'wb') as f:
        pickle.dump(trained_agent.get_q_table(), f)

    print("Trained Q-table saved to 'results/q_table.pkl'")