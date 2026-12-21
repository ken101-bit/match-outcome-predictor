# Each match contains:
import random  # Generate randomized synthetic data
import math  # Used to calculate win probabilities
# A rating, A win rate, A experience,
# B rating, B win rate, B experience,
# Actual outcome (1 = A wins, 0 = B wins)


def generate_player():
    # Generate a random player rating
    rating = random.randint(1200, 2000)

    # Generate a recent win rate between 30% and 80%
    win_rate = round(random.uniform(0.30, 0.80), 2)

    # Generate the number of matches played
    experience = random.randint(20, 500)

    # Return all three player attributes
    return rating, win_rate, experience
# Create a random player profile with a rating, win rate, and match count.


def generate_match():
    # Generate statistics for both players
    player_a = generate_player()
    player_b = generate_player()

    # Calculate scaled feature differences
    rating_diff = (player_a[0] - player_b[0]) / 400
    win_rate_diff = player_a[1] - player_b[1]
    experience_diff = (player_a[2] - player_b[2]) / 100
# Find how much Player A leads or trails on each feature.

    # Simulate how strongly each feature influences winning
    score = (
        2.0 * rating_diff
        + 1.5 * win_rate_diff
        + 0.3 * experience_diff
    )# Combine the differences into one weighted score.

    # Convert the score into a win probability
    probability = 1 / (1 + math.exp(-score))
# Turn the score into Player A's win probability.


    # Randomly determine the winner based on probability
    outcome = 1 if random.random() < probability else 0
# Randomly choose the result using that probability.


    # Combine both players' statistics and the actual outcome
    return (*player_a, *player_b, outcome)
# Return both players' stats and the match outcome.



def generate_dataset(size):
    # Create an empty list to store matches
    dataset = []
#It makes a list of random matches. size tells it how many to make.
    # Generate the requested number of matches
    for _ in range(size):
        match = generate_match()
        dataset.append(match)

    return dataset
# Generate and return the requested number of matches.

# Set a fixed seed for reproducible results
random.seed(42)

# Generate 1,000 synthetic matches
full_dataset = generate_dataset(1000)

# Split the dataset into 80% training and 20% testing
training_data = full_dataset[:800]
testing_data = full_dataset[800:]



def analyze_dataset(data):
    # Count matches where Player A won
    wins = sum(match[-1] == 1 for match in data)

    # Calculate how many matches Player B won
    losses = len(data) - wins

    # Calculate the percentage of each outcome
    win_rate = wins / len(data)
    loss_rate = losses / len(data)

    # Display the class distribution
    print(f"Player A wins: {wins} ({win_rate:.2%})")
    print(f"Player B wins: {losses} ({loss_rate:.2%})")



if __name__ == "__main__":

    # Display dataset sizes
    print("\n=== V2 DATASET ===")
    print(f"Total samples: {len(full_dataset)}")
    print(f"Training samples: {len(training_data)}")
    print(f"Testing samples: {len(testing_data)}")

    # Analyze training data distribution
    print("\n=== TRAINING DATA DISTRIBUTION ===")
    analyze_dataset(training_data)

    # Analyze testing data distribution
    print("\n=== TESTING DATA DISTRIBUTION ===")
    analyze_dataset(testing_data)