# Player A's statistics
player_a = [1600, 0.70, 150]

# Player B's statistics
player_b = [1400, 0.50, 100]

# Calculate the difference for each feature
features = [
    # Compare the players' ratings, win rates, and match experience.
    (player_a[0] - player_b[0]) / 400,  # Rating difference
    player_a[1] - player_b[1],         # Win rate difference
    (player_a[2] - player_b[2]) / 100   # Experience difference
]
# Store the scaled differences as a feature vector.
# Display the feature vector
print(features)




# Assign a separate weight to each feature
weights = [2.0, 1.5, 0.8]

# Initialize the weighted sum
z = 0.0

# Multiply each feature by its corresponding weight
for feature, weight in zip(features, weights):
    z += feature * weight

# Display the dot product
print(f"Weighted sum: {z:.4f}")
# Multiply each feature by its weight and add the results into one score.

# Assign a temporary bias for demonstration
bias = 0.3

# Add the bias to our weighted sum
z = z + bias

# Display the adjusted weighted sum
print(f"Weighted sum with bias: {z:.4f}")
# Add a fixed adjustment to the weighted sum.

#A trainable parameter is a number the model adjusts while learning.

import math  # Provides mathematical functions

def sigmoid(z):
    # Convert the weighted sum into a probability
    return 1 / (1 + math.exp(-z))


# Calculate Player A's win probability
probability = sigmoid(z)
# Turn the score into win probabilities for both players.

# Display both players' probabilities
print(f"Player A win probability: {probability:.2%}")
print(f"Player B win probability: {1 - probability:.2%}")