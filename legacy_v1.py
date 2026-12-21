import math  # Provides mathematical functions for our model

# Format: (Player A rating, Player B rating, actual outcome)
# 1 = Player A wins
# 0 = Player A loses



# Features are the information given to the model.
# Here, the players' ratings are the features.
training_data = [
    (1600, 1400, 1),
    (1300, 1700, 0),
    (1500, 1450, 1),
    (1800, 1600, 0),
    (1400, 1600, 0),
    (1700, 1500, 1),
    (1200, 1500, 0),
    (1900, 1400, 1),
    (1500, 1550, 1),
    (1600, 1700, 0),
    (1800, 1500, 1),
    (1400, 1450, 0),
    (1550, 1500, 0),
    (1700, 1300, 1),
    (1300, 1600, 0),
    (1650, 1500, 1),
    (1500, 1800, 0),
    (1750, 1600, 1),
    (1450, 1650, 0),
    (1400, 1800, 1),
]

# Unseen matches used to evaluate the trained model
testing_data = [
    (1650, 1450, 1),
    (1350, 1750, 0),
    (1580, 1530, 1),
    (1850, 1500, 1),
    (1450, 1600, 0),
    (1500, 1700, 0),
    (1700, 1650, 0),
    (1400, 1550, 0),
    (1800, 1400, 1),
    (1600, 1550, 1),
]



# Labels are the correct answers the model learns to predict.
# Here, the match outcome is the label.
# Learning from examples with known answers is called supervised learning.

# Feature scaling makes input numbers easier for the model to work with.
def get_feature(rating_a, rating_b):
    # Calculate and scale the rating difference
    return (rating_a - rating_b) / 400
# A weight is a value the model learns to help make predictions.
# The sigmoid function turns a score into a probability between 0 and 1.

def sigmoid(z):
    # Convert a raw score into a probability between 0 and 1
    return 1 / (1 + math.exp(-z)) #math.exp() calculates the exponential function, using the mathematical constant \(e\).

def predict(rating_a, rating_b, weight):
    # Calculate the scaled rating difference
    x = get_feature(rating_a, rating_b)
#This part of predict takes the two players’ ratings and the model’s weight as inputs.
# It then calls get_feature to calculate a scaled difference between the ratings and stores that value in x. The scaled difference gives the model a useful number to work with in the next step.

    # Apply the weight to calculate a raw score
    z = weight * x

    # Convert the raw score into a win probability
    probability = sigmoid(z)

    return probability

# 0 into 0.5—or 50%. So 0 does not mean a 0% chance. It means the model gives no importance to the rating difference and predicts the same 50% chance either way.

def calculate_error(prediction, actual):
    # Measure the difference between prediction and actual outcome
    error = prediction - actual

    return error


# BCE measures how wrong a predicted probability is.
# Confident wrong predictions get a bigger penalty.
# A loss function measures how wrong the model's predictions are.

def calculate_loss(prediction, actual):
    # Prevent log(0), which would cause a mathematical error
    prediction = max(1e-10, min(1 - 1e-10, prediction))
# Keep the prediction away from 0 and 1 so the logarithm works.
# BCE compares the predicted probability with the actual result (0 or 1).
    # Calculate binary cross-entropy loss
    loss = -(
        actual * math.log(prediction)
        + (1 - actual) * math.log(1 - prediction)
    )
# A lower loss means a better prediction; a higher loss means a worse one.
    return loss

# Probability clipping keeps predictions just above 0 and below 1 to prevent log(0).


# Error = predicted probability - actual result.
# The gradient uses the error to help adjust the model's weight.

# Gradient = error * feature.
# It shows how the weight affects the loss.
# Training adjusts the weight opposite the gradient to reduce the loss.

def update_weight(rating_a, rating_b, actual, weight, learning_rate):
    # Calculate the scaled rating difference
    x = get_feature(rating_a, rating_b)
# Find the scaled rating difference.
    # Make a prediction using the current weight
    prediction = predict(rating_a, rating_b, weight)
# Predict the result and compare it with what happened.
    # Measure the difference between prediction and actual outcome
    error = calculate_error(prediction, actual)
# Use the error and feature to calculate the gradient.
    # Calculate how the weight affects the loss
    gradient = error * x
# Adjust the weight to reduce the error.
    # Adjust the weight in the direction that reduces loss
    new_weight = weight - learning_rate * gradient
# The learning rate controls the size of the adjustment.
    return new_weight
# ^^
# 1. Compare the players' ratings.
# 2. Use the weight to make a prediction.
# 3. Compare the prediction with what happened.
# 4. Figure out how to change the weight.
# 5. Change the weight a little.


## Gradient descent updates the weight based on prediction errors.
# Repeating this with many matches helps the model learn from the data.

def train(data, epochs=1000, learning_rate=0.1):
    weight = 0.0  # Start with an untrained model

    for epoch in range(epochs):

        # Learn from every match in the training dataset
        for rating_a, rating_b, actual in data:

            # Update the weight based on the match outcome
            weight = update_weight(
                rating_a,
                rating_b,
                actual,
                weight,
                learning_rate
            )
#^# Go through each match in the training data.
# Adjust the weight based on each match's result.


        total_loss = 0.0

        # Measure model performance after completing the epoch
        for rating_a, rating_b, actual in data:

            # Make a prediction using the updated weight
            prediction = predict(rating_a, rating_b, weight)
# Predict the chance that Player A wins this match.
            # Add the prediction loss to the total
            total_loss += calculate_loss(prediction, actual)
# Calculate the average loss for all matches.
        # Calculate the average loss across all training matches
        average_loss = total_loss / len(data)
# Calculate the average loss
        # Display progress after the first epoch and every 100 epochs
        if epoch == 0 or (epoch + 1) % 100 == 0: 
            # Print progress after the first epoch and every 100 epochs.
            print(
                f"Epoch {epoch + 1:4d} | "
                f"Loss: {average_loss:.4f} | "
                f"Weight: {weight:.4f}"
            )
# Return the final learned weight
    return weight 


def evaluate(data, weight):
    correct = 0      # Count correct predictions
    total_loss = 0.0  # Store the combined prediction loss
# Check the model's predictions on each match.
    for rating_a, rating_b, actual in data:
# Predict each match's outcome.

        # Predict the probability of Player A winning
        probability = predict(rating_a, rating_b, weight)

        # Convert the probability into a predicted outcome
        predicted_outcome = 1 if probability >= 0.5 else 0
# Predict a win if the probability is at least 50%; otherwise, predict a los.
# Binary classification chooses between two outcomes: win or lose.
        # Check whether the predicted winner actually won
        if predicted_outcome == actual:
            correct += 1

        # Calculate and accumulate the prediction loss
        total_loss += calculate_loss(probability, actual)
# Count correct predictions and add up the loss.

    # Calculate the proportion of correct predictions
    accuracy = correct / len(data)

    # Calculate the average loss across all matches
    average_loss = total_loss / len(data)

    return accuracy, average_loss
# Return the accuracy and average loss.



# Generalization means doing well on matches the model has not trained on.

# Evaluation checks the model without changing its weight.
# High training accuracy but low testing accuracy may mean overfitting.

def custom_prediction(weight):
    print("\n=== CUSTOM MATCH PREDICTOR ===")

    try:
        # Collect pre-match ratings from the user
        rating_a = float(input("Enter Player A rating: "))
        rating_b = float(input("Enter Player B rating: "))
# Ask for both players' ratings and check they are valid.
        # Prevent invalid ratings
        if not (0 < rating_a <= 10000 and 0 < rating_b <= 10000):
            print("Ratings must be between 0 and 10000 (excluding 0).")
            return

        # Predict using the weight learned during training
        probability = predict(rating_a, rating_b, weight)
# Predict each player's chance of winning.
        # Player B's probability is the remaining probability
        probability_b = 1 - probability

        print("\n=== MATCH PREDICTION ===")
        print(f"Player A win probability: {probability:.2%}")
        print(f"Player B win probability: {probability_b:.2%}")
# Display the probabilities and predicted winner.
        # Determine the predicted winner
        if probability > 0.5:
            print("Predicted winner: Player A")
        elif probability < 0.5:
            print("Predicted winner: Player B")
        else:
            print("Both players are equally favored.")

    except ValueError:
        # Handle inputs that are not valid numbers
        print("Invalid input. Please enter numerical ratings.")

# Use the trained model to make a custom prediction.
# Launch the predictor using our trained model

if __name__ == "__main__": # Main guard: run this code only when the file is started directly.
    # Only execute when this file is run directly
    # Run the program's main steps when this file is started directly.
    print("=== MATCH OUTCOME PREDICTOR V1 ===")

    # Evaluate the untrained model
    baseline_accuracy, baseline_loss = evaluate(testing_data, 0.0)
# Compare the untrained model with the trained model.
    # Train the model
    print("\n=== MODEL TRAINING ===")
    trained_weight = train(training_data, epochs=1000, learning_rate=0.1)
# Test the trained model on training and unseen matches.
    # Evaluate model performance
    train_accuracy, train_loss = evaluate(training_data, trained_weight)
    test_accuracy, test_loss = evaluate(testing_data, trained_weight)
# Let the user try a prediction with their own ratings.
    # Display evaluation results
    print("\n=== MODEL EVALUATION ===")
    print(f"Learned weight: {trained_weight:.4f}")

    print("\nBefore training:")
    print(f"Baseline accuracy: {baseline_accuracy:.2%}")
    print(f"Baseline loss: {baseline_loss:.4f}")

    print("\nAfter training:")
    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Testing accuracy: {test_accuracy:.2%}")
    print(f"Testing loss: {test_loss:.4f}")

    # Launch the interactive predictor
    custom_prediction(trained_weight)