import math  # Provides mathematical functions
# Import both training and unseen testing matches



def get_features(player_a, player_b):
    # Calculate and scale the rating difference
    rating_diff = (player_a[0] - player_b[0]) / 400

    # Calculate the recent win rate difference
    win_rate_diff = player_a[1] - player_b[1]

    # Calculate and scale the experience difference
    experience_diff = (player_a[2] - player_b[2]) / 100

    # Return all three features as a vector
    return [rating_diff, win_rate_diff, experience_diff]



def initialize_parameters(num_features):
    # Create one weight for each input feature
    weights = [0.0] * num_features

    # Initialize the baseline advantage to zero
    bias = 0.0

    # Return all trainable parameters
    return weights, bias


def calculate_score(features, weights, bias):
    # Start the score with the bias
    score = bias

    # Multiply each feature by its corresponding weight
    for feature, weight in zip(features, weights):
        score += feature * weight

    # Return the combined weighted score
    return score


# Combine the weighted features and bias into one score.
# Weight 1 × rating difference
# Weight 2 × win-rate difference
# Weight 3 × experience difference

# V2 uses several features, each with its own matching weight.
# Multiply each pair and add the results to get one score.
# The feature and weight lis

def sigmoid(score):
    # Convert the weighted score into a probability
    return 1 / (1 + math.exp(-score))

# Get the players' features, calculate a score, and turn it into a win probability.

def predict(player_a, player_b, weights, bias):
    # Extract the three input features
    features = get_features(player_a, player_b)

    # Calculate the weighted sum with bias
    score = calculate_score(features, weights, bias)

    # Convert the score into a win probability
    probability = sigmoid(score)

    return probability




def calculate_loss(probability, actual):
    # Prevent mathematical errors from log(0)
    probability = max(1e-10, min(1 - 1e-10, probability))

    # Calculate binary cross-entropy loss
    loss = -(actual * math.log(probability)
             + (1 - actual) * math.log(1 - probability))

    return loss

# Calculate how wrong a predicted probability is.

def calculate_gradients(features, probability, actual):
    # Calculate the prediction error
    error = probability - actual
# error = prediction - actual result
    # Store the gradient for each weight
    weight_gradients = []

    # Calculate each weight's individual gradient
    for feature in features:
        gradient = error * feature
        weight_gradients.append(gradient)

    # Calculate the gradient for the bias
    bias_gradient = error

    # Return all four gradients
    return weight_gradients, bias_gradient


def update_parameters(weights, bias, weight_gradients,
                      bias_gradient, learning_rate):
## Use the gradients to make a small update to each weight and the bias.

    # Store the updated weights
    new_weights = []

    # Update each weight using its corresponding gradient
    for weight, gradient in zip(weights, weight_gradients):
        new_weight = weight - learning_rate * gradient
        new_weights.append(new_weight)

    # Update the bias using its own gradient
    new_bias = bias - learning_rate * bias_gradient

    # Return the updated model parameters
    return new_weights, new_bias


def train_match(player_a, player_b, actual, weights,
                bias, learning_rate):# Learn from one match and return the updated weights and bias.

     # Extract the input features
    features = get_features(player_a, player_b)

    # Generate a prediction using current parameters
    probability = predict(player_a, player_b, weights, bias)

    # Measure how wrong the prediction is
    loss = calculate_loss(probability, actual)

    # Calculate gradients for all parameters
    weight_gradients, bias_gradient = calculate_gradients(
        features, probability, actual
    )

    # Update the weights and bias
    weights, bias = update_parameters(
        weights, bias, weight_gradients,
        bias_gradient, learning_rate
    )

    # Return updated parameters and prediction loss
    return weights, bias, loss



def train(data, epochs=100, learning_rate=0.01):

    # Initialize three weights and one bias
    weights, bias = initialize_parameters(3)

    # Repeat training for the specified number of epochs
    for epoch in range(epochs):

        total_loss = 0.0  # Track combined prediction loss

        # Train on every match in the dataset
        for match in data:

            # Extract both players' statistics
            player_a = match[:3]
            player_b = match[3:6]

            # Extract the actual match outcome
            actual = match[6]

            # Learn from one match and update parameters
            weights, bias, loss = train_match(
                player_a, player_b, actual,
                weights, bias, learning_rate
            )# Get both players' stats and the match result, then learn from that match.

            # Accumulate prediction loss
            total_loss += loss

        # Calculate average loss for the current epoch
        average_loss = total_loss / len(data)

        # Display progress every 10 epochs
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d} | Loss: {average_loss:.4f}")

    # Return the final learned parameters
    return weights, bias # Train on the matches repeatedly and return the learned parameters.




# Convergence means the model's loss and parameters have mostly stopped changing.

def evaluate(data, weights, bias):

    correct = 0       # Count correct predictions
    total_loss = 0.0  # Store combined prediction loss

    for match in data:

        # Extract player statistics and actual outcome
        player_a = match[:3]
        player_b = match[3:6]
        actual = match[6]

        # Generate a prediction using learned parameters
        probability = predict(player_a, player_b, weights, bias)

        # Convert probability into a predicted winner
        predicted_outcome = 1 if probability >= 0.5 else 0

        # Count correct predictions
        if predicted_outcome == actual:
            correct += 1

        # Accumulate prediction loss
        total_loss += calculate_loss(probability, actual)

    # Calculate overall model performance
    accuracy = correct / len(data)
    average_loss = total_loss / len(data)

    return accuracy, average_loss
# Check predictions and return accuracy and average loss.



def confusion_matrix(data, weights, bias, threshold=0.5): # Use a probability threshold to decide the predicted outcome.
# A confusion matrix counts correct and incorrect predictions.
# True positive: predicted A wins, and A won.
# False positive: predicted A wins, but A lost.
# True negative: predicted A loses, and A lost.
# False negative: predicted A loses, but A won.

    # Initialize all four prediction categories
    tp = 0  # True positive
    tn = 0  # True negative
    fp = 0  # False positive
    fn = 0  # False negative

    for match in data:

        # Extract player statistics and actual outcome
        player_a = match[:3]
        player_b = match[3:6]
        actual = match[6]

        # Generate the model's prediction
        probability = predict(player_a, player_b, weights, bias)

        # Convert probability into a predicted outcome
        predicted = 1 if probability >= threshold else 0
        # Classify the outcome using the selected threshold

        # Categorize the prediction
        if predicted == 1 and actual == 1:
            tp += 1

        elif predicted == 0 and actual == 0:
            tn += 1

        elif predicted == 1 and actual == 0:
            fp += 1

        elif predicted == 0 and actual == 1:
            fn += 1
            # Count correct and incorrect predictions for each outcome.

    # Return all four categories
    return tp, tn, fp, fn
# True/false means the prediction was right/wrong.
# Positive/negative means the model predicted an A win/loss.



def calculate_metrics(tp, tn, fp, fn):

    # Calculate overall prediction accuracy
    accuracy = (tp + tn) / (tp + tn + fp + fn)
# Accuracy: how many predictions were correct.
    # Calculate how reliable positive predictions are
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
# Precision: how often predicted A wins were correct.
    # Calculate how many actual positives we identified
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
# Recall: how many actual A wins were found.
    # Calculate the balance between precision and recall
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )# F1: combines precision and recall.

    # Return all four evaluation metrics
    return accuracy, precision, recall, f1





