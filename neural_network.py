# Import mathematical functions
import math
import random  # Generate random initial weights


# Reuse existing feature extraction and loss functions
from model import get_features, calculate_loss
from dataset import training_data, testing_data


# Convert a weighted score into an activation value
def sigmoid(score):
    return 1 / (1 + math.exp(-score))


# Calculate the output of a single neuron
def neuron(inputs, weights, bias):# A neuron combines inputs and weights into a score, then turns it into an output.

    # Start with the neuron's bias
    score = bias

    # Multiply each input by its corresponding weight
    for input_value, weight in zip(inputs, weights):
        score += input_value * weight

    # Apply the activation function
    return sigmoid(score)
# Multiply each input by its weight, add the bias, and apply sigmoid.


# Calculate the derivative using an existing activation
def sigmoid_derivative(activation):
    return activation * (1 - activation)


# Calculate the output of every neuron in a layer
def dense_layer(inputs, layer_weights, layer_biases):
# Run each neuron's calculation and return all their outputs.\

    # Store the activation of each neuron
    outputs = []

    # Process each neuron using its own weights and bias
    for weights, bias in zip(layer_weights, layer_biases):

        # Calculate the individual neuron's activation
        output = neuron(inputs, weights, bias)

        # Store the activation in the layer output
        outputs.append(output)
# Run several neurons and collect their outputs.
    return outputs

# Initialize the weights and biases of a layer
def initialize_layer(num_inputs, num_neurons):
# Give each neuron a small random weight for every input.

    weights = []
    biases = []

    # Create parameters for each neuron
    for _ in range(num_neurons):

        # Generate one random weight per input
        neuron_weights = [
            random.uniform(-0.5, 0.5)
            for _ in range(num_inputs)
        ]

        # Store the neuron's weights
        weights.append(neuron_weights)

        # Initialize the neuron's bias to zero
        biases.append(0.0)
# Start each neuron's bias at zero.
    return weights, biases

# Pass information through the entire neural network
def forward(inputs, hidden_weights, hidden_biases,
            output_weights, output_bias):
    
# Send inputs through the hidden layer, then the output neuron.

    # Calculate the four hidden neuron activations
    hidden_outputs = dense_layer(
        inputs, hidden_weights, hidden_biases
    )

    # Pass hidden activations into the output neuron
    prediction = neuron(
        hidden_outputs, output_weights, output_bias
    )

    # Return intermediate activations and final prediction
    return hidden_outputs, prediction

# Calculate gradients for the output neuron
def calculate_output_gradients(hidden_outputs, prediction, actual):

# Use the output error to calculate adjustments for the output weights and bias.
    
    # Calculate the output error signal
    output_error = prediction - actual

    # Calculate the gradient of each output weight
    weight_gradients = [
        output_error * activation
        for activation in hidden_outputs
    ]

    # The bias gradient equals the output error
    bias_gradient = output_error

    return weight_gradients, bias_gradient

# Calculate gradients for every hidden neuron
def calculate_hidden_gradients(
    inputs, hidden_outputs, output_weights, output_error
):

    hidden_weight_gradients = []
    hidden_bias_gradients = []

    # Process each hidden neuron
    for activation, weight in zip(hidden_outputs, output_weights):

        # Propagate the error backward using the chain rule
        hidden_error = (
            output_error
            * weight
            * sigmoid_derivative(activation)
        )# Work backward to calculate adjustment signals for the hidden neurons.

        # Calculate the gradient for each incoming weight
        neuron_gradients = [
            hidden_error * input_value
            for input_value in inputs
        ]

        # Store this neuron's weight and bias gradients
        hidden_weight_gradients.append(neuron_gradients)
        hidden_bias_gradients.append(hidden_error)

    return hidden_weight_gradients, hidden_bias_gradients


# Update the weights and biases of an entire layer
def update_layer(weights, biases, weight_gradients,
                 bias_gradients, learning_rate):
# Use the gradients to update every weight and bias in the layer.
    # Loop through every neuron
    for i in range(len(weights)):

        # Update every weight belonging to the neuron
        for j in range(len(weights[i])):
            weights[i][j] -= (
                learning_rate * weight_gradients[i][j]
            )

        # Update the neuron's bias
        biases[i] -= learning_rate * bias_gradients[i]


# Perform one complete training iteration
def train_match(inputs, actual, hidden_weights, hidden_biases,
                output_weights, output_biases, learning_rate):

# Make a prediction, measure its loss, calculate gradients, and update the network.

    # Step 1: Forward propagation
    hidden_outputs, prediction = forward(
        inputs, hidden_weights, hidden_biases,
        output_weights[0], output_biases[0]
    )

    # Step 2: Calculate prediction loss
    loss = calculate_loss(prediction, actual)

    # Step 3: Calculate output gradients
    output_w_grad, output_b_grad = calculate_output_gradients(
        hidden_outputs, prediction, actual
    )

    # Step 4: Calculate hidden gradients
    hidden_w_grad, hidden_b_grad = calculate_hidden_gradients(
        inputs, hidden_outputs,
        output_weights[0], output_b_grad
    )

    # Step 5: Update hidden parameters
    update_layer(
        hidden_weights, hidden_biases,
        hidden_w_grad, hidden_b_grad, learning_rate
    )

    # Step 6: Update output parameters
    update_layer(
        output_weights, output_biases,
        [output_w_grad], [output_b_grad], learning_rate
    )

    return loss

# Train the neural network across multiple epochs
def train(data, epochs=100, learning_rate=0.1):

# Train on every match repeatedly, then return the learned parameters.

    # Initialize reproducible random parameters
    random.seed(42)

    hidden_weights, hidden_biases = initialize_layer(3, 4)
    output_weights, output_biases = initialize_layer(4, 1)

    # Repeat training for the specified number of epochs
    for epoch in range(epochs):

        total_loss = 0.0

        # Train on every match in the dataset
        for match in data:

            # Extract player information and actual outcome
            player_a = match[:3]
            player_b = match[3:6]
            actual = match[6]

            # Convert player information into input features
            inputs = get_features(player_a, player_b)

            # Perform one complete training iteration
            loss = train_match(
                inputs, actual,
                hidden_weights, hidden_biases,
                output_weights, output_biases,
                learning_rate
            )

            total_loss += loss

        # Calculate average loss for this epoch
        average_loss = total_loss / len(data)

        # Display progress every 10 epochs
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: Loss = {average_loss:.4f}")

    # Return all trained parameters
    return (
        hidden_weights, hidden_biases,
        output_weights, output_biases
    )

# Evaluate the trained neural network without updating parameters
def evaluate(data, hidden_weights, hidden_biases,
             output_weights, output_biases):
# Check predictions on matches without changing the network.
    correct = 0
    total_loss = 0.0

    # Evaluate every match
    for match in data:

        # Extract player information and actual outcome
        player_a = match[:3]
        player_b = match[3:6]
        actual = match[6]

        # Convert player information into input features
        inputs = get_features(player_a, player_b)

        # Make a prediction using trained parameters
        _, prediction = forward(
            inputs,
            hidden_weights,
            hidden_biases,
            output_weights[0],
            output_biases[0]
        )

        # Convert probability into a binary prediction
        predicted_class = 1 if prediction >= 0.5 else 0

        # Count correct predictions
        if predicted_class == actual:
            correct += 1

        # Accumulate prediction loss
        total_loss += calculate_loss(prediction, actual)

    # Calculate final evaluation metrics
    accuracy = correct / len(data)
    average_loss = total_loss / len(data)

    return accuracy, average_loss



if __name__ == "__main__":

    print("Training V3 Neural Network...")

    # Train using all 800 training matches
    hidden_weights, hidden_biases, output_weights, output_biases = train(
        training_data,
        epochs=100,
        learning_rate=0.1
    )

    print("\nTraining complete!")

    # Display the learned parameters
    print("Hidden weights:", hidden_weights)
    print("Hidden biases:", hidden_biases)
    print("Output weights:", output_weights)
    print("Output biases:", output_biases)

        # Evaluate performance on training data
    train_accuracy, train_loss = evaluate(
        training_data,
        hidden_weights,
        hidden_biases,
        output_weights,
        output_biases
    )

    # Evaluate performance on unseen testing data
    test_accuracy, test_loss = evaluate(
        testing_data,
        hidden_weights,
        hidden_biases,
        output_weights,
        output_biases
    )
# Compare the network's results on training matches and unseen matches.
    # Display final performance metrics
    print("\n--- V3 Model Evaluation ---")
    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Testing accuracy: {test_accuracy:.2%}")
    print(f"Testing loss: {test_loss:.4f}")