# Import mathematical functions
import math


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


# Test our first neuron
if __name__ == "__main__": # Test the neuron with sample inputs, weights, and bias.

    # Define three input features
    inputs = [0.5, 0.2, 0.5]

    # Define three weights
    weights = [2.0, 1.5, 0.8]

    # Define the neuron's bias
    bias = 0.3

    # Calculate the neuron's output
    output = neuron(inputs, weights, bias)

    print(f"Neuron output: {output:.4f}")