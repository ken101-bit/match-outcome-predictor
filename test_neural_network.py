import unittest 
import random

# Import neural network functions for testing
from neural_network import (
    sigmoid,
    sigmoid_derivative,
    neuron,
    dense_layer,
    initialize_layer,
    forward,
    update_layer,
    calculate_output_gradients,
    calculate_hidden_gradients,
    train_match,
    calculate_loss
)

class TestNeuralNetwork(unittest.TestCase):

    # Verify sigmoid returns 0.5 for a zero score
    def test_sigmoid(self):
        self.assertAlmostEqual(sigmoid(0), 0.5)

    # Verify the sigmoid derivative
    def test_sigmoid_derivative(self):
        self.assertAlmostEqual(
            sigmoid_derivative(0.5), 0.25
        )

    # Verify a single neuron's calculation
    def test_neuron(self):
        result = neuron(
            [0.5, 0.2, 0.5],
            [2.0, 1.5, 0.8],
            0.3
        )

        self.assertAlmostEqual(result, 0.880797, places=6)

    # Verify a dense layer produces four activations
    def test_dense_layer(self):
        weights, biases = initialize_layer(3, 4)
        outputs = dense_layer(
            [0.5, 0.2, 0.5], weights, biases
        )

        self.assertEqual(len(outputs), 4)

    # Verify parameter dimensions
    def test_initialize_layer(self):
        weights, biases = initialize_layer(3, 4)

        self.assertEqual(len(weights), 4)
        self.assertEqual(len(biases), 4)

        for row in weights:
            self.assertEqual(len(row), 3)

    # Verify forward propagation produces a probability
    def test_forward(self):
        random.seed(42)

        hw, hb = initialize_layer(3, 4)
        ow, ob = initialize_layer(4, 1)

        hidden, prediction = forward(
            [0.5, 0.2, 0.5],
            hw, hb, ow[0], ob[0]
        )

        self.assertEqual(len(hidden), 4)
        self.assertGreater(prediction, 0)
        self.assertLess(prediction, 1)

    # Verify gradient descent updates parameters correctly
    def test_update_layer(self):
        weights = [[0.5]]
        biases = [0.0]

        update_layer(
            weights, biases,
            [[0.2]], [0.1], 0.1
        )

        self.assertAlmostEqual(weights[0][0], 0.48)
        self.assertAlmostEqual(biases[0], -0.01)





    # Verify output layer gradients
    def test_output_gradients(self):
        weights, bias = calculate_output_gradients(
            [0.5, 0.5, 0.5, 0.5],
            0.5,
            1
        )

        self.assertEqual(weights, [-0.25] * 4)
        self.assertAlmostEqual(bias, -0.5)

    # Verify hidden layer gradients
    def test_hidden_gradients(self):
        weights, biases = calculate_hidden_gradients(
            [0.5, 0.2, 0.5],
            [0.5] * 4,
            [0.4] * 4,
            -0.5
        )

        self.assertEqual(len(weights), 4)
        self.assertEqual(len(biases), 4)

        # Verify the calculated gradient values
        for row in weights:
            self.assertEqual(len(row), 3)
            self.assertAlmostEqual(row[0], -0.025)
            self.assertAlmostEqual(row[1], -0.01)
            self.assertAlmostEqual(row[2], -0.025)

        for bias in biases:
            self.assertAlmostEqual(bias, -0.05)

    # Verify analytical gradients using numerical approximation
    def test_numerical_gradient(self):
        inputs = [0.5, 0.2, 0.5]
        hw = [[0.1, 0.2, 0.3] for _ in range(4)]
        hb = [0.0] * 4
        ow = [0.4] * 4
        ob = 0.0
        actual = 1

        # Calculate the gradient using backpropagation
        hidden, prediction = forward(
            inputs, hw, hb, ow, ob
        )

        gradients, _ = calculate_hidden_gradients(
            inputs, hidden, ow, prediction - actual
        )

        # Slightly increase and decrease the first weight
        epsilon = 0.00001
        original = hw[0][0]

        hw[0][0] = original + epsilon
        _, plus = forward(inputs, hw, hb, ow, ob)

        hw[0][0] = original - epsilon
        _, minus = forward(inputs, hw, hb, ow, ob)

        # Restore the original weight
        hw[0][0] = original

        # Estimate the gradient from the change in loss
        numerical = (
            calculate_loss(plus, actual)
            - calculate_loss(minus, actual)
        ) / (2 * epsilon)

        # Compare both gradient calculation methods
        self.assertAlmostEqual(
            gradients[0][0], numerical, places=6
        )

    # Verify that training reduces prediction loss
    def test_training_reduces_loss(self):
        random.seed(42)

        hw, hb = initialize_layer(3, 4)
        ow, ob = initialize_layer(4, 1)

        inputs = [0.5, 0.2, 0.5]
        actual = 1

        # Measure loss before training
        _, before = forward(
            inputs, hw, hb, ow[0], ob[0]
        )
        old_loss = calculate_loss(before, actual)

        # Perform one training iteration
        train_match(
            inputs, actual, hw, hb, ow, ob, 0.1
        )

        # Measure loss after training
        _, after = forward(
            inputs, hw, hb, ow[0], ob[0]
        )
        new_loss = calculate_loss(after, actual)

        self.assertLess(new_loss, old_loss)
    # Verify output layer gradients
    def test_output_gradients(self):
        weights, bias = calculate_output_gradients(
            [0.5, 0.5, 0.5, 0.5],
            0.5,
            1
        )

        self.assertEqual(weights, [-0.25] * 4)
        self.assertAlmostEqual(bias, -0.5)

    # Verify hidden layer gradients
    def test_hidden_gradients(self):
        weights, biases = calculate_hidden_gradients(
            [0.5, 0.2, 0.5],
            [0.5] * 4,
            [0.4] * 4,
            -0.5
        )

        self.assertEqual(len(weights), 4)
        self.assertEqual(len(biases), 4)

        # Verify the calculated gradient values
        for row in weights:
            self.assertEqual(len(row), 3)
            self.assertAlmostEqual(row[0], -0.025)
            self.assertAlmostEqual(row[1], -0.01)
            self.assertAlmostEqual(row[2], -0.025)

        for bias in biases:
            self.assertAlmostEqual(bias, -0.05)

    # Verify analytical gradients using numerical approximation
    def test_numerical_gradient(self):
        inputs = [0.5, 0.2, 0.5]
        hw = [[0.1, 0.2, 0.3] for _ in range(4)]
        hb = [0.0] * 4
        ow = [0.4] * 4
        ob = 0.0
        actual = 1

        # Calculate the gradient using backpropagation
        hidden, prediction = forward(
            inputs, hw, hb, ow, ob
        )

        gradients, _ = calculate_hidden_gradients(
            inputs, hidden, ow, prediction - actual
        )

        # Slightly increase and decrease the first weight
        epsilon = 0.00001
        original = hw[0][0]

        hw[0][0] = original + epsilon
        _, plus = forward(inputs, hw, hb, ow, ob)

        hw[0][0] = original - epsilon
        _, minus = forward(inputs, hw, hb, ow, ob)

        # Restore the original weight
        hw[0][0] = original

        # Estimate the gradient from the change in loss
        numerical = (
            calculate_loss(plus, actual)
            - calculate_loss(minus, actual)
        ) / (2 * epsilon)

        # Compare both gradient calculation methods
        self.assertAlmostEqual(
            gradients[0][0], numerical, places=6
        )

    # Verify that training reduces prediction loss
    def test_training_reduces_loss(self):
        random.seed(42)

        hw, hb = initialize_layer(3, 4)
        ow, ob = initialize_layer(4, 1)

        inputs = [0.5, 0.2, 0.5]
        actual = 1

        # Measure loss before training
        _, before = forward(
            inputs, hw, hb, ow[0], ob[0]
        )
        old_loss = calculate_loss(before, actual)

        # Perform one training iteration
        train_match(
            inputs, actual, hw, hb, ow, ob, 0.1
        )

        # Measure loss after training
        _, after = forward(
            inputs, hw, hb, ow[0], ob[0]
        )
        new_loss = calculate_loss(after, actual)

        self.assertLess(new_loss, old_loss)


# Run the tests directly
if __name__ == "__main__":
    unittest.main()