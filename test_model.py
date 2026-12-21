# Import Python's built-in testing framework
import unittest

# Import machine learning functions for testing
# Import machine learning functions for testing
from model import (
    initialize_parameters,
    get_features,
    calculate_score,
    sigmoid,
    predict,
    calculate_loss,
    calculate_gradients,
    update_parameters,
    train_match,
    train,
    evaluate,
    confusion_matrix,
    calculate_metrics
)

# Group our machine learning unit tests
class TestModel(unittest.TestCase):

    # Verify parameter initialization
    def test_initialize_parameters(self):

        weights, bias = initialize_parameters(3)

        # Verify all three weights start at zero
        self.assertEqual(weights, [0.0, 0.0, 0.0])

        # Verify the bias starts at zero
        self.assertEqual(bias, 0.0)

    # Verify feature extraction
    def test_get_features(self):

        # Define two sample players
        player_a = (1600, 0.70, 150)
        player_b = (1400, 0.50, 100)

        # Extract normalized feature differences
        features = get_features(player_a, player_b)

        # Verify each calculated feature
        self.assertAlmostEqual(features[0], 0.5)
        self.assertAlmostEqual(features[1], 0.2)
        self.assertAlmostEqual(features[2], 0.5)

        # Verify that the weighted score is calculated correctly
    def test_calculate_score(self):

        # Define sample features, weights, and bias
        features = [0.5, 0.2, 0.5]
        weights = [2.0, 1.5, 0.8]
        bias = 0.3

        # Calculate the model's weighted score
        score = calculate_score(features, weights, bias)

        # Verify the expected mathematical result
        self.assertAlmostEqual(score, 2.0)

    # Verify that sigmoid converts scores into probabilities
    def test_sigmoid(self):

        # A neutral score should produce a 50% probability
        self.assertAlmostEqual(sigmoid(0), 0.5)

        # A positive score should produce a probability above 50%
        self.assertGreater(sigmoid(2), 0.5)

        # A negative score should produce a probability below 50%
        self.assertLess(sigmoid(-2), 0.5)

        # Verify that the model generates correct probabilities
    def test_predict(self):

        # Define two sample players
        player_a = (1600, 0.70, 150)
        player_b = (1400, 0.50, 100)

        # Initialize an untrained model
        weights, bias = initialize_parameters(3)

        # Generate a prediction before training
        probability = predict(player_a, player_b, weights, bias)

        # An untrained model should predict 50%
        self.assertAlmostEqual(probability, 0.5)

        # Assign sample learned parameters
        weights = [2.0, 1.5, 0.8]
        bias = 0.3

        # Generate another prediction
        probability = predict(player_a, player_b, weights, bias)

        # Verify the expected probability of approximately 88.08%
        self.assertAlmostEqual(probability, 0.880797, places=6)

        # Verify that the loss function penalizes incorrect predictions
    def test_calculate_loss(self):

        # Player A actually won the match
        actual = 1

        # Calculate loss for three different predictions
        correct_loss = calculate_loss(0.9, actual)
        uncertain_loss = calculate_loss(0.5, actual)
        incorrect_loss = calculate_loss(0.1, actual)

        # Correct predictions should have lower loss
        self.assertLess(correct_loss, uncertain_loss)

        # Incorrect predictions should have higher loss
        self.assertGreater(incorrect_loss, uncertain_loss)

        # Verify the numerical loss of an uncertain prediction
        self.assertAlmostEqual(uncertain_loss, 0.693147, places=6)

        # Verify that gradients are calculated correctly
    def test_calculate_gradients(self):

        # Define sample features and prediction
        features = [0.5, 0.2, 0.5]
        probability = 0.5
        actual = 1

        # Calculate weight and bias gradients
        weight_gradients, bias_gradient = calculate_gradients(
            features, probability, actual
        )

        # Verify each weight gradient
        self.assertAlmostEqual(weight_gradients[0], -0.25)
        self.assertAlmostEqual(weight_gradients[1], -0.10)
        self.assertAlmostEqual(weight_gradients[2], -0.25)

        # Verify the bias gradient
        self.assertAlmostEqual(bias_gradient, -0.5)

        # Test 8: Verify gradient descent updates
    def test_update_parameters(self):

        weights = [0.0, 0.0, 0.0]
        bias = 0.0

        weight_gradients = [-0.25, -0.10, -0.25]
        bias_gradient = -0.5
        learning_rate = 0.1

        # Update the model parameters
        new_weights, new_bias = update_parameters(
            weights,
            bias,
            weight_gradients,
            bias_gradient,
            learning_rate
        )

        # Verify the updated parameters
        self.assertAlmostEqual(new_weights[0], 0.025)
        self.assertAlmostEqual(new_weights[1], 0.010)
        self.assertAlmostEqual(new_weights[2], 0.025)
        self.assertAlmostEqual(new_bias, 0.05)

        # Verify the original weights were not modified
        self.assertEqual(weights, [0.0, 0.0, 0.0])


    # Test 9: Verify learning from a single match
    def test_train_match(self):

        player_a = (1600, 0.70, 150)
        player_b = (1400, 0.50, 100)

        actual = 1
        weights, bias = initialize_parameters(3)

        # Calculate probability before training
        before = predict(player_a, player_b, weights, bias)

        # Train the model on one match
        weights, bias, loss = train_match(
            player_a,
            player_b,
            actual,
            weights,
            bias,
            0.1
        )

        # Calculate probability after training
        after = predict(player_a, player_b, weights, bias)

        # The model should move toward the correct outcome
        self.assertGreater(after, before)
        self.assertGreater(loss, 0)


    # Test 10: Verify the complete training process
    def test_train(self):

        # Create a small controlled training dataset
        data = [
            (1800, 0.8, 200, 1200, 0.3, 50, 1),
            (1200, 0.3, 50, 1800, 0.8, 200, 0)
        ]

        weights, bias = initialize_parameters(3)

        # Measure loss before training
        before_accuracy, before_loss = evaluate(
            data, weights, bias
        )

        # Train the model
        weights, bias = train(
            data,
            epochs=20,
            learning_rate=0.1
        )

        # Measure performance after training
        after_accuracy, after_loss = evaluate(
            data, weights, bias
        )

        # Verify that training improves performance
        self.assertLess(after_loss, before_loss)
        self.assertGreater(after_accuracy, before_accuracy)


    # Test 11: Verify model evaluation
    def test_evaluate(self):

        data = [
            (1800, 0.8, 200, 1200, 0.3, 50, 1),
            (1200, 0.3, 50, 1800, 0.8, 200, 0)
        ]

        weights = [2.0, 1.5, 0.3]
        bias = 0.0

        # Evaluate the model on controlled data
        accuracy, loss = evaluate(data, weights, bias)

        # Both predictions should be correct
        self.assertAlmostEqual(accuracy, 1.0)
        self.assertGreater(loss, 0)
        self.assertLess(loss, 0.693147)


    # Test 12: Verify confusion matrix calculations
    def test_confusion_matrix(self):

        # Create one example of each classification outcome
        data = [
            (1800, 0.8, 200, 1200, 0.3, 50, 1),  # TP
            (1200, 0.3, 50, 1800, 0.8, 200, 0),  # TN
            (1800, 0.8, 200, 1200, 0.3, 50, 0),  # FP
            (1200, 0.3, 50, 1800, 0.8, 200, 1)   # FN
        ]

        weights = [2.0, 1.5, 0.3]
        bias = 0.0

        # Calculate all four classification outcomes
        tp, tn, fp, fn = confusion_matrix(
            data, weights, bias
        )

        # Verify each outcome was counted correctly
        self.assertEqual(tp, 1)
        self.assertEqual(tn, 1)
        self.assertEqual(fp, 1)
        self.assertEqual(fn, 1)


    # Test 13: Verify advanced evaluation metrics
    def test_calculate_metrics(self):

        # Define known classification results
        tp = 8
        tn = 6
        fp = 2
        fn = 4

        # Calculate performance metrics
        accuracy, precision, recall, f1 = calculate_metrics(
            tp, tn, fp, fn
        )

        # Verify each mathematical result
        self.assertAlmostEqual(accuracy, 0.7)
        self.assertAlmostEqual(precision, 0.8)
        self.assertAlmostEqual(recall, 8 / 12)
        self.assertAlmostEqual(f1, 16 / 22)

# Execute all tests when this file runs directly
if __name__ == "__main__":

    unittest.main()