# Import the generated training and testing datasets
from dataset import training_data, testing_data

# Import the machine learning functions
from model import (
    initialize_parameters,
    train,
    evaluate,
    confusion_matrix,
    calculate_metrics
)

# Main function that controls the V2 application
def main():
    # Initialize the untrained model
    weights, bias = initialize_parameters(3)

    print("\n=== V2 AUTOMATED TRAINING ===")

    # Train the model across 100 epochs
    final_weights, final_bias = train(
        training_data,
        epochs=100,
        learning_rate=0.01
    )

    # Display the learned parameters
    print("\n=== LEARNED PARAMETERS ===")
    print(f"Rating weight: {final_weights[0]:.4f}")
    print(f"Win rate weight: {final_weights[1]:.4f}")
    print(f"Experience weight: {final_weights[2]:.4f}")
    print(f"Bias: {final_bias:.4f}")
    # Evaluate the untrained model
    baseline_accuracy, baseline_loss = evaluate(
        testing_data, weights, bias
    )

    # Evaluate the trained model on familiar matches
    train_accuracy, train_loss = evaluate(
        training_data, final_weights, final_bias
    )

    # Evaluate the trained model on unseen matches
    test_accuracy, test_loss = evaluate(
        testing_data, final_weights, final_bias
    )

    print("\n=== V2 MODEL EVALUATION ===")

    print("\nBefore training:")
    print(f"Baseline accuracy: {baseline_accuracy:.2%}")
    print(f"Baseline loss: {baseline_loss:.4f}")

    print("\nAfter training:")
    print(f"Training accuracy: {train_accuracy:.2%}")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Testing accuracy: {test_accuracy:.2%}")
    print(f"Testing loss: {test_loss:.4f}")
        # Analyze predictions on all 200 testing matches
    tp, tn, fp, fn = confusion_matrix(
        testing_data, final_weights, final_bias
    )

    print("\n=== CONFUSION MATRIX ===")

    print(f"True positives: {tp}")
    print(f"True negatives: {tn}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")

    # Verify that every match was categorized
    print(f"Total predictions: {tp + tn + fp + fn}")

    # Verify the number of correct and incorrect predictions
    print(f"Correct predictions: {tp + tn}")
    print(f"Incorrect predictions: {fp + fn}")
    # Count the model's correct and incorrect predictions on the test matches.
    # Calculate metrics using our confusion matrix
    accuracy, precision, recall, f1 = calculate_metrics(
        tp, tn, fp, fn
    )

    print("\n=== ADVANCED MODEL METRICS ===")

    # Display each metric as a percentage
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 Score: {f1:.2%}")# Calculate and display the model's evaluation metrics.
    # Evaluation metrics measure how well the model performs.
    print("\n=== THRESHOLD COMPARISON ===")
    # Compare model results using different probability thresholds.

    # Define three experimental classification thresholds
    thresholds = [0.3, 0.5, 0.7]

    # Evaluate model performance at each threshold
    for threshold in thresholds:

        # Calculate the confusion matrix
        tp, tn, fp, fn = confusion_matrix(
            testing_data, final_weights, final_bias, threshold
        )

        # Calculate evaluation metrics
        accuracy, precision, recall, f1 = calculate_metrics(
            tp, tn, fp, fn
        )

        # Display performance for the selected threshold
        print(f"\nThreshold: {threshold:.0%}")
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall: {recall:.2%}")
        print(f"F1 Score: {f1:.2%}")
        # Lower cutoff: usually higher recall, but more false A-win predictions.
    # Higher cutoff: usually higher precision, but may miss more A wins.


# Execute the application when run directly
if __name__ == "__main__":
    main()
    # Start the app and initialize the model when this file runs directly.