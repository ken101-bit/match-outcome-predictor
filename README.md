## V3 — Artificial Neural Network

V3 extends the logistic regression model introduced in V2 into a fully connected neural network implemented from scratch in Python, without external machine learning libraries.

### Model Architecture

- Input layer: 3 features
- Hidden layer: 4 neurons
- Output layer: 1 neuron
- Activation function: Sigmoid
- Loss function: Binary cross-entropy
- Optimization: Stochastic gradient descent
- Trainable parameters: 21 (16 weights and 5 biases)

### Core Implementations

- Random weight initialization
- Dense neural network layers
- Forward propagation
- Backpropagation using the chain rule
- Analytical gradient calculations
- Numerical gradient verification
- Automated parameter updates
- Model training and evaluation

### Training Configuration

| Configuration | Value |
|---|---:|
| Training samples | 800 |
| Testing samples | 200 |
| Epochs | 100 |
| Learning rate | 0.1 |
| Training iterations | 80,000 |
| Individual parameter updates | 1,680,000 |

### Performance Comparison

| Metric | V2 | V3 |
|---|---:|---:|
| Trainable parameters | 4 | 21 |
| Training accuracy | 79.00% | 79.38% |
| Testing accuracy | 74.00% | 74.00% |
| Training loss | 0.4552 | 0.4479 |
| Testing loss | 0.4969 | 0.5110 |
| Cumulative automated tests | 17 | 28 |

### Testing and Validation

The project contains 28 passing automated unit tests, covering dataset generation, logistic regression, neural network architecture, gradient calculations, numerical gradient verification, and training behavior.

### Limitations

V3 introduces nonlinear modeling capabilities but does not outperform V2 on the current synthetic dataset. The dataset's underlying probability model