# Match Outcome Predictor V1

A machine learning project that predicts the probability of a
player winning a match based on pre-match player ratings.

The model implements logistic regression from scratch in Python,
without relying on external machine learning libraries.

## Features

- Binary classification using logistic regression
- Rating-based feature engineering
- Sigmoid probability function
- Binary cross-entropy loss
- Stochastic gradient descent
- Separate training and testing datasets
- Interactive match predictions
- Input validation and error handling

## Technologies

- Python 3
- Python Standard Library
- Git and GitHub

## Model Architecture

Player Ratings → Feature Scaling → Learned Weight
→ Sigmoid Function → Win Probability

The model learns a single weight by minimizing prediction loss
through repeated gradient descent updates.

## Training Configuration

| Parameter | Value |
|---|---:|
| Training samples | 20 |
| Testing samples | 10 |
| Epochs | 1000 |
| Learning rate | 0.1 |
| Initial weight | 0.0 |
| Final learned weight | 2.4615 |

## Model Performance

| Metric | Result |
|---|---:|
| Baseline accuracy (test set) | 50% |
| Baseline loss (test set) | 0.6931 |
| Training accuracy | 80% |
| Training loss | 0.4886 |
| Testing accuracy | 90% |
| Testing loss | 0.3416 |

## Getting Started

Python 3 is required. No external dependencies are needed.

Run the application from the project directory:

```bash
python main.py
```

## Example Prediction

Input:

- Player A rating: 1600
- Player B rating: 1400

Output:

- Player A win probability: 77.40%
- Player B win probability: 22.60%
- Predicted winner: Player A

## Limitations

- Uses a small synthetic dataset.
- Uses only player rating differences as an input feature.
- Does not account for historical performance, fatigue,
  playstyle, or other match conditions.
- Testing accuracy does not establish real-world predictive
  performance.

## Development Roadmap

- [x] V1 — Logistic regression from scratch
- [ ] V2 — Multiple input features and learned weights
- [ ] V3 — Neural network implementation
- [ ] V4 — Real-world dataset integration
- [ ] V5 — Production deployment

## Project Objective

Develop a foundational understanding of machine learning
mathematics, model optimization, classification, and evaluation
by implementing core algorithms without external ML libraries.

## Author

Thien Tran