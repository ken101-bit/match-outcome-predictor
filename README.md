# Match Outcome Predictor

A machine learning system built from scratch in Python to predict competitive match outcomes using logistic regression, without external machine learning libraries.

## Version 2.0

V2 expands the original single-feature prediction model into a modular, multi-feature machine learning system with automated training, performance evaluation, and unit testing.

## Features

- Multivariate logistic regression
- Synthetic dataset generation
- Feature normalization
- Sigmoid activation
- Binary cross-entropy loss
- Stochastic gradient descent
- Automated training and testing
- Confusion matrix
- Precision, recall, and F1 score
- Classification threshold analysis
- Reproducible dataset generation
- Automated unit testing

## Architecture

```text
Synthetic Dataset
       |
Feature Extraction
       |
Weighted Score + Bias
       |
Sigmoid Activation
       |
Outcome Probability
       |
Loss Calculation
       |
Gradient Descent
       |
Parameter Updates
```

## Input Features

| Feature | Description |
|---|---|
| Rating | Relative player skill |
| Win Rate | Historical winning percentage |
| Experience | Relative player experience |

## Model Performance

| Metric | Result |
|---|---:|
| Dataset Size | 1,000 matches |
| Training Samples | 800 |
| Testing Samples | 200 |
| Training Epochs | 100 |
| Parameter Updates | 80,000 |
| Baseline Accuracy | 51.5% |
| Training Accuracy | 79.0% |
| Testing Accuracy | 74.0% |
| Testing Loss | 0.4969 |
| Precision | 77.42% |
| Recall | 69.90% |
| F1 Score | 73.47% |

## Project Structure

```text
match-outcome-predictor/
├── main.py
├── model.py
├── dataset.py
├── test_model.py
├── test_dataset.py
├── legacy_v1.py
├── vector_practice.py
├── README.md
└── .gitignore
```

## Running the Model

Requires Python 3. No external machine learning dependencies are required.

```bash
python main.py
```

## Running Automated Tests

```bash
python -m unittest discover -v
```

The test suite covers model mathematics, prediction, parameter updates, training, evaluation, and dataset generation.

## Version History

### V1 — Logistic Regression Foundation

- Single-feature logistic regression
- Manual gradient descent
- Basic synthetic training and testing data
- Foundational probability prediction

### V2 — Multivariate Machine Learning

- Multiple input features
- Modular architecture
- Expanded synthetic dataset
- Advanced performance metrics
- Automated unit testing

## Limitations

- Training and testing data are synthetic.
- Performance does not establish real-world predictive accuracy.
- The current model uses linear decision boundaries.
- Automated tests do not guarantee exhaustive coverage.

## Future Development

- V3: Neural networks from scratch
- V4: Real-world dataset integration
- V5: Production deployment and inference API

## Author

Thien Tran

Software Engineering Student | Machine Learning and Systems Development