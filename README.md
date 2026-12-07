# Multi-Objective Ant Colony Optimization for Radial Basis Function Neural Networks (MO-ACO-RBFNN)

## Project Overview

This project presents a Multi-Objective Ant Colony Optimization (MO-ACO) approach for optimizing Radial Basis Function Neural Networks (RBFNN).

The proposed approach combines the optimization capability of Ant Colony Optimization with the learning capability of Radial Basis Function Neural Networks to identify an effective network structure.

The optimization considers two objectives:

- **Minimizing Prediction Error:** Reducing the Mean Squared Error (MSE) on the validation dataset.
- **Minimizing Network Complexity:** Finding an optimal number of RBF neurons.

A Pareto-based optimization strategy is used to maintain non-dominated solutions and identify a suitable compromise model.

## Objectives

- Implement a Radial Basis Function Neural Network (RBFNN).
- Apply Multi-Objective Ant Colony Optimization (MO-ACO) for selecting RBF centers.
- Minimize validation error and network complexity simultaneously.
- Maintain a Pareto archive of non-dominated solutions.
- Select a compromise solution based on normalized objective values.
- Evaluate the selected model using test data.

## Methodology

The project follows these steps:

1. Generate a synthetic nonlinear dataset using a sine function with random noise.
2. Divide the dataset into training, validation, and testing sets.
3. Initialize the Multi-Objective Ant Colony Optimization algorithm.
4. Generate candidate RBF neuron centers using ant-based selection.
5. Evaluate each candidate solution using validation MSE and neuron count.
6. Maintain non-dominated solutions in the Pareto archive.
7. Update pheromone values through evaporation and deposition.
8. Select a compromise solution from the Pareto solutions.
9. Train the selected RBFNN using training and validation data.
10. Evaluate the final model on the test dataset.

## Project Structure

```text
MO-ACO-RBFNN/
│
├── main.py
├── moaco.py
├── rbfnn.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Technologies Used

- Python
- NumPy
- Matplotlib

## Installation

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd MO-ACO-RBFNN
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the main Python program:

```bash
python main.py
```

## Output

The implementation produces:

- Pareto-optimal solutions.
- Selected RBF neuron centers.
- Number of neurons in the selected model.
- Validation Mean Squared Error (MSE).
- Final Test MSE.
- Pareto front visualization.
- RBFNN prediction visualization.

## Optimization Objectives

The MO-ACO algorithm considers two objectives:

1. **Prediction Error:** Minimize validation MSE.
2. **Network Complexity:** Minimize the number of RBF neurons.

The Pareto archive stores solutions that are not dominated by other solutions in both objectives.

## Author

**Ratna21052004**

## License

This project is currently available without a specified open-source license.
