

import numpy as np
import matplotlib.pyplot as plt

from rbfnn import RBFNN
from moaco import MOACO


# 1. Generate synthetic nonlinear dataset
np.random.seed(42)

X = np.linspace(-5, 5, 100)
y = np.sin(X) + 0.1 * np.random.randn(100)


# 2. Split dataset: 60% training, 20% validation, 20% testing
indices = np.random.permutation(len(X))

train_idx = indices[:60]
val_idx = indices[60:80]
test_idx = indices[80:]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]


# 3. Initialize Multi-Objective ACO
optimizer = MOACO(
    X_train,
    y_train,
    X_val,
    y_val,
    n_ants=20,
    iterations=50,
    max_neurons=6
)


# 4. Run optimization
pareto_solutions = optimizer.run()


# 5. Display Pareto solutions
print("\n========== PARETO SOLUTIONS ==========")

for i, solution in enumerate(pareto_solutions):

    print(
        f"Solution {i + 1}: "
        f"Centers = {np.round(solution['centers'], 3)}, "
        f"Neurons = {solution['neurons']}, "
        f"Validation MSE = {solution['mse']:.6f}"
    )


# 6. Select a compromise solution
errors = np.array([
    s["mse"] for s in pareto_solutions
])

complexities = np.array([
    s["neurons"] for s in pareto_solutions
])

error_norm = (
    (errors - errors.min()) /
    (np.ptp(errors) + 1e-12)
)

complexity_norm = (
    (complexities - complexities.min()) /
    (np.ptp(complexities) + 1e-12)
)

scores = 0.5 * error_norm + 0.5 * complexity_norm

best = pareto_solutions[np.argmin(scores)]

print("\n========== SELECTED MODEL ==========")
print("Selected centers:", best["centers"])
print("Number of neurons:", best["neurons"])
print("Validation MSE:", best["mse"])


# 7. Train selected model on training + validation data
X_final = np.concatenate([X_train, X_val])
y_final = np.concatenate([y_train, y_val])

final_model = RBFNN(best["centers"], sigma=1.0)
final_model.fit(X_final, y_final)

test_error = final_model.mse(X_test, y_test)

print("Test MSE:", test_error)


# 8. Pareto front visualization
plt.figure(figsize=(8, 5))

plt.scatter(
    complexities,
    errors,
    s=70,
    label="Pareto solutions"
)

plt.scatter(
    best["neurons"],
    best["mse"],
    marker="*",
    s=200,
    label="Selected solution"
)

plt.xlabel("Number of RBF Neurons")
plt.ylabel("Validation MSE")
plt.title("MOACO-RBFNN Pareto Front")
plt.legend()
plt.grid()
plt.show()


# 9. Prediction visualization
order = np.argsort(X_test)

predictions = final_model.predict(X_test)

plt.figure(figsize=(8, 5))

plt.scatter(X_test, y_test, label="Test data")
plt.plot(
    X_test[order],
    predictions[order],
    label="RBFNN predictions"
)

plt.xlabel("Input X")
plt.ylabel("Output Y")
plt.title("MOACO Optimized RBFNN Prediction")
plt.legend()
plt.grid()
plt.show()
