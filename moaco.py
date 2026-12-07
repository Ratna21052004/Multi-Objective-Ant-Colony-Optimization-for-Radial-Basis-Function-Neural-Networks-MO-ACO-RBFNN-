

import numpy as np
from rbfnn import RBFNN


class MOACO:

    def __init__(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        n_ants=20,
        iterations=50,
        max_neurons=6,
        alpha=1.0,
        evaporation=0.5
    ):

        self.X_train = np.asarray(X_train)
        self.y_train = np.asarray(y_train)

        self.X_val = np.asarray(X_val)
        self.y_val = np.asarray(y_val)

        self.n_ants = n_ants
        self.iterations = iterations
        self.max_neurons = max_neurons
        self.alpha = alpha
        self.evaporation = evaporation

        self.candidates = np.linspace(
            np.min(X_train),
            np.max(X_train),
            30
        )

        self.pheromone = np.ones(len(self.candidates))
        self.archive = []

    # Check Pareto dominance
    def dominates(self, a, b):

        no_worse = (
            a["mse"] <= b["mse"]
            and a["neurons"] <= b["neurons"]
        )

        strictly_better = (
            a["mse"] < b["mse"]
            or a["neurons"] < b["neurons"]
        )

        return no_worse and strictly_better

    # Maintain non-dominated solutions
    def update_archive(self, solution):

        for existing in self.archive:

            if existing["indices"] == solution["indices"]:
                return

            if self.dominates(existing, solution):
                return

        self.archive = [
            existing for existing in self.archive
            if not self.dominates(solution, existing)
        ]

        self.archive.append(solution)

    # Evaluate one candidate solution
    def evaluate(self, indices):

        centers = self.candidates[indices]

        model = RBFNN(centers, sigma=1.0)

        model.fit(self.X_train, self.y_train)

        error = model.mse(self.X_val, self.y_val)

        return {
            "indices": tuple(sorted(indices)),
            "centers": centers.copy(),
            "mse": float(error),
            "neurons": len(centers)
        }

    # Multi-objective ACO
    def run(self):

        for iteration in range(self.iterations):

            for ant in range(self.n_ants):

                # Each ant chooses a variable number of neurons
                k = np.random.randint(
                    1, self.max_neurons + 1
                )

                # Selection probability
                desirability = self.pheromone ** self.alpha

                probabilities = (
                    desirability / np.sum(desirability)
                )

                indices = np.random.choice(
                    len(self.candidates),
                    size=k,
                    replace=False,
                    p=probabilities
                )

                solution = self.evaluate(indices)

                self.update_archive(solution)

            # Pheromone evaporation
            self.pheromone *= (1 - self.evaporation)

            # Calculate normalized objective values
            errors = np.array([
                s["mse"] for s in self.archive
            ])

            complexities = np.array([
                s["neurons"] for s in self.archive
            ])

            error_range = np.ptp(errors)
            complexity_range = np.ptp(complexities)

            error_norm = (
                (errors - errors.min()) /
                (error_range + 1e-12)
            )

            complexity_norm = (
                (complexities - complexities.min()) /
                (complexity_range + 1e-12)
            )

            # Equal-weight compromise for pheromone deposits
            scores = 0.5 * error_norm + 0.5 * complexity_norm

            for solution, score in zip(self.archive, scores):

                deposit = 1.0 / (1.0 + score)

                for index in solution["indices"]:
                    self.pheromone[index] += deposit

            best_mse = min(s["mse"] for s in self.archive)

            print(
                f"Iteration {iteration + 1}: "
                f"Pareto solutions = {len(self.archive)}, "
                f"Best validation MSE = {best_mse:.6f}"
            )

        return sorted(
            self.archive,
            key=lambda s: (s["neurons"], s["mse"])
        )
