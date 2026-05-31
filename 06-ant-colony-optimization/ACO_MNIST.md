---
jupyter:
  colab:
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .markdown id="9c0eec3e"}
## Ant Colony Optimization (ACO) for Feature Selection on MNIST
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="3aeb6718" outputId="a7ff0345-f2f9-4d72-d3bf-729f302adc13"}
``` python
#Implementing Ant Colony Optimization algorithm from scratch to
#perform feature selection on a subset of the MNIST dataset. The
#goal is to find a subset of pixels that still yield high classification
#accuracy, thereby reducing the dimensionality of the problem.
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import time

# 1. Loading MNIST Dataset and Restricting Subset
print("Loading MNIST dataset...")
mint_data = fetch_openml('mnist_784', version=1, parser='auto')
X, y = mint_data.data.astype('float32'), mint_data.target.astype('int')

# Normalizing pixel values to [0, 1]
X /= 255.0

# Restricting to a small subset for fast execution
n_samples = 5000  # Updated to 5000 samples for better learning
X_subset, _, y_subset, _ = train_test_split(X, y, train_size=n_samples, stratify=y, random_state=42)

print(f"Loaded {len(X_subset)} samples from MNIST dataset.")

# Spliting the subset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_subset, y_subset, test_size=0.3, random_state=42, stratify=y_subset)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
print(f"Number of initial features (pixels): {X_train.shape[1]}")

# 2. Baseline Accuracy with all pixels (fast classifier: KNN)
print("\nCalculating baseline accuracy with all features (KNN)...")
start_time = time.time()
knn = KNeighborsClassifier(n_neighbors=3, n_jobs=-1) # Use n_jobs=-1 for parallel processing
knn.fit(X_train, y_train)
y_pred_baseline = knn.predict(X_test)
baseline_accuracy = accuracy_score(y_test, y_pred_baseline)
end_time = time.time()

print(f"Baseline Accuracy (all {X_train.shape[1]} features): {baseline_accuracy:.4f}")
print(f"Baseline calculation time: {end_time - start_time:.2f} seconds")
```
:::

::: {.cell .markdown id="2a015e80"}
## Ant Colony Optimization Implementation
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="ca67ca00" outputId="65fa50d8-1a6c-47d8-d7be-e5dc2244142a"}
``` python
# 3. Ant Colony Optimization (ACO) Loop Implementation

# ACO Parameters - globally for easier tuning
num_features = X_train.shape[1] # 784 pixels
num_ants = 10
num_iterations = 20
initial_pheromone = 0.1
evaporation_rate = 0.1
pheromone_deposit_factor = 1.0 # Q in some ACO formulations
feature_selection_threshold = 0.5 # A new parameter to control how selective ants are in picking features

# To store the best solution found
best_accuracy = 0.0
best_features = None
best_num_features = num_features

print("\nStarting ACO feature selection...")

for iteration in range(num_iterations):
    print(f"\nIteration {iteration + 1}/{num_iterations}")
    iteration_solutions = [] # Store solutions for this iteration

    for ant in range(num_ants):
        # Ant builds a solution (selects a subset of features)
        # The probability of selecting a feature is proportional to its pheromone level
        probabilities = pheromones / pheromones.sum()

        selected_features_indices = []
        # Loop until a valid subset (not empty and not all features) is selected.
        # This prevents scenarios where an ant might not select any features or selects all.
        while True:
            current_ant_features = []
            for i in range(num_features):
                # Use a selection threshold to make ants more selective, can be tuned
                if np.random.rand() < (pheromones[i] / pheromones.sum()) * feature_selection_threshold:
                    current_ant_features.append(i)

            if len(current_ant_features) > 0 and len(current_ant_features) < num_features:
                selected_features_indices = np.array(current_ant_features)
                break
            elif len(current_ant_features) == 0:
                # If no features selected, force selection of a few random ones
                selected_features_indices = np.random.choice(num_features, num_features // 10, replace=False) # Select 10% randomly
                break
            elif len(current_ant_features) == num_features:
                # If all features selected, randomly drop some to create a subset
                num_to_select = np.random.randint(num_features // 10, num_features - 1) # Select between 10% and num_features-1
                selected_features_indices = np.random.choice(num_features, num_to_select, replace=False)
                break

        # Evaluating fitness (classifier accuracy)
        # Convert DataFrame to NumPy array for correct slicing
        X_train_selected = X_train.values[:, selected_features_indices]
        X_test_selected = X_test.values[:, selected_features_indices]

        if X_train_selected.shape[1] == 0:
            current_accuracy = 0.0 # Cannot train with no features
        else:
            knn = KNeighborsClassifier(n_neighbors=3, n_jobs=-1)
            knn.fit(X_train_selected, y_train)
            y_pred = knn.predict(X_test_selected)
            current_accuracy = accuracy_score(y_test, y_pred)

        iteration_solutions.append((current_accuracy, selected_features_indices))

        # Update global best if this ant found a better solution
        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            best_features = selected_features_indices
            best_num_features = len(selected_features_indices)
            print(f"  Ant {ant+1}: Accuracy = {current_accuracy:.4f} ({len(selected_features_indices)} features) -> NEW BEST")
        else:
            print(f"  Ant {ant+1}: Accuracy = {current_accuracy:.4f} ({len(selected_features_indices)} features)")

    # Pheromone Updation
    # 1. Evaporation: All pheromones decrease over time.
    # This prevents features from accumulating too much pheromone indefinitely,
    # allowing the algorithm to 'forget' less useful features and explore new paths.
    pheromones *= (1 - evaporation_rate)

    # 2. Deposit: Ants deposit pheromone on the features they used in their solutions.
    # The amount of pheromone deposited is typically proportional to the quality (fitness) of the solution.
    # This reinforces good features, making them more likely to be selected in future iterations.
    for accuracy, features_used in iteration_solutions:
        # Only deposit pheromone if the solution was somewhat good (or scale by accuracy)
        if accuracy > baseline_accuracy * 0.8: # Example: Only reinforce reasonably good solutions
            # The amount of pheromone to deposit for this solution.
            # We scale it by the accuracy, so better solutions deposit more pheromone.
            # A common formula: Q / (1 - accuracy) or simply accuracy * Q
            pheromone_to_deposit = accuracy * pheromone_deposit_factor

            # For each feature used in this ant's solution, add the calculated pheromone.
            for feature_idx in features_used:
                pheromones[feature_idx] += pheromone_to_deposit

    # Optional: Pheromone limits (min/max) to prevent values from exploding or going to zero entirely
    pheromones = np.clip(pheromones, 0.001, 100.0) # Example min/max values

    # Ensure the best solution is always considered for pheromone deposition (elitist strategy)
    # This helps in converging faster to the optimal solution by always reinforcing the best path found so far.
    if best_features is not None:
        # Deposit a fixed or scaled amount of pheromone for the global best solution
        for feature_idx in best_features:
            pheromones[feature_idx] += (best_accuracy * pheromone_deposit_factor * 2) # Elite ants deposit more

    # After pheromone update, the distribution of pheromones will have shifted,
    # influencing feature selection in the next iteration.

print("\nACO feature selection completed.")
```
:::

::: {.cell .markdown id="cb45a984"}
## Results
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="36e775e2" outputId="dc250e8e-ebf3-4664-d78b-84bfccce1293"}
``` python
# --- 4. Print Results ---
print("\n--- ACO Feature Selection Results ---")
print(f"Baseline Accuracy (all {num_features} features): {baseline_accuracy:.4f}")

if best_features is not None:
    print(f"ACO Optimized Accuracy (KNN): {best_accuracy:.4f}")
    print(f"Number of features selected by ACO: {best_num_features}")
    dropped_features = num_features - best_num_features
    print(f"Number of features dropped: {dropped_features}")
    print(f"Percentage of features dropped: {dropped_features / num_features * 100:.2f}%")
else:
    print("No optimal features found by ACO (this should not happen with proper configuration).")
```
:::

::: {.cell .markdown id="bfb96e4f"}
## Distribution of Selected Pixel Indices
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":564}" id="68b61147" outputId="d9909b16-62ad-408b-e001-a1f54c67f7c6"}
``` python
import matplotlib.pyplot as plt
import seaborn as sns

if best_features is not None:
    plt.figure(figsize=(12, 6))
    sns.histplot(best_features, bins=50, kde=True)
    plt.title('Distribution of Selected Pixel Indices by ACO')
    plt.xlabel('Pixel Index (0-783)')
    plt.ylabel('Frequency of Selection')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()
else:
    print("No best features found to plot.")
```
:::

::: {.cell .markdown id="\"74551197\""}
## Analyzing the Effect of `num_ants`
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="1eb44f74" outputId="79607314-ff3d-4cc5-df24-160983296b9d"}
``` python
# Encapsulate ACO logic into a function
def run_aco_experiment(num_ants_param, num_iterations_param=20, initial_pheromone=0.1, evaporation_rate=0.1, pheromone_deposit_factor=1.0):
    print(f"\n--- Running ACO with {num_ants_param} ants ---")
    pheromones = np.full(num_features, initial_pheromone)
    best_accuracy_run = 0.0
    best_features_run = None
    best_num_features_run = num_features

    for iteration in range(num_iterations_param):
        iteration_solutions = []
        for ant in range(num_ants_param):
            selected_features_indices = []
            while True:
                current_ant_features = []
                for i in range(num_features):
                    selection_probability = pheromones[i] / (pheromones.sum() + 1e-9)
                    if np.random.rand() < selection_probability:
                        current_ant_features.append(i)

                if len(current_ant_features) > 0 and len(current_ant_features) < num_features:
                    selected_features_indices = np.array(current_ant_features)
                    break
                elif len(current_ant_features) == 0:
                    selected_features_indices = np.random.choice(num_features, num_features // 10, replace=False)
                    break
                elif len(current_ant_features) == num_features:
                    num_to_select = np.random.randint(num_features // 10, num_features - 1)
                    selected_features_indices = np.random.choice(num_features, num_to_select, replace=False)
                    break

            X_train_selected = X_train.values[:, selected_features_indices]
            X_test_selected = X_test.values[:, selected_features_indices]

            if X_train_selected.shape[1] == 0:
                current_accuracy = 0.0
            else:
                knn = KNeighborsClassifier(n_neighbors=3, n_jobs=-1)
                knn.fit(X_train_selected, y_train)
                y_pred = knn.predict(X_test_selected)
                current_accuracy = accuracy_score(y_test, y_pred)

            iteration_solutions.append((current_accuracy, selected_features_indices))

            if current_accuracy > best_accuracy_run:
                best_accuracy_run = current_accuracy
                best_features_run = selected_features_indices
                best_num_features_run = len(selected_features_indices)

        pheromones *= (1 - evaporation_rate)

        for accuracy, features_used in iteration_solutions:
            if accuracy > baseline_accuracy * 0.8:
                pheromone_to_deposit = accuracy * pheromone_deposit_factor
                for feature_idx in features_used:
                    pheromones[feature_idx] += pheromone_to_deposit

        pheromones = np.clip(pheromones, 0.001, 100.0)

        if best_features_run is not None:
            for feature_idx in best_features_run:
                pheromones[feature_idx] += (best_accuracy_run * pheromone_deposit_factor * 2)

    print(f"ACO with {num_ants_param} ants completed.")
    return best_accuracy_run, best_num_features_run, best_features_run

# Define different numbers of ants to test
ants_to_test = [5, 10, 20]
experiment_results = []

for n_ants in ants_to_test:
    accuracy, num_feats, _ = run_aco_experiment(n_ants, num_iterations_param=10) # Reduce iterations for quicker tests
    experiment_results.append({'num_ants': n_ants, 'accuracy': accuracy, 'num_features': num_feats})

# Display summary of results
print("\n--- ACO Experiment Results (varying num_ants) ---")
print(f"Baseline Accuracy (all {num_features} features): {baseline_accuracy:.4f}")
for result in experiment_results:
    print(f"Num Ants: {result['num_ants']}, ACO Accuracy: {result['accuracy']:.4f}, Features Selected: {result['num_features']}")
```
:::

::: {.cell .markdown id="8bcb8fba"}
## Classifier Upgrade: Random Forest Evaluation
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\"}" id="f463ab03" outputId="aee1b594-0414-4ddb-f70f-7094c9ed670d"}
``` python
from sklearn.ensemble import RandomForestClassifier

# --- 5. Evaluate with Random Forest on ACO Selected Features ---
print("\n--- Evaluating with Random Forest on ACO Selected Features ---")

if best_features is not None:
    X_train_aco_rf = X_train.values[:, best_features]
    X_test_aco_rf = X_test.values[:, best_features]

    # Train a Random Forest Classifier
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_classifier.fit(X_train_aco_rf, y_train)
    y_pred_rf = rf_classifier.predict(X_test_aco_rf)
    rf_accuracy = accuracy_score(y_test, y_pred_rf)

    print(f"Random Forest Accuracy (ACO selected {best_num_features} features): {rf_accuracy:.4f}")

    # Compare with KNN accuracy on ACO features and baseline
    print(f"  -> ACO KNN Accuracy: {best_accuracy:.4f}")
    print(f"  -> Baseline (All Features) Accuracy: {baseline_accuracy:.4f}")

else:
    print("No best features found from ACO to evaluate with Random Forest.")
```
:::

::: {.cell .markdown id="8bae6829"}
## Pixel Importance Heatmap
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":701}" id="9d6e469d" outputId="7f0d4cce-c4ea-4d66-9681-c5a16a43b23e"}
``` python
import matplotlib.pyplot as plt
import seaborn as sns

# --- 6. Visualize Selected Features as a Heatmap ---
print("\n--- Visualizing Selected Features as a Heatmap ---")

if best_features is not None:
    # Create an empty 28x28 grid
    pixel_importance_grid = np.zeros(784)

    # Mark selected pixels as important (e.g., with a value of 1)
    pixel_importance_grid[best_features] = 1

    # Reshape the 1D array into a 28x28 image grid
    heatmap_data = pixel_importance_grid.reshape(28, 28)

    plt.figure(figsize=(8, 8))
    sns.heatmap(heatmap_data, cmap='viridis', cbar=True, square=True,
                xticklabels=False, yticklabels=False)
    plt.title('Heatmap of ACO Selected Pixels (28x28 Grid)')
    plt.xlabel('Pixel Column')
    plt.ylabel('Pixel Row')
    plt.show()
else:
    print("No best features found to create a heatmap.")
```
:::
