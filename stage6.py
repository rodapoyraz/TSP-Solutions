import numpy as np
import matplotlib.pyplot as plt
from stage4 import parse_tsp_file, precompute_distances, generate_initial_population, create_new_epoch, calculate_fitness

# Parameters
file_name = 'berlin52.tsp'
num_epochs = 100
mutation_probs = [0.01, 0.05, 0.1]
pop_size = 50  # Fixed population size for this experiment
tournament_size = 3
crossover_prob = 0.8

# Load TSP data
df = parse_tsp_file(file_name)
distance_matrix = precompute_distances(df)

# Store results
results = {}
best_scores = {}

for mutation_prob in mutation_probs:
    print(f"\nRunning GA for Mutation Probability: {mutation_prob}")
    population, _ = generate_initial_population(df, pop_size, distance_matrix, include_greedy=True)

    best_overall_solution = None
    epoch_fitnesses = []

    for epoch in range(num_epochs):
        population, best_solution = create_new_epoch(
            population, distance_matrix, mutation_prob, crossover_prob, pop_size
        )

        best_fitness = calculate_fitness(best_solution, distance_matrix)
        epoch_fitnesses.append(best_fitness)

        if best_overall_solution is None or best_fitness < calculate_fitness(best_overall_solution, distance_matrix):
            best_overall_solution = best_solution

    results[mutation_prob] = epoch_fitnesses
    best_scores[mutation_prob] = min(epoch_fitnesses)

# Plot results
plt.figure(figsize=(12, 6))

# Plot the fitnesses for different mutation probabilities
for mutation_prob, fitnesses in results.items():
    plt.plot(range(1, num_epochs + 1), fitnesses, label=f'Mutation Prob: {mutation_prob} (Best: {best_scores[mutation_prob]:.2f})')

# Add legend with mutation probability, population size, and tournament size
plt.xlabel('Epoch')
plt.ylabel('Best Fitness (Total Distance)')
plt.title(f'GA Performance for Different Mutation Probabilities\nPop Size: {pop_size}, Tournament Size: {tournament_size}')
plt.legend()
plt.grid(True)
plt.show()
