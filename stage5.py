import pandas as pd
import numpy as np
import random
import math
import matplotlib.pyplot as plt
import calculate_statistics  # Importing the statistics module

# parse the file and load data in DataFrame
def parse_tsp_file(file_name):
    with open(file_name, 'r') as file:
        lines = file.readlines()

    data_start = False
    cities = []

    for line in lines:
        line = line.strip()
        if line == 'NODE_COORD_SECTION':
            data_start = True
            continue
        if line == 'EOF':
            break
        if data_start:
            parts = line.split()
            cities.append((int(parts[0]), float(parts[1]), float(parts[2])))

    df = pd.DataFrame(cities, columns=['City', 'X', 'Y'])
    return df

# Calculate distance between two cities
def calculate_distance(city1, city2):
    return math.sqrt((city2['X'] - city1['X']) ** 2 + (city2['Y'] - city1['Y']) ** 2)

# Precompute distances to avoid recalculations
def precompute_distances(df):
    cities = df.to_dict(orient='records')
    distances = {}
    for i, city1 in enumerate(cities):
        for j, city2 in enumerate(cities):
            if i != j:
                distances[(city1['City'], city2['City'])] = calculate_distance(city1, city2)
    return distances

# Random solutions
def generate_random_solution(df):
    cities = df['City'].tolist()
    random_solution = random.sample(cities, len(cities))
    return random_solution

# Calculate the fitness
def calculate_fitness(solution, distance_matrix):
    total_distance = 0
    for i in range(len(solution) - 1):
        total_distance += distance_matrix.get((solution[i], solution[i + 1]), float('inf'))
    total_distance += distance_matrix.get((solution[-1], solution[0]), float('inf'))
    return total_distance

# Find the next closest city
def find_closest_city(current_city, remaining_cities, distance_matrix):
    closest_city = None
    min_distance = float('inf')
    for city in remaining_cities:
        distance = distance_matrix.get((current_city, city), float('inf'))
        if distance < min_distance:
            min_distance = distance
            closest_city = city
    return closest_city

def greedy_algorithm(df, start_city, distance_matrix):
    remaining_cities = set(df['City'].tolist())
    solution = [start_city]
    remaining_cities.remove(start_city)

    while remaining_cities:
        current_city = solution[-1]
        next_city = find_closest_city(current_city, remaining_cities, distance_matrix)
        solution.append(next_city)
        remaining_cities.remove(next_city)

    return solution

# Tournament selection
def tournament_selection(population, distance_matrix, tournament_size=3):
    selected = random.sample(population, tournament_size)
    fitness_values = [calculate_fitness(individual, distance_matrix) for individual in selected]
    best_individual_index = fitness_values.index(min(fitness_values))
    return selected[best_individual_index]

# Ordered crossover (OC)
def ordered_crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))

    child = [None] * size

    # Copy the slice from parent1 to child
    child[start:end + 1] = parent1[start:end + 1]

    # Fill the remaining positions with genes from parent2
    current_position = (end + 1) % size
    for gene in parent2:
        if gene not in child:
            while child[current_position] is not None:
                current_position = (current_position + 1) % size
            child[current_position] = gene

    return child

# Mutation: swap
def mutate(solution, mutation_prob=0.1):
    if random.random() < mutation_prob:
        i, j = random.sample(range(len(solution)), 2)
        solution[i], solution[j] = solution[j], solution[i]
    return solution

# 2-opt local search for improvement
def two_opt(solution, distance_matrix):
    best = solution
    best_fitness = calculate_fitness(best, distance_matrix)

    for i in range(len(solution) - 1):
        for j in range(i + 2, len(solution)):
            new_solution = solution[:]
            new_solution[i:j + 1] = reversed(new_solution[i:j + 1])
            new_fitness = calculate_fitness(new_solution, distance_matrix)

            if new_fitness < best_fitness:
                best = new_solution
                best_fitness = new_fitness

    return best

# Generate the initial population
def generate_initial_population(df, num_individuals, distance_matrix, include_greedy=True):
    population = []
    greedy_solutions = []

    if include_greedy:
        for start_city in df['City'][:min(len(df['City']), num_individuals)]:
            solution = greedy_algorithm(df, start_city, distance_matrix)
            greedy_solutions.append(solution)

    population.extend(greedy_solutions)

    while len(population) < num_individuals:
        random_solution = generate_random_solution(df)
        if random_solution not in population:
            population.append(random_solution)

    return population, greedy_solutions

# Create new population
def create_new_epoch(population, distance_matrix, mutation_prob=0.1, crossover_prob=0.9, pop_size=20):
    new_population = []
    best_solution = None

    while len(new_population) < pop_size:
        parent1 = tournament_selection(population, distance_matrix)
        parent2 = tournament_selection(population, distance_matrix)

        if random.random() < crossover_prob:
            child = ordered_crossover(parent1, parent2)
        else:
            child = parent1

        child = mutate(child, mutation_prob)
        child = two_opt(child, distance_matrix)

        child_fitness = calculate_fitness(child, distance_matrix)
        new_population.append(child)

        if best_solution is None or child_fitness < calculate_fitness(best_solution, distance_matrix):
            best_solution = child

    return new_population, best_solution

# Main execution
if __name__ == "__main__":
    random.seed(None)
    np.random.seed(None)

    file_name = ('kroA100.tsp')
    df = parse_tsp_file(file_name)

    print("Parsed Data:")
    print(df)

    distance_matrix = precompute_distances(df)

    # Generate initial population and greedy solutions
    population, greedy_solutions = generate_initial_population(df, 20, distance_matrix, include_greedy=True)

    # Fitness of all greedy solutions
    greedy_fitnesses = [calculate_fitness(solution, distance_matrix) for solution in greedy_solutions]

    # Random algorithm solutions
    random_fitnesses = [calculate_fitness(generate_random_solution(df), distance_matrix) for _ in range(20)]

    # Genetic Algorithm execution
    num_epochs = 100
    best_overall_solution = None
    epoch_fitnesses = []

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        population, best_solution = create_new_epoch(population, distance_matrix, mutation_prob=0.02,
                                                     crossover_prob=0.8, pop_size=100)

        best_fitness = calculate_fitness(best_solution, distance_matrix)
        epoch_fitnesses.append(best_fitness)

        if best_overall_solution is None or best_fitness < calculate_fitness(best_overall_solution, distance_matrix):
            best_overall_solution = best_solution

        print("\nBest Solution in this Epoch:")
        print_solution_info(best_solution, best_fitness)

    print("\nBest Solution after all epochs:")
    print_solution_info(best_overall_solution, calculate_fitness(best_overall_solution, distance_matrix))

    # Calculate and display statistics
    calculate_statistics.display_results(
        epoch_fitnesses, greedy_fitnesses, random_fitnesses
    )

    # Plot all results
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, num_epochs + 1), epoch_fitnesses, label='Epoch Best Fitness (GA)', color='blue', marker='o')
    plt.plot(range(1, len(greedy_fitnesses) + 1), greedy_fitnesses, label='Greedy Solutions Fitness', color='red', marker='x')
    plt.xlabel('Epochs/Greedy Solutions')
    plt.ylabel('Fitness (Total Distance)')
    plt.title('Comparison of Genetic Algorithm and Greedy Solutions Fitness')
    plt.legend()
    plt.grid(True)
    plt.show()
