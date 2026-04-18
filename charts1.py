import matplotlib.pyplot as plt


def plot_tsp_solution(df, best_solution):
    if df.empty or not best_solution:
        print("Error: DataFrame is empty or best solution is not provided.")
        return

    plt.figure(figsize=(8, 6))

    # Extract city coordinates
    city_positions = {row['City']: (row['X'], row['Y']) for _, row in df.iterrows()}

    # Plot cities as dots
    for city, (x, y) in city_positions.items():
        plt.scatter(x, y, color='red', s=50)
        plt.text(x, y, str(city), fontsize=9, verticalalignment='bottom', horizontalalignment='right')

    # Draw lines connecting the best solution path
    for i in range(len(best_solution) - 1):
        city1, city2 = best_solution[i], best_solution[i + 1]
        x1, y1 = city_positions[city1]
        x2, y2 = city_positions[city2]
        plt.plot([x1, x2], [y1, y2], 'b-', linewidth=1)

    # Connect last city to the first (closing the loop)
    first_city, last_city = best_solution[0], best_solution[-1]
    x1, y1 = city_positions[first_city]
    x2, y2 = city_positions[last_city]
    plt.plot([x1, x2], [y1, y2], 'b-', linewidth=1)

    plt.title("Traveling Salesman Problem - Best Route (berlin52.tsp)")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.show()


if not df.empty and best_overall_solution:
     plot_tsp_solution(df, best_overall_solution)
 else:
     print("Error: Data not loaded correctly or best solution missing.")
