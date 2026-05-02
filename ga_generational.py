import time
import random
import networkx as nx

from fitness import count_conflicts


def _random_chromosome(n_vertices: int, n_colors: int) -> list[int]:
    return [random.randint(0, n_colors-1) for _ in range(n_vertices)]

def _tournament_selection(
        population: list[list[int]],
        scores: list[int],
        tournament_size: int = 3,
) -> list[int]:
    contestants_idx = random.sample(range(len(population)), tournament_size)
    best_idx = min(contestants_idx, key=lambda i: scores[i])
    return population[best_idx][:]

def _two_point_crossover(
    parent1: list[int],
    parent2: list[int],
) -> tuple[list[int], list[int]]:
    size = len(parent1)
    a, b = sorted(random.sample(range(size), 2))
    child1 = parent2[:a] + parent1[a:b] + parent2[b:]
    child2 = parent1[:a] + parent2[a:b] + parent1[b:]
    return child1, child2

def _mutate(
    chromosome: list[int],
    n_colors: int,
    mutation_rate: float,
) -> list[int]:
    mutant = chromosome[:]
    for i in range(len(mutant)):
        if random.random() < mutation_rate:
            # выбираем другой цвет, чтобы мутация что-то меняла
            other_colors = list(range(n_colors))
            other_colors.remove(mutant[i])
            if other_colors:
                mutant[i] = random.choice(other_colors)
    return mutant

def run_generational_ga(
    graph: nx.Graph,
    n_colors: int,
    population_size: int = 100,
    max_generations: int = 500,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.02,
    tournament_size: int = 3,
    elite_size: int = 2,
    seed: int | None = None,
) -> dict:
    """
    Генерационный ГА для раскраски графа.

    Parameters
    ----------
    graph           : граф NetworkX (вершины 0..N-1)
    n_colors        : число допустимых цветов k
    population_size : размер популяции
    max_generations : максимальное число поколений
    crossover_rate  : вероятность скрещивания пары родителей
    mutation_rate   : вероятность мутации одного гена
    tournament_size : размер турнира при отборе
    elite_size      : число лучших особей, переходящих без изменений
    seed            : зерно генератора (для воспроизводимости)

    Returns
    -------
    dict с ключами:
      best_chromosome  — лучшая найденная раскраска
      best_conflicts   — число конфликтов в ней
      history          — список (generation, min_conflicts) по поколениям
      elapsed_time     — время работы в секундах
      generations_run  — сколько поколений выполнено до остановки
    """
    if seed is not None:
        random.seed(seed)

    n = graph.number_of_nodes()
    start_time = time.perf_counter()

    # --- Инициализация ---
    population = [_random_chromosome(n, n_colors) for _ in range(population_size)]
    scores = [count_conflicts(ind, graph) for ind in population]

    history: list[tuple[int, int]] = []
    best_idx = min(range(population_size), key=lambda i: scores[i])
    best_chromosome = population[best_idx][:]
    best_conflicts = scores[best_idx]

    history.append((0, best_conflicts))

    for generation in range(1, max_generations + 1):

        # --- Элитизм: сохраняем elite_size лучших ---
        elite_indices = sorted(range(population_size), key=lambda i: scores[i])[:elite_size]
        new_population = [population[i][:] for i in elite_indices]

        # --- Заполняем остаток популяции потомками ---
        while len(new_population) < population_size:
            parent1 = _tournament_selection(population, scores, tournament_size)
            parent2 = _tournament_selection(population, scores, tournament_size)

            if random.random() < crossover_rate:
                child1, child2 = _two_point_crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]

            child1 = _mutate(child1, n_colors, mutation_rate)
            child2 = _mutate(child2, n_colors, mutation_rate)

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        # --- Полная замена популяции ---
        population = new_population
        scores = [count_conflicts(ind, graph) for ind in population]

        # --- Обновление лучшего ---
        gen_best_idx = min(range(population_size), key=lambda i: scores[i])
        if scores[gen_best_idx] < best_conflicts:
            best_conflicts = scores[gen_best_idx]
            best_chromosome = population[gen_best_idx][:]

        history.append((generation, best_conflicts))

        # --- Ранняя остановка ---
        if best_conflicts == 0:
            break

    elapsed = time.perf_counter() - start_time

    return {
        "best_chromosome": best_chromosome,
        "best_conflicts": best_conflicts,
        "history": history,
        "elapsed_time": elapsed,
        "generations_run": generation,
    }