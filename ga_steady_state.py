"""
ga_steady_state.py
------------------
Стационарный генетический алгоритм (Steady-State GA)
для задачи раскраски графа.

Отличие от генерационного ГА:
  • Популяция НЕ заменяется целиком каждое поколение.
  • На каждой итерации рождается одна пара потомков.
  • Лучший потомок заменяет ХУДШУЮ особь в популяции,
    только если он лучше неё (или не хуже, при равенстве).
  • Это сохраняет «память» хороших решений и снижает
    генетический дрейф.

Итерация ≠ поколение: «поколением» считается каждые
population_size итераций (для честного сравнения по оси x).
"""

import random
import time
import networkx as nx

from fitness import count_conflicts


# ---------------------------------------------------------------------------
# Вспомогательные операторы (те же, что в генерационном ГА)
# ---------------------------------------------------------------------------

def _random_chromosome(n_vertices: int, n_colors: int) -> list[int]:
    return [random.randint(0, n_colors - 1) for _ in range(n_vertices)]


def _tournament_selection(
    population: list[list[int]],
    scores: list[int],
    tournament_size: int = 3,
) -> tuple[list[int], int]:
    """
    Возвращает (хромосому-победителя, её индекс в популяции).
    """
    contestants_idx = random.sample(range(len(population)), tournament_size)
    best_idx = min(contestants_idx, key=lambda i: scores[i])
    return population[best_idx][:], best_idx


def _uniform_crossover(
    parent1: list[int],
    parent2: list[int],
    mix_prob: float = 0.5,
) -> tuple[list[int], list[int]]:
    """
    Равномерный кроссовер: каждый ген берётся от одного
    из родителей с вероятностью mix_prob.
    Хорошо перемешивает гены в стационарной модели.
    """
    child1, child2 = [], []
    for g1, g2 in zip(parent1, parent2):
        if random.random() < mix_prob:
            child1.append(g1); child2.append(g2)
        else:
            child1.append(g2); child2.append(g1)
    return child1, child2


def _mutate(
    chromosome: list[int],
    n_colors: int,
    mutation_rate: float,
) -> list[int]:
    mutant = chromosome[:]
    for i in range(len(mutant)):
        if random.random() < mutation_rate:
            other = list(range(n_colors))
            other.remove(mutant[i])
            if other:
                mutant[i] = random.choice(other)
    return mutant


# ---------------------------------------------------------------------------
# Главная функция
# ---------------------------------------------------------------------------

def run_steady_state_ga(
    graph: nx.Graph,
    n_colors: int,
    population_size: int = 100,
    max_generations: int = 500,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.02,
    tournament_size: int = 3,
    seed: int | None = None,
) -> dict:
    """
    Стационарный ГА для раскраски графа.

    Parameters
    ----------
    graph           : граф NetworkX (вершины 0..N-1)
    n_colors        : число допустимых цветов k
    population_size : размер популяции
    max_generations : максимальное число «поколений»
                      (1 поколение = population_size итераций замены)
    crossover_rate  : вероятность скрещивания
    mutation_rate   : вероятность мутации одного гена
    tournament_size : размер турнира при отборе
    seed            : зерно генератора

    Returns
    -------
    dict с ключами:
      best_chromosome  — лучшая найденная раскраска
      best_conflicts   — число конфликтов в ней
      history          — список (generation, min_conflicts)
      elapsed_time     — время работы в секундах
      generations_run  — сколько поколений выполнено
    """
    if seed is not None:
        random.seed(seed)

    n = graph.number_of_nodes()
    start_time = time.perf_counter()

    # --- Инициализация ---
    population = [_random_chromosome(n, n_colors) for _ in range(population_size)]
    scores = [count_conflicts(ind, graph) for ind in population]

    best_idx = min(range(population_size), key=lambda i: scores[i])
    best_chromosome = population[best_idx][:]
    best_conflicts = scores[best_idx]

    history: list[tuple[int, int]] = [(0, best_conflicts)]

    # Число итераций замены = поколения × размер популяции
    total_iterations = max_generations * population_size
    generation = 0

    for iteration in range(1, total_iterations + 1):

        # --- Отбор двух родителей ---
        parent1, _ = _tournament_selection(population, scores, tournament_size)
        parent2, _ = _tournament_selection(population, scores, tournament_size)

        # --- Кроссовер ---
        if random.random() < crossover_rate:
            child1, child2 = _uniform_crossover(parent1, parent2)
        else:
            child1, child2 = parent1[:], parent2[:]

        # --- Мутация ---
        child1 = _mutate(child1, n_colors, mutation_rate)
        child2 = _mutate(child2, n_colors, mutation_rate)

        # --- Выбираем лучшего потомка ---
        score1 = count_conflicts(child1, graph)
        score2 = count_conflicts(child2, graph)
        if score1 <= score2:
            best_child, best_child_score = child1, score1
        else:
            best_child, best_child_score = child2, score2

        # --- Заменяем худшую особь, если потомок не хуже ---
        worst_idx = max(range(population_size), key=lambda i: scores[i])
        if best_child_score <= scores[worst_idx]:
            population[worst_idx] = best_child
            scores[worst_idx] = best_child_score

        # --- Обновление глобального лучшего ---
        if best_child_score < best_conflicts:
            best_conflicts = best_child_score
            best_chromosome = best_child[:]

        # --- Запись истории раз в поколение ---
        if iteration % population_size == 0:
            generation += 1
            history.append((generation, best_conflicts))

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
