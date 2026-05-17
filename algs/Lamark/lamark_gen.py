"""
ga_lamarck.py
-------------
Ламарковский генетический алгоритм для задачи раскраски графа.

Ключевое отличие от стандартного (дарвиновского) ГА:
  После мутации каждый потомок проходит локальный поиск —
  «обучается в течение жизни», улучшая свою раскраску.
  Улучшенная хромосома НАСЛЕДУЕТСЯ потомками (в отличие от
  мемного алгоритма, где в популяцию попадает только оценка,
  а не сама улучшенная особь).

Схема одного поколения:
  1. Турнирный отбор двух родителей.
  2. Двухточечный кроссовер → два потомка.
  3. Мутация каждого потомка.
  4. Локальный поиск (lamarckian_local_search) → потомки улучшаются.
  5. Улучшенные потомки идут в новую популяцию (+ элитизм).

Локальный поиск (greedy conflict repair):
  Для каждой конфликтующей вершины перебираем все цвета и
  выбираем тот, что даёт минимум конфликтов с соседями.
  Повторяем ls_iterations раз или до нуля конфликтов.
"""

import random
import time
import networkx as nx

from fitness import count_conflicts


# ---------------------------------------------------------------------------
# Локальный поиск — «жизнь» особи
# ---------------------------------------------------------------------------

def lamarckian_local_search(
    chromosome: list[int],
    graph: nx.Graph,
    n_colors: int,
    ls_iterations: int = 5,
) -> list[int]:
    """
    Жадный локальный поиск: итеративно перекрашиваем конфликтующие вершины.

    Для каждой вершины, участвующей в конфликте, выбираем цвет,
    минимизирующий число конфликтов с её непосредственными соседями.

    Parameters
    ----------
    chromosome    : исходная хромосома (не изменяется — возвращается копия)
    graph         : граф раскраски
    n_colors      : число допустимых цветов
    ls_iterations : сколько проходов по конфликтующим вершинам делать

    Returns
    -------
    Улучшенная копия хромосомы.
    """
    improved = chromosome[:]

    for _ in range(ls_iterations):
        # Собираем вершины, участвующие хотя бы в одном конфликте
        conflicting = [
            v for v in graph.nodes()
            if any(improved[v] == improved[u] for u in graph.neighbors(v))
        ]
        if not conflicting:
            break  # раскраска уже корректна

        # Перемешиваем, чтобы не было систематического смещения
        random.shuffle(conflicting)

        for v in conflicting:
            neighbor_colors = [improved[u] for u in graph.neighbors(v)]

            # Считаем конфликты для каждого цвета
            best_color = improved[v]
            best_conflicts = neighbor_colors.count(improved[v])

            for color in range(n_colors):
                c = neighbor_colors.count(color)
                if c < best_conflicts:
                    best_conflicts = c
                    best_color = color

            improved[v] = best_color

            if best_conflicts == 0 and count_conflicts(improved, graph) == 0:
                return improved  # нашли корректную раскраску досрочно

    return improved


# ---------------------------------------------------------------------------
# Вспомогательные операторы (идентичны генерационному ГА)
# ---------------------------------------------------------------------------

def _random_chromosome(n_vertices: int, n_colors: int) -> list[int]:
    return [random.randint(0, n_colors - 1) for _ in range(n_vertices)]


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
            other = list(range(n_colors))
            other.remove(mutant[i])
            if other:
                mutant[i] = random.choice(other)
    return mutant


# ---------------------------------------------------------------------------
# Главная функция
# ---------------------------------------------------------------------------

def run_lamarck_ga(
    graph: nx.Graph,
    n_colors: int,
    population_size: int = 100,
    max_generations: int = 500,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.02,
    tournament_size: int = 3,
    elite_size: int = 2,
    ls_iterations: int = 5,       # шагов локального поиска на потомка
    seed: int | None = None,
) -> dict:
    """
    Ламарковский ГА для раскраски графа.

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
    ls_iterations   : число итераций локального поиска для каждого потомка
    seed            : зерно генератора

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
    # Уже начальную популяцию улучшаем локальным поиском (Ламарк с рождения)
    population = [
        lamarckian_local_search(
            _random_chromosome(n, n_colors), graph, n_colors, ls_iterations
        )
        for _ in range(population_size)
    ]
    scores = [count_conflicts(ind, graph) for ind in population]

    history: list[tuple[int, int]] = []
    best_idx = min(range(population_size), key=lambda i: scores[i])
    best_chromosome = population[best_idx][:]
    best_conflicts = scores[best_idx]

    history.append((0, best_conflicts))

    for generation in range(1, max_generations + 1):

        # --- Элитизм ---
        elite_indices = sorted(range(population_size), key=lambda i: scores[i])[:elite_size]
        new_population = [population[i][:] for i in elite_indices]

        # --- Порождение потомков ---
        while len(new_population) < population_size:
            parent1 = _tournament_selection(population, scores, tournament_size)
            parent2 = _tournament_selection(population, scores, tournament_size)

            if random.random() < crossover_rate:
                child1, child2 = _two_point_crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]

            child1 = _mutate(child1, n_colors, mutation_rate)
            child2 = _mutate(child2, n_colors, mutation_rate)

            # *** Ламарковское обучение: потомки улучшают сами себя ***
            child1 = lamarckian_local_search(child1, graph, n_colors, ls_iterations)
            child2 = lamarckian_local_search(child2, graph, n_colors, ls_iterations)

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        # --- Полная замена популяции (улучшенными потомками) ---
        population = new_population
        scores = [count_conflicts(ind, graph) for ind in population]

        # --- Обновление лучшего ---
        gen_best_idx = min(range(population_size), key=lambda i: scores[i])
        if scores[gen_best_idx] < best_conflicts:
            best_conflicts = scores[gen_best_idx]
            best_chromosome = population[gen_best_idx][:]

        history.append((generation, best_conflicts))

        if best_conflicts == 0:
            break

    elapsed = time.perf_counter() - start_time

    return {
        "best_chromosome": best_chromosome,
        "best_conflicts":  best_conflicts,
        "history":         history,
        "elapsed_time":    elapsed,
        "generations_run": generation,
    }
