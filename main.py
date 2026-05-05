
import random
import time
import statistics

import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from fitness import count_conflicts, is_valid_coloring, num_colors_used
from ga_generational import run_generational_ga
from ga_steady_state import run_steady_state_ga
from draw_graph import draw_two_algo_results, draw_comparison


# ===========================================================================
# 1. ГЕНЕРАТОРЫ ГРАФОВ
# ===========================================================================

def make_random_graph(n_vertices: int, edge_prob: float = 0.4, seed: int | None = None) -> nx.Graph:
    """Граф Эрдёша–Реньи: каждое ребро присутствует с вероятностью edge_prob."""
    return nx.erdos_renyi_graph(n_vertices, edge_prob, seed=seed)


def make_cycle_graph(n_vertices: int) -> nx.Graph:
    """Простой цикл — хроматическое число 2 или 3."""
    return nx.cycle_graph(n_vertices)


def make_petersen_graph() -> nx.Graph:
    """Граф Петерсена — хроматическое число 3."""
    return nx.petersen_graph()


def make_complete_graph(n_vertices: int) -> nx.Graph:
    """Полный граф — хроматическое число = n."""
    return nx.complete_graph(n_vertices)


def make_grid_graph(rows: int, cols: int) -> nx.Graph:
    """Решётка rows×cols — хроматическое число 2."""
    g = nx.grid_2d_graph(rows, cols)
    return nx.convert_node_labels_to_integers(g)


# ===========================================================================
# 2. ЗАПУСК ОДНОГО ЭКСПЕРИМЕНТА
# ===========================================================================

def run_experiment(
    algorithm: str,          # "generational" | "steady_state"
    graph: nx.Graph,
    n_colors: int,
    n_runs: int = 5,
    **algo_kwargs,
) -> dict:
    """
    Запускает алгоритм n_runs раз на одном графе и собирает статистику.

    Returns
    -------
    dict:
      times         — список времён каждого запуска (сек)
      conflicts     — список best_conflicts каждого запуска
      mean_time     — среднее время
      mean_conflicts— средние конфликты
      std_time      — стд. откл. времени
      std_conflicts — стд. откл. конфликтов
      best_history  — история лучшего (по конфликтам) запуска
      best_result   — полный результат лучшего запуска
    """
    algo_fn = {
        "generational": run_generational_ga,
        "steady_state": run_steady_state_ga,
    }[algorithm]

    results = []
    for run_i in range(n_runs):
        seed = run_i * 42        # воспроизводимо, но каждый запуск разный
        res = algo_fn(graph, n_colors, seed=seed, **algo_kwargs)
        results.append(res)

    times     = [r["elapsed_time"]  for r in results]
    conflicts = [r["best_conflicts"] for r in results]

    best_result = min(results, key=lambda r: r["best_conflicts"])

    return {
        "times":          times,
        "conflicts":      conflicts,
        "mean_time":      statistics.mean(times),
        "mean_conflicts": statistics.mean(conflicts),
        "std_time":       statistics.stdev(times) if n_runs > 1 else 0.0,
        "std_conflicts":  statistics.stdev(conflicts) if n_runs > 1 else 0.0,
        "best_history":   best_result["history"],
        "best_result":    best_result,
    }


# ===========================================================================
# 3. СРАВНИТЕЛЬНЫЙ ЭКСПЕРИМЕНТ ПО РАЗМЕРНОСТИ
# ===========================================================================

def compare_by_size(
    sizes: list[int],
    n_colors: int = 4,
    edge_prob: float = 0.4,
    n_runs: int = 5,
    max_generations: int = 300,
    population_size: int = 80,
) -> dict:
    """
    Для каждого числа вершин из `sizes` запускает оба алгоритма и
    собирает среднее время и среднее число конфликтов.

    Returns
    -------
    dict с ключами:
      sizes, gen_times, ss_times,
      gen_conflicts, ss_conflicts,
      gen_std_times, ss_std_times
    """
    gen_times, ss_times = [], []
    gen_conflicts, ss_conflicts = [], []
    gen_std_times, ss_std_times = [], []

    for n in sizes:
        print(f"  Размерность {n} вершин ...", end=" ", flush=True)
        graph = make_random_graph(n, edge_prob=edge_prob, seed=n)

        kwargs = dict(
            n_colors=n_colors,
            population_size=population_size,
            max_generations=max_generations,
            n_runs=n_runs,
        )

        res_gen = run_experiment("generational", graph, **kwargs)
        res_ss  = run_experiment("steady_state",  graph, **kwargs)

        gen_times.append(res_gen["mean_time"])
        ss_times.append(res_ss["mean_time"])
        gen_conflicts.append(res_gen["mean_conflicts"])
        ss_conflicts.append(res_ss["mean_conflicts"])
        gen_std_times.append(res_gen["std_time"])
        ss_std_times.append(res_ss["std_time"])

        print(
            f"Gen: {res_gen['mean_time']:.3f}s / {res_gen['mean_conflicts']:.1f} конф. | "
            f"SS: {res_ss['mean_time']:.3f}s / {res_ss['mean_conflicts']:.1f} конф."
        )

    return {
        "sizes": sizes,
        "gen_times":      gen_times,
        "ss_times":       ss_times,
        "gen_conflicts":  gen_conflicts,
        "ss_conflicts":   ss_conflicts,
        "gen_std_times":  gen_std_times,
        "ss_std_times":   ss_std_times,
    }


# ===========================================================================
# 4. ПОСТРОЕНИЕ ГРАФИКОВ
# ===========================================================================

def plot_convergence(
    gen_history: list[tuple[int, int]],
    ss_history:  list[tuple[int, int]],
    title: str = "Сходимость алгоритмов",
    save_path: str | None = None,
) -> None:
    """
    График: число конфликтов (целевая функция) от номера поколения.

    Parameters
    ----------
    gen_history : [(generation, conflicts), ...]  для генерационного ГА
    ss_history  : то же для стационарного ГА
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    gen_x = [h[0] for h in gen_history]
    gen_y = [h[1] for h in gen_history]
    ss_x  = [h[0] for h in ss_history]
    ss_y  = [h[1] for h in ss_history]

    ax.plot(gen_x, gen_y, color="#E74C3C", linewidth=2,
            marker="o", markersize=3, label="Генерационный ГА")
    ax.plot(ss_x,  ss_y,  color="#2980B9", linewidth=2,
            marker="s", markersize=3, label="Стационарный ГА")

    ax.set_xlabel("Поколение", fontsize=12)
    ax.set_ylabel("Число конфликтов", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  График сохранён: {save_path}")
    plt.show()


def plot_time_vs_size(
    data: dict,
    save_path: str | None = None,
) -> None:
    """
    График: время выполнения от размерности графа (с планками ошибок).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # --- Левый: время ---
    ax = axes[0]
    ax.errorbar(
        data["sizes"], data["gen_times"],
        yerr=data["gen_std_times"],
        color="#E74C3C", linewidth=2, marker="o",
        capsize=4, label="Генерационный ГА",
    )
    ax.errorbar(
        data["sizes"], data["ss_times"],
        yerr=data["ss_std_times"],
        color="#2980B9", linewidth=2, marker="s",
        capsize=4, label="Стационарный ГА",
    )
    ax.set_xlabel("Число вершин", fontsize=12)
    ax.set_ylabel("Время (сек)", fontsize=12)
    ax.set_title("Время от размерности задачи", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Правый: качество ---
    ax2 = axes[1]
    ax2.plot(data["sizes"], data["gen_conflicts"],
             color="#E74C3C", linewidth=2, marker="o",
             label="Генерационный ГА")
    ax2.plot(data["sizes"], data["ss_conflicts"],
             color="#2980B9", linewidth=2, marker="s",
             label="Стационарный ГА")
    ax2.set_xlabel("Число вершин", fontsize=12)
    ax2.set_ylabel("Среднее число конфликтов", fontsize=12)
    ax2.set_title("Качество решения от размерности", fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  График сохранён: {save_path}")
    plt.show()


# ===========================================================================
# 5. ВЫВОД РЕЗУЛЬТАТА В КОНСОЛЬ
# ===========================================================================

def print_result(name: str, result: dict, graph: nx.Graph) -> None:
    chrom    = result["best_chromosome"]
    conflicts = result["best_conflicts"]
    valid    = is_valid_coloring(chrom, graph)
    colors   = num_colors_used(chrom)
    time_s   = result["elapsed_time"]
    gens     = result["generations_run"]

    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Поколений выполнено : {gens}")
    print(f"  Время               : {time_s:.4f} сек")
    print(f"  Конфликтов          : {conflicts}")
    print(f"  Корректная раскраска: {'ДА ✓' if valid else 'НЕТ ✗'}")
    print(f"  Использовано цветов : {colors}")
    print(f"  Раскраска (первые 20 вершин): {chrom[:20]} ...")


# ===========================================================================
# 6. ТОЧКА ВХОДА
# ===========================================================================

if __name__ == "__main__":

    # ------------------------------------------------------------------
    # ПАРАМЕТРЫ ЭКСПЕРИМЕНТА — меняйте здесь
    # ------------------------------------------------------------------
    DEMO_GRAPH_SIZE  = 15       # вершин для демонстрации сходимости
    N_COLORS         = 4        # число цветов
    EDGE_PROB        = 0.2      # плотность рёбер
    POPULATION_SIZE  = 80
    MAX_GENERATIONS  = 400
    N_RUNS           = 5        # запусков для статистики

    # Размерности для сравнительного графика (время vs размер)
    SIZES = [10, 20, 30, 50, 75, 100]
    # ------------------------------------------------------------------

    random.seed(0)

    # ---- Демонстрация на одном графе ----
    print("\n" + "="*55)
    print("  ДЕМОНСТРАЦИЯ НА ОДНОМ ГРАФЕ")
    print("="*55)
    demo_graph = make_random_graph(DEMO_GRAPH_SIZE, edge_prob=EDGE_PROB, seed=42)
    print(f"  Граф: {demo_graph.number_of_nodes()} вершин, "
          f"{demo_graph.number_of_edges()} рёбер, "
          f"{N_COLORS} цветов")

    print("\n[1/2] Генерационный ГА ...")
    res_gen = run_generational_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    print("[2/2] Стационарный ГА ...")
    res_ss = run_steady_state_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    print_result("Генерационный ГА", res_gen, demo_graph)
    print_result("Стационарный ГА",  res_ss,  demo_graph)

    # Случайная начальная раскраска для визуализации "до"
    random.seed(1)
    initial_chromosome = [random.randint(0, N_COLORS - 1)
                          for _ in range(DEMO_GRAPH_SIZE)]

    # Три графа рядом: случайная + Генерационный + Стационарный
    print("\nОтрисовка раскраски графов ...")
    draw_two_algo_results(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_gen=res_gen["best_chromosome"],
        result_ss=res_ss["best_chromosome"],
        n_colors=N_COLORS,
        save_path="graph_coloring_results.png",
    )

    # Отдельно: до/после для каждого алгоритма
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_gen["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="Генерационный ГА",
        save_path="graph_coloring_generational.png",
    )
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_ss["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="Стационарный ГА",
        save_path="graph_coloring_steady_state.png",
    )

    # График сходимости
    print("\nПостроение графика сходимости ...")
    plot_convergence(
        gen_history=res_gen["history"],
        ss_history=res_ss["history"],
        title=f"Сходимость ГА (граф {DEMO_GRAPH_SIZE} вершин, {N_COLORS} цвета)",
        save_path="convergence.png",
    )

    # ---- Сравнение по размерности ----
    print("\n" + "="*55)
    print("  СРАВНЕНИЕ ПО РАЗМЕРНОСТИ ЗАДАЧИ")
    print("="*55)
    size_data = compare_by_size(
        sizes=SIZES,
        n_colors=N_COLORS,
        edge_prob=EDGE_PROB,
        n_runs=N_RUNS,
        max_generations=MAX_GENERATIONS,
        population_size=POPULATION_SIZE,
    )

    print("\nПостроение графика время/качество vs размерность ...")
    plot_time_vs_size(size_data, save_path="time_vs_size.png")

    print("\nГотово.")