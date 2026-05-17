"""
main.py
-------
Точка входа для экспериментов с раскраской графа.

Что здесь есть:
  • Генераторы тестовых графов.
  • Функция запуска одного эксперимента (один алгоритм, один граф).
  • Функция сравнительного эксперимента (оба ГА по нескольким размерностям).
  • Построение графиков:
      – Зависимость времени от размерности графа.
      – Зависимость числа конфликтов (целевой функции) от номера поколения.

В будущем сюда будет встроена графическая оболочка (GUI).
"""

import random
import time
import statistics

import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from fitness import count_conflicts, is_valid_coloring, num_colors_used
from algs.Darvin.darvin_gen import run_generational_ga
from algs.Darvin.darvin_sa import run_steady_state_ga
from algs.Lamark.lamark_gen import run_lamarck_ga
from algs.Lamark.lamark_sa import run_steady_state_lamarck_ga
from draw_graph import draw_all_algo_results, draw_comparison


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
        "generational":        run_generational_ga,
        "steady_state":        run_steady_state_ga,
        "lamarck":             run_lamarck_ga,
        "steady_state_lamarck": run_steady_state_lamarck_ga,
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
    Для каждого числа вершин из `sizes` запускает все три алгоритма и
    собирает среднее время и среднее число конфликтов.

    Returns
    -------
    dict с ключами:
      sizes,
      gen_times,  ss_times,  lam_times,
      gen_conflicts, ss_conflicts, lam_conflicts,
      gen_std_times, ss_std_times, lam_std_times
    """
    gen_times, ss_times, lam_times, ssl_times = [], [], [], []
    gen_conflicts, ss_conflicts, lam_conflicts, ssl_conflicts = [], [], [], []
    gen_std_times, ss_std_times, lam_std_times, ssl_std_times = [], [], [], []

    for n in sizes:
        print(f"  Размерность {n} вершин ...", end=" ", flush=True)
        graph = make_random_graph(n, edge_prob=edge_prob, seed=n)

        kwargs = dict(
            n_colors=n_colors,
            population_size=population_size,
            max_generations=max_generations,
            n_runs=n_runs,
        )

        res_gen = run_experiment("generational",         graph, **kwargs)
        res_ss  = run_experiment("steady_state",          graph, **kwargs)
        res_lam = run_experiment("lamarck",               graph, **kwargs)
        res_ssl = run_experiment("steady_state_lamarck",  graph, **kwargs)

        gen_times.append(res_gen["mean_time"])
        ss_times.append(res_ss["mean_time"])
        lam_times.append(res_lam["mean_time"])
        ssl_times.append(res_ssl["mean_time"])
        gen_conflicts.append(res_gen["mean_conflicts"])
        ss_conflicts.append(res_ss["mean_conflicts"])
        lam_conflicts.append(res_lam["mean_conflicts"])
        ssl_conflicts.append(res_ssl["mean_conflicts"])
        gen_std_times.append(res_gen["std_time"])
        ss_std_times.append(res_ss["std_time"])
        lam_std_times.append(res_lam["std_time"])
        ssl_std_times.append(res_ssl["std_time"])

        print(
            f"Gen: {res_gen['mean_time']:.3f}s/{res_gen['mean_conflicts']:.1f}к | "
            f"SS: {res_ss['mean_time']:.3f}s/{res_ss['mean_conflicts']:.1f}к | "
            f"Lam: {res_lam['mean_time']:.3f}s/{res_lam['mean_conflicts']:.1f}к | "
            f"SSL: {res_ssl['mean_time']:.3f}s/{res_ssl['mean_conflicts']:.1f}к"
        )

    return {
        "sizes":           sizes,
        "gen_times":       gen_times,
        "ss_times":        ss_times,
        "lam_times":       lam_times,
        "ssl_times":       ssl_times,
        "gen_conflicts":   gen_conflicts,
        "ss_conflicts":    ss_conflicts,
        "lam_conflicts":   lam_conflicts,
        "ssl_conflicts":   ssl_conflicts,
        "gen_std_times":   gen_std_times,
        "ss_std_times":    ss_std_times,
        "lam_std_times":   lam_std_times,
        "ssl_std_times":   ssl_std_times,
    }


# ===========================================================================
# 4. ПОСТРОЕНИЕ ГРАФИКОВ
# ===========================================================================

def plot_convergence(
    gen_history: list[tuple[int, int]],
    ss_history:  list[tuple[int, int]],
    lam_history: list[tuple[int, int]],
    ssl_history: list[tuple[int, int]],
    title: str = "Сходимость алгоритмов",
    save_path: str | None = None,
) -> None:
    """График сходимости всех четырёх алгоритмов."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for history, color, marker, label in [
        (gen_history, "#E74C3C", "o", "Генерационный ГА (Дарвин)"),
        (ss_history,  "#2980B9", "s", "Стационарный ГА (Дарвин)"),
        (lam_history, "#27AE60", "^", "Генерационный ГА (Ламарк)"),
        (ssl_history, "#8E44AD", "D", "Стационарный ГА (Ламарк)"),
    ]:
        x = [h[0] for h in history]
        y = [h[1] for h in history]
        ax.plot(x, y, color=color, linewidth=2,
                marker=marker, markersize=3, label=label)

    ax.set_xlabel("Поколение", fontsize=12)
    ax.set_ylabel("Число конфликтов", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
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
    """График время и качество от размерности для всех четырёх алгоритмов."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    algo_styles = [
        ("gen", "#E74C3C", "o", "Генерационный ГА (Дарвин)"),
        ("ss",  "#2980B9", "s", "Стационарный ГА (Дарвин)"),
        ("lam", "#27AE60", "^", "Генерационный ГА (Ламарк)"),
        ("ssl", "#8E44AD", "D", "Стационарный ГА (Ламарк)"),
    ]

    # --- Левый: время ---
    ax = axes[0]
    for key, color, marker, label in algo_styles:
        ax.errorbar(
            data["sizes"], data[f"{key}_times"],
            yerr=data[f"{key}_std_times"],
            color=color, linewidth=2, marker=marker,
            capsize=4, label=label,
        )
    ax.set_xlabel("Число вершин", fontsize=12)
    ax.set_ylabel("Время (сек)", fontsize=12)
    ax.set_title("Время от размерности задачи", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Правый: качество ---
    ax2 = axes[1]
    for key, color, marker, label in algo_styles:
        ax2.plot(data["sizes"], data[f"{key}_conflicts"],
                 color=color, linewidth=2, marker=marker, label=label)
    ax2.set_xlabel("Число вершин", fontsize=12)
    ax2.set_ylabel("Среднее число конфликтов", fontsize=12)
    ax2.set_title("Качество решения от размерности", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  График сохранён: {save_path}")
    plt.show()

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

if __name__ == "__main__":
    DEMO_GRAPH_SIZE  = 20       # вершин для демонстрации сходимости
    N_COLORS         = 4        # число цветов
    EDGE_PROB        = 0.4      # плотность рёбер
    POPULATION_SIZE  = 80
    MAX_GENERATIONS  = 200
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

    res_gen = run_generational_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    res_ss = run_steady_state_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    res_lam = run_lamarck_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    res_ssl = run_steady_state_lamarck_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    print_result("Генерационный ГА (Дарвин)",  res_gen, demo_graph)
    print_result("Стационарный ГА (Дарвин)",   res_ss,  demo_graph)
    print_result("Генерационный ГА (Ламарк)",  res_lam, demo_graph)
    print_result("Стационарный ГА (Ламарк)",   res_ssl, demo_graph)

    # Случайная начальная раскраска для визуализации "до"
    random.seed(1)
    initial_chromosome = [random.randint(0, N_COLORS - 1)
                          for _ in range(DEMO_GRAPH_SIZE)]

    # Раскраски графов: до/после для каждого алгоритма
    print("\nОтрисовка раскраски графов ...")
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_gen["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="Генерационный ГА (Дарвин)",
        save_path="graph_coloring_generational.png",
    )
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_ss["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="Стационарный ГА (Дарвин)",
        save_path="graph_coloring_steady_state.png",
    )
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_lam["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="Генерационный ГА (Ламарк)",
        save_path="graph_coloring_lamarck.png",
    )
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_ssl["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="Стационарный ГА (Ламарк)",
        save_path="graph_coloring_steady_state_lamarck.png",
    )

    draw_all_algo_results(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        results={
            "Генерационный (Дарвин)": res_gen["best_chromosome"],
            "Стационарный (Дарвин)":  res_ss["best_chromosome"],
            "Генерационный (Ламарк)": res_lam["best_chromosome"],
            "Стационарный (Ламарк)":  res_ssl["best_chromosome"],
        },
        n_colors=N_COLORS,
        save_path="graph_coloring_all.png",
    )

    print("\nПостроение графика сходимости ...")
    plot_convergence(
        gen_history=res_gen["history"],
        ss_history=res_ss["history"],
        lam_history=res_lam["history"],
        ssl_history=res_ssl["history"],
        title=f"Сходимость ГА (граф {DEMO_GRAPH_SIZE} вершин, {N_COLORS} цвета)",
        save_path="convergence.png",
    )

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