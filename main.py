import random
import statistics

import networkx as nx
import matplotlib.pyplot as plt

from fitness import is_valid_coloring, num_colors_used
from ga_generational import run_generational_ga
from ga_steady_state import run_steady_state_ga
from em_lamark import run_lamarck_ga
from draw_graph import draw_comparison

def make_random_graph(n_vertices: int, edge_prob: float = 0.4, seed: int | None = None) -> nx.Graph:
    return nx.erdos_renyi_graph(n_vertices, edge_prob, seed=seed)


def make_cycle_graph(n_vertices: int) -> nx.Graph:
    return nx.cycle_graph(n_vertices)


def make_petersen_graph() -> nx.Graph:
    return nx.petersen_graph()


def make_complete_graph(n_vertices: int) -> nx.Graph:
    return nx.complete_graph(n_vertices)


def make_grid_graph(rows: int, cols: int) -> nx.Graph:
    g = nx.grid_2d_graph(rows, cols)
    return nx.convert_node_labels_to_integers(g)

def run_experiment(
    algorithm: str,
    graph: nx.Graph,
    n_colors: int,
    n_runs: int = 5,
    **algo_kwargs,
) -> dict:

    algo_fn = {
        "generational": run_generational_ga,
        "steady_state": run_steady_state_ga,
        "lamarck":      run_lamarck_ga,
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

def compare_by_size(
    sizes: list[int],
    n_colors: int = 4,
    edge_prob: float = 0.4,
    n_runs: int = 5,
    max_generations: int = 300,
    population_size: int = 80,
) -> dict:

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
        res_lam = run_experiment("lamarck",        graph, **kwargs)

        gen_times.append(res_gen["mean_time"])
        ss_times.append(res_ss["mean_time"])
        lam_times.append(res_lam["mean_time"])
        gen_conflicts.append(res_gen["mean_conflicts"])
        ss_conflicts.append(res_ss["mean_conflicts"])
        lam_conflicts.append(res_lam["mean_conflicts"])
        gen_std_times.append(res_gen["std_time"])
        ss_std_times.append(res_ss["std_time"])
        lam_std_times.append(res_lam["std_time"])

        print(
            f"Gen: {res_gen['mean_time']:.3f}s/{res_gen['mean_conflicts']:.1f}к | "
            f"SS: {res_ss['mean_time']:.3f}s/{res_ss['mean_conflicts']:.1f}к | "
            f"Lam: {res_lam['mean_time']:.3f}s/{res_lam['mean_conflicts']:.1f}к"
        )

    return {
        "sizes":          sizes,
        "gen_times":      gen_times,
        "ss_times":       ss_times,
        "lam_times":      lam_times,
        "gen_conflicts":  gen_conflicts,
        "ss_conflicts":   ss_conflicts,
        "lam_conflicts":  lam_conflicts,
        "gen_std_times":  gen_std_times,
        "ss_std_times":   ss_std_times,
        "lam_std_times":  lam_std_times,
    }



def plot_convergence(
    gen_history: list[tuple[int, int]],
    ss_history:  list[tuple[int, int]],
    lam_history: list[tuple[int, int]],
    title: str = "Сходимость алгоритмов",
    save_path: str | None = None,
) -> None:

    fig, ax = plt.subplots(figsize=(9, 5))

    for history, color, marker, label in [
        (gen_history, "#E74C3C", "o", "Генерационный ГА"),
        (ss_history,  "#2980B9", "s", "Стационарный ГА"),
        (lam_history, "#27AE60", "^", "Ламарковский ГА"),
    ]:
        x = [h[0] for h in history]
        y = [h[1] for h in history]
        ax.plot(x, y, color=color, linewidth=2,
                marker=marker, markersize=3, label=label)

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

    algo_styles = [
        ("gen", "#E74C3C", "o", "МЭ Дарвина (Генерационный ГА)"),
        ("ss",  "#2980B9", "s", "МЭ Дарвина (Стационарный ГА)"),
        ("lam", "#27AE60", "^", "МЭ Ламарка"),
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
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Правый: качество ---
    ax2 = axes[1]
    for key, color, marker, label in algo_styles:
        ax2.plot(data["sizes"], data[f"{key}_conflicts"],
                 color=color, linewidth=2, marker=marker, label=label)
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
    print(f"  Корректная раскраска: {'ДА' if valid else 'НЕТ'}")
    print(f"  Использовано цветов : {colors}")
    print(f"  Раскраска (первые 20 вершин): {chrom[:20]} ...")




if __name__ == "__main__":
    DEMO_GRAPH_SIZE  = 20
    N_COLORS         = 4
    EDGE_PROB        = 0.3
    POPULATION_SIZE  = 80
    MAX_GENERATIONS  = 200
    N_RUNS           = 5

    SIZES = [10, 20, 30, 50, 75, 100]

    random.seed(0)

    print("\n" + "="*55)
    print("  ДЕМОНСТРАЦИЯ НА ОДНОМ ГРАФЕ")
    print("="*55)
    demo_graph = make_random_graph(DEMO_GRAPH_SIZE, edge_prob=EDGE_PROB, seed=42)
    print(f"  Граф: {demo_graph.number_of_nodes()} вершин, "
          f"{demo_graph.number_of_edges()} рёбер, "
          f"{N_COLORS} цветов")

    print("\n[1/3] Генерационный ГА ...")
    res_gen = run_generational_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    print("[2/3] Стационарный ГА ...")
    res_ss = run_steady_state_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    print("[3/3] МЭ Ламарка ...")
    res_lam = run_lamarck_ga(
        demo_graph, n_colors=N_COLORS,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        seed=42,
    )

    print_result("МЭ Дарвина (Генерационный ГА)", res_gen, demo_graph)
    print_result("МЭ Дарвина (Стационарный ГА)",  res_ss,  demo_graph)
    print_result("МЭ Ламарка",  res_lam, demo_graph)

    random.seed(1)
    initial_chromosome = [random.randint(0, N_COLORS - 1)
                          for _ in range(DEMO_GRAPH_SIZE)]

    print("\nОтрисовка раскраски графов ...")
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_gen["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="МЭ Дарвина (Генерационный ГА)",
        save_path="graph_coloring_generational.png",
    )
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_ss["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="МЭ Дарвина (Стационарный ГА)",
        save_path="graph_coloring_steady_state.png",
    )
    draw_comparison(
        graph=demo_graph,
        initial_chromosome=initial_chromosome,
        result_chromosome=res_lam["best_chromosome"],
        n_colors=N_COLORS,
        algo_name="МЭ Ламарка",
        save_path="graph_coloring_lamarck.png",
    )

    print("\nПостроение графика сходимости ...")
    plot_convergence(
        gen_history=res_gen["history"],
        ss_history=res_ss["history"],
        lam_history=res_lam["history"],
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