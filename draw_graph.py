import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


PALETTE = [
    "#E74C3C", "#2ECC71", "#3498DB", "#F39C12",
    "#9B59B6", "#1ABC9C", "#E67E22", "#34495E",
    "#F1C40F", "#D35400", "#27AE60", "#2980B9",
    "#8E44AD", "#C0392B", "#16A085", "#7F8C8D",
    "#D4AC0D", "#A93226", "#148F77", "#1F618D",
]

CONFLICT_COLOR = "#FF0000"
NORMAL_EDGE    = "#AAAAAA"
CONFLICT_EDGE_WIDTH = 2.5
NORMAL_EDGE_WIDTH   = 0.8

def get_node_colors(chromosome: list[int], n_colors: int) -> list[str]:
    palette = PALETTE[:n_colors] if n_colors <= len(PALETTE) else PALETTE
    return [palette[c % len(palette)] for c in chromosome]

def get_edge_styles(chromosome: list[int], graph: nx.Graph):
    edge_colors = []
    edge_widths = []
    for u, v in graph.edges():
        if chromosome[u] == chromosome[v]:
            edge_colors.append(CONFLICT_COLOR)
            edge_widths.append(CONFLICT_EDGE_WIDTH)
        else:
            edge_colors.append(NORMAL_EDGE)
            edge_widths.append(NORMAL_EDGE_WIDTH)
    return edge_colors, edge_widths

def build_legend(n_colors: int, conflicts: int | None = None) -> list:
    handles = []
    palette = PALETTE[:n_colors] if n_colors <= len(PALETTE) else PALETTE
    for c in range(n_colors):
        patch = mpatches.Patch(color=palette[c % len(palette)], label=f"Цвет: {c}")
        handles.append(patch)
    if conflicts is not None:
        conflict_line = mpatches.Patch(
            color=CONFLICT_COLOR,
            label=f"Конфликт: {conflicts}",
        )
        handles.append(conflict_line)
    return handles

def draw_graph_coloring(
    graph: nx.Graph,
    chromosome: list[int],
    n_colors: int,
    title: str = "Раскраска графа",
    ax: plt.Axes | None = None,
    pos: dict | None = None,
    show: bool = True,
    save_path: str | None = None,
) -> dict:
    from fitness import count_conflicts

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 6))

    if pos is None:
        pos = nx.spring_layout(graph, seed=42, k=1.5 / (graph.number_of_nodes() ** 0.5))

    conflicts = count_conflicts(chromosome, graph)
    node_colors = get_node_colors(chromosome, n_colors)
    edge_colors, edge_widths = get_edge_styles(chromosome, graph)

    nx.draw_networkx_nodes(
        graph, pos, ax=ax,
        node_color=node_colors,
        node_size=max(80, 500 - graph.number_of_nodes() * 5),
        alpha=0.92,
    )
    nx.draw_networkx_edges(
        graph, pos, ax=ax,
        edge_color=edge_colors,
        width=edge_widths,
        alpha=0.7,
    )

    if graph.number_of_nodes() <= 30:
        nx.draw_networkx_labels(
            graph, pos, ax=ax,
            font_size=8, font_color="white", font_weight="bold",
        )

    status = "корректная" if conflicts == 0 else f"конфликтов: {conflicts}"
    ax.set_title(f"{title}\n{status}", fontsize=11, pad=8)
    ax.legend(
        handles=build_legend(n_colors, conflicts),
        loc="upper right",
        fontsize=7,
        framealpha=0.8,
    )
    ax.axis("off")

    if standalone:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        if show:
            plt.show()

    return {"pos": pos, "conflicts": conflicts}


def draw_comparison(
    graph: nx.Graph,
    initial_chromosome: list[int],
    result_chromosome: list[int],
    n_colors: int,
    algo_name: str = "ГА",
    save_path: str | None = None,
    show: bool = True,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Раскраска графа — {algo_name}", fontsize=14, fontweight="bold")

    pos = nx.spring_layout(graph, seed=42, k=1.5 / (graph.number_of_nodes() ** 0.5))

    draw_graph_coloring(graph, initial_chromosome, n_colors,
                        title="Начальная раскраска (случайная)",
                        ax=axes[0], pos=pos)
    draw_graph_coloring(graph, result_chromosome, n_colors,
                        title=f"Результат {algo_name}",
                        ax=axes[1], pos=pos)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Сохранено: {save_path}")
    if show:
        plt.show()


def draw_all_algo_results(
    graph: nx.Graph,
    initial_chromosome: list[int],
    results: dict[str, list[int]],
    n_colors: int,
    save_path: str | None = None,
    show: bool = True,
) -> None:
    n_algos = len(results)
    n_cols = min(3, n_algos + 1)          # не более 3 в ряду
    n_rows = (n_algos + 1 + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(6 * n_cols, 5.5 * n_rows))
    fig.suptitle(
        f"Раскраска графа  ({graph.number_of_nodes()} вершин, "
        f"{graph.number_of_edges()} рёбер, {n_colors} цвета)",
        fontsize=13, fontweight="bold",
    )

    # Выравниваем axes в плоский список
    if n_rows == 1 and n_cols == 1:
        axes_flat = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes_flat = list(axes.flat) if hasattr(axes, 'flat') else [axes]
    else:
        axes_flat = list(axes.flat)

    pos = nx.spring_layout(graph, seed=42, k=1.5 / (graph.number_of_nodes() ** 0.5))

    # Первый: начальная раскраска
    draw_graph_coloring(graph, initial_chromosome, n_colors,
                        title="Начальная (случайная)",
                        ax=axes_flat[0], pos=pos)

    # Остальные: результаты алгоритмов
    for idx, (algo_name, chromosome) in enumerate(results.items(), start=1):
        draw_graph_coloring(graph, chromosome, n_colors,
                            title=algo_name,
                            ax=axes_flat[idx], pos=pos)

    # Скрываем лишние оси если есть
    for idx in range(n_algos + 1, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Сохранено: {save_path}")
    if show:
        plt.show()