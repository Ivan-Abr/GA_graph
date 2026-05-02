import networkx as nx
from networkx.classes import graph


def count_conflicts(chromosome: list[int], graph: nx.Graph) -> int:
    conflicts = 0
    for u,v in graph.edges():
        if chromosome[u] == chromosome[v]:
            conflicts += 1
    return conflicts

def fitness(chromosome: list[int], graph: nx.Graph) -> float:
    return -count_conflicts(chromosome, graph)

def is_valid_coloring(chromosome: list[int], graph: nx.Graph) -> bool:
    return count_conflicts(chromosome, graph) == 0

def num_colors_used(chromosome: list[int]) -> int:
    return len(set(chromosome))

