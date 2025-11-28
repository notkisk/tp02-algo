import random
import time
import os
from dataclasses import dataclass
from typing import List, Callable, Tuple

import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# Data structure for statistics
# ----------------------------

@dataclass
class SortResult:
    algorithm: str
    variant: str
    n: int
    array_type: str
    run: int
    comparisons: int
    moves: int
    time_sec: float


# ----------------------------
# Sorting algorithms with counters
# ----------------------------

def selection_sort(arr: List[int]) -> Tuple[List[int], int, int]:
    """Selection sort with comparison & move counters."""
    a = arr[:]  # work on a copy
    n = len(a)
    comparisons = 0
    moves = 0

    for i in range(n - 1):
        min_idx = i
        for j in range(i + 1, n):
            comparisons += 1
            if a[j] < a[min_idx]:
                min_idx = j
        if min_idx != i:
            # swap involves 3 assignments (3 moves)
            a[i], a[min_idx] = a[min_idx], a[i]
            moves += 3

    return a, comparisons, moves


def bubble_sort(arr: List[int]) -> Tuple[List[int], int, int]:
    """Bubble sort with early exit and counters."""
    a = arr[:]
    n = len(a)
    comparisons = 0
    moves = 0

    for i in range(n - 1):
        swapped = False
        for j in range(0, n - 1 - i):
            comparisons += 1
            if a[j] > a[j + 1]:
                a[j], a[j + 1] = a[j + 1], a[j]
                moves += 3
                swapped = True
        if not swapped:
            break

    return a, comparisons, moves


def insertion_sort_swap(arr: List[int]) -> Tuple[List[int], int, int]:
    """
    Insertion sort (variant using successive swaps) with counters.
    """
    a = arr[:]
    n = len(a)
    comparisons = 0
    moves = 0

    for i in range(1, n):
        j = i
        while j > 0:
            comparisons += 1
            if a[j] < a[j - 1]:
                a[j], a[j - 1] = a[j - 1], a[j]
                moves += 3
                j -= 1
            else:
                break

    return a, comparisons, moves


def insertion_sort_shift(arr: List[int]) -> Tuple[List[int], int, int]:
    """
    Insertion sort (variant using shifts) with counters.
    We count only writes to the array as 'moves'.
    """
    a = arr[:]
    n = len(a)
    comparisons = 0
    moves = 0

    for i in range(1, n):
        key = a[i]
        j = i - 1
        # we will count each comparison with key explicitly
        while j >= 0:
            comparisons += 1
            if a[j] > key:
                a[j + 1] = a[j]
                moves += 1
                j -= 1
            else:
                break
        a[j + 1] = key
        moves += 1

    return a, comparisons, moves


# ----------------------------
# Data generation
# ----------------------------

def make_array(n: int, kind: str, rng: random.Random) -> List[int]:
    if kind == "aleatoire":
        # random integers in [0, n]
        return [rng.randint(0, n) for _ in range(n)]
    elif kind == "trie_croissant":
        return list(range(n))
    elif kind == "trie_decroissant":
        return list(range(n, 0, -1))
    else:
        raise ValueError(f"Unknown array type: {kind}")


# ----------------------------
# Experiment runner
# ----------------------------

def run_one_sort(
    sort_func: Callable[[List[int]], Tuple[List[int], int, int]],
    algorithm_name: str,
    variant: str,
    arr: List[int],
    array_type: str,
    n: int,
    run_idx: int,
) -> SortResult:
    start = time.perf_counter()
    sorted_arr, comparisons, moves = sort_func(arr)
    end = time.perf_counter()

    # Optional sanity check: ensure sorted
    # assert sorted_arr == sorted(arr), "Sorting failed!"

    return SortResult(
        algorithm=algorithm_name,
        variant=variant,
        n=n,
        array_type=array_type,
        run=run_idx,
        comparisons=comparisons,
        moves=moves,
        time_sec=(end - start),
    )


def run_experiments(
    sizes=None,
    n_runs: int = 10,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Run experiments for all algorithms, sizes and array types.
    Returns a DataFrame with all raw results.
    """
    if sizes is None:
        # You can increase these, but avoid 1_000_000 with O(n^2) sorts :)
        sizes = [1000, 2000, 5000, 10000]

    rng = random.Random(seed)

    algorithms = [
        ("Selection", "standard", selection_sort),
        ("Bulles", "standard", bubble_sort),
        ("Insertion", "echanges", insertion_sort_swap),
        ("Insertion", "deplacements", insertion_sort_shift),
    ]

    array_types = ["aleatoire", "trie_croissant", "trie_decroissant"]

    results: List[SortResult] = []

    for n in sizes:
        for array_type in array_types:
            for run_idx in range(1, n_runs + 1):
                base_arr = make_array(n, array_type, rng)
                for algo_name, variant, func in algorithms:
                    res = run_one_sort(
                        func, algo_name, variant, base_arr, array_type, n, run_idx
                    )
                    results.append(res)
                print(
                    f"n={n}, type={array_type}, run={run_idx} terminé."
                )

    df = pd.DataFrame([r.__dict__ for r in results])
    return df


# ----------------------------
# Plotting helpers
# ----------------------------

def plot_metric(grouped: pd.DataFrame, metric: str, ylabel: str, filename_prefix: str):
    os.makedirs("figures", exist_ok=True)

    for array_type in grouped["array_type"].unique():
        sub = grouped[grouped["array_type"] == array_type]

        plt.figure()
        for (algo, var), rows in sub.groupby(["algorithm", "variant"]):
            label = f"{algo} ({var})"
            rows = rows.sort_values("n")
            plt.plot(rows["n"], rows[metric], marker="o", label=label)

        plt.xlabel("Taille du tableau n")
        plt.ylabel(ylabel)
        if array_type == "aleatoire":
            titre_type = "Tableau aléatoire"
        elif array_type == "trie_croissant":
            titre_type = "Tableau trié croissant"
        else:
            titre_type = "Tableau trié décroissant"

        plt.title(f"{ylabel} - {titre_type}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        fname = f"figures/{filename_prefix}_{array_type}.png"
        plt.savefig(fname, dpi=200)
        plt.close()
        print(f"Sauvegardé: {fname}")


def main():
    # 1. Run experiments
    df = run_experiments(
        sizes=[1000, 2000, 5000, 10000],
        n_runs=10,
        seed=42,
    )

    # 2. Save raw data
    df.to_csv("sort_results_raw.csv", index=False)
    print("Résultats bruts sauvegardés dans sort_results_raw.csv")

    # 3. Compute averages
    grouped = (
        df.groupby(["algorithm", "variant", "n", "array_type"])
        .agg(
            mean_comparisons=("comparisons", "mean"),
            mean_moves=("moves", "mean"),
            mean_time_sec=("time_sec", "mean"),
        )
        .reset_index()
    )

    grouped.to_csv("sort_results_means.csv", index=False)
    print("Moyennes sauvegardées dans sort_results_means.csv")

    # 4. Generate graphs (to be used in LaTeX)
    plot_metric(grouped, "mean_comparisons", "Nombre moyen de comparaisons", "comparisons")
    plot_metric(grouped, "mean_moves", "Nombre moyen de déplacements", "moves")
    plot_metric(grouped, "mean_time_sec", "Temps CPU moyen (s)", "time")


if __name__ == "__main__":
    main()
