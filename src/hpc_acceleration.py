"""
============================================================
MODULE 6
Optimisation et Calcul Haute Performance (HPC)
TP2 - Grand Projet Intégrateur Doctoral
============================================================
"""

import time
import cProfile
import pstats
import numpy as np
from pathlib import Path
import json

from numba import njit, prange
from multiprocessing import Pool


# ============================================================
# QUESTION 1
# Fonction lente
# ============================================================

def slow_filter(matrix):

    rows, cols = matrix.shape

    result = np.zeros_like(matrix)

    for i in range(1, rows - 1):

        for j in range(1, cols - 1):

            result[i, j] = (
                matrix[i - 1, j]
                + matrix[i + 1, j]
                + matrix[i, j - 1]
                + matrix[i, j + 1]
            ) / 4

    return result


# ============================================================
# QUESTION 2
# Version accélérée
# ============================================================

@njit(parallel=True, fastmath=True)
def fast_filter(matrix):

    rows, cols = matrix.shape

    result = np.zeros_like(matrix)

    for i in prange(1, rows - 1):

        for j in range(1, cols - 1):

            result[i, j] = (
                matrix[i - 1, j]
                + matrix[i + 1, j]
                + matrix[i, j - 1]
                + matrix[i, j + 1]
            ) / 4

    return result


# ============================================================
# Benchmark
# ============================================================

def benchmark():

    matrix = np.random.rand(1000, 1000)

    # Version Python

    t0 = time.perf_counter()

    slow_filter(matrix)

    t1 = time.perf_counter()

    # Compilation Numba

    fast_filter(matrix)

    # Benchmark Numba

    t2 = time.perf_counter()

    fast_filter(matrix)

    t3 = time.perf_counter()

    return (t1 - t0), (t3 - t2)


# ============================================================
# Profiling
# ============================================================

def profiling():

    matrix = np.random.rand(500, 500)

    profiler = cProfile.Profile()

    profiler.enable()

    slow_filter(matrix)

    profiler.disable()

    stats = pstats.Stats(profiler)

    stats.sort_stats("cumtime")

    stats.print_stats(10)


# ============================================================
# QUESTION 3
# Multiprocessing
# ============================================================

def simulation(parameter):

    c, nu = parameter

    matrix = np.random.rand(700, 700)

    result = fast_filter(matrix)

    return np.mean(result) + c + nu


def parallel_execution():

    parameters = [

        (0.1, 0.01),
        (0.2, 0.01),
        (0.3, 0.01),
        (0.4, 0.01),
        (0.5, 0.01),
        (0.6, 0.01),
        (0.7, 0.01),
        (0.8, 0.01)

    ]

    with Pool() as pool:

        results = pool.map(simulation, parameters)

    return results


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 6 : OPTIMISATION HPC")
    print("=" * 70)

    # --------------------------------------------------------

    print("\nQUESTION 1")
    print("Profiler une fonction afin d'identifier le goulot d'étranglement.")

    print("\nRéponse :\n")

    profiling()

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 2")
    print("Comparer une implémentation Python et une version Numba.")

    python_time, numba_time = benchmark()

    print("\nRéponse :\n")

    print(f"Temps Python : {python_time:.4f} s")

    print(f"Temps Numba : {numba_time:.4f} s")

    print(f"Accélération : {python_time/numba_time:.2f} x")

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("\nQUESTION 3")
    print("Paralléliser plusieurs simulations.")

    results = parallel_execution()

    print("\nRéponse :\n")

    for i, value in enumerate(results):

        print(f"Simulation {i+1} : {value:.5f}")

    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("INTERPRÉTATION")

    print("""
1. cProfile permet d'identifier les fonctions les plus coûteuses.

2. Numba compile le code Python en code machine.

3. parallel=True exploite plusieurs cœurs CPU.

4. prange remplace range afin de paralléliser les boucles.

5. fastmath=True autorise certaines optimisations
   mathématiques qui peuvent légèrement modifier
   les résultats numériques.

6. Le multiprocessing permet d'exécuter plusieurs
   simulations indépendantes simultanément.

7. Ces techniques sont utilisées dans le calcul
   scientifique haute performance (HPC).
""")

    print("=" * 70)
    # ============================================================
# Sauvegarde benchmark
# ============================================================

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

benchmark = {
    "python_time": python_time,
    "numba_time": numba_time,
    "speedup": python_time / numba_time,
}

with open(output_dir / "hpc_benchmark.json", "w") as f:
    json.dump(benchmark, f, indent=4)

print("\nBenchmark sauvegardé dans outputs/hpc_benchmark.json")