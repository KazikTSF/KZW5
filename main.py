import csv
import os
from time import perf_counter
import numpy as np
from numba import njit


def get_tasks(path):
    tasks = []
    with open(path, "r", encoding="utf-8") as file:
        header = file.readline().split()
        if len(header) != 2:
            raise Exception("Invalid input file format")

        n, machines = map(int, header)

        for _ in range(n):
            timeList = file.readline().split()
            if len(timeList) != machines:
                raise Exception("Invalid input file format")
            tasks.append([int(x) for x in timeList])

    return tasks


def get_cmax(tasks, order):
    if not order:
        return 0

    machines = len(tasks[0])
    currentEnd = [0] * machines

    first_task = tasks[order[0]]
    currentEnd[0] = first_task[0]
    for m in range(1, machines):
        currentEnd[m] = currentEnd[m - 1] + first_task[m]

    for i in range(1, len(order)):
        task = tasks[order[i]]
        currentEnd[0] += task[0]
        for m in range(1, machines):
            currentEnd[m] = max(currentEnd[m], currentEnd[m - 1]) + task[m]

    return int(currentEnd[-1])


@njit(cache=True)
def _get_cmax_numba(tasks, order, order_len):
    if order_len == 0:
        return 0

    machines = tasks.shape[1]
    currentEnd = np.zeros(machines, dtype=np.int64)

    first_task = order[0]
    currentEnd[0] = tasks[first_task, 0]
    for m in range(1, machines):
        currentEnd[m] = currentEnd[m - 1] + tasks[first_task, m]

    for i in range(1, order_len):
        task_idx = order[i]
        currentEnd[0] += tasks[task_idx, 0]
        for m in range(1, machines):
            prev = currentEnd[m]
            left = currentEnd[m - 1]
            if prev > left:
                currentEnd[m] = prev + tasks[task_idx, m]
            else:
                currentEnd[m] = left + tasks[task_idx, m]

    return int(currentEnd[-1])


@njit(cache=True)
def _sa_numba_chunk(tasks, current_order, current_cmax, best_order, best_cmax, temp, chunk_size):
    n = tasks.shape[0]
    history_chunk = np.empty((chunk_size, 2), dtype=np.int64)

    for i in range(chunk_size):
        rand1 = np.random.randint(0, n)
        rand2 = np.random.randint(0, n)

        new_order = current_order.copy()
        val = new_order[rand1]

        if rand1 < rand2:
            new_order[rand1:rand2] = new_order[rand1 + 1:rand2 + 1]
        elif rand1 > rand2:
            new_order[rand2 + 1:rand1 + 1] = new_order[rand2:rand1]

        new_order[rand2] = val

        new_cmax = _get_cmax_numba(tasks, new_order, n)
        delta = new_cmax - current_cmax

        if delta < 0 or np.random.random() < np.exp(-delta / temp):
            current_order = new_order
            current_cmax = new_cmax

            if current_cmax < best_cmax:
                best_cmax = current_cmax
                best_order = current_order.copy()

        history_chunk[i, 0] = current_cmax
        history_chunk[i, 1] = best_cmax

    return current_order, current_cmax, best_order, best_cmax, history_chunk


@njit(cache=True)
def _is_tabu(job, target_pos, tabu):
    for i in range(tabu.shape[0]):
        if tabu[i, 0] == job and tabu[i, 1] == target_pos:
            return True
    return False


@njit(cache=True)
def _ts_find_best_move(tasks, order, tabu, global_best_cmax):
    n = order.shape[0]
    best_move_i = -1
    best_move_j = -1
    best_neighborhood_cmax = 9223372036854775807

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            new_order = order.copy()
            element = new_order[i]

            if i < j:
                new_order[i:j] = new_order[i + 1:j + 1]
            else:
                new_order[j + 1:i + 1] = new_order[j:i]

            new_order[j] = element
            new_cmax = _get_cmax_numba(tasks, new_order, n)

            job = order[i]
            tabu_status = _is_tabu(job, j, tabu)

            if new_cmax < global_best_cmax:
                tabu_status = False

            if not tabu_status:
                if new_cmax < best_neighborhood_cmax:
                    best_neighborhood_cmax = new_cmax
                    best_move_i = i
                    best_move_j = j

    return best_move_i, best_move_j, best_neighborhood_cmax


@njit(cache=True)
def _ts_numba_step(tasks, current_order, tabu, best_cmax):
    i, j, next_cmax = _ts_find_best_move(tasks, current_order, tabu, best_cmax)

    if i == -1:
        return current_order, -1

    tabu[:-1] = tabu[1:]
    tabu[-1, 0] = current_order[i]
    tabu[-1, 1] = i

    element = current_order[i]
    if i < j:
        current_order[i:j] = current_order[i + 1:j + 1]
    else:
        current_order[j + 1:i + 1] = current_order[j:i]
    current_order[j] = element

    return current_order, next_cmax


def simulated(tasks, initial_order=None, duration=1.0):
    if len(tasks) == 0:
        return [], []

    tasks_np = np.asarray(tasks, dtype=np.int64)
    n = tasks_np.shape[0]

    if initial_order is None:
        current_order = np.arange(n, dtype=np.int64)
    else:
        current_order = np.asarray(initial_order, dtype=np.int64)

    current_cmax = _get_cmax_numba(tasks_np, current_order, n)
    best_order = current_order.copy()
    best_cmax = current_cmax

    init_temp = 5000.0
    history_list = []

    start_time = perf_counter()
    chunk_size = 5000  # Size of calculation block sent to native instructions

    while True:
        elapsed = perf_counter() - start_time
        if elapsed >= duration:
            break

        temp = init_temp * (1.0 - (elapsed / duration))
        if temp < 1e-4:
            temp = 1e-4

        current_order, current_cmax, best_order, best_cmax, hist_chunk = _sa_numba_chunk(
            tasks_np, current_order, current_cmax, best_order, best_cmax, temp, chunk_size
        )
        history_list.append(hist_chunk)

    full_history = np.vstack(history_list) if history_list else np.empty((0, 2), dtype=np.int64)
    return best_order.tolist(), full_history.tolist()


def tabu(tasks, initial_order=None, duration=1.0):
    if len(tasks) == 0:
        return [], []

    tasks_np = np.asarray(tasks, dtype=np.int64)
    n = tasks_np.shape[0]

    if initial_order is None:
        current_order = np.arange(n, dtype=np.int64)
    else:
        current_order = np.asarray(initial_order, dtype=np.int64)

    current_cmax = _get_cmax_numba(tasks_np, current_order, n)
    best_order = current_order.copy()
    best_cmax = current_cmax

    tabu_size = 10
    tabu_list = np.full((tabu_size, 2), -1, dtype=np.int64)

    history = [[current_cmax, best_cmax]]
    start_time = perf_counter()

    while True:
        if perf_counter() - start_time >= duration:
            break

        current_order, next_cmax = _ts_numba_step(tasks_np, current_order, tabu_list, best_cmax)

        if next_cmax == -1:
            break

        current_cmax = next_cmax
        if current_cmax < best_cmax:
            best_cmax = current_cmax
            best_order = current_order.copy()

        history.append([current_cmax, best_cmax])

    return best_order.tolist(), history


# Numba Warmup Phase
def warmup_numba():
    print(">>> Starting Numba JIT Warmup (Compiling pipeline)...")
    mock_tasks = np.random.randint(10, 50, size=(5, 3)).astype(np.int64)
    mock_order = np.arange(5, dtype=np.int64)
    mock_tabu = np.full((10, 2), -1, dtype=np.int64)

    _ = _get_cmax_numba(mock_tasks, mock_order, 5)
    _, _, _, _, _ = _sa_numba_chunk(mock_tasks, mock_order, 100, mock_order.copy(), 100, 5000.0, 10)
    _ = _is_tabu(0, 0, mock_tabu)
    _, _, _ = _ts_find_best_move(mock_tasks, mock_order, mock_tabu, 100)
    _, _ = _ts_numba_step(mock_tasks, mock_order, mock_tabu, 100)
    print(">>> Warmup complete! Core functions fully compiled.\n")


if __name__ == "__main__":
    warmup_numba()

    file_numbers = [60, 80, 100, 120]
    time_budget = 1.0

    comparison_path = "sprawozdanie/comparison_summary.csv"
    summary_records = []

    for num in file_numbers:
        input_file = f"data/data{num}.txt"
        sa_history_path = f"sprawozdanie/sa_iterations_data{num}.csv"
        ts_history_path = f"sprawozdanie/ts_iterations_data{num}.csv"

        try:
            tasksInput = get_tasks(input_file)
        except FileNotFoundError:
            print(f"File {input_file} not found. Generating mock task map for size {num}...")
            tasksInput = np.random.randint(10, 100, size=(num, 20)).tolist()

        n = len(tasksInput)
        print("=" * 50)
        print(f"Running benchmarks for {input_file} ({n} tasks)")

        # Execute Simulated Annealing
        with open(sa_history_path, "w", newline="", encoding="utf-8") as sa_history_file:
            history_writer = csv.writer(sa_history_file)
            history_writer.writerow(["iteration", "current_cmax", "best_cmax"])

            start = perf_counter()
            sa_order, sa_history = simulated(tasksInput, list(range(n)), duration=time_budget)
            sa_elapsed = perf_counter() - start
            sa_cmax = get_cmax(tasksInput, sa_order)

            print(f"  [SA] Iterations: {len(sa_history)} | Best CMAX: {sa_cmax} | Time: {sa_elapsed:.4f}s")

            # Downsample millions of rows evenly to cleanly output ~500 items to the CSV
            save_interval = max(1, len(sa_history) // 500)
            for i, row in enumerate(sa_history):
                if i % save_interval == 0:
                    history_writer.writerow([i, row[0], row[1]])

        # Execute Tabu Search
        with open(ts_history_path, "w", newline="", encoding="utf-8") as ts_history_file:
            history_writer = csv.writer(ts_history_file)
            history_writer.writerow(["iteration", "current_cmax", "best_cmax"])

            start = perf_counter()
            ts_order, ts_history = tabu(tasksInput, list(range(n)), duration=time_budget)
            ts_elapsed = perf_counter() - start
            ts_cmax = get_cmax(tasksInput, ts_order)

            print(f"  [TS] Iterations: {len(ts_history)} | Best CMAX: {ts_cmax} | Time: {ts_elapsed:.4f}s")

            for i, row in enumerate(ts_history):
                history_writer.writerow([i, row[0], row[1]])

        summary_records.append([
            f"data{num}",
            sa_cmax, len(sa_history), f"{sa_elapsed:.4f}",
            ts_cmax, len(ts_history), f"{ts_elapsed:.4f}"
        ])

    # Write Master Performance Summary
    with open(comparison_path, "w", newline="", encoding="utf-8") as comp_file:
        comp_writer = csv.writer(comp_file)
        comp_writer.writerow([
            "dataset",
            "sa_best_cmax", "sa_total_iterations", "sa_actual_time",
            "ts_best_cmax", "ts_total_iterations", "ts_actual_time"
        ])
        comp_writer.writerows(summary_records)

    print("\n" + "=" * 50)
    print(f"All runs completed successfully! Summary saved to: {comparison_path}")