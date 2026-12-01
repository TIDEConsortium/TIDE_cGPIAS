"""Compute positive-tail graph TFCE with the MNE 1.9.0 threshold-step definition."""

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def positive_tfce(field, indptr, indices, step=0.2):
    n = len(field)
    scores = np.zeros(n, np.float64)
    queue = np.empty(n, np.int64)
    maxvalue = 0.0
    for i in range(n):
        if field[i] > maxvalue:
            maxvalue = field[i]
    thresholds = np.arange(0.0, maxvalue, step)
    for ti in range(1, len(thresholds)):
        threshold = thresholds[ti]
        contribution = abs(threshold - thresholds[ti - 1]) ** 2
        visited = np.zeros(n, np.bool_)
        for start in range(n):
            if visited[start] or not field[start] > threshold:
                continue
            visited[start] = True
            queue[0] = start
            head = 0
            tail = 1
            while head < tail:
                vertex = queue[head]
                head += 1
                for j in range(indptr[vertex], indptr[vertex + 1]):
                    neighbor = indices[j]
                    if not visited[neighbor] and field[neighbor] > threshold:
                        visited[neighbor] = True
                        queue[tail] = neighbor
                        tail += 1
            value = contribution * np.sqrt(tail)
            for j in range(tail):
                scores[queue[j]] += value
    return scores
