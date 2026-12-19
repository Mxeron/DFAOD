"""Deterministic granular-ball generation used by DFAOD."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def _radius(ball: np.ndarray) -> float:
    samples = ball[:, :-1]
    center = samples.mean(axis=0)
    return float(np.sqrt(np.sum((samples - center) ** 2, axis=1)).max())


def _split_ball(ball: np.ndarray) -> list[np.ndarray]:
    samples = ball[:, :-1]
    distances = cdist(samples, samples)
    rows, columns = np.where(distances == distances.max())
    first = rows[1]
    second = columns[1]
    first_mask = distances[:, first] < distances[:, second]
    return [ball[first_mask], ball[~first_mask]]


def _density_volume(ball: np.ndarray) -> float:
    samples = ball[:, :-1]
    center = samples.mean(axis=0)
    radius_sum = np.sqrt(np.sum((samples - center) ** 2, axis=1)).sum()
    return float(len(samples) / radius_sum) if radius_sum != 0 else float(len(samples))


def _quality_division(balls: list[np.ndarray]) -> list[np.ndarray]:
    divided: list[np.ndarray] = []
    for ball in balls:
        if len(ball) < 4:
            divided.append(ball)
            continue

        first, second = _split_ball(ball)
        if len(first) == 0 or len(second) == 0:
            divided.append(ball)
            continue

        parent_density = _density_volume(ball)
        first_weight = len(first) / len(ball)
        second_weight = len(second) / len(ball)
        child_density = (
            first_weight * _density_volume(first)
            + second_weight * _density_volume(second)
        )
        divided.extend([first, second] if child_density > parent_density else [ball])
    return divided


def _radius_division(
    balls: list[np.ndarray], radius_threshold: float
) -> list[np.ndarray]:
    divided: list[np.ndarray] = []
    for ball in balls:
        if len(ball) < 2 or _radius(ball) <= 2 * radius_threshold:
            divided.append(ball)
        else:
            divided.extend(_split_ball(ball))
    return divided


def generate_granular_balls(features: np.ndarray) -> list[np.ndarray]:
    """Generate the final granular-ball partition.

    The last column of every returned array stores the original zero-based
    sample index. The procedure is deterministic for a fixed input order.
    """

    features = np.asarray(features)
    indices = np.arange(features.shape[0]).reshape(-1, 1)
    balls = [np.hstack((features, indices))]

    while True:
        previous_count = len(balls)
        balls = _quality_division(balls)
        if len(balls) == previous_count:
            break

    radii = [_radius(ball) for ball in balls if len(ball) >= 2]
    if radii:
        radius_threshold = max(float(np.median(radii)), float(np.mean(radii)))
        while True:
            previous_count = len(balls)
            balls = _radius_division(balls, radius_threshold)
            if len(balls) == previous_count:
                break

    return balls
