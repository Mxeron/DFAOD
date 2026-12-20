"""Distribution-aware fuzzy approximation-based outlier detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


_config = Path(__file__).resolve().parents[1] / "dfaod_fixed_params.json"
_params = json.loads(_config.read_text(encoding="utf-8"))
DEFAULT_DELTA = _params["delta"]
DEFAULT_ALPHA = _params["alpha"]
DEFAULT_ATTRIBUTE_FUSION = _params["attribute_aggregation"]
DEFAULT_CONTAMINATION = _params["contamination"]
DEFAULT_WORK_MEMORY_MB = 512

if _params["relation_fusion"] != "max":
    raise ValueError("DFAOD supports only 'max' for relation_fusion")
if DEFAULT_ATTRIBUTE_FUSION not in {"min", "max", "multiply"}:
    raise ValueError("Unsupported attribute_aggregation")
for key in ("delta", "alpha", "contamination"):
    value = _params[key]
    if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive number")
if DEFAULT_CONTAMINATION > 1:
    raise ValueError("contamination must be at most 1")


def _solve_reconstruction(values: np.ndarray, alpha: float) -> np.ndarray:
    """Evaluate the LRM solution using its exact rank-one form."""

    vector = values[:, 0]
    denominator = alpha + float(np.dot(vector, vector))
    return np.outer(vector, vector) / denominator


def _distribution_relation(coefficients: np.ndarray) -> np.ndarray:
    relation = np.minimum(np.abs(coefficients), np.abs(coefficients).T)
    column_min = relation.min(axis=0, keepdims=True)
    column_max = relation.max(axis=0, keepdims=True)
    column_range = column_max - column_min
    normalized = np.zeros_like(relation, dtype=np.float64)
    np.divide(
        relation - column_min,
        column_range,
        out=normalized,
        where=column_range > 0,
    )
    return normalized


def _approximation_accuracy(
    full_relation: np.ndarray,
    unique_rows: np.ndarray,
    inverse: np.ndarray,
    work_memory_mb: int,
) -> np.ndarray:
    """Compute fuzzy approximation accuracy with bounded temporary arrays."""

    object_count = full_relation.shape[0]
    unique_count = unique_rows.shape[0]
    complement = 1.0 - full_relation
    budget_elements = max(1, work_memory_mb * 1024**2 // np.dtype(np.float64).itemsize)
    target_batch = min(8, unique_count)
    source_block = max(
        1,
        min(
            object_count,
            budget_elements // max(1, 4 * target_batch * object_count),
        ),
    )
    accuracy_by_unique = np.empty(unique_count, dtype=np.float64)

    for target_start in range(0, unique_count, target_batch):
        target_stop = min(target_start + target_batch, unique_count)
        targets = unique_rows[target_start:target_stop, None, :]
        lower_sum = np.zeros(target_stop - target_start, dtype=np.float64)
        upper_sum = np.zeros_like(lower_sum)

        for source_start in range(0, object_count, source_block):
            source_stop = min(source_start + source_block, object_count)
            lower_values = np.maximum(
                complement[None, source_start:source_stop, :], targets
            ).min(axis=2)
            lower_sum += lower_values.sum(axis=1)

            upper_values = np.minimum(
                full_relation[None, source_start:source_stop, :], targets
            ).max(axis=2)
            upper_sum += upper_values.sum(axis=1)

        accuracy_by_unique[target_start:target_stop] = lower_sum / (
            upper_sum + 1e-4
        )

    return accuracy_by_unique[inverse]


def dfaod_ball_scores(
    centers: np.ndarray,
    delta: float = DEFAULT_DELTA,
    fusion: str = DEFAULT_ATTRIBUTE_FUSION,
    alpha: float = DEFAULT_ALPHA,
    work_memory_mb: int = DEFAULT_WORK_MEMORY_MB,
) -> np.ndarray:
    """Calculate one DFAOD score for each granular-ball center."""

    if fusion not in {"min", "max", "multiply"}:
        raise ValueError("fusion must be one of: min, max, multiply")
    if delta <= 0 or alpha <= 0 or work_memory_mb <= 0:
        raise ValueError("delta, alpha, and work_memory_mb must be positive")

    centers = np.asarray(centers, dtype=float)
    ball_count, attribute_count = centers.shape
    epsilon = np.std(centers, axis=0, ddof=1) / delta

    relations: list[np.ndarray] = []
    for attribute in range(attribute_count):
        values = centers[:, attribute]
        distance_relation = 1.0 - np.abs(values[:, None] - values[None, :])
        distance_relation[distance_relation < epsilon[attribute]] = 0.0
        coefficients = _solve_reconstruction(values[:, None], alpha)
        reconstruction_relation = _distribution_relation(coefficients)
        fused_relation = np.maximum(
            reconstruction_relation, distance_relation
        )
        np.fill_diagonal(fused_relation, 1.0)
        relations.append(fused_relation)

    if fusion == "min":
        full_relation = relations[0].copy()
        for relation in relations[1:]:
            np.minimum(full_relation, relation, out=full_relation)
    elif fusion == "max":
        full_relation = relations[0].copy()
        for relation in relations[1:]:
            np.maximum(full_relation, relation, out=full_relation)
    else:
        full_relation = relations[0].copy()
        for relation in relations[1:]:
            np.multiply(full_relation, relation, out=full_relation)

    weighted_sum = np.zeros(ball_count, dtype=np.float64)
    for relation in relations:
        unique_rows, inverse = np.unique(relation, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        accuracy = _approximation_accuracy(
            full_relation,
            unique_rows,
            inverse,
            work_memory_mb,
        )
        weight = unique_rows.mean(axis=1, dtype=np.float64)[inverse]
        outlier_degree = 1.0 - accuracy * weight
        weighted_sum += outlier_degree * (1.0 - np.sqrt(weight))

    return weighted_sum / attribute_count
