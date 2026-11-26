"""Candidate-logit decision losses in NumPy and PyTorch.

``torch`` is imported lazily inside the PyTorch functions so this module remains
importable in lightweight evaluation environments.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _numpy_2d(values: Any, name: str) -> tuple[np.ndarray, bool]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        return array[None, :], True
    if array.ndim == 2:
        return array, False
    raise ValueError(f"{name} must have shape [K] or [B, K], got {array.shape}")


def _numpy_teacher(teacher_probs: Any, batch: int, width: int) -> np.ndarray:
    teacher = np.asarray(teacher_probs, dtype=np.float64)
    if teacher.ndim == 1:
        if teacher.shape[0] != width:
            raise ValueError("1D teacher_probs length must match the candidate count")
        teacher = np.broadcast_to(teacher[None, :], (batch, width)).copy()
    if teacher.shape != (batch, width):
        raise ValueError(
            f"teacher_probs must have shape [K] or [B, K], got {teacher.shape}; "
            f"expected {(batch, width)}"
        )
    return teacher


def _numpy_hard_index(hard_index: Any, batch: int) -> np.ndarray:
    hard = np.asarray(hard_index)
    if hard.ndim == 0:
        hard = hard.reshape(1)
    if hard.shape != (batch,):
        raise ValueError(f"hard_index must be scalar or shape [B], got {hard.shape}")
    hard = hard.astype(np.int64)
    if np.any(hard < 0):
        raise ValueError("hard_index entries must be non-negative")
    return hard


def _apply_numpy_mask(logits: np.ndarray, valid_mask: Any | None) -> np.ndarray:
    if valid_mask is None:
        return logits
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.ndim == 1:
        mask = np.broadcast_to(mask[None, :], logits.shape).copy()
    if mask.shape != logits.shape:
        raise ValueError(f"valid_mask must have shape [K] or [B, K], got {mask.shape}")
    if np.any(~mask.any(axis=1)):
        raise ValueError("each row must contain at least one valid candidate")
    return np.where(mask, logits, -1e9)


def _softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _log_softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def candidate_decision_loss_numpy(
    cand_logits: Any,
    hard_index: Any | None = None,
    teacher_probs: Any | None = None,
    alpha_kl: float = 0.5,
    lambda_brier: float = 0.25,
    valid_mask: Any | None = None,
) -> float:
    """Reference NumPy implementation of the candidate decision loss.

    Returns the mean scalar loss over the batch. ``valid_mask`` entries set to
    ``False`` are replaced with ``-1e9`` before the softmax.
    """

    if hard_index is None and teacher_probs is None:
        raise ValueError("hard_index and/or teacher_probs must be provided")
    if not 0 <= alpha_kl <= 1:
        raise ValueError("alpha_kl must be between 0 and 1")
    if lambda_brier < 0:
        raise ValueError("lambda_brier must be non-negative")

    logits, _ = _numpy_2d(cand_logits, "cand_logits")
    logits = _apply_numpy_mask(logits, valid_mask)
    batch, width = logits.shape
    probs = _softmax_numpy(logits)
    log_probs = _log_softmax_numpy(logits)

    teacher = None
    if teacher_probs is not None:
        teacher = _numpy_teacher(teacher_probs, batch, width)

    hard = None
    if hard_index is not None:
        hard = _numpy_hard_index(hard_index, batch)
        if np.any(hard >= width):
            raise ValueError("hard_index entries must be smaller than the candidate count")

    losses = np.zeros(batch, dtype=np.float64)
    if teacher is not None and hard is not None:
        positive = teacher > 0
        safe_log_teacher = np.where(positive, np.log(np.maximum(teacher, 1e-300)), 0.0)
        safe_log_probs = np.where(positive, log_probs, 0.0)
        kl = np.sum(teacher * (safe_log_teacher - safe_log_probs), axis=1)
        ce = -log_probs[np.arange(batch), hard]
        losses += alpha_kl * kl + (1.0 - alpha_kl) * ce
    elif teacher is not None:
        positive = teacher > 0
        safe_log_teacher = np.where(positive, np.log(np.maximum(teacher, 1e-300)), 0.0)
        safe_log_probs = np.where(positive, log_probs, 0.0)
        losses += np.sum(teacher * (safe_log_teacher - safe_log_probs), axis=1)
    else:
        assert hard is not None
        losses += -log_probs[np.arange(batch), hard]

    if teacher is not None:
        target = teacher
    else:
        assert hard is not None
        target = np.zeros_like(probs)
        target[np.arange(batch), hard] = 1.0
    brier = np.sum((probs - target) ** 2, axis=1)
    losses += lambda_brier * brier
    return float(losses.mean())


def _torch_module() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required for torch loss functions") from exc
    return torch


def _torch_2d(torch: Any, values: Any, name: str) -> tuple[Any, bool]:
    if torch.is_tensor(values):
        tensor = values if values.is_floating_point() else values.float()
    else:
        tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim == 1:
        return tensor.unsqueeze(0), True
    if tensor.ndim == 2:
        return tensor, False
    raise ValueError(f"{name} must have shape [K] or [B, K], got {tuple(tensor.shape)}")


def candidate_decision_loss_torch(
    cand_logits: Any,
    hard_index: Any | None = None,
    teacher_probs: Any | None = None,
    alpha_kl: float = 0.5,
    lambda_brier: float = 0.25,
    valid_mask: Any | None = None,
) -> Any:
    """PyTorch candidate decision loss.

    The returned scalar differentiates into ``cand_logits``. Padded positions
    can be suppressed with boolean ``valid_mask``; masked logits are set to
    ``-1e9`` before the softmax.
    """

    torch = _torch_module()
    if hard_index is None and teacher_probs is None:
        raise ValueError("hard_index and/or teacher_probs must be provided")
    if not 0 <= alpha_kl <= 1:
        raise ValueError("alpha_kl must be between 0 and 1")
    if lambda_brier < 0:
        raise ValueError("lambda_brier must be non-negative")

    logits, _ = _torch_2d(torch, cand_logits, "cand_logits")
    batch, width = logits.shape

    if valid_mask is not None:
        mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=logits.device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0).expand(batch, width)
        if tuple(mask.shape) != (batch, width):
            raise ValueError(f"valid_mask must have shape [K] or [B, K], got {tuple(mask.shape)}")
        if torch.any(~mask.any(dim=1)):
            raise ValueError("each row must contain at least one valid candidate")
        logits = logits.masked_fill(~mask, -1e9)

    log_probs = torch.log_softmax(logits, dim=1)
    probs = torch.softmax(logits, dim=1)

    teacher = None
    if teacher_probs is not None:
        if torch.is_tensor(teacher_probs):
            teacher = teacher_probs.to(device=logits.device, dtype=logits.dtype)
        else:
            teacher = torch.as_tensor(teacher_probs, dtype=logits.dtype, device=logits.device)
        if teacher.ndim == 1:
            if teacher.shape[0] != width:
                raise ValueError("1D teacher_probs length must match the candidate count")
            teacher = teacher.unsqueeze(0).expand(batch, width)
        if tuple(teacher.shape) != (batch, width):
            raise ValueError(
                f"teacher_probs must have shape [K] or [B, K], got {tuple(teacher.shape)}"
            )

    hard = None
    if hard_index is not None:
        hard = torch.as_tensor(hard_index, dtype=torch.long, device=logits.device)
        if hard.ndim == 0:
            hard = hard.reshape(1)
        if tuple(hard.shape) != (batch,):
            raise ValueError(f"hard_index must be scalar or shape [B], got {tuple(hard.shape)}")
        if torch.any((hard < 0) | (hard >= width)):
            raise ValueError("hard_index entries must be valid candidate indices")

    losses = torch.zeros(batch, dtype=logits.dtype, device=logits.device)
    if teacher is not None:
        positive = teacher > 0
        safe_log_teacher = torch.where(
            positive, torch.log(torch.clamp(teacher, min=1e-45)), torch.zeros_like(teacher)
        )
        safe_log_probs = torch.where(positive, log_probs, torch.zeros_like(log_probs))
        kl = torch.sum(teacher * (safe_log_teacher - safe_log_probs), dim=1)

    if teacher is not None and hard is not None:
        ce = -log_probs.gather(1, hard.unsqueeze(1)).squeeze(1)
        losses = losses + alpha_kl * kl + (1.0 - alpha_kl) * ce
    elif teacher is not None:
        losses = losses + kl
    else:
        assert hard is not None
        losses = losses - log_probs.gather(1, hard.unsqueeze(1)).squeeze(1)

    if teacher is not None:
        target = teacher
    else:
        assert hard is not None
        target = torch.zeros_like(probs)
        target.scatter_(1, hard.unsqueeze(1), 1.0)
    brier = torch.sum((probs - target) ** 2, dim=1)
    losses = losses + lambda_brier * brier
    return losses.mean()


def _validate_permutation_numpy(perm_indices: Any, width: int) -> np.ndarray:
    permutation = np.asarray(perm_indices, dtype=np.int64).reshape(-1)
    if permutation.shape != (width,) or set(permutation.tolist()) != set(range(width)):
        raise ValueError("perm_indices must be a permutation of range(K)")
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(width, dtype=np.int64)
    return inverse


def order_consistency_kl_numpy(
    logits_orig: Any,
    logits_perm: Any,
    perm_indices: Any,
) -> float:
    """Symmetric KL between original and permutation-aligned distributions.

    ``perm_indices`` follows the convention produced by
    ``permute_choice_sample``: ``permuted_options[j] = original_options[perm_indices[j]]``.
    """

    orig, _ = _numpy_2d(logits_orig, "logits_orig")
    permuted, _ = _numpy_2d(logits_perm, "logits_perm")
    if orig.shape != permuted.shape:
        raise ValueError("logits_orig and logits_perm must have the same shape")
    inverse = _validate_permutation_numpy(perm_indices, orig.shape[1])
    aligned = permuted[:, inverse]

    log_p = _log_softmax_numpy(orig)
    log_q = _log_softmax_numpy(aligned)
    p = np.exp(log_p)
    q = np.exp(log_q)
    positive_p = p > 0
    positive_q = q > 0
    kl_pq = np.sum(
        p * (np.where(positive_p, log_p, 0.0) - np.where(positive_p, log_q, 0.0)), axis=1
    )
    kl_qp = np.sum(
        q * (np.where(positive_q, log_q, 0.0) - np.where(positive_q, log_p, 0.0)), axis=1
    )
    return float((0.5 * (kl_pq + kl_qp)).mean())


def order_consistency_kl_torch(
    logits_orig: Any,
    logits_perm: Any,
    perm_indices: Any,
) -> Any:
    """Torch symmetric KL order-consistency loss.

    ``perm_indices`` uses the same convention as ``permute_choice_sample``:
    entry ``j`` is the original option index at permuted position ``j``.
    """

    torch = _torch_module()
    orig, _ = _torch_2d(torch, logits_orig, "logits_orig")
    permuted, _ = _torch_2d(torch, logits_perm, "logits_perm")
    if tuple(orig.shape) != tuple(permuted.shape):
        raise ValueError("logits_orig and logits_perm must have the same shape")

    width = orig.shape[1]
    permutation = torch.as_tensor(perm_indices, dtype=torch.long, device=orig.device).reshape(-1)
    if permutation.shape[0] != width or set(permutation.tolist()) != set(range(width)):
        raise ValueError("perm_indices must be a permutation of range(K)")
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(width, dtype=torch.long, device=orig.device)
    aligned = permuted.index_select(1, inverse)

    log_p = torch.log_softmax(orig, dim=1)
    log_q = torch.log_softmax(aligned, dim=1)
    p = torch.exp(log_p)
    q = torch.exp(log_q)
    positive_p = p > 0
    positive_q = q > 0
    kl_pq = torch.sum(
        p
        * (
            torch.where(positive_p, log_p, torch.zeros_like(log_p))
            - torch.where(positive_p, log_q, torch.zeros_like(log_q))
        ),
        dim=1,
    )
    kl_qp = torch.sum(
        q
        * (
            torch.where(positive_q, log_q, torch.zeros_like(log_q))
            - torch.where(positive_q, log_p, torch.zeros_like(log_p))
        ),
        dim=1,
    )
    return (0.5 * (kl_pq + kl_qp)).mean()


candidate_decision_loss = candidate_decision_loss_numpy
order_consistency_kl = order_consistency_kl_numpy
