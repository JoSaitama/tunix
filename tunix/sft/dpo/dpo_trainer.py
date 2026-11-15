# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DPO trainer."""

from __future__ import annotations

import csv
import dataclasses
import os
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from absl import logging
import flax
from flax import nnx
import jax
from jax.interpreters import pxla
import jax.numpy as jnp
import numpy as np
import optax
# TODO(abheesht): We should move TokenizerAdapter outside `generate`.
from tunix.generate import tokenizer_adapter
from tunix.rl import common
from tunix.sft import peft_trainer
from tunix.sft import profiler
from tunix.sft import progress_bar
from tunix.sft import sharding_utils
from tunix.sft import utils as sft_utils
from typing_extensions import override


@flax.struct.dataclass(frozen=True)
class DataInput:
  """Training data input for DPO.

  This can be used when inputs are raw strings. Tokenization, padding and
  preprocessing is taken care of by `DPOTrainer`.

  Attributes:
    prompts: A list of prompts.
    chosen_responses: A list of chosen responses.
    rejected_responses: A list of rejected responses.
  """

  prompts: list[str]
  chosen_responses: list[str]
  rejected_responses: list[str]


@flax.struct.dataclass(frozen=True)
class TrainingInput:
  """Tokenized training input for DPO.

  This can be used when inputs are already tokenized, padded and preprocessed.

  Attributes:
    prompt_ids: Prompt IDs. Should be left-padded.
    prompt_mask: Prompt mask. Should be left-padded.
    chosen_ids: Chosen response IDs. Should be right-padded.
    chosen_mask: Chosen response mask. Should be right-padded.
    rejected_ids: Rejected response IDs. Should be right-padded.
    rejected_mask: Rejected response mask. Should be right-padded.
  """

  # Prompt IDs should be left padded.
  prompt_ids: jax.Array | np.ndarray
  prompt_mask: jax.Array | np.ndarray
  # Chosen IDs should be right padded.
  chosen_ids: jax.Array | np.ndarray
  chosen_mask: jax.Array | np.ndarray
  # Rejected IDs should be right padded.
  rejected_ids: jax.Array | np.ndarray
  rejected_mask: jax.Array | np.ndarray


@flax.struct.dataclass(frozen=True)
class TrainExample:
  input_ids: jax.Array  # Concatenated [prompt_ids, completion_ids]
  positions: jax.Array
  attention_mask: jax.Array
  ref_chosen_logps: jax.Array | None
  ref_rejected_logps: jax.Array | None
  completion_mask: jax.Array
  logits_to_keep: int = flax.struct.field(pytree_node=False)


@dataclasses.dataclass(slots=True, kw_only=True)
class DPOTrainingConfig(peft_trainer.TrainingConfig):
  """DPO/ORPO Training Config."""

  algorithm: str = "dpo"  # "dpo" or "orpo"
  beta: float = (
      0.1  # 𝛽 for KL penalty (DPO only) https://arxiv.org/pdf/2305.18290
  )
  lambda_orpo: float = 0.1  # Weight for preference loss (ORPO only)
  label_smoothing: float = 0.0

  # Should be specified only if your input has strings instead of tokenized IDs.
  max_prompt_length: int | None = None
  max_response_length: int | None = None
  use_dynamic_batch_curation: bool = False
  curation_variant: str = "outlier_l2"
  curation_threshold: float = 3.0
  curation_keep_ratio: float = 1.0
  curation_seed: int = 0
  self_influence_dot_threshold: float = 0.0
  max_flip_percent: float = 10.0
  flip_frequency: int = 0
  late_flip_ratio: float = 0.0
  late_flip_start_step: int | None = None
  late_flip_seed: int = 123

  def __post_init__(self) -> None:
    self.curation_variant = _normalize_curation_variant(self.curation_variant)
    if not 0.0 <= self.curation_keep_ratio <= 1.0:
      raise ValueError(
          "curation_keep_ratio must be between 0.0 and 1.0 inclusive. "
          f"Received: {self.curation_keep_ratio!r}"
      )
    if not 0.0 <= self.max_flip_percent <= 100.0:
      raise ValueError("max_flip_percent must be between 0 and 100.")
    if type(self.flip_frequency) is not int or self.flip_frequency < 0:
      raise ValueError("flip_frequency must be a nonnegative integer.")


@nnx.jit(static_argnums=(4,))
def compute_logps(
    model,
    input_ids,
    positions,
    attention_mask,
    logits_to_keep,
    completion_mask,
):
  """Computes the log probabilities for chosen and rejected tokens."""
  token_logps = common.get_per_token_logps(
      model,
      input_tokens=input_ids,
      positions=positions,
      attn_mask=attention_mask,
      logits_to_keep=logits_to_keep,
  )
  token_logps = (token_logps * completion_mask).sum(axis=-1)

  batch_size = token_logps.shape[0]
  chosen_logps = token_logps[: batch_size // 2]
  rejected_logps = token_logps[batch_size // 2 :]
  return chosen_logps, rejected_logps


def _stack_preference_pairs(train_example: TrainExample) -> TrainExample:
  """Regroups concatenated chosen/rejected rows into per-example pairs."""
  batch_size = train_example.input_ids.shape[0] // 2

  def stack_pairs(value):
    if value is None:
      return None
    return jnp.stack([value[:batch_size], value[batch_size:]], axis=1)

  return TrainExample(
      input_ids=stack_pairs(train_example.input_ids),
      positions=stack_pairs(train_example.positions),
      attention_mask=stack_pairs(train_example.attention_mask),
      ref_chosen_logps=train_example.ref_chosen_logps,
      ref_rejected_logps=train_example.ref_rejected_logps,
      completion_mask=stack_pairs(train_example.completion_mask),
      logits_to_keep=train_example.logits_to_keep,
  )


def dpo_loss_fn_per_sample(
    model: nnx.Module,
    train_example: TrainExample,
    algorithm: str = "dpo",
    beta: float = 0.1,
    lambda_orpo: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """Returns unreduced per-sample DPO/ORPO losses and aux metrics."""
  chosen_logps, rejected_logps = compute_logps(
      model,
      train_example.input_ids,
      train_example.positions,
      train_example.attention_mask,
      train_example.logits_to_keep,
      train_example.completion_mask,
  )

  if algorithm == "orpo":
    batch_size = train_example.completion_mask.shape[0] // 2
    chosen_mask = train_example.completion_mask[:batch_size]
    chosen_lengths = jnp.maximum(chosen_mask.sum(axis=-1), 1.0)
    sft_loss = -chosen_logps / chosen_lengths
    log_odds = (chosen_logps - rejected_logps) - (
        jnp.log1p(-jnp.exp(chosen_logps)) - jnp.log1p(-jnp.exp(rejected_logps))
    )
    or_loss = -(
        jax.nn.log_sigmoid(log_odds) * (1 - label_smoothing)
        + jax.nn.log_sigmoid(-log_odds) * label_smoothing
    )
    total_loss = sft_loss + lambda_orpo * or_loss
    chosen_rewards = lambda_orpo * chosen_logps
    rejected_rewards = lambda_orpo * rejected_logps
    odds_ratio = jnp.exp(log_odds)

    return total_loss, {
        "rewards/chosen": chosen_rewards,
        "rewards/rejected": rejected_rewards,
        "rewards/margin": chosen_rewards - rejected_rewards,
        "rewards/accuracy": (chosen_rewards > rejected_rewards).astype(
            jnp.float32
        ),
        "log_probs/chosen": chosen_logps,
        "log_probs/rejected": rejected_logps,
        "odds_ratio": odds_ratio,
        "sft_loss": sft_loss,
        "or_loss": or_loss,
    }

  chosen_log_ratio = chosen_logps
  if train_example.ref_chosen_logps is not None:
    chosen_log_ratio = chosen_log_ratio - train_example.ref_chosen_logps
  rejected_log_ratio = rejected_logps
  if train_example.ref_rejected_logps is not None:
    rejected_log_ratio = rejected_log_ratio - train_example.ref_rejected_logps
  delta = chosen_log_ratio - rejected_log_ratio
  losses = -(
      jax.nn.log_sigmoid(beta * delta) * (1 - label_smoothing)
      + jax.nn.log_sigmoid(-beta * delta) * label_smoothing
  )

  chosen_rewards = beta * chosen_log_ratio
  rejected_rewards = beta * rejected_log_ratio
  return losses, {
      "rewards/chosen": chosen_rewards,
      "rewards/rejected": rejected_rewards,
      "rewards/margin": chosen_rewards - rejected_rewards,
      "rewards/accuracy": (chosen_rewards > rejected_rewards).astype(
          jnp.float32
      ),
      "log_probs/chosen": chosen_logps,
      "log_probs/rejected": rejected_logps,
  }


def _masked_mean(values: jax.Array, weights: jax.Array) -> jax.Array:
  """Computes the mean of batched values using 1-D sample weights."""
  broadcast_weights = weights.reshape(
      (weights.shape[0],) + (1,) * (values.ndim - 1)
  )
  return jnp.sum(values * broadcast_weights, axis=0) / jnp.maximum(
      weights.sum(), 1.0
  )


def _normalize_curation_variant(variant: str) -> str:
  """Normalizes user-facing DBC variant names to canonical DPO values."""
  normalized_variant = variant.strip().lower().replace("-", "_")
  alias_map = {
      "outlier_l2": "outlier_l2",
      "random_pair_filtering": "random_pair_filtering",
      "reward_based_filtering": "reward_based_filtering",
      "self_inf_batch": "self_inf_batch",
      "self_inf_filter": "self_inf_filter",
      "self_inf_flip": "self_inf_flip",
      "self_inf_flip10": "self_inf_flip10",
      "random_flip": "random_flip",
      "reward_flip": "reward_flip",
      "self_influence_batch": "self_inf_batch",
      "self_inf_norm": "self_inf_norm_batch",
      "self_inf_norm_batch": "self_inf_norm_batch",
      "self_influence_norm": "self_inf_norm_batch",
      "self_influence_norm_batch": "self_inf_norm_batch",
      "self_dtv_norm": "self_inf_norm_batch",
      "dtv_norm": "self_inf_norm_batch",
      "self_inf_loo": "self_inf_loo_batch",
      "self_inf_re_loo": "self_inf_re_loo_batch",
      "self_inf_re_loo_batch": "self_inf_re_loo_batch",
      "self_inf_reliable_loo": "self_inf_re_loo_batch",
      "self_inf_reliable_loo_batch": "self_inf_re_loo_batch",
      "self_dtv_re_loo": "self_inf_re_loo_batch",
      "dtv_re_loo": "self_inf_re_loo_batch",
      "self_inf_lambda": "self_inf_lambda_batch",
      "self_inf_lambda_batch": "self_inf_lambda_batch",
      "self_influence_lambda": "self_inf_lambda_batch",
      "self_influence_lambda_batch": "self_inf_lambda_batch",
      "self_dtv_lambda": "self_inf_lambda_batch",
      "dtv_lambda": "self_inf_lambda_batch",
      "self_inf_loo_batch": "self_inf_loo_batch",
      "self_influence_loo": "self_inf_loo_batch",
      "self_influence_loo_batch": "self_inf_loo_batch",
      "self_inf_loo_cos": "self_inf_loo_cos_batch",
      "self_inf_loo_cos_batch": "self_inf_loo_cos_batch",
      "self_influence_loo_cos": "self_inf_loo_cos_batch",
      "self_influence_loo_cos_batch": "self_inf_loo_cos_batch",
  }
  if normalized_variant not in alias_map:
    raise ValueError(
        "curation_variant must be one of "
        "'outlier_l2', 'outlier-l2', 'random_pair_filtering', "
        "'random-pair-filtering', 'reward_based_filtering', "
        "'reward-based-filtering', 'self_inf_batch', 'self-inf-batch', "
        "'self_inf_norm', 'self-inf-norm', 'dtv_norm', "
        "'self_inf_loo', 'self-inf-loo', 'self_inf_loo_cos', "
        "'self-inf-loo-cos', 'self_inf_filter', 'self_inf_flip', 'self_inf_flip10', "
        "'random_flip', 'reward_flip', "
        "or 'self_influence_batch'. "
        f"Received: {variant!r}"
    )
  return alias_map[normalized_variant]


def _finite_mean_and_std(values: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Returns a finite mask together with finite-only mean/std statistics."""
  finite_mask = jnp.isfinite(values)
  finite_weights = finite_mask.astype(jnp.float32)
  safe_values = jnp.where(finite_mask, values, 0.0)
  finite_count = jnp.maximum(finite_weights.sum(), 1.0)
  mean_value = safe_values.sum() / finite_count
  centered_values = jnp.where(finite_mask, values - mean_value, 0.0)
  std_value = jnp.sqrt(jnp.sum(centered_values**2) / finite_count)
  return finite_mask, mean_value, std_value


def _fallback_keep_mask(finite_mask: jax.Array) -> jax.Array:
  """Returns a non-empty keep mask, preferring finite samples."""
  return jnp.where(
      jnp.any(finite_mask),
      finite_mask,
      jnp.ones_like(finite_mask, dtype=bool),
  )


def _requested_keep_count(valid_mask: jax.Array, keep_ratio: float) -> jax.Array:
  """Returns the requested keep count for a finite candidate set."""
  valid_count = valid_mask.astype(jnp.int32).sum()
  requested_count = jnp.asarray(
      jnp.rint(valid_mask.shape[0] * keep_ratio), dtype=jnp.int32
  )
  requested_count = jnp.minimum(requested_count, valid_count)
  return jnp.where(
      valid_count > 0, jnp.maximum(requested_count, 1), requested_count
  )


def _top_k_keep_mask(
    scores: jax.Array, valid_mask: jax.Array, keep_count: jax.Array
) -> jax.Array:
  """Returns a boolean mask for the top-k highest valid scores."""
  masked_scores = jnp.where(valid_mask, scores, -jnp.inf)
  sorted_indices = jnp.argsort(masked_scores)
  ranks = jnp.argsort(sorted_indices)
  threshold_rank = scores.shape[0] - keep_count
  return valid_mask & (ranks >= threshold_rank)


def _top_k_score_cutoff(
    scores: jax.Array, valid_mask: jax.Array, keep_count: jax.Array
) -> jax.Array:
  """Returns the smallest score that still survives the top-k filter."""
  masked_scores = jnp.where(valid_mask, scores, -jnp.inf)
  sorted_scores = jnp.sort(masked_scores)
  cutoff_index = jnp.clip(
      scores.shape[0] - jnp.maximum(keep_count, 1),
      0,
      scores.shape[0] - 1,
  )
  cutoff = sorted_scores[cutoff_index]
  return jnp.where(keep_count > 0, cutoff, jnp.array(jnp.nan))


def _dbc_common_aux(
    *,
    keep_weights: jax.Array,
    total_samples: jax.Array,
    grad_norm_mean: jax.Array,
    grad_norm_std: jax.Array,
) -> dict[str, jax.Array]:
  kept_samples = keep_weights.sum()
  filtered_samples = total_samples - kept_samples
  return {
      "dbc/num_samples_total": total_samples,
      "dbc/num_samples_kept": kept_samples,
      "dbc/num_samples_filtered": filtered_samples,
      "dbc/keep_ratio": kept_samples / jnp.maximum(total_samples, 1.0),
      "dbc/grad_norm_mean": grad_norm_mean,
      "dbc/grad_norm_std": grad_norm_std,
  }


def _finalize_curated_step(
    *,
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    per_sample_grad_norms: jax.Array,
    keep_mask: jax.Array,
    grad_norm_mean: jax.Array,
    grad_norm_std: jax.Array,
    extra_aux: dict[str, jax.Array] | None = None,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Averages gradients and metrics after a curation mask is chosen."""
  keep_weights = keep_mask.astype(jnp.float32)
  final_grads = jax.tree.map(
      lambda grad: _masked_mean(grad, keep_weights), per_sample_grads
  )
  final_loss = _masked_mean(per_sample_losses, keep_weights)
  final_aux = jax.tree.map(
      lambda value: _masked_mean(value, keep_weights), per_sample_aux
  )
  final_aux = dict(final_aux)
  total_samples = jnp.array(per_sample_grad_norms.shape[0], dtype=jnp.float32)
  final_aux.update(
      _dbc_common_aux(
          keep_weights=keep_weights,
          total_samples=total_samples,
          grad_norm_mean=grad_norm_mean,
          grad_norm_std=grad_norm_std,
      )
  )
  if extra_aux:
    final_aux.update(extra_aux)
  return final_grads, final_loss, final_aux


def aggregate_curated_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    per_sample_grad_norms: jax.Array,
    curation_threshold: float,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Applies outlier filtering over a full accumulation window."""
  finite_mask, mean_norm, std_norm = _finite_mean_and_std(per_sample_grad_norms)
  cutoff = mean_norm + curation_threshold * std_norm
  keep_mask = finite_mask & (per_sample_grad_norms <= cutoff)
  fallback_mask = _fallback_keep_mask(finite_mask)
  keep_mask = jnp.where(jnp.any(keep_mask), keep_mask, fallback_mask)

  # Optional plot diagnostics for the main DTV mechanism figure.
  # These values are raw-scale decompositions for interpretability:
  #   DTV_raw = ||g_j||^2 + g_j^T sum_{i!=j} g_i
  #   LOO_raw = g_j^T sum_{i!=j} g_i
  # The training score itself remains unchanged.
  dtv_plot_diag_aux = {}
  if (
      str(os.environ.get("DPO_DTV_PLOT_DIAG", "")).lower()
      in ("1", "true", "yes", "y", "on")
      and score_mode in ("full", "loo")
  ):
    leaves = jax.tree_util.tree_leaves(per_sample_grads)
    batch_size = leaves[0].shape[0]
    self_sq_norm = _tree_dot_per_sample(per_sample_grads, per_sample_grads)
    if score_mode == "full":
      batch_scale = jnp.asarray(batch_size, dtype=self_inf_scores.dtype)
      dtv_raw_score = self_inf_scores * batch_scale
      cross_raw_score = dtv_raw_score - self_sq_norm
    else:
      denom = jnp.asarray(max(batch_size - 1, 1), dtype=self_inf_scores.dtype)
      cross_raw_score = self_inf_scores * denom
      dtv_raw_score = self_sq_norm + cross_raw_score

    dtv_plot_diag_aux = {
        "dbc/dtv_diag_dtv_score": dtv_raw_score,
        "dbc/dtv_diag_self_term": self_sq_norm,
        "dbc/dtv_diag_cross_term": cross_raw_score,
        "dbc/dtv_diag_loo_score": cross_raw_score,
    }

  return _finalize_curated_step(
      per_sample_grads=per_sample_grads,
      per_sample_losses=per_sample_losses,
      per_sample_aux=per_sample_aux,
      per_sample_grad_norms=per_sample_grad_norms,
      keep_mask=keep_mask,
      grad_norm_mean=mean_norm,
      grad_norm_std=std_norm,
      extra_aux={
          "dbc/grad_norm_cutoff": cutoff,
      },
  )


def aggregate_random_curated_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    per_sample_grad_norms: jax.Array,
    curation_keep_ratio: float,
    curation_seed: int | jax.Array,
    window_seed: int | jax.Array,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Randomly keeps a fixed fraction of pairs over a full accumulation window."""
  finite_mask, mean_norm, std_norm = _finite_mean_and_std(per_sample_grad_norms)
  keep_count = _requested_keep_count(finite_mask, curation_keep_ratio)
  base_key = jax.random.PRNGKey(jnp.asarray(curation_seed, dtype=jnp.uint32))
  key = jax.random.fold_in(base_key, jnp.asarray(window_seed, dtype=jnp.uint32))
  random_scores = jax.random.uniform(key, shape=per_sample_grad_norms.shape)
  keep_mask = _top_k_keep_mask(random_scores, finite_mask, keep_count)
  fallback_mask = _fallback_keep_mask(finite_mask)
  keep_mask = jnp.where(jnp.any(keep_mask), keep_mask, fallback_mask)
  return _finalize_curated_step(
      per_sample_grads=per_sample_grads,
      per_sample_losses=per_sample_losses,
      per_sample_aux=per_sample_aux,
      per_sample_grad_norms=per_sample_grad_norms,
      keep_mask=keep_mask,
      grad_norm_mean=mean_norm,
      grad_norm_std=std_norm,
      extra_aux={
          "dbc/random_keep_ratio_target": jnp.array(
              curation_keep_ratio, dtype=jnp.float32
          )
      },
  )


def aggregate_reward_margin_curated_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    per_sample_grad_norms: jax.Array,
    curation_keep_ratio: float,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Keeps the top reward-margin preference pairs over a full window."""
  grad_norm_finite_mask, grad_norm_mean, grad_norm_std = _finite_mean_and_std(
      per_sample_grad_norms
  )
  reward_margins = per_sample_aux["rewards/margin"]
  reward_finite_mask, reward_mean, reward_std = _finite_mean_and_std(
      reward_margins
  )
  finite_mask = grad_norm_finite_mask & reward_finite_mask
  keep_count = _requested_keep_count(finite_mask, curation_keep_ratio)
  keep_mask = _top_k_keep_mask(reward_margins, finite_mask, keep_count)
  fallback_mask = _fallback_keep_mask(finite_mask)
  keep_mask = jnp.where(jnp.any(keep_mask), keep_mask, fallback_mask)
  reward_cutoff = _top_k_score_cutoff(reward_margins, finite_mask, keep_count)
  return _finalize_curated_step(
      per_sample_grads=per_sample_grads,
      per_sample_losses=per_sample_losses,
      per_sample_aux=per_sample_aux,
      per_sample_grad_norms=per_sample_grad_norms,
      keep_mask=keep_mask,
      grad_norm_mean=grad_norm_mean,
      grad_norm_std=grad_norm_std,
      extra_aux={
          "dbc/reward_margin_mean": reward_mean,
          "dbc/reward_margin_std": reward_std,
          "dbc/reward_margin_cutoff": reward_cutoff,
          # DTV diagnostics: vector fields are removed before normal metric logging.
          "dbc/filter_scores": reward_margins,
          "dbc/filter_keep_mask": keep_mask.astype(jnp.float32),
          "dbc/filter_finite_mask": finite_mask.astype(jnp.float32),
          "dbc/filter_method_code": jnp.array(2.0, dtype=jnp.float32),
      },
  )


def _tree_dot_per_sample(left_tree: Any, right_tree: Any) -> jax.Array:
  """Computes per-sample tree dot product.

  right_tree can either have the same batch dimension as left_tree, or no
  batch dimension and broadcast against left_tree.
  """

  def leaf_score(left, right):
    reduce_axes = tuple(range(1, left.ndim))
    return jnp.sum(left * right, axis=reduce_axes)

  scores = jax.tree.map(leaf_score, left_tree, right_tree)
  return jax.tree_util.tree_reduce(lambda left, right: left + right, scores)


def _self_influence_full_batch_scores(per_sample_grads: Any) -> jax.Array:
  """Original DTV score: g_j dot mean(all gradients)."""
  mean_grads = jax.tree.map(lambda grad: jnp.mean(grad, axis=0), per_sample_grads)
  return _tree_dot_per_sample(per_sample_grads, mean_grads)


def _self_influence_loo_batch_scores(per_sample_grads: Any) -> jax.Array:
  """LOO-DTV score: g_j dot mean(other gradients).

  This removes the positive self-term from the original DTV score:
    g_j^T mean(all gradients)
    = ||g_j||^2 / B + g_j^T sum_{i != j}(g_i) / B.
  """
  leaves = jax.tree_util.tree_leaves(per_sample_grads)
  batch_size = leaves[0].shape[0]
  if batch_size <= 1:
    return jnp.zeros((batch_size,), dtype=leaves[0].dtype)

  sum_grads = jax.tree.map(lambda grad: jnp.sum(grad, axis=0), per_sample_grads)
  denom = jnp.asarray(batch_size - 1, dtype=leaves[0].dtype)

  other_mean_grads = jax.tree.map(
      lambda grad, total: (total - grad) / denom,
      per_sample_grads,
      sum_grads,
  )
  return _tree_dot_per_sample(per_sample_grads, other_mean_grads)


def _normalize_per_sample_grads(
    per_sample_grads: Any,
    eps: float = 1e-12,
) -> Any:
  """Normalizes each per-sample gradient tree to unit global norm."""
  grad_norms = jax.vmap(optax.global_norm)(per_sample_grads)
  grad_norms = jnp.maximum(grad_norms, jnp.asarray(eps, dtype=grad_norms.dtype))

  def normalize_leaf(grad):
    reshape = (grad.shape[0],) + (1,) * (grad.ndim - 1)
    return grad / grad_norms.reshape(reshape)

  return jax.tree.map(normalize_leaf, per_sample_grads)




def _self_influence_re_loo_batch_scores(
    per_sample_grads: Any, eps: float = 1e-12
) -> jax.Array:
  """Reliability-aware LOO-DTV score.

  Let:
    G_{-j} = sum_{i != j} g_i
    rho_{-j} = ||G_{-j}|| / (sum_{i != j} ||g_i|| + eps)

  We compute:
    score_j = g_j^T mean(G_{-j})
              + (1 - rho_{-j}) * ||g_j||^2 / (B - 1)

  When rho_{-j} is high, the leave-one-out majority direction is reliable,
  so the score is close to LOO-DTV. When rho_{-j} is low, the reference
  direction is weak, so the score keeps part of the self-term to avoid
  over-filtering clean but diverse samples.

  If rho_{-j}=0, the score is sign-equivalent to original DTV:
    (g_j^T G_{-j} + ||g_j||^2) / (B - 1).
  """
  leaves = jax.tree_util.tree_leaves(per_sample_grads)
  batch_size = leaves[0].shape[0]
  if batch_size <= 1:
    return jnp.zeros((batch_size,), dtype=leaves[0].dtype)

  denom = jnp.asarray(batch_size - 1, dtype=leaves[0].dtype)
  eps = jnp.asarray(eps, dtype=leaves[0].dtype)

  # G = sum_i g_i
  sum_grads = jax.tree.map(lambda grad: jnp.sum(grad, axis=0), per_sample_grads)

  # G_{-j} = G - g_j
  other_sum_grads = jax.tree.map(
      lambda grad, total: total[None, ...] - grad,
      per_sample_grads,
      sum_grads,
  )

  # mean(G_{-j}) = G_{-j} / (B - 1)
  other_mean_grads = jax.tree.map(
      lambda grad: grad / denom,
      other_sum_grads,
  )

  # g_j^T mean(G_{-j})
  loo_score = _tree_dot_per_sample(per_sample_grads, other_mean_grads)

  # ||g_j||^2
  self_sq_norm = _tree_dot_per_sample(per_sample_grads, per_sample_grads)

  # ||G_{-j}||^2
  other_sum_sq_norm = _tree_dot_per_sample(other_sum_grads, other_sum_grads)

  # sum_{i != j} ||g_i||
  per_sample_norm = jnp.sqrt(jnp.maximum(self_sq_norm, 0.0))
  other_individual_norm_sum = jnp.maximum(
      jnp.sum(per_sample_norm) - per_sample_norm,
      eps,
  )

  # rho_{-j} = ||G_{-j}|| / sum_{i != j} ||g_i||
  rho_loo = (
      jnp.sqrt(jnp.maximum(other_sum_sq_norm, 0.0))
      / other_individual_norm_sum
  )
  rho_loo = jnp.clip(rho_loo, 0.0, 1.0)

  # Match LOO's mean scaling.
  self_term = self_sq_norm / denom
  return loo_score + (1.0 - rho_loo) * self_term



def _self_influence_lambda_batch_scores(
    per_sample_grads: Any,
    lambda_self: float | None = None,
) -> jax.Array:
  """Self-Inf-lambda scores.

  The raw score is:
    S_j(lambda) = g_j^T G_{-j} + lambda * ||g_j||^2

  The implementation uses the mean-scaled equivalent:
    S_j(lambda) = g_j^T mean(G_{-j}) + lambda * ||g_j||^2 / (B - 1)

  Special cases:
    lambda = 0.0 -> DTV-LOO
    lambda = 0.5 -> first-principle half self-norm criterion
    lambda = 1.0 -> sign-equivalent to original DTV

  This function is vectorized over the batch. It does not use a
  sample-level Python loop and keeps the same O(BP) asymptotic cost as
  LOO-DTV, with one extra per-sample squared-norm reduction.
  """
  leaves = jax.tree_util.tree_leaves(per_sample_grads)
  batch_size = leaves[0].shape[0]
  if batch_size <= 1:
    return jnp.zeros((batch_size,), dtype=leaves[0].dtype)

  if lambda_self is None:
    lambda_self = float(os.environ.get("DPO_SELF_INF_LAMBDA", "0.5"))

  denom = jnp.asarray(batch_size - 1, dtype=leaves[0].dtype)
  loo_score = _self_influence_loo_batch_scores(per_sample_grads)
  self_sq_norm = _tree_dot_per_sample(per_sample_grads, per_sample_grads)
  lambda_value = jnp.asarray(lambda_self, dtype=loo_score.dtype)
  return loo_score + lambda_value * self_sq_norm / denom


def _self_influence_batch_scores(
    per_sample_grads: Any,
    score_mode: str = "full",
) -> jax.Array:
  """Computes DTV-style scores.

  Modes:
    full: original self_inf / DTV score, g_j dot mean(all gradients).
    norm: normalized DTV score, u_j dot mean(all normalized gradients).
    loo: leave-one-out raw dot score, g_j dot mean(other gradients).
    loo_cos: leave-one-out directional score after per-sample normalization.
  """
  if score_mode == "full":
    return _self_influence_full_batch_scores(per_sample_grads)
  if score_mode == "norm":
    normalized_grads = _normalize_per_sample_grads(per_sample_grads)
    return _self_influence_full_batch_scores(normalized_grads)
  if score_mode == "loo":
    return _self_influence_loo_batch_scores(per_sample_grads)

  if score_mode == "re_loo":
    return _self_influence_re_loo_batch_scores(per_sample_grads)
  if score_mode == "lambda":
    return _self_influence_lambda_batch_scores(per_sample_grads)
  if score_mode == "loo_cos":
    normalized_grads = _normalize_per_sample_grads(per_sample_grads)
    return _self_influence_loo_batch_scores(normalized_grads)
  raise ValueError(f"Unknown self-influence score_mode: {score_mode!r}")


def _even_flip_quota(window_size: int, max_flip_percent: float) -> int:
  """Rounds the percentage of a window to the nearest feasible even count."""
  half_quota = Fraction(str(max_flip_percent)) * window_size / 200
  return 2 * min(int(half_quota + Fraction(1, 2)), window_size // 2)


def _flip_scheduled(completed_updates: jax.Array, frequency: int) -> jax.Array:
  """Schedules the first optimizer update and every frequency + 1 thereafter."""
  return completed_updates % (frequency + 1) == 0


_FLIP_VARIANTS = ("self_inf_flip", "random_flip", "reward_flip")


def _select_scheduled_gradients(
    per_sample_grads: Any,
    per_sample_aux: dict[str, jax.Array],
    *,
    window_size: int,
    variant: str,
    quota: int,
    enabled: bool | jax.Array,
    curation_seed: int = 0,
    window_seed: int | jax.Array = 0,
) -> tuple[jax.Array, jax.Array]:
  """Returns the shared sample selection for scheduled flip and filter updates."""
  def select_samples():
    if variant == "random_flip":
      base_key = jax.random.PRNGKey(jnp.asarray(curation_seed, dtype=jnp.uint32))
      key = jax.random.fold_in(base_key, jnp.asarray(window_seed, dtype=jnp.uint32))
      return jax.random.permutation(key, window_size) < quota, jnp.int32(-1)

    if variant == "reward_flip":
      scores = per_sample_aux["rewards/margin"]
    else:
      scores = _self_influence_batch_scores(per_sample_grads, score_mode="full")

    def reject_nonfinite():
      def fail():
        raise FloatingPointError(
            f"DPO gradient selection encountered nonfinite scores for {variant}."
        )

      jax.debug.callback(fail)

    jax.lax.cond(jnp.all(jnp.isfinite(scores)), lambda: None, reject_nonfinite)
    order = jnp.argsort(scores, stable=True)
    ranks = jnp.empty_like(order).at[order].set(jnp.arange(window_size))
    if variant == "reward_flip":
      return ranks < quota, jnp.int32(-1)
    negative = scores < 0
    return negative & (ranks < quota), negative.sum(dtype=jnp.int32)

  return jax.lax.cond(
      enabled,
      select_samples,
      lambda: (jnp.zeros(window_size, dtype=bool), jnp.int32(-1)),
  )


def aggregate_gradient_flip_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    *,
    variant: str,
    quota: int,
    enabled: bool | jax.Array,
    curation_seed: int = 0,
    window_seed: int | jax.Array = 0,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Selects gradients for sign reversal, then averages the full window."""
  flip_mask, negative_count = _select_scheduled_gradients(
      per_sample_grads, per_sample_aux,
      window_size=per_sample_losses.shape[0],
      variant=variant, quota=quota, enabled=enabled,
      curation_seed=curation_seed, window_seed=window_seed,
  )

  def signed_mean(grad):
    sample_mask = flip_mask.reshape(
        (flip_mask.size,) + (1,) * (grad.ndim - 1)
    )
    return jnp.mean(jnp.where(sample_mask, -grad, grad), axis=0)

  final_grads = jax.tree.map(signed_mean, per_sample_grads)
  aux = jax.tree.map(lambda value: jnp.mean(value, axis=0), per_sample_aux)
  aux.update({
      "dbc/flip_enabled": jnp.asarray(enabled, dtype=jnp.float32),
      "dbc/flip_quota": jnp.where(enabled, quota, 0).astype(jnp.float32),
      "dbc/num_negative_scores": negative_count.astype(jnp.float32),
      "dbc/num_samples_flipped": flip_mask.sum().astype(jnp.float32),
      "dbc/flip_ratio": flip_mask.mean(),
  })
  return final_grads, per_sample_losses.mean(), aux


def aggregate_self_influence_filter_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    per_sample_grad_norms: jax.Array,
    *,
    quota: int,
    enabled: bool | jax.Array,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Drops up to quota strictly negative DTV samples and averages survivors."""
  drop_mask, negative_count = _select_scheduled_gradients(
      per_sample_grads, per_sample_aux,
      window_size=per_sample_losses.shape[0],
      variant="self_inf_filter", quota=quota, enabled=enabled,
  )
  _, mean_norm, std_norm = _finite_mean_and_std(per_sample_grad_norms)
  return _finalize_curated_step(
      per_sample_grads=per_sample_grads,
      per_sample_losses=per_sample_losses,
      per_sample_aux=per_sample_aux,
      per_sample_grad_norms=per_sample_grad_norms,
      keep_mask=~drop_mask,
      grad_norm_mean=mean_norm,
      grad_norm_std=std_norm,
      extra_aux={
          "dbc/filter_enabled": jnp.asarray(enabled, dtype=jnp.float32),
          "dbc/filter_quota": jnp.where(enabled, quota, 0).astype(jnp.float32),
          "dbc/num_negative_scores": negative_count.astype(jnp.float32),
      },
  )


def aggregate_self_influence_flip_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    *,
    quota: int,
    enabled: bool | jax.Array,
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Reverses up to quota strictly negative DTV gradients."""
  return aggregate_gradient_flip_step(
      per_sample_grads, per_sample_losses, per_sample_aux,
      variant="self_inf_flip", quota=quota, enabled=enabled,
  )


def aggregate_self_influence_flip10_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Runs the original fixed 10% method used by existing configurations."""
  return aggregate_self_influence_flip_step(
      per_sample_grads, per_sample_losses, per_sample_aux,
      quota=per_sample_losses.shape[0] // 10,
      enabled=True,
  )


def aggregate_self_influence_curated_step(
    per_sample_grads: Any,
    per_sample_losses: jax.Array,
    per_sample_aux: dict[str, jax.Array],
    per_sample_grad_norms: jax.Array,
    dot_threshold: float,
    score_mode: str = "full",
) -> tuple[Any, jax.Array, dict[str, jax.Array]]:
  """Applies self-influence filtering over a full accumulation window."""
  grad_norm_finite_mask, grad_norm_mean, grad_norm_std = _finite_mean_and_std(
      per_sample_grad_norms
  )
  self_inf_scores = _self_influence_batch_scores(
      per_sample_grads, score_mode=score_mode
  )
  score_finite_mask, score_mean, score_std = _finite_mean_and_std(
      self_inf_scores
  )
  finite_mask = grad_norm_finite_mask & score_finite_mask
  keep_mask = finite_mask & (self_inf_scores >= dot_threshold)
  fallback_mask = _fallback_keep_mask(finite_mask)
  keep_mask = jnp.where(jnp.any(keep_mask), keep_mask, fallback_mask)

  # Optional plot diagnostics for the main DTV mechanism figure.
  # These values are raw-scale decompositions for interpretability:
  #   DTV_raw = ||g_j||^2 + g_j^T sum_{i!=j} g_i
  #   LOO_raw = g_j^T sum_{i!=j} g_i
  # The training score itself remains unchanged.
  dtv_plot_diag_aux = {}
  if (
      str(os.environ.get("DPO_DTV_PLOT_DIAG", "")).lower()
      in ("1", "true", "yes", "y", "on")
      and score_mode in ("full", "loo")
  ):
    leaves = jax.tree_util.tree_leaves(per_sample_grads)
    batch_size = leaves[0].shape[0]
    self_sq_norm = _tree_dot_per_sample(per_sample_grads, per_sample_grads)
    if score_mode == "full":
      batch_scale = jnp.asarray(batch_size, dtype=self_inf_scores.dtype)
      dtv_raw_score = self_inf_scores * batch_scale
      cross_raw_score = dtv_raw_score - self_sq_norm
    else:
      denom = jnp.asarray(max(batch_size - 1, 1), dtype=self_inf_scores.dtype)
      cross_raw_score = self_inf_scores * denom
      dtv_raw_score = self_sq_norm + cross_raw_score

    dtv_plot_diag_aux = {
        "dbc/dtv_diag_dtv_score": dtv_raw_score,
        "dbc/dtv_diag_self_term": self_sq_norm,
        "dbc/dtv_diag_cross_term": cross_raw_score,
        "dbc/dtv_diag_loo_score": cross_raw_score,
    }

  return _finalize_curated_step(
      per_sample_grads=per_sample_grads,
      per_sample_losses=per_sample_losses,
      per_sample_aux=per_sample_aux,
      per_sample_grad_norms=per_sample_grad_norms,
      keep_mask=keep_mask,
      grad_norm_mean=grad_norm_mean,
      grad_norm_std=grad_norm_std,
      extra_aux={
          "dbc/self_inf_dot_mean": score_mean,
          "dbc/self_inf_dot_std": score_std,
          "dbc/self_inf_dot_threshold": jnp.array(
              dot_threshold, dtype=jnp.float32
          ),
          # DTV diagnostics: vector fields are removed before normal metric logging.
          "dbc/filter_scores": self_inf_scores,
          "dbc/filter_keep_mask": keep_mask.astype(jnp.float32),
          "dbc/filter_finite_mask": finite_mask.astype(jnp.float32),
          "dbc/filter_method_code": jnp.array(
              {
                  "full": 1.0,
                  "loo": 1.1,
                  "loo_cos": 1.2,
                  "re_loo": 1.4,
              "lambda": 1.25,
                  "norm": 1.3,
              }[score_mode],
              dtype=jnp.float32,
          ),
          **dtv_plot_diag_aux,
      },
  )


class DPOTrainer(peft_trainer.PeftTrainer):
  """Direct Preference Optimization (DPO) and ORPO trainer.

  DPO is a preference tuning method for aligning large language models with
  human or AI preferences. It is a more efficient, performant alternative
  to RLHF.

  DPO is simpler because it eliminates the need for text generation in the
  training loop. Moreover, DPO bypasses the reward modeling step entirely, i.e.,
  we do not need to train a separate reward model. It uses a dataset of
  preferences (pairs of "chosen" and "rejected responses) to directly optimize
  the policy model by using a classification-style loss.

  ORPO (Odds Ratio Preference Optimization) is a memory-efficient variant that
  combines supervised fine-tuning with preference alignment without requiring
  a separate reference model, making it approximately 50% more memory-efficient.

  References:
  - DPO: https://arxiv.org/abs/2305.18290
  - ORPO: https://arxiv.org/abs/2403.07691
  """

  def __init__(
      self,
      model: nnx.Module,
      ref_model: nnx.Module | None,
      optimizer: optax.GradientTransformation,
      training_config: DPOTrainingConfig,
      tokenizer: Any | None = None,
  ):
    """Initializes the DPO/ORPO trainer.

    Args:
      model: The policy model to be trained.
      ref_model: The reference/anchor model which is kept fixed/frozen during
        training (DPO only). It is used to prevent the policy model from
        drifting too far from its original capabilities. For ORPO, this should
        be None. If `ref_model` is None for DPO, we don't use it in the loss
        term.
      optimizer: The optimizer used for training the policy model.
      training_config: A `DPOTrainingConfig` object containing DPO/ORPO-specific
        hyperparameters like `beta`, `lambda_orpo`, and `label_smoothing`.
      tokenizer: An optional tokenizer. If provided, the trainer can accept
        string inputs and tokenize them internally.
    """
    self.model = model
    self.ref_model = ref_model
    self.dpo_config = training_config
    self.algorithm = training_config.algorithm
    super().__init__(model, optimizer, training_config)
    self._configure_dpo_runtime(tokenizer)

  def _configure_dpo_runtime(self, tokenizer: Any | None) -> None:
    """Configures DPO-specific loss plumbing and metric logging."""
    self.tokenizer = (
        None
        if tokenizer is None
        else tokenizer_adapter.TokenizerAdapter(tokenizer)
    )

    self.with_loss_fn(dpo_loss_fn, has_aux=True)

    if self.algorithm == "orpo":
      self.with_gen_model_input_fn(
          lambda x: {
              "train_example": x,
              "algorithm": "orpo",
              "lambda_orpo": self.dpo_config.lambda_orpo,
              "label_smoothing": self.dpo_config.label_smoothing,
          }
      )
      self.gen_model_input_fn = lambda x: {
          "train_example": x,
          "algorithm": "orpo",
          "lambda_orpo": self.dpo_config.lambda_orpo,
          "label_smoothing": self.dpo_config.label_smoothing,
      }
    else:
      self.with_gen_model_input_fn(
          lambda x: {
              "train_example": x,
              "algorithm": "dpo",
              "beta": self.dpo_config.beta,
              "label_smoothing": self.dpo_config.label_smoothing,
          }
      )
      self.gen_model_input_fn = lambda x: {
          "train_example": x,
          "algorithm": "dpo",
          "beta": self.dpo_config.beta,
          "label_smoothing": self.dpo_config.label_smoothing,
      }

    self._has_aux = True

    # If reference model is not provided, we don't use it in the loss term.
    self._ref_model_exists = self.ref_model is not None
    self._is_running_eval = False
    self._late_flip_activation_logged = False

    self._aux_metrics_to_log = {
        "rewards/chosen": np.mean,
        "rewards/rejected": np.mean,
        "rewards/margin": np.mean,
        "rewards/accuracy": np.mean,
        "log_probs/chosen": np.mean,
        "log_probs/rejected": np.mean,
    }

    if self.algorithm == "orpo":
      self._aux_metrics_to_log["odds_ratio"] = np.mean

  def _maybe_apply_late_flip(
      self,
      training_input: DataInput | TrainingInput,
  ) -> DataInput | TrainingInput:
    """Applies dynamic chosen/rejected swapping after a configured step."""
    late_flip_ratio = self.dpo_config.late_flip_ratio
    late_flip_start_step = self.dpo_config.late_flip_start_step
    if (
        self._is_running_eval
        or late_flip_ratio <= 0.0
        or late_flip_start_step is None
        or self._train_steps < late_flip_start_step
    ):
      return training_input

    if not self._late_flip_activation_logged:
      logging.info(
          "Activating late preference flip at train step %d (configured start=%d, ratio=%.3f).",
          self._train_steps,
          late_flip_start_step,
          late_flip_ratio,
      )
      self._late_flip_activation_logged = True

    if isinstance(training_input, DataInput):
      batch_size = len(training_input.prompts)
    else:
      batch_size = int(training_input.prompt_ids.shape[0])

    if batch_size <= 0:
      return training_input

    num_to_flip = int(batch_size * late_flip_ratio)
    if late_flip_ratio > 0.0:
      num_to_flip = max(1, num_to_flip)
    num_to_flip = min(num_to_flip, batch_size)
    if num_to_flip <= 0:
      return training_input

    rng = np.random.default_rng(self.dpo_config.late_flip_seed + self._iter_steps)
    flip_indices = np.sort(rng.choice(batch_size, size=num_to_flip, replace=False))

    if isinstance(training_input, DataInput):
      chosen = list(training_input.chosen_responses)
      rejected = list(training_input.rejected_responses)
      for idx in flip_indices.tolist():
        chosen[idx], rejected[idx] = rejected[idx], chosen[idx]
      return DataInput(
          prompts=list(training_input.prompts),
          chosen_responses=chosen,
          rejected_responses=rejected,
      )

    chosen_ids = np.array(training_input.chosen_ids, copy=True)
    rejected_ids = np.array(training_input.rejected_ids, copy=True)
    chosen_mask = np.array(training_input.chosen_mask, copy=True)
    rejected_mask = np.array(training_input.rejected_mask, copy=True)
    chosen_ids[flip_indices], rejected_ids[flip_indices] = (
        rejected_ids[flip_indices].copy(),
        chosen_ids[flip_indices].copy(),
    )
    chosen_mask[flip_indices], rejected_mask[flip_indices] = (
        rejected_mask[flip_indices].copy(),
        chosen_mask[flip_indices].copy(),
    )
    return TrainingInput(
        prompt_ids=training_input.prompt_ids,
        prompt_mask=training_input.prompt_mask,
        chosen_ids=chosen_ids,
        chosen_mask=chosen_mask,
        rejected_ids=rejected_ids,
        rejected_mask=rejected_mask,
    )

  @override
  def _run_eval(
      self,
      eval_ds: Iterable[Any],
      eval_step_fn: Any,
  ) -> None:
    self._is_running_eval = True
    try:
      super()._run_eval(eval_ds, eval_step_fn)
    finally:
      self._is_running_eval = False

  @override
  def _prepare_inputs(
      self,
      training_input: dict[str, Any] | DataInput | TrainingInput,
  ) -> Any:
    if isinstance(training_input, dict):
      training_input = _preprocess_dict(training_input)

    training_input = self._maybe_apply_late_flip(training_input)

    # If the inputs are list of strings, let's tokenise them and pad them.
    if isinstance(training_input, DataInput):
      if self.tokenizer is None:
        raise ValueError(
            "Tokenizer must be provided if training input is not tokenized."
        )

      max_prompt_length = self.dpo_config.max_prompt_length
      max_response_length = self.dpo_config.max_response_length
      if (
          self.dpo_config.max_prompt_length is None
          or self.dpo_config.max_response_length is None
      ):
        raise ValueError(
            "max_prompt_length and max_response_length must be provided if "
            "training input is not tokenized. Received: "
            f"max_prompt_length={max_prompt_length}, "
            f"max_response_length={max_response_length}."
        )

      training_input = process_dpo_record(
          record={
              "prompts": training_input.prompts,
              "chosen_responses": training_input.chosen_responses,
              "rejected_responses": training_input.rejected_responses,
          },
          tokenizer=self.tokenizer,
          max_prompt_length=self.dpo_config.max_prompt_length,
          max_response_length=self.dpo_config.max_response_length,
      )

    # Concatenate chosen and rejected IDs so we can do a forward pass together.
    prompt_ids = jnp.concatenate(
        [training_input.prompt_ids, training_input.prompt_ids], axis=0
    )
    prompt_mask = jnp.concatenate(
        [training_input.prompt_mask, training_input.prompt_mask], axis=0
    )
    completion_ids = jnp.concatenate(
        [training_input.chosen_ids, training_input.rejected_ids], axis=0
    )
    completion_mask = jnp.concatenate(
        [training_input.chosen_mask, training_input.rejected_mask], axis=0
    )
    input_ids = jnp.concat([prompt_ids, completion_ids], axis=1)

    # Compute positions, attention mask, etc., to be fed to the model.
    mask = jnp.concat([prompt_mask, completion_mask], axis=1)
    attention_mask = common.make_causal_attn_mask(mask)
    logits_to_keep = completion_ids.shape[1]
    positions = common.build_positions_from_mask(mask)

    # Compute the log probabilities for the chosen and rejected tokens.
    ref_chosen_logps = None
    ref_rejected_logps = None
    if self._ref_model_exists:
      ref_chosen_logps, ref_rejected_logps = compute_logps(
          self.ref_model,
          input_ids,
          positions,
          attention_mask,
          logits_to_keep,
          completion_mask,
      )
    return TrainExample(
        input_ids=input_ids,
        positions=positions,
        attention_mask=attention_mask,
        ref_chosen_logps=ref_chosen_logps,
        ref_rejected_logps=ref_rejected_logps,
        completion_mask=completion_mask,
        logits_to_keep=logits_to_keep,
    )

  @override
  def _post_process_train_step(self, aux: Any) -> None:
    assert self._buffered_train_metrics is not None
    for metric_name, op in self._aux_metrics_to_log.items():
      if metric_name not in self._buffered_train_metrics.additional_metrics:
        self._buffered_train_metrics.additional_metrics[metric_name] = (
            [aux[metric_name]],
            op,
        )
      else:
        self._buffered_train_metrics.additional_metrics[metric_name][0].append(
            aux[metric_name]
        )

  @override
  def _post_process_eval_step(self, aux: Any) -> None:
    assert self._buffered_eval_metrics is not None
    for metric_name, op in self._aux_metrics_to_log.items():
      if metric_name not in self._buffered_eval_metrics.additional_metrics:
        self._buffered_eval_metrics.additional_metrics[metric_name] = (
            [aux[metric_name]],
            op,
        )
      else:
        self._buffered_eval_metrics.additional_metrics[metric_name][0].append(
            aux[metric_name]
        )


class CuratedDPOTrainer(DPOTrainer):
  """DPO trainer with curation applied across a full accumulation window."""

  def __init__(
      self,
      model: nnx.Module,
      ref_model: nnx.Module | None,
      optimizer: optax.GradientTransformation,
      training_config: DPOTrainingConfig,
      tokenizer: Any | None = None,
  ):
    self.model = model
    self.ref_model = ref_model
    self.dpo_config = training_config
    self.algorithm = training_config.algorithm
    self._gradient_accumulation_steps = training_config.get_with_default(
        "gradient_accumulation_steps", 1
    )
    self.curation_variant = training_config.curation_variant
    self.curation_threshold = training_config.curation_threshold
    self.curation_keep_ratio = training_config.curation_keep_ratio
    self.curation_seed = training_config.curation_seed
    self.self_influence_dot_threshold = (
        training_config.self_influence_dot_threshold
    )
    manual_config = dataclasses.replace(
        training_config, gradient_accumulation_steps=None
    )
    peft_trainer.PeftTrainer.__init__(self, model, optimizer, manual_config)
    self.config = training_config
    self.dpo_config = training_config
    self.algorithm = training_config.algorithm
    self._iter_steps = self._train_steps * self._gradient_accumulation_steps
    max_step = None
    if self.config.max_steps is not None:
      max_step = self.config.max_steps * self._gradient_accumulation_steps
    self._prof = profiler.Profiler(
        initial_step=self._iter_steps,
        max_step=max_step,
        profiler_options=self.config.profiler_options,
    )
    self._configure_dpo_runtime(tokenizer)
    self._dbc_aux_metrics_to_log = {
        "dbc/num_samples_total": np.mean,
        "dbc/num_samples_kept": np.mean,
        "dbc/num_samples_filtered": np.mean,
        "dbc/keep_ratio": np.mean,
        "dbc/grad_norm_mean": np.mean,
        "dbc/grad_norm_std": np.mean,
        "dbc/grad_norm_cutoff": np.mean,
        "dbc/random_keep_ratio_target": np.mean,
        "dbc/reward_margin_mean": np.mean,
        "dbc/reward_margin_std": np.mean,
        "dbc/reward_margin_cutoff": np.mean,
        "dbc/self_inf_dot_mean": np.mean,
        "dbc/self_inf_dot_std": np.mean,
        "dbc/self_inf_dot_threshold": np.mean,
        "dbc/flip_enabled": np.mean,
        "dbc/flip_quota": np.mean,
        "dbc/filter_enabled": np.mean,
        "dbc/filter_quota": np.mean,
        "dbc/num_negative_scores": np.mean,
        "dbc/num_samples_flipped": np.mean,
        "dbc/flip_ratio": np.mean,
    }
    self._jitted_microbatch_train_step_fn = None
    self._jitted_curated_apply_step_fn = None
    self._setup_filter_diagnostics()

  def _setup_filter_diagnostics(self) -> None:
    """Initializes lightweight CSV logging for DTV/reward filtering diagnostics.

    This diagnostic logger intentionally does not change curation behavior.
    It records compact per-step score statistics and, every N steps, a small
    set of dropped and kept-control window indices for qualitative inspection.
    """
    self._filter_diag_enabled = os.environ.get(
        "TUNIX_DPO_FILTER_DIAG", "1"
    ).lower() not in {"0", "false", "no"}
    self._filter_diag_interval = int(os.environ.get("TUNIX_DPO_FILTER_DIAG_INTERVAL", "10"))
    self._filter_diag_max_dropped = int(os.environ.get("TUNIX_DPO_FILTER_DIAG_MAX_DROPPED", "64"))
    self._filter_diag_max_kept = int(os.environ.get("TUNIX_DPO_FILTER_DIAG_MAX_KEPT", "16"))

    self._filter_diag_summary_path = None
    self._filter_diag_samples_path = None
    if not self._filter_diag_enabled:
      return

    ckpt_root = getattr(self.config, "checkpoint_root_directory", None)
    if ckpt_root is None:
      return

    run_dir = Path(str(ckpt_root)).parent
    diag_dir = run_dir / "filter_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    self._filter_diag_summary_path = diag_dir / "filter_summary.csv"
    self._filter_diag_samples_path = diag_dir / "filter_samples.csv"

    if not self._filter_diag_summary_path.exists():
      with self._filter_diag_summary_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step", "variant", "method_code", "n_total", "n_finite",
            "n_kept", "n_dropped", "drop_ratio",
            "score_min", "score_p10", "score_mean", "score_p50",
            "score_p90", "score_max",
            "kept_score_mean", "dropped_score_mean",
        ])

    if not self._filter_diag_samples_path.exists():
      with self._filter_diag_samples_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "step", "variant", "method_code", "record_type",
            "window_index", "global_window_index", "score", "rank_by_score",
            "kept", "finite",
        ])

  def _pop_filter_diagnostic_aux(self, aux: Any) -> dict[str, Any]:
    """Removes vector diagnostic arrays from aux before normal metric logging."""
    if not isinstance(aux, dict):
      return {}
    keys = [
        "dbc/filter_scores",
        "dbc/filter_keep_mask",
        "dbc/filter_finite_mask",
        "dbc/filter_method_code",
        "dbc/dtv_diag_dtv_score",
        "dbc/dtv_diag_self_term",
        "dbc/dtv_diag_cross_term",
        "dbc/dtv_diag_loo_score",
    ]
    diag = {}
    for key in keys:
      if key in aux:
        diag[key] = aux.pop(key)
    return diag

  def _write_filter_diagnostics(self, diag: dict[str, Any]) -> None:
    """Writes compact filtering diagnostics without changing training."""
    if not getattr(self, "_filter_diag_enabled", False):
      return
    if not diag or self._filter_diag_summary_path is None:
      return
    if "dbc/filter_scores" not in diag or "dbc/filter_keep_mask" not in diag:
      return

    try:
      scores = np.asarray(diag["dbc/filter_scores"], dtype=np.float64).reshape(-1)
      keep_mask = np.asarray(diag["dbc/filter_keep_mask"], dtype=np.float64).reshape(-1) > 0.5
      if "dbc/filter_finite_mask" in diag:
        finite_mask = np.asarray(diag["dbc/filter_finite_mask"], dtype=np.float64).reshape(-1) > 0.5
      else:
        finite_mask = np.isfinite(scores)

      method_code = float(np.asarray(diag.get("dbc/filter_method_code", -1.0)).reshape(-1)[0])
      n_total = int(scores.size)
      if n_total == 0:
        return

      valid = finite_mask & np.isfinite(scores)
      kept = keep_mask & valid
      dropped = (~keep_mask) & valid

      valid_scores = scores[valid]
      kept_scores = scores[kept]
      dropped_scores = scores[dropped]

      def safe_mean(x):
        return float(np.mean(x)) if x.size else float("nan")

      def safe_percentile(x, q):
        return float(np.percentile(x, q)) if x.size else float("nan")

      n_finite = int(np.sum(valid))
      n_kept = int(np.sum(kept))
      n_dropped = int(np.sum(dropped))
      drop_ratio = float(n_dropped / max(n_finite, 1))

      step = int(getattr(self, "_train_steps", -1))
      variant = str(getattr(self, "curation_variant", "unknown"))

      # Optional plot diagnostics for DTV decomposition.
      # This is intentionally a lazy import so the core trainer does not
      # depend on examples/dpo unless DPO_DTV_PLOT_DIAG is enabled.
      if (
          str(os.environ.get("DPO_DTV_PLOT_DIAG", "")).lower()
          in ("1", "true", "yes", "y", "on")
          and "dbc/dtv_diag_dtv_score" in diag
          and "dbc/dtv_diag_self_term" in diag
      ):
        try:
          from examples.dpo.dtv_diagnosis import maybe_log_dtv_decomposition

          n_for_index = int(
              np.asarray(diag["dbc/dtv_diag_dtv_score"]).reshape(-1).size
          )
          window_index = np.arange(n_for_index, dtype=np.int64)
          global_window_index = step * n_for_index + window_index

          maybe_log_dtv_decomposition(
              run_dir=self._filter_diag_summary_path.parent.parent,
              step=step,
              variant=variant,
              method_code=method_code,
              dtv_score=diag["dbc/dtv_diag_dtv_score"],
              self_term=diag["dbc/dtv_diag_self_term"],
              cross_term=diag.get("dbc/dtv_diag_cross_term"),
              loo_score=diag.get("dbc/dtv_diag_loo_score"),
              window_index=window_index,
              global_window_index=global_window_index,
          )
        except Exception as exc:
          print(f"[dtv_plot_diagnostics] skipped due to error: {exc}", flush=True)

      with self._filter_diag_summary_path.open("a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            step, variant, method_code, n_total, n_finite,
            n_kept, n_dropped, drop_ratio,
            safe_percentile(valid_scores, 0),
            safe_percentile(valid_scores, 10),
            safe_mean(valid_scores),
            safe_percentile(valid_scores, 50),
            safe_percentile(valid_scores, 90),
            safe_percentile(valid_scores, 100),
            safe_mean(kept_scores),
            safe_mean(dropped_scores),
        ])

      interval = max(int(getattr(self, "_filter_diag_interval", 10)), 1)
      if step < 0 or step % interval != 0:
        return

      # Lower score is more likely to be dropped for reward top-k and DTV threshold.
      order = np.argsort(scores)
      rank = np.empty_like(order)
      rank[order] = np.arange(scores.size)

      dropped_idx = np.where(dropped)[0]
      kept_idx = np.where(kept)[0]

      # Save lowest-scoring dropped examples, capped.
      dropped_sorted = dropped_idx[np.argsort(scores[dropped_idx])]
      dropped_sorted = dropped_sorted[: int(getattr(self, "_filter_diag_max_dropped", 64))]

      # Save a small deterministic set of kept controls from low/mid/high score regions.
      max_kept = int(getattr(self, "_filter_diag_max_kept", 16))
      kept_sorted = kept_idx[np.argsort(scores[kept_idx])]
      if kept_sorted.size > max_kept:
        positions = np.linspace(0, kept_sorted.size - 1, num=max_kept).round().astype(int)
        kept_sorted = kept_sorted[positions]

      with self._filter_diag_samples_path.open("a", newline="") as f:
        writer = csv.writer(f)
        for idx in dropped_sorted:
          writer.writerow([
              step, variant, method_code, "dropped",
              int(idx), int(step * n_total + idx), float(scores[idx]), int(rank[idx]),
              int(keep_mask[idx]), int(finite_mask[idx]),
          ])
        for idx in kept_sorted:
          writer.writerow([
              step, variant, method_code, "kept_control",
              int(idx), int(step * n_total + idx), float(scores[idx]), int(rank[idx]),
              int(keep_mask[idx]), int(finite_mask[idx]),
          ])
    except Exception as exc:  # Diagnostics must never break training.
      print(f"[filter_diagnostics] skipped due to error: {exc}", flush=True)


  @override
  def clear_jit_cache(self):
    super().clear_jit_cache()
    self._jitted_microbatch_train_step_fn = None
    self._jitted_curated_apply_step_fn = None

  @override
  def _post_process_train_step(self, aux: Any) -> None:
    # Remove vector-valued diagnostic arrays before normal metric logging.
    # This preserves training/metric behavior while allowing compact CSV diagnostics.
    filter_diag_aux = self._pop_filter_diagnostic_aux(aux)
    super()._post_process_train_step(aux)
    self._write_filter_diagnostics(filter_diag_aux)
    if self.curation_variant in _FLIP_VARIANTS:
      enabled, quota, negatives, flipped = jax.device_get((
          aux["dbc/flip_enabled"],
          aux["dbc/flip_quota"],
          aux["dbc/num_negative_scores"],
          aux["dbc/num_samples_flipped"],
      ))
      logging.info(
          "%s flip step=%d enabled=%d quota=%d negatives=%s flipped=%d",
          {
              "self_inf_flip": "DTV",
              "random_flip": "Random",
              "reward_flip": "Reward",
          }[self.curation_variant],
          self._train_steps + 1,
          int(enabled),
          int(quota),
          str(int(negatives)) if negatives >= 0 else "n/a",
          int(flipped),
      )
    elif self.curation_variant == "self_inf_filter":
      enabled, quota, negatives, filtered = jax.device_get((
          aux["dbc/filter_enabled"],
          aux["dbc/filter_quota"],
          aux["dbc/num_negative_scores"],
          aux["dbc/num_samples_filtered"],
      ))
      logging.info(
          "DTV filter step=%d enabled=%d quota=%d negatives=%s filtered=%d",
          self._train_steps + 1,
          int(enabled),
          int(quota),
          str(int(negatives)) if negatives >= 0 else "n/a",
          int(filtered),
      )
    assert self._buffered_train_metrics is not None
    for metric_name, op in self._dbc_aux_metrics_to_log.items():
      if metric_name not in aux:
        continue
      if metric_name not in self._buffered_train_metrics.additional_metrics:
        self._buffered_train_metrics.additional_metrics[metric_name] = (
            [aux[metric_name]],
            op,
        )
      else:
        self._buffered_train_metrics.additional_metrics[metric_name][0].append(
            aux[metric_name]
        )

  def _compute_microbatch_grads(
      self, model: nnx.Module, inputs: Any
  ) -> tuple[jax.Array, dict[str, jax.Array], Any, jax.Array]:
    """Computes per-sample grads for one micro-batch without updating params."""
    model_inputs = self.gen_model_input_fn(inputs)
    train_example = _stack_preference_pairs(model_inputs["train_example"])

    def per_example_loss_fn(model, train_example):
      losses, aux = dpo_loss_fn_per_sample(
          model,
          train_example,
          algorithm=model_inputs["algorithm"],
          beta=model_inputs.get("beta", 0.1),
          lambda_orpo=model_inputs.get("lambda_orpo", 0.1),
          label_smoothing=model_inputs.get("label_smoothing", 0.0),
      )
      return losses[0], jax.tree.map(lambda value: value[0], aux)

    wrt = nnx.LoRAParam if self._lora_enabled else nnx.Param
    grad_fn = nnx.value_and_grad(
        per_example_loss_fn,
        argnums=nnx.DiffState(0, wrt),
        has_aux=True,
    )
    train_example_in_axes = jax.tree.map(lambda _: 0, train_example)
    (per_sample_losses, per_sample_aux), per_sample_grads = jax.vmap(
        grad_fn, in_axes=(None, train_example_in_axes)
    )(model, train_example)
    per_sample_grad_norms = jax.vmap(optax.global_norm)(per_sample_grads)
    return per_sample_losses, per_sample_aux, per_sample_grads, per_sample_grad_norms

  def _apply_curated_grads(
      self,
      model: nnx.Module,
      optimizer: nnx.Optimizer,
      per_sample_grads: Any,
      per_sample_losses: jax.Array,
      per_sample_aux: dict[str, jax.Array],
      per_sample_grad_norms: jax.Array,
      window_seed: int | jax.Array,
  ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Applies the configured curation across the window, then updates once."""
    if self.curation_variant in _FLIP_VARIANTS:
      final_grads, final_loss, final_aux = aggregate_gradient_flip_step(
          per_sample_grads, per_sample_losses, per_sample_aux,
          variant=self.curation_variant,
          quota=_even_flip_quota(
              per_sample_losses.shape[0], self.dpo_config.max_flip_percent
          ),
          enabled=_flip_scheduled(window_seed, self.dpo_config.flip_frequency),
          curation_seed=self.curation_seed,
          window_seed=window_seed,
      )
    elif self.curation_variant == "self_inf_filter":
      final_grads, final_loss, final_aux = aggregate_self_influence_filter_step(
          per_sample_grads, per_sample_losses, per_sample_aux,
          per_sample_grad_norms,
          quota=_even_flip_quota(
              per_sample_losses.shape[0], self.dpo_config.max_flip_percent
          ),
          enabled=_flip_scheduled(window_seed, self.dpo_config.flip_frequency),
      )
    elif self.curation_variant == "self_inf_flip10":
      final_grads, final_loss, final_aux = aggregate_self_influence_flip10_step(
          per_sample_grads, per_sample_losses, per_sample_aux
      )
    elif self.curation_variant in (
        "self_inf_batch",
        "self_inf_norm_batch",
        "self_inf_loo_batch",
        "self_inf_re_loo_batch",
        "self_inf_lambda_batch",
        "self_inf_loo_cos_batch",
    ):
      score_mode = {
          "self_inf_batch": "full",
          "self_inf_norm_batch": "norm",
          "self_inf_loo_batch": "loo",
          "self_inf_re_loo_batch": "re_loo",
          "self_inf_lambda_batch": "lambda",
          "self_inf_loo_cos_batch": "loo_cos",
      }[self.curation_variant]
      final_grads, final_loss, final_aux = (
          aggregate_self_influence_curated_step(
              per_sample_grads=per_sample_grads,
              per_sample_losses=per_sample_losses,
              per_sample_aux=per_sample_aux,
              per_sample_grad_norms=per_sample_grad_norms,
              dot_threshold=self.self_influence_dot_threshold,
              score_mode=score_mode,
          )
      )
    elif self.curation_variant == "random_pair_filtering":
      final_grads, final_loss, final_aux = aggregate_random_curated_step(
          per_sample_grads=per_sample_grads,
          per_sample_losses=per_sample_losses,
          per_sample_aux=per_sample_aux,
          per_sample_grad_norms=per_sample_grad_norms,
          curation_keep_ratio=self.curation_keep_ratio,
          curation_seed=self.curation_seed,
          window_seed=window_seed,
      )
    elif self.curation_variant == "reward_based_filtering":
      final_grads, final_loss, final_aux = (
          aggregate_reward_margin_curated_step(
              per_sample_grads=per_sample_grads,
              per_sample_losses=per_sample_losses,
              per_sample_aux=per_sample_aux,
              per_sample_grad_norms=per_sample_grad_norms,
              curation_keep_ratio=self.curation_keep_ratio,
          )
      )
    else:
      final_grads, final_loss, final_aux = aggregate_curated_step(
          per_sample_grads=per_sample_grads,
          per_sample_losses=per_sample_losses,
          per_sample_aux=per_sample_aux,
          per_sample_grad_norms=per_sample_grad_norms,
          curation_threshold=self.curation_threshold,
      )
    optimizer.update(model, final_grads)
    return final_loss, final_aux

  def _jit_train_and_eval_step(self, skip_jit: bool = False):
    eval_step = self.create_eval_step_fn()
    if skip_jit:
      return self._compute_microbatch_grads, self._apply_curated_grads, eval_step

    if self._jitted_microbatch_train_step_fn is None:
      self._shard_optimizer(pxla.thread_resources.env.physical_mesh)
      self._jitted_microbatch_train_step_fn = nnx.jit(
          self._compute_microbatch_grads
      )
      self._jitted_curated_apply_step_fn = nnx.jit(
          self._apply_curated_grads, donate_argnames=("optimizer",)
      )
      self._jitted_eval_step_fn = nnx.jit(eval_step)
    return (
        self._jitted_microbatch_train_step_fn,
        self._jitted_curated_apply_step_fn,
        self._jitted_eval_step_fn,
    )

  @override
  def train(
      self,
      train_ds: Any,
      eval_ds: Any | None = None,
      skip_jit: bool = False,
      *,
      cache_nnx_graph: bool = False,
  ) -> None:
    micro_step, apply_step, eval_step = self._jit_train_and_eval_step(skip_jit)
    if not skip_jit:
      logging.info(
          "Training with curated DPO mesh: %s. Compiled micro_step cache size: %s",
          pxla.thread_resources.env.physical_mesh,
          micro_step.jitted_fn._cache_size(),  # pytype: disable=attribute-error,protected-access
      )

    if cache_nnx_graph:
      partial_micro_step = nnx.cached_partial(micro_step, self.model)
      partial_apply_step = nnx.cached_partial(
          apply_step, self.model, self.optimizer
      )
      partial_eval_step = nnx.cached_partial(eval_step, self.model)
    else:
      partial_micro_step = lambda inputs: micro_step(self.model, inputs)
      partial_apply_step = lambda grads, losses, aux, norms, seed: apply_step(
          self.model, self.optimizer, grads, losses, aux, norms, seed
      )
      partial_eval_step = lambda inputs: eval_step(self.model, inputs)

    if eval_ds:
      self._run_eval(eval_ds, partial_eval_step)

    if self.config.max_steps is not None and self._pbar is None:
      self._pbar = progress_bar.ProgressBar(
          metrics_prefix=self.metrics_prefix,
          metrics_logger=self.metrics_logger,
          initial_steps=self._train_steps,
          max_steps=self.config.max_steps,
          description=self.config.pbar_description,
      )

    if self.training_hooks:
      self.training_hooks.on_train_start(self)

    train_iterator = iter(train_ds)
    index = 0
    grad_window = []
    loss_window = []
    aux_window = []
    grad_norm_window = []
    last_step_completion_time = time.perf_counter()

    with sft_utils.time_measure("Train loop"):
      while True:
        self._prof.maybe_activate(self._iter_steps)
        with jax.profiler.StepTraceAnnotation(
            "train", step_num=self._iter_steps
        ):
          train_example = None
          if self.data_hooks:
            train_example = self.data_hooks.load_next_train_batch(self)
          else:
            try:
              train_example = next(train_iterator)
              if not self.is_managed_externally:
                if index < self._iter_steps:
                  index += 1
                  continue
              index += 1
            except StopIteration:
              pass

          if train_example is None:
            break
          if (
              self.config.max_steps is not None
              and self._train_steps >= self.config.max_steps
          ):
            break

          train_example = self._prepare_inputs(train_example)
          train_example = sharding_utils.shard_input(
              train_example, self.config.data_sharding_axis
          )

          if self.training_hooks:
            self.training_hooks.on_train_step_start(self)

          per_sample_loss, per_sample_aux, per_sample_grads, per_sample_grad_norms = (
              partial_micro_step(train_example)
          )
          grad_window.append(per_sample_grads)
          loss_window.append(per_sample_loss)
          aux_window.append(per_sample_aux)
          grad_norm_window.append(per_sample_grad_norms)
          self._iter_steps += 1

          if self._iter_steps % self._gradient_accumulation_steps != 0:
            continue

          window_grads = jax.tree.map(
              lambda *xs: jnp.concatenate(xs, axis=0), *grad_window
          )
          window_losses = jnp.concatenate(loss_window, axis=0)
          window_aux = jax.tree.map(
              lambda *xs: jnp.concatenate(xs, axis=0), *aux_window
          )
          window_grad_norms = jnp.concatenate(grad_norm_window, axis=0)
          window_seed = np.uint32(self._train_steps)
          train_loss, aux = partial_apply_step(
              window_grads,
              window_losses,
              window_aux,
              window_grad_norms,
              window_seed,
          )
          grad_window.clear()
          loss_window.clear()
          aux_window.clear()
          grad_norm_window.clear()

          current_time = time.perf_counter()
          step_time_delta = current_time - last_step_completion_time
          last_step_completion_time = current_time

          self._buffered_train_metrics = self._buffer_metrics(
              self._buffered_train_metrics,
              loss=train_loss,
              step=self._train_steps,
              step_time_delta=step_time_delta,
          )
          self._post_process_train_step(aux)
          self._train_steps += 1
          self._write_train_metrics()
          self.checkpoint_manager.save(
              self._train_steps,
              self.model,
              save_only_lora_params=self._lora_enabled,
              custom_metadata=self.custom_checkpoint_metadata(),
          )
          if eval_ds and self._train_steps % self.config.eval_every_n_steps == 0:
            self._run_eval(eval_ds, partial_eval_step)

        self._prof.maybe_deactivate(self._iter_steps)

    if grad_window:
      logging.warning(
          "Dropping %d pending micro-batches because the accumulation window "
          "was incomplete at trainer shutdown.",
          len(grad_window),
      )
    if self.training_hooks:
      self.training_hooks.on_train_end(self)
    if not self.is_managed_externally:
      self.close()


def dpo_loss_fn(
    model: nnx.Module,
    train_example: TrainExample,
    algorithm: str = "dpo",
    beta: float = 0.1,
    lambda_orpo: float = 0.1,
    label_smoothing: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """DPO/ORPO loss function.

  Args:
    model: The model to compute loss for.
    train_example: Training example containing input_ids, masks, etc.
    algorithm: "dpo" or "orpo".
    beta: Weight for KL penalty (DPO only).
    lambda_orpo: Weight for preference loss (ORPO only).
    label_smoothing: Label smoothing factor.

  Returns:
    A tuple of (loss, auxiliary_metrics_dict).
  """
  losses, aux = dpo_loss_fn_per_sample(
      model,
      train_example,
      algorithm=algorithm,
      beta=beta,
      lambda_orpo=lambda_orpo,
      label_smoothing=label_smoothing,
  )
  return losses.mean(), jax.tree.map(jnp.mean, aux)


def _generate_ids_and_masks(
    input_strings: list[str],
    tokenizer: Any,
    max_length: int,
    left_pad: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Generates ids and masks for a list of strings."""
  tokens = [_tokenize(x, tokenizer) for x in input_strings]
  all_input_ids = jnp.array([
      common.pad_to_length(
          x[:max_length],
          target_length=max_length,
          pad_value=tokenizer.pad_id(),
          left=left_pad,
          axis=-1,
      )
      for x in tokens
  ])
  # generate masks
  all_input_mask = (all_input_ids != tokenizer.pad_id()).astype("int32")
  return all_input_ids, all_input_mask


def _tokenize(input_string: str, tokenizer: Any) -> jax.Array:
  """Tokenizes the input string."""
  input_ids = tokenizer.encode(input_string)
  bos_tok = [tokenizer.bos_id()] if tokenizer.bos_id() else []
  input_ids = jnp.array(
    tokenizer.dedup_bos_ids(bos_tok + input_ids), dtype=jnp.int32
  )
  return input_ids


def _preprocess_dict(
    training_input: dict[str, Any],
) -> DataInput | TrainingInput:
  """Wraps input dict with either DataInput or TrainingInput."""

  training_input_fields = [
      field.name for field in dataclasses.fields(DataInput)
  ]
  tokenized_input_fields = [
      field.name for field in dataclasses.fields(TrainingInput)
  ]

  # If the dict contains tokenized fields, we should wrap it with
  # TrainingInput.
  if all(field in training_input for field in tokenized_input_fields):
    return TrainingInput(
        **{field: training_input[field] for field in tokenized_input_fields}
    )
  elif all(field in training_input for field in training_input_fields):
    return DataInput(
        **{field: training_input[field] for field in training_input_fields}
    )
  else:
    raise ValueError(
        "Training input must contain either tokenized fields "
        f"({training_input_fields}) or raw string fields "
        f"({training_input_fields}). Received: {training_input.keys()}."
    )


def process_dpo_record(
    record: dict[str, str | list[str]],
    tokenizer: Any,
    max_prompt_length: int,
    max_response_length: int,
) -> TrainingInput:
  """Processes and tokenizes a single record for DPO training.

  This function takes a dictionary containing a prompt, a chosen response,
  and a rejected response. It tokenizes each text field and creates the
  corresponding attention masks.

  Note: We use a dictionary here, to make it easier to use on any Grain dataset
  with `.map`.

  Args:
      record: A dictionary, containing "prompts", "chosen_responses", and
        "rejected_responses" as keys. The values can be a single string or a
        list of strings.
      tokenizer: The tokenizer to use for converting text into token IDs.
      max_prompt_length: The maximum length for the tokenized prompts. Any
        sequence longer than this will be truncated.
      max_response_length: The maximum length for the tokenized responses. Any
        sequence longer than this will be truncated.

  Returns:
      A `TrainingInput` object.
  """

  prompts = record["prompts"]
  chosen_responses = record["chosen_responses"]
  rejected_responses = record["rejected_responses"]

  unbatched = isinstance(prompts, str)

  if unbatched:
    prompts = [prompts]
  if isinstance(chosen_responses, str):
    chosen_responses = [chosen_responses]
  if isinstance(rejected_responses, str):
    rejected_responses = [rejected_responses]

  # Only prompt is left padded, others are right padded.
  prompt_ids, prompt_mask = _generate_ids_and_masks(
      prompts,
      tokenizer,
      max_prompt_length,
      left_pad=True,
  )
  chosen_ids, chosen_mask = _generate_ids_and_masks(
      chosen_responses, tokenizer, max_response_length, left_pad=False
  )
  rejected_ids, rejected_mask = _generate_ids_and_masks(
      rejected_responses, tokenizer, max_response_length, left_pad=False
  )

  if unbatched:
    prompt_ids = jnp.squeeze(prompt_ids, axis=0)
    chosen_ids = jnp.squeeze(chosen_ids, axis=0)
    rejected_ids = jnp.squeeze(rejected_ids, axis=0)
    prompt_mask = jnp.squeeze(prompt_mask, axis=0)
    chosen_mask = jnp.squeeze(chosen_mask, axis=0)
    rejected_mask = jnp.squeeze(rejected_mask, axis=0)

  return TrainingInput(
      prompt_ids=prompt_ids,
      prompt_mask=prompt_mask,
      chosen_ids=chosen_ids,
      chosen_mask=chosen_mask,
      rejected_ids=rejected_ids,
      rejected_mask=rejected_mask,
  )


DpoTrainingConfig = DPOTrainingConfig
DpoTrainer = DPOTrainer

# ORPO aliases
ORPOTrainingConfig = DPOTrainingConfig
ORPOTrainer = DPOTrainer
OrpoTrainingConfig = DPOTrainingConfig
OrpoTrainer = DPOTrainer
