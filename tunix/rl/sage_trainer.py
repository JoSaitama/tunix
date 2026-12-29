"""Batch or group-conditioned SAGE reference with streaming full-loss edits and fresh-run state."""

from __future__ import annotations

import copy
import json
import math
import os

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from tunix.rl import dtv_flip_trainer as dtv
from tunix.rl import trainer as rl_trainer


def validate_ema_type(ema_type, num_generations):
  if ema_type not in ('batch', 'group'):
    raise ValueError('TUNIX_SAGE_EMA_TYPE must be batch or group.')
  if ema_type == 'group' and num_generations < 2:
    raise ValueError('Group EMA requires at least two completions per prompt.')


def validate_score_objective(objective):
  if objective not in ('policy', 'total'):
    raise ValueError('TUNIX_SAGE_SCORE_OBJECTIVE must be policy or total.')
  return objective


def configuration_from_environment(environ):
  config = dtv.configuration_from_environment(environ)
  if config['scope'] != 'batch' or config['loo'] or config['random_flip_seed'] is not None:
    raise ValueError('SAGE requires the batch launcher without LOO or random flip.')
  ema_type = environ.get('TUNIX_SAGE_EMA_TYPE', 'batch')
  validate_ema_type(ema_type, config['num_generations'])
  beta = float(environ.get('TUNIX_SAGE_EMA_BETA', '0.5'))
  if not math.isfinite(beta) or not 0 <= beta < 1:
    raise ValueError('TUNIX_SAGE_EMA_BETA must be finite and in [0, 1).')
  budget = environ.get('TUNIX_SAGE_BUDGET', 'fraction')
  if budget not in ('fraction', 'all-negative'):
    raise ValueError('TUNIX_SAGE_BUDGET must be fraction or all-negative.')
  return dict(
      score_objective=validate_score_objective(environ.get('TUNIX_SAGE_SCORE_OBJECTIVE', 'policy')),
      ema_type=ema_type, num_generations=config['num_generations'],
      ema_beta=beta, budget=budget, filter_only=config['filter_only'],
      batch_flip_fraction=config['batch_flip_fraction'],
      max_flip_fraction=config['max_flip_fraction'], frequency=config['frequency'],
      decisions_path=config['decisions_path'],
  )


def tree_finite(tree):
  return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))


def tree_norm(tree):
  return jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(jnp.float32)))
                      for x in jax.tree.leaves(tree)))


def update_reference(moment, raw_mean, count, beta):
  next_count = count + 1
  next_moment = jax.tree.map(
      lambda m, g: beta * m + (1 - beta) * g.astype(jnp.float32), moment, raw_mean
  )
  reference = jax.tree.map(
      lambda m: m / (1 - beta ** next_count), next_moment
  )
  return next_moment, next_count, reference


def score_gradient(gradient, reference, *, legacy_dtype=False):
  # beta=0 retains the old DTV leaf multiplication/reduction precision.
  def inner(g, r):
    if legacy_dtype:
      return jnp.sum(g * r.astype(g.dtype))
    return jnp.sum(g.astype(jnp.float32) * r)
  return sum(jax.tree.leaves(jax.tree.map(inner, gradient, reference)))


def select_weights(scores, valid, quota, *, filter_only=False):
  candidates = valid & jnp.isfinite(scores) & (scores < 0)
  order = jnp.argsort(jnp.where(candidates, scores, jnp.inf), stable=True)
  rank = jnp.empty_like(order).at[order].set(jnp.arange(scores.size))
  selected = candidates & (rank < quota)
  weights = jnp.where(valid, jnp.where(selected, 0.0 if filter_only else -1.0, 1.0), 0.0)
  return jax.lax.stop_gradient(weights), selected


class SageState(nnx.Module):
  def __init__(self, parameters):
    self.moment = nnx.Variable(jax.tree.map(
        lambda x: jnp.zeros_like(x, dtype=jnp.float32), parameters))
    self.count = nnx.Variable(jnp.int32(0))
    self.remainder = nnx.Variable(jnp.int32(0))
    self.seen_active = nnx.Variable(jnp.int32(0))
    self.seen_all = nnx.Variable(jnp.int32(0))
    self.edited = nnx.Variable(jnp.int32(0))


class SageTrainer(rl_trainer.Trainer):
  """One EMA and optimizer update for each complete logical batch.

  Existing upstream micro-batches are concatenated as input tokens before the
  trainer step. Gradient passes process one completion at a time, using O(P)
  gradient memory. No N-by-P gradient array or JVP is constructed.
  """

  requires_sequence_mean = True

  def __init__(self, *args, ema_beta=0.5, budget='fraction', filter_only=False,
               batch_flip_fraction=None, max_flip_fraction='0.1', frequency=1,
               decisions_path=None, ema_type='batch', num_generations=0,
               score_objective='policy', **kwargs):
    self.score_objective = validate_score_objective(score_objective)
    self._policy_score_loss_fn = None
    validate_ema_type(ema_type, num_generations)
    self.ema_type = ema_type
    self.num_generations = num_generations
    if not math.isfinite(ema_beta) or not 0 <= ema_beta < 1:
      raise ValueError('SAGE EMA beta must be finite and in [0, 1).')
    if budget not in ('fraction', 'all-negative'):
      raise ValueError('Unsupported SAGE budget.')
    config = copy.copy(kwargs['training_config'])
    self.input_accumulation_steps = config.get_with_default('gradient_accumulation_steps', 1)
    self._pending_batches = []
    self._pending_eval_ds = None
    config.gradient_accumulation_steps = 1
    config.checkpoint_root_directory = None
    kwargs['training_config'] = config
    self.ema_beta = ema_beta
    self.budget = budget
    self.filter_only = filter_only
    self.frequency = dtv.flip_frequency(frequency)
    self.quota_policy = ('cumulative_floor_no_catchup' if batch_flip_fraction is None
                         else 'batch_nearest_even')
    self.numerator, self.denominator = dtv.ratio_terms(
        max_flip_fraction if batch_flip_fraction is None else batch_flip_fraction)
    self.decisions_path = decisions_path
    super().__init__(*args, **kwargs)
    parameters = nnx.to_pure_dict(nnx.state(
        self.model, nnx.LoRAParam if self._lora_enabled else nnx.Param))
    self.optimizer.sage = SageState(parameters)
    if decisions_path:
      os.makedirs(os.path.dirname(os.path.abspath(decisions_path)), exist_ok=True)

  def with_policy_score_loss_fn(self, loss_fn, *, has_aux=False):
    # GRPOLearner supplies its existing GRPO loss with only KL disabled.
    if self.score_objective == 'policy':
      if not has_aux:
        raise ValueError('SAGE expects the GRPO policy loss with auxiliary metrics.')
      self.clear_jit_cache()
      self._policy_score_loss_fn = loss_fn

  @property
  def iter_steps(self):
    return self._iter_steps * self.input_accumulation_steps + len(self._pending_batches)

  def train(self, train_ds, eval_ds=None, skip_jit=False):
    if self.input_accumulation_steps == 1:
      return super().train(train_ds, eval_ds, skip_jit)
    # RLLearner may pass one micro-batch per call, so buffer across calls.
    for micro_batch in train_ds:
      self._pending_batches.append(micro_batch)
      if self._pending_eval_ds is None:
        self._pending_eval_ds = eval_ds
      if len(self._pending_batches) == self.input_accumulation_steps:
        logical_batch = jax.tree.map(
            lambda *arrays: jnp.concatenate(arrays, axis=0), *self._pending_batches)
        evaluation = self._pending_eval_ds
        self._pending_batches, self._pending_eval_ds = [], None
        super().train([logical_batch], evaluation, skip_jit)

  def close(self):
    if self._pending_batches:
      raise ValueError('Incomplete SAGE logical optimizer batch at shutdown.')
    return super().close()

  def _train_step(self, model, optimizer, inputs):
    inputs = self.gen_model_input_fn(inputs)
    n = jax.tree.leaves(inputs)[0].shape[0]
    if n == 0:
      raise ValueError('SAGE requires a nonempty completion batch.')
    example = inputs.get('train_example') if isinstance(inputs, dict) else inputs
    mask = getattr(example, 'completion_mask', None)
    valid = jnp.ones(n, dtype=bool) if mask is None else jnp.any(mask != 0, axis=-1)
    population = jnp.sum(valid)
    denominator = jnp.maximum(population, 1)
    wrt = nnx.LoRAParam if self._lora_enabled else nnx.Param
    template = nnx.state(model, wrt)
    parameters = nnx.to_pure_dict(template)
    zero = jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.float32), parameters)

    policy_score = self.score_objective == 'policy'
    if policy_score and self._policy_score_loss_fn is None:
      raise RuntimeError('SAGE policy scoring requires the GRPO policy loss hook.')

    graphdef, trainable, frozen = nnx.split(model, wrt, ...)
    trainable_structure = jax.tree.structure(trainable)
    frozen_structure = jax.tree.structure(frozen)
    trainable_arrays = tuple(jax.tree.leaves(trainable))
    frozen_arrays = tuple(jax.tree.leaves(frozen))

    def functional_loss(parameter_arrays, backbone_arrays, item, *, scoring=False):
      # Raw JAX transforms must capture arrays, not live NNX Variables. Rebuild
      # both states inside this trace so nested nnx.jit model forwards can
      # merge their state without mutating a Param created in an outer trace.
      parameter_state = jax.tree.unflatten(trainable_structure, parameter_arrays)
      backbone_state = jax.tree.unflatten(frozen_structure, backbone_arrays)
      merged = nnx.merge(graphdef, parameter_state, backbone_state)
      fn = self._policy_score_loss_fn if scoring and policy_score else self.loss_fn
      return fn(merged, **item) if isinstance(item, dict) else fn(merged, item)

    grad_fn = jax.value_and_grad(functional_loss, has_aux=True)

    def sample(i, scoring=False):
      item = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, i, 1, axis=0), inputs)
      (loss, aux), gradient = grad_fn(trainable_arrays, frozen_arrays, item, scoring=scoring)
      return loss, aux, nnx.to_pure_dict(jax.tree.unflatten(trainable_structure, gradient))

    def masked_sampler(scoring):
      # Policy and full losses can have different auxiliary dtypes.
      def one(i):
        return sample(i, scoring=scoring)
      shape = jax.eval_shape(lambda: one(0))
      return lambda i: jax.lax.cond(
          valid[i], one, lambda _: jax.tree.map(
              lambda x: jnp.zeros(x.shape, x.dtype), shape), i)

    valid_sample = masked_sampler(False)
    score_sample = masked_sampler(True) if policy_score else valid_sample

    def collect(total, i):
      loss, aux, g = score_sample(i)
      return jax.tree.map(lambda s, x: s + x.astype(jnp.float32), total, g), (loss, aux)

    state = optimizer.sage
    old_moment, old_count = state.moment.get_value(), state.count[...]
    enabled = (old_count % self.frequency) == 0

    def score_rows(indices, ref):
      def score_one(_, i):
        _, _, gradient = score_sample(i)
        score = score_gradient(gradient, ref, legacy_dtype=self.ema_beta == 0)
        return None, score

      return jax.lax.cond(
          enabled, lambda: jax.lax.scan(score_one, None, indices)[1].astype(jnp.float32),
          lambda: jnp.zeros(indices.shape, dtype=jnp.float32))

    layout_ok = refs_ok = jnp.bool_(True)
    if self.ema_type == 'group':
      size = self.num_generations
      prompts = getattr(example, 'prompt_ids', None)
      if n % size or prompts is None or prompts.shape[0] != n:
        raise ValueError('Group EMA requires complete contiguous groups with prompt_ids.')
      groups = jnp.arange(n).reshape(-1, size)
      prompt_rows = prompts.reshape(n // size, size, -1)
      members = valid.reshape(-1, size)
      first = jnp.argmax(members, axis=1)
      anchor = prompt_rows[jnp.arange(n // size), first]
      layout_ok = jnp.all(~members | jnp.all(prompt_rows == anchor[:, None], axis=-1))

      def process_group(running, indices):
        # Preserve the flat FP32 summation order for the global history.
        def collect_both(carry, i):
          loss, aux, g = score_sample(i)
          def add(acc):
            return jax.tree.map(lambda s, x: s + x.astype(jnp.float32), acc, g)
          return (add(carry[0]), add(carry[1])), (loss, aux)

        (running, subtotal), outputs = jax.lax.scan(collect_both, (running, zero), indices)
        num_valid = jnp.sum(valid[indices])
        local = jax.tree.map(lambda g: g / jnp.maximum(num_valid, 1), subtotal)
        # Temporary reference only. All groups read the SAME pre-step history.
        _, _, ref = update_reference(old_moment, local, old_count, self.ema_beta)
        ref = jax.tree.map(jax.lax.stop_gradient, ref)
        return running, (outputs, score_rows(indices, ref), tree_norm(ref), tree_finite(ref))

      total, (group_outputs, grouped_scores, group_norms, ok) = jax.lax.scan(
          process_group, zero, groups)
      losses, sample_aux = jax.tree.map(
          lambda x: x.reshape((n,) + x.shape[2:]), group_outputs)
      scores = grouped_scores.reshape(n)
      refs_ok = jnp.all(ok)
    else:
      total, (losses, sample_aux) = jax.lax.scan(collect, zero, jnp.arange(n))

    raw_mean = jax.tree.map(lambda g: g / denominator, total)
    moment, count, reference = update_reference(old_moment, raw_mean, old_count, self.ema_beta)
    reference = jax.tree.map(jax.lax.stop_gradient, reference)
    if self.ema_type == 'batch':
      scores = score_rows(jnp.arange(n), reference)
    remainder = state.remainder[...]
    if self.budget == 'all-negative':
      quota, next_remainder = population, remainder
    elif self.quota_policy == 'batch_nearest_even':
      quota = 2 * jnp.minimum((population * self.numerator + self.denominator)
                             // (2 * self.denominator), population // 2)
      next_remainder = remainder
    else:
      quota, next_remainder = jnp.divmod(population * self.numerator + remainder,
                                        self.denominator)
    quota = jnp.where(enabled, quota, 0)

    weights, selected = select_weights(scores, valid, quota, filter_only=self.filter_only)
    retained = jnp.sum(weights > 0) if self.filter_only else population
    update_denominator = jnp.maximum(retained, 1)

    def metrics(losses, sample_aux):
      loss = jnp.sum(weights * losses) / update_denominator
      raw_loss = jnp.sum(losses) / denominator
      aux_weights = (weights > 0) if self.filter_only else valid
      aux = jax.tree.map(lambda x: jnp.sum(x * aux_weights) / update_denominator, sample_aux)
      return loss, raw_loss, aux

    def signed_pass():
      def add(total, i):
        full_loss, full_aux, g = valid_sample(i)
        summed = jax.tree.map(lambda s, x: s + weights[i] * x.astype(jnp.float32), total, g)
        return summed, (full_loss, full_aux)
      summed, outputs = jax.lax.scan(add, zero, jnp.arange(n))
      def normalize(g, p):
        # Existing filter sums in the gradient dtype before dividing; flip
        # uses a mean with FP32 accumulation for BF16 leaves.
        if self.filter_only:
          return (g.astype(p.dtype) / update_denominator).astype(p.dtype)
        return (g / update_denominator).astype(p.dtype)
      return jax.tree.map(normalize, summed, parameters), metrics(*outputs)

    def ordinary_pass():
      # Keep vanilla batch differentiation. Policy-only diagnostics must never
      # replace the full training loss or its KL metric.
      (loss, aux), gradient = grad_fn(trainable_arrays, frozen_arrays, inputs)
      stats = (loss, loss, aux) if policy_score else metrics(losses, sample_aux)
      return nnx.to_pure_dict(jax.tree.unflatten(trainable_structure, gradient)), stats

    direction, (loss, raw_loss, aux) = jax.lax.cond(
        jnp.any(selected) | ~jnp.all(valid), signed_pass, ordinary_pass)
    finite = (layout_ok & refs_ok & (population > 0)
              & tree_finite((losses, raw_loss, raw_mean, moment, reference, direction))
              & jnp.isfinite(loss))

    def commit(model, optimizer):
      # A finite score is not required; a finite loss/gradient/EMA is required.
      gradients = nnx.state(model, wrt)
      nnx.replace_by_pure_dict(gradients, direction)
      optimizer.update(model, gradients)
      optimizer.sage.moment.set_value(moment)
      optimizer.sage.count[...] = count
      optimizer.sage.remainder[...] = jnp.where(enabled, next_remainder, remainder)
      optimizer.sage.seen_all[...] += population
      optimizer.sage.seen_active[...] += jnp.where(enabled, population, 0)
      optimizer.sage.edited[...] += jnp.sum(selected)

    nnx.cond(finite, commit, lambda model, optimizer: None, model, optimizer)
    def fail(_):
      def raise_error(aligned):
        if not aligned:
          raise ValueError('Group EMA found mixed prompt_ids in a completion group.')
        raise FloatingPointError('SAGE: nonfinite loss, raw/update gradient or EMA; state not advanced.')
      jax.debug.callback(raise_error, layout_ok)
    jax.lax.cond(finite, lambda _: None, fail, None)
    aux.update(
        skipped_samples=jnp.sum(selected) if self.filter_only else jnp.int32(0),
        self_inf_kept_fraction=retained / denominator if self.filter_only else jnp.float32(1),
        sage_raw_loss=raw_loss, sage_enabled=enabled, sage_quota=quota,
        sage_count=jnp.sum(selected), sage_fraction=jnp.sum(selected) / denominator,
        sage_ema_step=count, sage_raw_mean_norm=tree_norm(raw_mean),
        sage_ema_norm=tree_norm(moment), sage_reference_norm=tree_norm(reference),
        sage_nonfinite_scores=jnp.sum(valid & ~jnp.isfinite(scores)),
        sage_active_fraction=state.edited[...] / jnp.maximum(state.seen_active[...], 1),
        sage_cumulative_fraction=state.edited[...] / jnp.maximum(state.seen_all[...], 1),
        sage_scores=scores, sage_weights=weights, sage_valid=valid,
    )
    if self.ema_type == 'group':
      aux['sage_group_reference_norms'] = group_norms
    return loss, aux

  def _post_process_train_step(self, aux):
    scores, weights, valid = (np.asarray(aux.pop('sage_' + key))
                              for key in ('scores', 'weights', 'valid'))
    group_norms = aux.pop('sage_group_reference_norms', None)
    if self.decisions_path:
      enabled = bool(aux['sage_enabled'])
      record = dict(
          method='sage', edit='filter' if self.filter_only else 'flip',
          ema_beta=self.ema_beta, score_objective=self.score_objective, edit_application='full',
          scope=self.ema_type, ema_type=self.ema_type, quota_scope='batch',
          num_generations=self.num_generations, frequency=self.frequency, quota_policy=self.quota_policy,
          budget=self.budget, configured_fraction=self.numerator / self.denominator,
          valid=valid.tolist(), selected_indices=np.flatnonzero(valid & (weights != 1)).tolist(),
          scores=[float(s) if np.isfinite(s) else None for s in scores] if enabled else None,
          nonfinite_score_indices=np.flatnonzero(valid & ~np.isfinite(scores)).tolist(),
          weights=weights.tolist(),
          **{key: np.asarray(value).item() if np.isfinite(value) else None
             for key, value in aux.items() if key.startswith('sage_')},
      )
      if group_norms is not None:
        record['sage_group_reference_norms'] = [
            float(x) if any(rows) and np.isfinite(x) else None
            for x, rows in zip(np.asarray(group_norms), valid.reshape(-1, self.num_generations))]
      with open(self.decisions_path, 'a', encoding='utf-8') as output:
        output.write(json.dumps(record, allow_nan=False) + '\n')
    for key in aux:
      if key.startswith('sage_'):
        self.rl_metrics_to_log.setdefault(key, np.mean)
    super()._post_process_train_step(aux)
