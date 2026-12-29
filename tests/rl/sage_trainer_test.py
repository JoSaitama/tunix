"""SAGE fixed-input numerical oracles with an optional isolated Trainer import."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from flax import nnx
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[2]


def load_modules():
  if os.environ.get('TUNIX_SAGE_TEST_ISOLATED') != '1':
    from tunix.rl import sage_trainer
    from tunix.rl import dtv_flip_trainer
    return sage_trainer, dtv_flip_trainer, None
  os.environ['TUNIX_FLIP_TEST_ISOLATED'] = '1'
  spec = importlib.util.spec_from_file_location('dtv_tests', ROOT / 'tests/rl/dtv_flip_trainer_test.py')
  old = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(old)
  source = ROOT / 'tunix/rl/sage_trainer.py'
  tree = ast.parse(source.read_text())
  tree.body = [node for node in tree.body if not (
      isinstance(node, ast.ImportFrom) and node.module == 'tunix.rl')]
  base = type('IsolatedTrainer', (), {'_post_process_train_step': lambda self, aux: None})
  namespace = {'dtv': old.flip, 'rl_trainer': SimpleNamespace(Trainer=base)}
  exec(compile(tree, str(source), 'exec'), namespace)
  return SimpleNamespace(**namespace), old.flip, old


sage, dtv, legacy = load_modules()


@struct.dataclass
class Example:
  completion_ids: object
  completion_mask: object
  prompt_ids: object
  advantages: object
  old_per_token_logps: object
  ref_per_token_logps: object


class Model(nnx.Module):
  def __init__(self, dtype=jnp.float32):
    self.weight = nnx.Param(jnp.asarray([0.4, -0.2], dtype))


def loss_fn(model, x, kl):
  w = model.weight[...]
  policy = jnp.sum(x * w, axis=-1)
  penalty = kl * jnp.sum(w * w) / 2
  return jnp.mean(policy + penalty), {'kl': jnp.mean(penalty)}


def batch():
  return dict(x=jnp.asarray([[2., 1.], [-3., 1.], [1., 2.], [-1., -3.]]),
              kl=jnp.asarray([.08, .16, .04, .08]))


def make_trainer(model, beta=.5, filter_only=False, fraction='0.5', frequency=1):
  trainer = object.__new__(sage.SageTrainer)
  trainer.score_objective = 'total'  # Legacy full-gradient oracles.
  trainer.ema_type, trainer.num_generations = 'batch', 4
  trainer.ema_beta, trainer.budget = beta, 'fraction'
  trainer.filter_only, trainer.frequency = filter_only, frequency
  trainer.quota_policy = 'batch_nearest_even'
  trainer.numerator, trainer.denominator = dtv.ratio_terms(fraction)
  trainer.decisions_path = None
  trainer._lora_enabled, trainer._has_aux = False, True
  trainer.gen_model_input_fn = lambda x: x
  trainer.loss_fn = loss_fn
  trainer.rl_metrics_to_log = {}
  optimizer = nnx.Optimizer(model, optax.adamw(1e-3, weight_decay=.1), wrt=nnx.Param)
  optimizer.sage = sage.SageState(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
  return trainer, optimizer


def snapshot(model):
  return jax.tree.map(lambda x: np.asarray(x).copy(), nnx.to_pure_dict(nnx.state(model)))


def assert_trees(test, left, right, **kwargs):
  a, ta = jax.tree.flatten(left)
  b, tb = jax.tree.flatten(right)
  test.assertEqual(ta, tb)
  for x, y in zip(a, b):
    np.testing.assert_allclose(x, y, **kwargs)


class SageTest(unittest.TestCase):
  def test_ema_type_config(self):
    self.assertEqual(sage.configuration_from_environment({})['ema_type'], 'batch')
    self.assertEqual(sage.configuration_from_environment({})['score_objective'], 'policy')
    self.assertEqual(sage.configuration_from_environment(
        {'TUNIX_SAGE_SCORE_OBJECTIVE': 'total'})['score_objective'], 'total')
    with self.assertRaises(ValueError):
      sage.configuration_from_environment({'TUNIX_SAGE_SCORE_OBJECTIVE': 'typo'})
    env = {'TUNIX_SAGE_EMA_TYPE': 'group', 'TUNIX_GRPO_NUM_GENERATIONS': '4'}
    self.assertEqual(sage.configuration_from_environment(env)['num_generations'], 4)
    for bad in ({'TUNIX_SAGE_EMA_TYPE': 'group'}, {'TUNIX_SAGE_EMA_TYPE': 'typo'}):
      with self.assertRaises(ValueError):
        sage.configuration_from_environment(bad)

  def test_group_ema_4x4_against_independent_signed_adam(self):
    # First group has three negative scores. The quota is shared across groups.
    prompts = jnp.repeat(jnp.arange(4), 4)[:, None]
    x = jnp.array([[-1., 0], [-2., 0], [-3., 0], [10., 0],
                   [0, -1], [0, 4], [0, -2], [0, 3],
                   [2, 2], [3, 3], [-2, -2], [1, 1],
                   [-2, 0], [-3, 0], [1, 0], [1, 0]])
    for beta in (.5, 0.):
      model, oracle = Model(), Model()
      trainer, optimizer = make_trainer(model, beta=beta, fraction='0.2', frequency=2)
      trainer.ema_type = 'group'
      trainer.gen_model_input_fn = lambda x: {'train_example': x}
      trainer.loss_fn = lambda m, train_example: loss_fn(
          m, train_example.completion_ids, train_example.advantages)
      expected = nnx.Optimizer(oracle, optax.adamw(.001, weight_decay=.1), wrt=nnx.Param)
      step = nnx.jit(trainer._train_step, donate_argnames=('optimizer',))
      history = np.zeros(2)
      for t in range(1, 6):
        mask = jnp.arange(16) < (16 if t < 3 else 11)
        item = Example(x + .1*t, mask[:, None], prompts, jnp.arange(16)*.02, None, None)
        g = np.asarray(item.completion_ids + item.advantages[:, None]*oracle.weight[...])
        g = g * np.asarray(mask[:, None])
        counts = np.asarray(mask).reshape(4, 4).sum(1)
        local = g.reshape(4, 4, 2).sum(1) / np.maximum(counts[:, None], 1)
        refs = (beta*history + (1-beta)*local) / (1-beta**t)
        scores = (g * refs.repeat(4, axis=0)).sum(1)
        history = beta*history + (1-beta)*g.sum(0)/counts.sum()
        quota = (4 if t < 3 else 2) if t % 2 else 0
        chosen = np.argsort(scores, kind='stable')[:min(quota, int((scores < 0).sum()))]
        weights = np.asarray(mask, dtype=float)
        weights[chosen] = -1
        def signed(m):
          values, _ = jax.vmap(loss_fn, in_axes=(None, 0, 0))(
              m, item.completion_ids, item.advantages)
          return jnp.sum(values * jnp.asarray(weights)) / mask.sum()

        direction = nnx.grad(signed, argnums=nnx.DiffState(0, nnx.Param))(oracle)
        expected.update(oracle, direction)
        _, aux = step(model, optimizer, item)
        np.testing.assert_allclose(aux['sage_scores'], scores if t % 2 else 0, atol=3e-6)
        np.testing.assert_array_equal(aux['sage_weights'], weights)
        self.assertEqual(int(aux['sage_quota']), quota)
        self.assertEqual(int(optimizer.sage.count[...]), t)
        np.testing.assert_allclose(optimizer.sage.moment.get_value()['weight'], history, atol=1e-6)
        np.testing.assert_allclose(model.weight[...], oracle.weight[...], atol=1e-6)
        assert_trees(self, nnx.to_pure_dict(nnx.state(optimizer.opt_state)),
                     nnx.to_pure_dict(nnx.state(expected.opt_state)), atol=1e-6)
        if t == 1:
          self.assertEqual(len(chosen), 4)
          with tempfile.TemporaryDirectory() as folder:
            trainer.decisions_path = str(Path(folder) / 'decisions.jsonl')
            trainer._post_process_train_step(aux)
            record = json.loads(Path(trainer.decisions_path).read_text())
            self.assertEqual(record['ema_type'], 'group')
            np.testing.assert_allclose(record['sage_group_reference_norms'],
                                       np.linalg.norm(refs, axis=1), atol=1e-6)

  def test_policy_grpo_tied_rewards_keep_kl_and_match_dtv_group_filter(self):
    if legacy is None:
      from tunix.rl import common, self_inf_trainer
      from tunix.rl.grpo.grpo_learner import compute_advantages, grpo_loss_fn
    else:
      grpo_loss_fn, common = legacy.load_grpo_loss()
      self_inf_trainer = legacy.ordinary
      source = ROOT / 'tunix/rl/grpo/grpo_learner.py'
      node = next(n for n in ast.parse(source.read_text()).body
                  if isinstance(n, ast.FunctionDef) and n.name == 'compute_advantages')
      node.decorator_list = []
      namespace = dict(np=np)
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
      compute_advantages = namespace['compute_advantages']

    cfg = dict(epsilon=.2, loss_algo='grpo', loss_agg_mode='sequence-mean-token-mean')
    def full(model, train_example):
      return grpo_loss_fn(model, train_example, SimpleNamespace(beta=.08, **cfg), 0, 1)
    def policy(model, train_example):
      return grpo_loss_fn(model, train_example, SimpleNamespace(beta=0., **cfg), 0, 1)
    def logps(model, completion_tokens, **kwargs):
      return -.1 * model.weight[0] * completion_tokens - .07 * model.weight[1]

    tokens = jnp.tile(jnp.array([[2, 3], [3, 4], [4, 5], [5, 6]]), (4, 1))
    rewards = np.array([2.]*4 + [1., 2., 3., 4.]*3, dtype=np.float32)
    adv = jnp.asarray(compute_advantages(rewards, 4))
    np.testing.assert_array_equal(adv[:4], 0.)
    example = Example(tokens, tokens != 0, jnp.arange(4).repeat(4)[:, None],
                      adv, None, jnp.full(tokens.shape, -.75))
    def prepare(model, filtering=False):
      trainer, opt = make_trainer(model, beta=0., filter_only=filtering)
      trainer.loss_fn = full
      trainer.score_objective = 'policy'
      trainer.gen_model_input_fn = lambda x: {'train_example': x}
      with mock.patch.object(trainer, 'clear_jit_cache', create=True):
        trainer.with_policy_score_loss_fn(policy, has_aux=True)
      trainer.ema_type, trainer.budget = 'group', 'all-negative'
      return trainer, opt

    with mock.patch.object(common, 'compute_per_token_logps', side_effect=logps):
      # Exercise the actual DTV masking/normalization with its policy hook.
      dtv_model = Model()
      dtv_opt = nnx.Optimizer(dtv_model, optax.adamw(.001, weight_decay=.1), wrt=nnx.Param)
      old = object.__new__(self_inf_trainer.SelfInfTrainer)
      old._lora_enabled, old._has_aux = False, True
      old.scope, old.num_generations, old.dot_threshold = 'group', 4, 0.
      old.gen_model_input_fn = lambda x: {'train_example': x}
      old.loss_fn = full
      old._with_score_loss_fn(policy, has_aux=True)
      _, dtv_aux = old._train_step(dtv_model, dtv_opt, example)
      self.assertGreater(int(dtv_aux['skipped_samples']), 0)
      for filtering in (False, True):
        model = Model()
        trainer, opt = prepare(model, filtering)
        grads = jax.vmap(nnx.grad(policy, argnums=nnx.DiffState(0, nnx.Param),
                                  has_aux=True), in_axes=(None, 0))(model, example)[0]
        scores = dtv.alignment_scores(grads, scope='group', num_generations=4)
        loss, aux = nnx.jit(trainer._train_step)(model, opt, example)
        np.testing.assert_allclose(aux['sage_scores'], scores, atol=1e-7)
        np.testing.assert_array_equal(aux['sage_scores'][:4], 0.)
        np.testing.assert_array_equal(aux['sage_weights'][:4], 1.)
        self.assertEqual(int(aux['sage_count']), int(dtv_aux['skipped_samples']))
        self.assertEqual(int(opt.sage.seen_all[...]), 16)
        if filtering:
          assert_trees(self, snapshot(model), snapshot(dtv_model), atol=1e-6)
          assert_trees(self, snapshot(opt)['opt_state'], snapshot(dtv_opt)['opt_state'], atol=1e-6)
        else:
          self.assertTrue(jnp.any(aux['sage_weights'] == -1))
          oracle = Model()
          def signed(m):
            values = jax.vmap(full, in_axes=(None, 0))(m, example)[0]
            return jnp.mean(values * jnp.where(scores < 0, -1., 1.))
          expected_loss, gradient = nnx.value_and_grad(signed)(oracle)
          oracle_opt = nnx.Optimizer(oracle, optax.adamw(.001, weight_decay=.1), wrt=nnx.Param)
          oracle_opt.update(oracle, gradient)
          np.testing.assert_allclose(loss, expected_loss, atol=1e-6)
          assert_trees(self, snapshot(opt)['opt_state'], snapshot(oracle_opt)['opt_state'], atol=1e-6)

      # A completely tied batch still updates via KL with a nonzero EMA history.
      model = Model()
      trainer, opt = prepare(model)
      trainer.ema_type, trainer.ema_beta = 'batch', .5
      step = nnx.jit(trainer._train_step)
      step(model, opt, example)
      prev = opt.sage.moment.get_value()['weight'].copy()
      self.assertGreater(float(jnp.linalg.norm(prev)), 0)
      tied = example.replace(advantages=jnp.zeros_like(adv))
      expected_loss, expected_aux = full(model, tied)
      loss, aux = step(model, opt, tied)
      np.testing.assert_array_equal(aux['sage_scores'], 0.)
      np.testing.assert_array_equal(aux['sage_weights'], 1.)
      np.testing.assert_allclose(opt.sage.moment.get_value()['weight'], .5 * prev, atol=1e-7)
      self.assertGreater(float(loss), 0)
      np.testing.assert_allclose(loss, expected_loss, atol=1e-7)
      np.testing.assert_allclose(aux['kl'], expected_aux['kl'], atol=1e-6)

  def test_policy_history_ignores_kl_even_between_edits(self):
    def policy(model, x, kl):
      return loss_fn(model, x, jnp.zeros_like(kl))

    model = Model()
    trainer, opt = make_trainer(model, frequency=2)
    trainer.score_objective = 'policy'
    trainer._policy_score_loss_fn = None
    with self.assertRaisesRegex(RuntimeError, 'policy loss hook'):
      trainer._train_step(model, opt, batch())
    trainer._policy_score_loss_fn = policy
    step = nnx.jit(trainer._train_step)
    moment = np.zeros(2)
    with tempfile.TemporaryDirectory() as folder:
      trainer.decisions_path = str(Path(folder) / 'policy.jsonl')
      for t, scale in enumerate([1., 2., -1.], 1):
        b = batch()
        b['x'] *= scale
        b['kl'] *= 1000 if t == 2 else 1
        moment = .5 * moment + .5 * np.mean(b['x'], axis=0)
        scores = np.asarray(b['x']) @ moment / (1 - .5**t)
        _, aux = step(model, opt, b)
        np.testing.assert_allclose(aux['sage_scores'], scores if t % 2 else 0., atol=1e-6)
        np.testing.assert_allclose(opt.sage.moment.get_value()['weight'], moment, atol=1e-6)
        self.assertGreater(float(aux['kl']), 0)
        trainer._post_process_train_step(aux)
      for line in Path(trainer.decisions_path).read_text().splitlines():
        row = json.loads(line)
        self.assertEqual((row['score_objective'], row['edit_application']), ('policy', 'full'))

  def test_ema_three_steps(self):
    mean = [jnp.array([1., -2.]), jnp.array([-3., 4.]), jnp.array([5., 6.])]
    moment, count = jnp.zeros(2), jnp.int32(0)
    expected = [mean[0], (mean[0] + 2*mean[1])/3, (mean[0] + 2*mean[1] + 4*mean[2])/7]
    for g, r in zip(mean, expected):
      moment, count, reference = sage.update_reference(moment, g, count, .5)
      np.testing.assert_allclose(reference, r, rtol=1e-6)
      self.assertEqual(moment.dtype, jnp.float32)

  def test_multistep_ema_flip_filter_against_explicit_gradient_oracle(self):
    for filter_only in (False, True):
      for frequency in (1, 2):
        model, oracle = Model(), Model()
        trainer, _ = make_trainer(model, filter_only=filter_only, frequency=frequency)
        transformation = optax.chain(optax.clip_by_global_norm(.1),
                                      optax.adamw(.001, weight_decay=.1))
        optimizer = nnx.Optimizer(model, transformation, wrt=nnx.Param)
        optimizer.sage = sage.SageState(nnx.to_pure_dict(nnx.state(model, nnx.Param)))
        expected_optimizer = nnx.Optimizer(oracle, transformation, wrt=nnx.Param)
        expected_moment = jnp.zeros(2)
        step = nnx.jit(trainer._train_step)
        for update in range(1, 9):
          data = batch()
          data['x'] = data['x'] * (1 + update / 9)
          data['kl'] = data['kl'] * (30 if update == 4 else update)
          gradient = nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param), has_aux=True)
          g = jax.vmap(gradient, in_axes=(None, 0, 0))(
              oracle, data['x'], data['kl'])[0]['weight'][...]
          expected_moment = .5 * expected_moment + .5 * jnp.mean(g, axis=0)
          reference = expected_moment / (1 - .5**update)
          scores = jnp.sum(g * reference, axis=1)
          active = (update - 1) % frequency == 0
          selected = sorted((i for i in range(4) if float(scores[i]) < 0),
                            key=lambda i: (float(scores[i]), i))[:2] if active else []
          weights = jnp.ones(4).at[jnp.asarray(selected, jnp.int32)].set(0 if filter_only else -1)
          denominator = max(4 - len(selected), 1) if filter_only else 4
          direction = nnx.state(oracle, nnx.Param)
          nnx.replace_by_pure_dict(direction, {'weight': jnp.sum(g * weights[:, None], axis=0) / denominator})
          expected_optimizer.update(oracle, direction)
          _, aux = step(model, optimizer, data)
          np.testing.assert_allclose(aux['sage_scores'], scores if active else 0, rtol=2e-5, atol=2e-6)
          np.testing.assert_array_equal(aux['sage_weights'], weights)
          self.assertEqual(int(optimizer.sage.count[...]), update)
          np.testing.assert_allclose(optimizer.sage.moment.get_value()['weight'], expected_moment,
                                     rtol=2e-5, atol=2e-6)
          np.testing.assert_allclose(model.weight[...], oracle.weight[...], rtol=2e-5, atol=2e-6)
          assert_trees(self, nnx.to_pure_dict(nnx.state(optimizer.opt_state)),
                       nnx.to_pure_dict(nnx.state(expected_optimizer.opt_state)), rtol=2e-5, atol=2e-7)

  def test_beta_zero_matches_old_dtv_and_adam(self):
    for filter_only in (False, True):
      for dtype in (jnp.float32, jnp.bfloat16):
        with self.subTest(filter=filter_only, dtype=dtype):
          model, oracle = Model(dtype), Model(dtype)
          trainer, optimizer = make_trainer(model, beta=0, filter_only=filter_only)
          data = batch()
          grads = jax.vmap(nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param),
                                     has_aux=True), in_axes=(None, 0, 0))(oracle, data['x'], data['kl'])[0]
          scores = dtv.alignment_scores(grads)
          weights = dtv._lowest_negative_weights(scores, 2)
          if filter_only:
            weights = (weights > 0).astype(jnp.float32)
            direction = dtv._kept_mean(grads, weights)
          else:
            direction = dtv.signed_mean(grads, weights)
          expected_optimizer = nnx.Optimizer(oracle, optax.adamw(1e-3, weight_decay=.1), wrt=nnx.Param)
          expected_optimizer.update(oracle, direction)
          _, aux = nnx.jit(trainer._train_step)(model, optimizer, data)
          np.testing.assert_allclose(aux['sage_scores'], scores, rtol=.02 if dtype == jnp.bfloat16 else 1e-6)
          np.testing.assert_array_equal(aux['sage_weights'], weights)
          np.testing.assert_allclose(model.weight[...], oracle.weight[...], rtol=.01 if dtype == jnp.bfloat16 else 1e-6)
          assert_trees(self, nnx.to_pure_dict(nnx.state(optimizer.opt_state)),
                       nnx.to_pure_dict(nnx.state(expected_optimizer.opt_state)), rtol=.02, atol=1e-6)

  def test_streamed_edit_matches_signed_loss(self):
    for filter_only in (False, True):
      model, oracle = Model(), Model()
      trainer, optimizer = make_trainer(model, filter_only=filter_only)
      expected_optimizer = nnx.Optimizer(oracle, optax.adamw(1e-3, weight_decay=.1), wrt=nnx.Param)
      _, aux = nnx.jit(trainer._train_step)(model, optimizer, batch())
      weights = aux['sage_weights']

      def signed(model):
        data = batch()
        values, _ = jax.vmap(loss_fn, in_axes=(None, 0, 0))(model, data['x'], data['kl'])
        denominator = jnp.maximum(jnp.sum(weights > 0), 1) if filter_only else len(weights)
        return jnp.sum(weights * values) / denominator

      gradient = nnx.grad(signed, argnums=nnx.DiffState(0, nnx.Param))(oracle)
      expected_optimizer.update(oracle, gradient)
      np.testing.assert_allclose(model.weight[...], oracle.weight[...], rtol=1e-6)
      assert_trees(self, nnx.to_pure_dict(nnx.state(optimizer.opt_state)),
                   nnx.to_pure_dict(nnx.state(expected_optimizer.opt_state)), rtol=1e-6, atol=1e-8)

  def test_zero_budget_matches_vanilla(self):
    model, oracle = Model(), Model()
    trainer, optimizer = make_trainer(model, fraction='0')
    other = nnx.Optimizer(oracle, optax.adamw(1e-3, weight_decay=.1), wrt=nnx.Param)
    step = nnx.jit(trainer._train_step)

    @nnx.jit
    def vanilla(model, optimizer, data):
      g = nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param), has_aux=True)(model, **data)[0]
      optimizer.update(model, g)

    for _ in range(3):
      step(model, optimizer, batch())
      vanilla(oracle, other, batch())
    np.testing.assert_array_equal(model.weight[...], oracle.weight[...])
    assert_trees(self, nnx.to_pure_dict(nnx.state(optimizer.opt_state)),
                 nnx.to_pure_dict(nnx.state(other.opt_state)), rtol=1e-6, atol=1e-8)
    self.assertEqual(int(optimizer.sage.count[...]), 3)

  def test_frequency_advances_raw_ema_on_skipped_update(self):
    model = Model()
    trainer, optimizer = make_trainer(model, frequency=2)
    step = nnx.jit(trainer._train_step)
    expected_moment = jnp.zeros(2)
    for t in range(1, 4):
      before = nnx.to_pure_dict(nnx.grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param),
                                      has_aux=True)(model, **batch())[0])['weight']
      expected_moment = .5*expected_moment + .5*before
      _, aux = step(model, optimizer, batch())
      self.assertEqual(bool(aux['sage_enabled']), t % 2 == 1)
      self.assertEqual(int(optimizer.sage.count[...]), t)
      np.testing.assert_allclose(optimizer.sage.moment.get_value()['weight'], expected_moment, rtol=1e-6)

  def test_score_only_nonfinite_and_stable_ties(self):
    scores = jnp.array([float('nan'), -2., -2., float('inf'), 0., -1.])
    weights, selected = sage.select_weights(scores, jnp.ones(6, bool), 1)
    np.testing.assert_array_equal(weights, [1, -1, 1, 1, 1, 1])
    self.assertEqual(int(selected.sum()), 1)

  def test_nonfinite_loss_leaves_model_adam_ema_untouched(self):
    for compiled in (False, True):
      model = Model()
      trainer, optimizer = make_trainer(model)
      before_model, before_optimizer = snapshot(model), snapshot(optimizer)
      data = batch()
      data['x'] = data['x'].at[0, 0].set(jnp.nan)
      call = nnx.jit(trainer._train_step) if compiled else trainer._train_step
      with self.assertRaises(Exception):
        out = call(model, optimizer, data)
        jax.block_until_ready(out)
      assert_trees(self, before_model, snapshot(model), rtol=0, atol=0)
      assert_trees(self, before_optimizer, snapshot(optimizer), rtol=0, atol=0)

  def test_decisions_log_has_method_and_full_loss_scope(self):
    model = Model()
    trainer, optimizer = make_trainer(model)
    with tempfile.TemporaryDirectory() as folder:
      trainer.decisions_path = str(Path(folder) / 'decisions.jsonl')
      _, aux = trainer._train_step(model, optimizer, batch())
      trainer._post_process_train_step(aux)
      record = json.loads(Path(trainer.decisions_path).read_text())
      self.assertEqual((record['method'], record['score_objective']), ('sage', 'total'))
      self.assertEqual(record['sage_ema_step'], 1)
      self.assertEqual(len(record['scores']), 4)

  def test_real_grpo_loss_16_completions_and_padding(self):
    if legacy is None:
      from tunix.rl.grpo.grpo_learner import grpo_loss_fn as grpo_loss
      from tunix.rl import common
    else:
      grpo_loss, common = legacy.load_grpo_loss()
    from unittest import mock
    config = SimpleNamespace(beta=.08, epsilon=.2, loss_algo='grpo',
                             loss_agg_mode='sequence-mean-token-mean')
    tokens = jnp.tile(jnp.array([[2, 3, 0], [3, 2, 4]]), (8, 1))
    example = Example(tokens, tokens != 0, jnp.ones((16, 2), jnp.int32),
                      jnp.linspace(-1., 1., 16), jnp.full((16, 3), -.07),
                      jnp.full((16, 3), -.3))

    def full_loss(model, train_example):
      return grpo_loss(model, train_example, config, 0, 1)

    def logps(model, completion_tokens, **kwargs):
      del kwargs
      return -.1 * model.weight[0] * completion_tokens - .07*model.weight[1]

    with mock.patch.object(common, 'compute_per_token_logps', side_effect=logps):
      for filter_only in (False, True):
        model = Model()
        trainer, optimizer = make_trainer(model, beta=0, fraction='0.1', filter_only=filter_only)
        trainer.loss_fn = full_loss
        trainer.gen_model_input_fn = lambda x: {'train_example': x}
        grads = jax.vmap(nnx.grad(full_loss, argnums=nnx.DiffState(0, nnx.Param),
                                  has_aux=True), in_axes=(None, 0))(model, example)[0]
        expected_scores = dtv.alignment_scores(grads)
        _, aux = nnx.jit(trainer._train_step)(model, optimizer, example)
        np.testing.assert_allclose(aux['sage_scores'], expected_scores, rtol=2e-5, atol=1e-7)
        expected_weights = dtv._lowest_negative_weights(expected_scores, 2)
        if filter_only:
          expected_weights = (expected_weights > 0).astype(jnp.float32)
        np.testing.assert_array_equal(aux['sage_weights'], expected_weights)

      padded = example.replace(completion_mask=example.completion_mask.at[-1].set(False))
      model = Model()
      trainer, optimizer = make_trainer(model, fraction='0.1')
      trainer.loss_fn = full_loss
      trainer.gen_model_input_fn = lambda x: {'train_example': x}
      _, aux = nnx.jit(trainer._train_step)(model, optimizer, padded)
      self.assertEqual(float(aux['sage_weights'][-1]), 0)
      self.assertEqual(int(optimizer.sage.seen_all[...]), 15)

  def test_lora_space_and_sharded_execution(self):
    class LoRAModel(nnx.Module):
      def __init__(self):
        self.weight = nnx.LoRAParam(jnp.array([.4, -.2]))
        self.backbone = nnx.Param(jnp.array([2., 3.]))
    model = LoRAModel()
    trainer, _ = make_trainer(model)
    trainer._lora_enabled = True
    optimizer = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.LoRAParam)
    optimizer.sage = sage.SageState(nnx.to_pure_dict(nnx.state(model, nnx.LoRAParam)))
    mesh = jax.sharding.Mesh(np.asarray(jax.local_devices()), ('data',))
    data = jax.device_put(batch(), jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('data')))
    before = model.backbone[...].copy()
    _, aux = nnx.jit(trainer._train_step)(model, optimizer, data)
    np.testing.assert_array_equal(model.backbone[...], before)
    self.assertEqual(int(aux['sage_ema_step']), 1)
    self.assertEqual(list(optimizer.sage.moment.get_value()), ['weight'])

  def test_all_negative_budget_and_quota_shortage(self):
    scores = jnp.array([-3., -1., -2., 1.])
    weights, selected = sage.select_weights(scores, jnp.ones(4, bool), 4)
    np.testing.assert_array_equal(weights, [-1, -1, -1, 1])
    self.assertEqual(int(selected.sum()), 3)
    model = Model()
    trainer, optimizer = make_trainer(model, fraction='0.1')
    trainer.budget = 'all-negative'
    _, aux = nnx.jit(trainer._train_step)(model, optimizer, batch())
    self.assertEqual(int(aux['sage_quota']), 4)
    self.assertEqual(int(aux['sage_count']), int((aux['sage_scores'] < 0).sum()))

  def test_frozen_backbone_with_nested_nnx_jit(self):
    class LoRAModel(nnx.Module):
      def __init__(self):
        self.weight = nnx.LoRAParam(jnp.array([.4, -.2]))
        self.backbone = nnx.Param(jnp.array([[2., 1.], [-1., 3.]]))

    @nnx.jit
    def forward(model, x):
      return jnp.sum((x @ model.backbone[...]) * model.weight[...], axis=-1)

    def nested_loss(model, x, kl):
      penalty = kl * jnp.sum(model.weight[...] ** 2) / 2
      return jnp.mean(forward(model, x) + penalty), {'kl': jnp.mean(penalty)}

    model = LoRAModel()
    trainer, _ = make_trainer(model, frequency=2)
    trainer._lora_enabled = True
    trainer.loss_fn = nested_loss
    optimizer = nnx.Optimizer(model, optax.adamw(.001), wrt=nnx.LoRAParam)
    optimizer.sage = sage.SageState(nnx.to_pure_dict(nnx.state(model, nnx.LoRAParam)))
    backbone_before = model.backbone[...].copy()
    step = nnx.jit(trainer._train_step, donate_argnames=('optimizer',))
    # The production trainer lowers once for TFLOPs before the first update.
    step.lower(model, optimizer, batch()).compile()
    self.assertEqual(int(optimizer.sage.count[...]), 0)
    for update in range(1, 4):
      _, aux = step(model, optimizer, batch())
      self.assertEqual(int(aux['sage_ema_step']), update)
      self.assertEqual(bool(aux['sage_enabled']), update % 2 == 1)
      np.testing.assert_array_equal(model.backbone[...], backbone_before)

  def test_production_logps_jit_with_frozen_backbone(self):
    if legacy is None:
      from tunix.rl.grpo.grpo_learner import grpo_loss_fn as grpo_loss
      from tunix.rl import common
      logps = common.compute_per_token_logps
    else:
      grpo_loss, common = legacy.load_grpo_loss()
      namespace = dict(jax=jax, jnp=jnp, nnx=nnx)
      # Preserve the production decorators and log-softmax/token-mask code.
      for filename, names in (
          ('tunix/sft/utils.py', {'build_positions_from_mask', 'make_causal_attn_mask'}),
          ('tunix/rl/common.py', {'make_completion_mask', 'selective_log_softmax',
                                'process_ids', 'compute_per_token_logps'}),
      ):
        source = ROOT / filename
        nodes = [n for n in ast.parse(source.read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
      logps = namespace['compute_per_token_logps']

    class Transformer(nnx.Module):
      def __init__(self):
        self.embedding = nnx.Param(jnp.arange(12, dtype=jnp.float32).reshape(6, 2) / 10)
        self.lora = nnx.LoRAParam(jnp.array([.4, -.2]))

      def __call__(self, tokens, **kwargs):
        del kwargs
        hidden = self.embedding[...][tokens] * self.lora[...]
        return hidden @ self.embedding[...].T, None

    config = SimpleNamespace(beta=.08, epsilon=.2, loss_algo='grpo',
                             loss_agg_mode='sequence-mean-token-mean')
    tokens = jnp.tile(jnp.array([[2, 3, 0], [3, 2, 4]]), (8, 1))
    example = Example(tokens, tokens != 0, jnp.ones((16, 2), jnp.int32),
                      jnp.linspace(-1., 1., 16), jnp.full((16, 3), -1.5),
                      jnp.full((16, 3), -1.7))

    def loss(model, train_example):
      return grpo_loss(model, train_example, config, 0, 1)

    model = Transformer()
    trainer, _ = make_trainer(model, beta=0, fraction='0.1')
    trainer._lora_enabled, trainer.loss_fn = True, loss
    trainer.gen_model_input_fn = lambda x: {'train_example': x}
    optimizer = nnx.Optimizer(model, optax.adamw(.001), wrt=nnx.LoRAParam)
    optimizer.sage = sage.SageState(nnx.to_pure_dict(nnx.state(model, nnx.LoRAParam)))
    with mock.patch.object(common, 'compute_per_token_logps', logps):
      gradient = nnx.grad(loss, argnums=nnx.DiffState(0, nnx.LoRAParam), has_aux=True)
      grads = jax.vmap(gradient, in_axes=(None, 0))(model, example)[0]
      expected = dtv.alignment_scores(grads)
      def policy(model, train_example):
        cfg = SimpleNamespace(**{**vars(config), 'beta': 0.})
        return grpo_loss(model, train_example, cfg, 0, 1)
      policy_grads = jax.vmap(nnx.grad(policy, argnums=nnx.DiffState(0, nnx.LoRAParam),
                                      has_aux=True), in_axes=(None, 0))(model, example)[0]
      trainer.score_objective, trainer._policy_score_loss_fn = 'policy', policy
      group_model = Transformer()
      group_opt = nnx.Optimizer(group_model, optax.adamw(.001), wrt=nnx.LoRAParam)
      group_opt.sage = sage.SageState(nnx.to_pure_dict(nnx.state(group_model, nnx.LoRAParam)))
      trainer.ema_type, trainer.ema_beta = 'group', .5
      group_step = nnx.jit(trainer._train_step, donate_argnames=('optimizer',))
      _, group_aux = group_step(group_model, group_opt, example)
      np.testing.assert_allclose(group_aux['sage_scores'], dtv.alignment_scores(
          policy_grads, scope='group', num_generations=4), rtol=2e-5, atol=1e-7)
      trainer.score_objective = 'total'
      trainer.ema_type, trainer.ema_beta = 'batch', 0
      before = model.embedding[...].copy()
      step = nnx.jit(trainer._train_step, donate_argnames=('optimizer',))
      step.lower(model, optimizer, example).compile()
      _, aux = step(model, optimizer, example)
    np.testing.assert_allclose(aux['sage_scores'], expected, rtol=2e-5, atol=1e-7)
    np.testing.assert_array_equal(model.embedding[...], before)
    self.assertEqual(int(aux['sage_ema_step']), 1)

  def test_logical_batch_across_separate_calls(self):
    model, oracle = Model(), Model()
    trainer, optimizer = make_trainer(model)
    other, other_optimizer = make_trainer(oracle)
    trainer.optimizer = optimizer
    trainer._iter_steps = 0
    trainer.input_accumulation_steps = 2
    trainer._pending_batches, trainer._pending_eval_ds = [], None
    parent = sage.SageTrainer.__mro__[1]

    def parent_train(self, data, eval_ds, skip_jit):
      del eval_ds, skip_jit
      for item in data:
        nnx.jit(self._train_step)(model, optimizer, item)
        self._iter_steps += 1

    data = batch()
    first, second = [jax.tree.map(lambda x: x[start:start+2], data) for start in (0, 2)]
    with mock.patch.object(parent, 'train', parent_train, create=True):
      trainer.train([first])
      self.assertEqual(int(optimizer.sage.count[...]), 0)
      self.assertEqual(int(optimizer.step[...]), 0)
      self.assertEqual(trainer.iter_steps, 1)
      trainer.train([second])
    nnx.jit(other._train_step)(oracle, other_optimizer, data)
    self.assertEqual(int(optimizer.sage.count[...]), 1)
    self.assertEqual(int(optimizer.step[...]), 1)
    self.assertEqual(trainer.iter_steps, 2)
    assert_trees(self, snapshot(optimizer), snapshot(other_optimizer), rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(model.weight[...], oracle.weight[...])

  def test_constructor_disables_checkpoint_without_mutating_config(self):
    class Config:
      gradient_accumulation_steps = 2
      checkpoint_root_directory = '/original/checkpoints'
      def get_with_default(self, key, default):
        return getattr(self, key, default)
    original = Config()

    def initialize(self, *, model, optimizer, training_config):
      self.config, self.model = training_config, model
      self._lora_enabled = False
      self.optimizer = nnx.Optimizer(model, optimizer, wrt=nnx.Param)

    with mock.patch.object(sage.SageTrainer.__mro__[1], '__init__', initialize):
      trainer = sage.SageTrainer(model=Model(), optimizer=optax.adamw(.001),
                                training_config=original)
    self.assertIsNone(trainer.config.checkpoint_root_directory)
    self.assertEqual(original.checkpoint_root_directory, '/original/checkpoints')
    self.assertEqual(trainer.input_accumulation_steps, 2)
    self.assertEqual(trainer.config.gradient_accumulation_steps, 1)
    self.assertEqual(int(trainer.optimizer.sage.count[...]), 0)

  def test_launcher_flip_filter_and_parameters(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      scripts = root / 'my_example'
      scripts.mkdir()
      for name in ('run_sage.sh', 'run_dtv_flip.sh'):
        (scripts / name).write_text((ROOT / 'my_example' / name).read_text())
      downstream = scripts / 'run_grpo_gemma.sh'
      downstream.write_text('''#!/bin/bash
printf '%s\\n' "$TUNIX_SAGE" "$TUNIX_SAGE_EMA_BETA" "$TUNIX_DTV_FILTER" "$TUNIX_DTV_FLIP_FREQUENCY" "$TUNIX_DTV_FLIP_BATCH_FRACTION" "$TUNIX_DTV_FLIP_DECISIONS_PATH" > "$CAPTURE"
''')
      downstream.chmod(0o755)
      (scripts / 'save_results_to_my_result.py').write_text('pass\n')
      results = root / 'results'
      results.mkdir()
      env = dict(os.environ, CAPTURE=str(root / 'capture'),
                 PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH'],
                 TUNIX_MY_RESULT_DIR=str(results), TUNIX_SAGE_EMA_BETA='0',
                 TUNIX_DTV_FLIP_FREQUENCY='2', TUNIX_DTV_FLIP_BATCH_FRACTION='0.1')
      env.pop('TUNIX_SAGE_EMA_TYPE', None)
      env.pop('TUNIX_SAGE_SCORE_OBJECTIVE', None)
      for edit in ('flip', 'filter'):
        run = subprocess.run(['bash', str(scripts / 'run_sage.sh'), edit],
                             env=env, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        values = (root / 'capture').read_text().splitlines()
        self.assertEqual(values[:5], ['1', '0', '1' if edit == 'filter' else '0', '2', '0.1'])
        self.assertIn('sage_' + edit + '_ema0_', values[5])
        self.assertIn('_scorepolicy_', values[5])
      env['TUNIX_SAGE_SCORE_OBJECTIVE'] = 'total'
      env['TUNIX_SAGE_EMA_TYPE'] = 'group'
      subprocess.run(['bash', str(scripts / 'run_sage.sh'), 'flip'],
                     env=env, text=True, capture_output=True, check=True)
      self.assertIn('sage_flip_group_ema0_', (root / 'capture').read_text())
      self.assertIn('_scoretotal_', (root / 'capture').read_text())


if __name__ == '__main__':
  unittest.main()
