"""Regression tests for CarRacing resize/fallback, dream batching, and x64 isolation."""

import argparse
import functools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from src.config import resolve_checkpoint_dir
from src.env_utils import make_env
import src.rnn
import train_dream


class TestMergeRegressions(unittest.TestCase):
    def test_make_env_carracing_returns_64x64x3_uint8(self):
        env = make_env("CarRacing-v3", render_mode="rgb_array")
        try:
            self.assertEqual(env.observation_space.shape, (64, 64, 3))
            self.assertEqual(env.observation_space.dtype, np.uint8)
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs.shape, (64, 64, 3))
            self.assertEqual(obs.dtype, np.uint8)
            next_obs, _, _, _, _ = env.step(np.array([0.0, 0.5, 0.0], dtype=np.float32))
            self.assertEqual(next_obs.shape, (64, 64, 3))
            self.assertEqual(next_obs.dtype, np.uint8)
        finally:
            env.close()

    def test_carracing_async_vector_env_returns_64x64x3_uint8(self):
        from gymnasium.vector import AsyncVectorEnv, AutoresetMode

        make_fn = functools.partial(make_env, "CarRacing-v3", render_mode="rgb_array")
        envs = AsyncVectorEnv(
            [make_fn, make_fn],
            context="spawn",
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
        try:
            obs, _ = envs.reset(seed=0)
            self.assertEqual(obs.shape, (2, 64, 64, 3))
            self.assertEqual(obs.dtype, np.uint8)
            actions = np.zeros((2, 3), dtype=np.float32)
            next_obs, _, _, _, _ = envs.step(actions)
            self.assertEqual(next_obs.shape, (2, 64, 64, 3))
            self.assertEqual(next_obs.dtype, np.uint8)
        finally:
            envs.close()

    def test_resolve_checkpoint_dir_fallback_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            explicit = str(base / "custom_explicit")
            self.assertEqual(
                resolve_checkpoint_dir("CarRacing-v3", explicit, base_dir=str(base)),
                explicit,
            )
            # Neither env dir nor legacy checkpoint exists -> return env dir
            self.assertEqual(
                resolve_checkpoint_dir("CarRacing-v3", None, base_dir=str(base)),
                os.path.join(str(base), "CarRacing-v3"),
            )
            # Legacy checkpoint directly in base -> fall back to base
            (base / "rnn.eqx").write_bytes(b"legacy")
            self.assertEqual(
                resolve_checkpoint_dir("CarRacing-v3", None, base_dir=str(base)),
                str(base),
            )
            # Once env subdir exists -> prefer env subdir over legacy fallback
            env_dir = base / "CarRacing-v3"
            env_dir.mkdir()
            self.assertEqual(
                resolve_checkpoint_dir("CarRacing-v3", None, base_dir=str(base)),
                str(env_dir),
            )

    def test_train_dream_batching_handles_small_and_non_multiple_populations(self):
        self.assertIs(train_dream.load_rnn, src.rnn.load_rnn)

        def score_batch(cands, zs, key, temperature):
            return jnp.sum(cands, axis=1) + jnp.sum(zs, axis=1) + temperature

        for pop_size in (4, 33):
            candidates = jnp.arange(pop_size * 5, dtype=jnp.float32).reshape(
                pop_size, 5
            )
            start_zs = jnp.ones((pop_size, 3), dtype=jnp.float32)
            rewards = train_dream.evaluate_population_batches(
                score_batch,
                candidates,
                start_zs,
                jax.random.PRNGKey(pop_size),
                1.15,
                mini_batch_size=32,
            )
            self.assertEqual(rewards.shape, (pop_size,))
            expected = jnp.sum(candidates, axis=1) + 3.0 + 1.15
            np.testing.assert_allclose(np.asarray(rewards), np.asarray(expected))

            eps = train_dream.sample_es_perturbations(
                jax.random.PRNGKey(pop_size), pop_size, 5
            )
            self.assertEqual(eps.shape, (pop_size, 5))
            self.assertTrue(bool(jnp.all(jnp.isfinite(eps))))

    def test_importing_reference_tools_does_not_enable_x64(self):
        before = bool(jax.config.jax_enable_x64)
        import scripts.tools.evaluate_doom_reference  # noqa: F401
        import scripts.tools.train_doom_reference_controller  # noqa: F401

        self.assertEqual(bool(jax.config.jax_enable_x64), before)

        # Also verify in a completely clean Python process
        code = (
            "import jax; "
            "assert not jax.config.jax_enable_x64; "
            "import scripts.tools.evaluate_doom_reference; "
            "import scripts.tools.train_doom_reference_controller; "
            "assert not jax.config.jax_enable_x64, 'jax_enable_x64 leaked on import'"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, JAX_PLATFORMS="cpu"),
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_train_vae_export_and_on_policy_collector_delegation(self):
        from scripts.data_collection.data_collection_on_policy import build_command
        from train_vae import train_vae

        fake = np.zeros((4, 3, 64, 64), dtype=np.float32)
        model = train_vae(fake, epochs=1, batch_size=4, latent_dim=32, seed=0)
        recon, mu, logvar = model(jnp.asarray(fake[0]), key=jax.random.PRNGKey(0))
        self.assertEqual(recon.shape, (3, 64, 64))
        self.assertEqual(mu.shape, (32,))
        self.assertEqual(logvar.shape, (32,))

        args = argparse.Namespace(
            env="CarRacing-v3",
            episodes=5,
            workers=2,
            checkpoint_dir=None,
            controller=None,
            data_dir=None,
            seed=42,
        )
        cmd = build_command(args)
        self.assertIn("--save_data", cmd)
        self.assertIn("--no_video", cmd)
        self.assertIn("CarRacing-v3", cmd)
        self.assertIn("42", cmd)


if __name__ == "__main__":
    unittest.main()
