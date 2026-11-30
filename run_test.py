"""Quick end-to-end VAE smoke test on synthetic input using a temporary directory."""

from pathlib import Path
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.vae import load_vae
from train_vae import train_vae


def run_test():
    print("=== Running Smoke Test ===")

    # 1. Create synthetic input: (64 images, 3 channels, 64 height, 64 width)
    print("Generating synthetic random data...")
    rng = np.random.default_rng(0)
    fake_data = rng.random((64, 3, 64, 64), dtype=np.float32)

    # 2. Run training loop through the supported VAE entry point
    print("Attempting to train VAE on synthetic data...")
    model = train_vae(fake_data, epochs=3, batch_size=32, latent_dim=32, seed=0)
    print("Training successful!")

    # 3. Test inference
    print("Testing inference on a single input...")
    dummy_input = jnp.asarray(fake_data[0])
    key = jax.random.PRNGKey(42)

    recon, mu, logvar = model(dummy_input, key=key)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Recon shape: {recon.shape}")  # Should be (3, 64, 64)
    print(f"Latent z shape: {mu.shape}")  # Should be (32,)

    assert recon.shape == (3, 64, 64), f"Reconstruction shape mismatch: {recon.shape}"
    assert mu.shape == (32,), f"Latent shape mismatch: {mu.shape}"
    assert logvar.shape == (32,), f"Logvar shape mismatch: {logvar.shape}"
    assert bool(jnp.all(jnp.isfinite(recon))), "Non-finite reconstruction!"
    assert bool(jnp.all(jnp.isfinite(mu))), "Non-finite latent mean!"
    assert bool(jnp.all(jnp.isfinite(logvar))), "Non-finite latent logvar!"
    print("Inference successful!")

    # 4. Test save & reload in a temporary directory (no leftover files in checkpoints/)
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "vae_test.eqx"
        print(f"Verifying serialization round-trip in {tmp_dir}...")
        eqx.tree_serialise_leaves(ckpt_path, model)
        reloaded = load_vae(ckpt_path, latent_dim=32)
        recon_reloaded, mu_reloaded, logvar_reloaded = reloaded(dummy_input, key=key)
        np.testing.assert_allclose(np.asarray(recon_reloaded), np.asarray(recon))
        np.testing.assert_allclose(np.asarray(mu_reloaded), np.asarray(mu))
        np.testing.assert_allclose(np.asarray(logvar_reloaded), np.asarray(logvar))
    print("Serialization round-trip successful!")
    print("Done.")


if __name__ == "__main__":
    run_test()
