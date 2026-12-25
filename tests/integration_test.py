import logging
import subprocess
import tempfile
import os
import pytest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from tensorflow_training.saving import export_model


@pytest.mark.integration
def test_train_runs_successfully():
    """Integration test for train.py end-to-end training run."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # point model/log dirs to temp
        cfg_path = "config/train_image_clsf.yaml"
        run_id = "pytest_test_run"

        cmd = [
            "python",
            "train.py",
            "--cfg", cfg_path,
            "--id", run_id,
            "-o",  # overrides to make test fast
            "save_dir=" + tmpdir,
            "trainer.epochs=1",
            "data.num_train_samples=8",
            "data.num_val_samples=4",
            "data.train_bsize=4",
            "data.val_bsize=2",
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        # debug on failure
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)

        assert result.returncode == 0, "train.py crashed"

        # check that model was saved
        model_dir = Path(tmpdir) / "Image_Classification" / run_id / "models"
        assert model_dir.exists(), "Model directory not created"
        saved = list(model_dir.glob("**/*"))
        assert saved, "No model artifacts saved"
        assert (model_dir / "served_model/1/model.savedmodel/saved_model.pb").exists()


@pytest.mark.integration
def test_served_model_matches_keras_model():
    """The served model must give the scores of the Keras model for the same raw images."""
    h, w, c = 8, 6, 3
    model = tf.keras.Sequential(
        [
            tf.keras.Input((h, w, c)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(4, activation="softmax"),
        ]
    )
    # MobileNetV2 preprocessing changes the pixel values, MobileNetV3 preprocessing does not
    parent_module = tf.keras.applications.mobilenet_v2
    images = np.random.default_rng(0).integers(0, 256, (2, h, w, c), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmpdir:
        config = SimpleNamespace(
            models_dir=tmpdir,
            logger=logging.getLogger("test"),
            model=SimpleNamespace(
                args=SimpleNamespace(input_shape=(h, w, c)), parent_module=parent_module
            ),
        )
        tf.keras.models.save_model(model, tmpdir + "/infer_model")
        export_model(tmpdir + "/infer_model", config)
        loaded = tf.saved_model.load(tmpdir + "/served_model/1/model.savedmodel")
        served = loaded.signatures["serving_default"](input_images=tf.constant(images))

    expected = model(parent_module.preprocess_input(images.astype(np.float32)))
    np.testing.assert_allclose(served["predictions"], expected, rtol=1e-5)
