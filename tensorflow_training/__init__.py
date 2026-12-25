import os

# tensorflow_model_optimization and the saved models need Keras 2 (tf_keras).
# tf.keras reads this at its first use, thus the import order of tensorflow has no effect.
os.environ["TF_USE_LEGACY_KERAS"] = "1"
