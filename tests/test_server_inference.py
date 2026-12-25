import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

SERVER_INFERENCE = Path(__file__).parents[1] / "server" / "inference.py"


def test_threshold_uses_the_model_confidence(monkeypatch):
    """The model output is already softmax. A second softmax made each score too small."""
    # the training environment does not have the server packages
    for name in ("cv2", "triton_server", "triton_server.utils"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    spec = importlib.util.spec_from_file_location("server_inference", SERVER_INFERENCE)
    inference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inference)
    inference.FLAGS.threshold = 0.3

    def predict(first_conf):
        confs = np.full((1, 10), (1 - first_conf) / 9, dtype=np.float32)
        confs[0, 0] = first_conf
        return inference.postprocess(SimpleNamespace(as_numpy=lambda _: confs), ["out"])

    assert predict(0.9) == ["c1"]
    assert predict(0.31) == ["c1"]
    assert predict(0.29) != ["c1"]
