"""Checks of the frame mapping. Drive scaling is checked in ``test_sweep_contract``."""

import numpy as np
import pytest

from hornlab_beat_bem.config import ObservationFrame
from hornlab_beat_bem.sweep import _validated_frame_translation


def test_frame_translation_moves_origin_to_solver_origin():
    frame = ObservationFrame(
        axis=np.array([0.0, 0.0, 1.0]),
        origin=np.array([0.0, 0.0, 0.25]),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
    )
    assert _validated_frame_translation(frame) == (0.0, 0.0, -0.25)


def test_frame_translation_none_is_identity():
    assert _validated_frame_translation(None) == (0.0, 0.0, 0.0)


def test_tilted_frame_is_rejected():
    frame = ObservationFrame(
        axis=np.array([0.1, 0.0, 0.99498743710662]),
        origin=np.zeros(3),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
    )
    with pytest.raises(NotImplementedError, match="tilted"):
        _validated_frame_translation(frame)
