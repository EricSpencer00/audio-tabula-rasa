"""Post-hoc analysis: pitch reference and scale matching."""
import numpy as np

from src.analysis.scale_identify import (
    closest_12tet_scale, melody_scale_distribution,
)


def _hz(semitones_from_a4):
    return 440.0 * 2.0 ** (np.asarray(semitones_from_a4) / 12.0)


def test_scale_root_is_measured_from_a440():
    a_major = _hz([0, 2, 4, 5, 7, 9, 11])
    assert melody_scale_distribution([a_major]) == {("major", 0): 1}
    d_major = _hz(np.array([0, 2, 4, 5, 7, 9, 11]) + 5)
    assert melody_scale_distribution([d_major]) == {("major", 5): 1}


def test_slightly_flat_root_is_kept():
    pcs = np.array([-0.2, 2, 4, 7, 9]) % 12
    name, root, score = closest_12tet_scale(pcs)
    assert (name, root, score) == ("pent major", 0, 1.0)
