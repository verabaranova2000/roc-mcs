from __future__ import annotations

import numpy as np
import pytest

from roc_mcs.monochromator_optics.apertures import capsule_mask


def test_capsule_mask_has_semicircular_ends_and_straight_sides():
    y = np.array([0.0, 5.0, 0.0, 5.0, 4.9, 0.0, 4.0, 0.0])
    z = np.array([13.5, 8.5, -13.5, 8.5, 13.5, 13.51, 13.0, 8.5])
    expected = np.array([True, True, True, True, False, False, False, True])
    assert np.array_equal(capsule_mask(y, z, 10.0, 27.0), expected)


def test_capsule_mask_broadcasts_inputs_and_shifts_centre():
    y = np.array([[0.0], [1.0], [5.0]])
    z = np.array([[-13.5, 0.0, 13.5]])
    mask = capsule_mask(y, z, 10.0, 27.0, center_y_mm=1.0)
    assert mask.shape == (3, 3)
    assert mask[1, 0]
    assert mask[1, 1]
    assert not mask[2, 2]


def test_capsule_mask_rejects_non_capsule_dimensions():
    with pytest.raises(ValueError, match="height >= width"):
        capsule_mask(0.0, 0.0, 10.0, 9.0)
