"""Tests for cutoff_frequency consistency in thermal property calculation.

These tests pin down an internal-consistency property of
``ThermalProperties``: the stored zero-point energy must filter modes with
the same ``cutoff_frequency`` that the free energy / entropy / heat capacity
kernels use.

Before the fix, ``ThermalProperties.__init__`` computed the zero-point energy
with ``freqs > 0.0`` while ``run_free_energy``/``run_entropy``/
``run_heat_capacity`` (and the C/Rust ``thermal_properties`` kernels) filter
with ``freqs > cutoff_frequency``. At the default cutoff (0.0) the two are
identical, so the tests below are only meaningful with a nonzero cutoff that
straddles some positive phonon frequencies.
"""

from __future__ import annotations

import numpy as np

from phonopy.physical_units import get_physical_units


def test_zero_point_energy_uses_cutoff_frequency(ph_nacl):
    """ZPE must exclude positive modes below a nonzero cutoff_frequency.

    With cutoff_frequency = 1.5 THz the NaCl 5x5x5 mesh has a few positive
    modes below the cutoff (near-Gamma acoustic branches). The stored
    ``zero_point_energy`` must drop those modes, matching the manual
    cutoff-filtered sum. The pre-fix code (``freqs > 0.0``) included them and
    therefore returned a larger ZPE.
    """
    cutoff = 1.5  # THz
    ph_nacl.run_mesh([5, 5, 5])
    ph_nacl.run_thermal_properties(t_step=100, t_max=100, cutoff_frequency=cutoff)
    tp = ph_nacl.thermal_properties

    # There must actually be positive sub-cutoff modes for this test to bite.
    freqs_thz = ph_nacl._mesh.frequencies
    n_sub = int(np.sum((freqs_thz > 0.0) & (freqs_thz < cutoff)))
    assert n_sub > 0, "test data has no positive sub-cutoff modes; choose a cutoff that straddles modes"

    # Reference ZPE computed with the SAME cutoff filter used by the other
    # thermodynamic functions (everything done in eV, as in the class).
    units = get_physical_units()
    freqs_ev = freqs_thz * units.THzToEv
    cutoff_ev = cutoff * units.THzToEv
    weights = ph_nacl._mesh.weights
    zp = 0.0
    for fs, w in zip(freqs_ev, weights):
        zp += np.sum(fs[fs > cutoff_ev]) * w / 2
    zpe_ref_cutoff = zp / np.sum(weights) * units.EvTokJmol

    # And the (wrong) reference if one filtered with freqs > 0 instead.
    zp0 = 0.0
    for fs, w in zip(freqs_ev, weights):
        zp0 += np.sum(fs[fs > 0.0]) * w / 2
    zpe_ref_positive = zp0 / np.sum(weights) * units.EvTokJmol

    # The two references must differ (otherwise the test is vacuous).
    assert not np.isclose(zpe_ref_cutoff, zpe_ref_positive)

    # The stored ZPE must match the cutoff-filtered reference, NOT freqs>0.
    np.testing.assert_allclose(tp.zero_point_energy, zpe_ref_cutoff, atol=1e-8)


def test_zero_point_energy_matches_free_energy_at_zero(ph_nacl):
    """tp.zero_point_energy must equal run_free_energy(T=0) under any cutoff.

    ``run_free_energy(0)`` evaluates ``mode_ZPE`` through
    ``_calculate_thermal_property``, which filters with ``cutoff_frequency``.
    The stored ``zero_point_energy`` must agree with it. With a nonzero cutoff
    that straddles positive modes, the pre-fix ``freqs > 0.0`` ZPE disagreed.
    """
    cutoff = 1.5  # THz
    ph_nacl.run_mesh([5, 5, 5])
    ph_nacl.run_thermal_properties(t_step=100, t_max=100, cutoff_frequency=cutoff)
    tp = ph_nacl.thermal_properties

    np.testing.assert_allclose(tp.zero_point_energy, tp.run_free_energy(0.0), atol=1e-8)
