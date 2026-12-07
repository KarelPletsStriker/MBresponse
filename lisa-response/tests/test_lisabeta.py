"""Cross-checks against lisabeta (Marsat, Baker & Dal Canton 2021, arXiv:2003.00357).

lisabeta implements the same frequency-domain response in C. These tests drive it
with exactly the geometry gwresponse uses (orbit, sky direction, polarization,
evaluation times t(f)) and compare the outputs. They are skipped unless lisabeta
is installed (``pip install -e ".[reference]"``).

Conventions to map between the two codes:

- lisabeta uses the Fourier convention exp(+2i pi f t), Jim exp(-2i pi f t), so
  lisabeta's transfer functions are the complex conjugates of ours.
- lisabeta returns the orbital-delay phase k.R separately from the transfer.
- Its (2,2)-mode transfer includes the spin-weighted spherical harmonics; at
  inclination pi/2 and phi = 0 it reduces to c (cos 2psi G+ + sin 2psi Gx), with
  c = sqrt(5 / 64 pi) and psi its ecliptic polarization angle.
- lisabeta evaluates the orbit at the SSB time t_f; gwresponse at the time the
  wave reaches LISA, t_f + k.R/c (more accurate by O(v/c)). The tests pass
  gwresponse's evaluation times to lisabeta to compare like with like.
"""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from conftest import GPS, LISA_PARAMS
from gwresponse import SpaceBased, ecliptic_polarization, equatorial_to_ecliptic, tdi_noise_psd, time_to_merger
from gwresponse.constants import AU, C_SI, MTSUN, SIDEREAL_YEAR
from gwresponse.orbits import spacecraft_positions
from gwresponse.sky import source_direction
from jimgw.core.single_event.data import Data

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    lisabeta = pytest.importorskip("lisabeta")
    from lisabeta.lisa import pyLISAnoise, pyresponse
    from lisabeta.waveforms.bbh.pyIMRPhenomD import IMRPhenomDh22AmpPhase

Y22_EQUATOR = np.sqrt(5 / (64 * np.pi))


def _detectors(channels="AET"):
    dets = []
    for c in channels:
        det = SpaceBased(f"LISA_{c}", channel=c, orbit_kappa=0.7, orbit_t0=GPS - 3e6)
        det.data = Data.from_td(jnp.zeros(16), 1.0, start_time=GPS - 8.0, trigger_time=GPS)
        dets.append(det)
    return dets


def _lisabeta_transfer(det, params, f):
    """lisabeta's A, E, T transfer for unit h+ in Jim's polarization at params["psi"]."""
    k = -np.asarray(source_direction(params["ra"], params["dec"], det.sky_rotation()))
    lam, beta = (float(x) for x in equatorial_to_ecliptic(params["ra"], params["dec"], GPS))
    psi = float(ecliptic_polarization(params["ra"], params["dec"], params["psi"], GPS))
    # gwresponse's orbit evaluation times
    t_ssb = GPS + params["t_c"] + float(det.ssb_delay(jnp.asarray(k), params["t_c"]))
    t_ssb = t_ssb + np.asarray(time_to_merger(jnp.asarray(f), params))
    _, centre = spacecraft_positions(jnp.asarray(t_ssb), det.arm_length, det.orbit_kappa, det.orbit_lambda, det.orbit_t0)
    t_eval = t_ssb + np.asarray(centre) @ k / C_SI

    constellation = {**pyresponse.LISAconstProposal, "OrbitPhi0": det.orbit_kappa, "Orbitt0": det.orbit_t0,
                     "OrbitR": AU, "OrbitL": det.arm_length}
    response = pyresponse.LISAFDresponseTDI3Chan(
        np.ascontiguousarray(f), np.ascontiguousarray(t_eval), 0.0, 2, 2, np.pi / 2, 0.0, lam, beta, psi,
        TDI="TDIAET", LISAconst=constellation, responseapprox="full", TDIrescaled=False,
    )
    phase_delay, a, e, t = response.get_response()
    return {c: np.conj(x * np.exp(1j * phase_delay)) / Y22_EQUATOR for c, x in zip("AET", (a, e, t))}


def test_orbital_frequency_matches_lisabeta():
    np.testing.assert_allclose(2 * np.pi / SIDEREAL_YEAR, pyresponse.LISAconstProposal["OrbitOmega"], rtol=1e-15)


@pytest.mark.parametrize("seed", range(4))
def test_tdi_transfer_matches_lisabeta(seed):
    """A, E, T responses to h+ (Jim's psi) equal lisabeta's to machine precision."""
    rng = np.random.default_rng(seed)
    params = {**LISA_PARAMS, "ra": rng.uniform(0, 2 * np.pi), "dec": np.arcsin(rng.uniform(-1, 1)),
              "psi": rng.uniform(0, np.pi)}
    f = np.geomspace(1e-4, 0.05, 300)
    expected = _lisabeta_transfer(_detectors()[0], params, f)
    for det in _detectors():
        ours = np.asarray(det.tdi_transfer(jnp.asarray(f), params)["p"])
        np.testing.assert_allclose(ours, expected[det.channel], rtol=0, atol=1e-11 * np.max(np.abs(ours)))


def test_cross_polarization_matches_lisabeta():
    """In Jim's convention ex(psi) = e+(psi + pi/4), so the cross response is lisabeta's at psi + pi/4."""
    f = np.geomspace(1e-4, 0.05, 300)
    rotated = {**LISA_PARAMS, "psi": LISA_PARAMS["psi"] + np.pi / 4}
    expected = _lisabeta_transfer(_detectors()[0], rotated, f)
    for det in _detectors():
        ours = np.asarray(det.tdi_transfer(jnp.asarray(f), LISA_PARAMS)["c"])
        np.testing.assert_allclose(ours, expected[det.channel], rtol=0, atol=1e-11 * np.max(np.abs(ours)))


@pytest.mark.parametrize(
    "params",
    [
        {"M_c": 4e5, "eta": 0.24, "s1_z": 0.3, "s2_z": -0.1},
        {"M_c": 2e6, "eta": 0.16, "s1_z": 0.8, "s2_z": 0.5},
        {"M_c": 8e6, "eta": 0.2, "s1_z": 0.0, "s2_z": 0.95},
    ],
)
def test_time_to_merger_matches_lisabeta(params):
    """t(f) equals lisabeta's analytic IMRPhenomD t(f) in LAL's time convention.

    ripple (and so Jim) places t = 0 as LAL's IMRPhenomD does, which lisabeta
    reproduces with ``use_buggy_LAL_tpeak``; its default puts t = 0 at the amplitude
    peak instead, up to ~30 M away. lisabeta's solar-mass time constant differs
    from ripple's by 1.6e-8, which rescales t(f) by 5/3 of that.
    """
    from ripplegw.constants import MTSUN as RIPPLE_MTSUN  # differs from lisabeta's by 1.6e-8
    from ripplegw.conversions import Mc_eta_to_ms
    from lisabeta import pyconstants

    m1, m2 = (float(x) for x in Mc_eta_to_ms(jnp.array([params["M_c"], params["eta"]])))
    M_s = (m1 + m2) * MTSUN
    f = np.geomspace(5e-4 / M_s, 0.1 / M_s, 500)
    ours = np.asarray(time_to_merger(jnp.asarray(f), params))
    waveform = IMRPhenomDh22AmpPhase(np.ascontiguousarray(f), m1, m2, params["s1_z"], params["s2_z"], 1e3,
                                     extra_params={"use_buggy_LAL_tpeak": True})
    scale = (pyconstants.MTSUN_SI / RIPPLE_MTSUN) ** (-5 / 3)
    np.testing.assert_allclose(waveform.get_waveform()[(2, 2)]["tf"], ours * scale, rtol=1e-8, atol=1e-3 * M_s)


def test_noise_matches_lisabeta_scird():
    f = np.geomspace(1e-5, 0.05, 400)
    model = dict(pyLISAnoise.LISAnoiseSciRDv1, WDbackground=False)
    evaluator = pyLISAnoise.initialize_noise(model, TDI="TDIAET", TDIrescaled=False)
    expected = pyLISAnoise.evaluate_noise(evaluator, f, TDI="TDIAET", TDIrescaled=False)
    for i, channel in enumerate("AET"):
        np.testing.assert_allclose(np.asarray(tdi_noise_psd(f, channel)), expected[i], rtol=1e-10)
