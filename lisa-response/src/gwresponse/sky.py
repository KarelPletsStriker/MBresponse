"""Sky geometry shared by the space-based and ground-based detectors.

All LISA computations are done in the ecliptic frame centred at the Solar System
Barycentre (SSB). Source parameters are, as everywhere in Jim, the equatorial
right ascension ``ra``, declination ``dec`` and polarization angle ``psi``, so a
joint LISA + ground-based analysis shares one set of sky parameters.

The polarization tensors are built with Jim's own
:class:`~jimgw.core.single_event.polarization.Polarization` convention (evaluated
with zero sidereal time, where Jim's Earth-fixed frame coincides with the
equatorial frame) and rotated to the ecliptic frame, so that ``psi`` has the
same meaning for LISA and for the ground-based detectors.

Jim's ground-based detectors turn ``ra`` into an hour angle with the Greenwich
*mean* sidereal time, which is measured from the mean equinox of date. Their
``ra``, ``dec`` and ``psi`` are therefore effectively referred to the mean equator
and equinox at the trigger time, not to J2000 (the two differ by ~0.35 deg in
2025). :func:`sky_rotation` applies the same convention to LISA, so that both
detectors see the same source direction.
"""

from functools import lru_cache

import numpy as np

import jax.numpy as jnp
from jaxtyping import Array, Float

from jimgw.core.single_event.polarization import Polarization
from jimgw.typing import FloatLike

from .constants import OBLIQUITY

_COS_EPS = jnp.cos(OBLIQUITY)
_SIN_EPS = jnp.sin(OBLIQUITY)

#: Rotation matrix from equatorial (ICRS) to ecliptic Cartesian coordinates.
EQUATORIAL_TO_ECLIPTIC = jnp.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, _COS_EPS, _SIN_EPS],
        [0.0, -_SIN_EPS, _COS_EPS],
    ]
)


def equatorial_to_ecliptic(
    ra: FloatLike, dec: FloatLike, gps_time: float | None = None
) -> tuple[FloatLike, FloatLike]:
    """Convert equatorial ``(ra, dec)`` to J2000 ecliptic longitude and latitude, in rad.

    Args:
        ra: Right ascension, in rad.
        dec: Declination, in rad.
        gps_time: If given, ``ra`` and ``dec`` are Jim's sky angles at this trigger
            time (mean equator and equinox of date), as used by
            :class:`~gwresponse.detector.SpaceBased`. If ``None``, they are ICRS (J2000).
    """
    n = source_direction(ra, dec, sky_rotation(gps_time))
    return jnp.mod(jnp.arctan2(n[1], n[0]), 2 * jnp.pi), jnp.arcsin(jnp.clip(n[2], -1.0, 1.0))


def ecliptic_to_equatorial(
    lambd: FloatLike, beta: FloatLike, gps_time: float | None = None
) -> tuple[FloatLike, FloatLike]:
    """Convert J2000 ecliptic longitude and latitude to equatorial ``(ra, dec)``, in rad.

    Args:
        lambd: Ecliptic longitude, in rad.
        beta: Ecliptic latitude, in rad.
        gps_time: If given, return Jim's sky angles at this trigger time (mean equator
            and equinox of date), the parameters :class:`~gwresponse.detector.SpaceBased`
            expects. If ``None``, return ICRS (J2000) coordinates.
    """
    n_ecl = jnp.array(
        [jnp.cos(beta) * jnp.cos(lambd), jnp.cos(beta) * jnp.sin(lambd), jnp.sin(beta)]
    )
    n = sky_rotation(gps_time).T @ n_ecl
    return jnp.mod(jnp.arctan2(n[1], n[0]), 2 * jnp.pi), jnp.arcsin(jnp.clip(n[2], -1.0, 1.0))


def ecliptic_polarization(
    ra: FloatLike, dec: FloatLike, psi: FloatLike, gps_time: float | None = None
) -> FloatLike:
    """Polarization angle in the SSB ecliptic convention of LDC, lisabeta and BBHx.

    Those codes build the polarization basis from ecliptic north, u = (sin l, -cos l, 0)
    and v = (-sin b cos l, -sin b sin l, cos b) (arXiv:2003.00357), while Jim's ``psi``
    is measured from equatorial north. The two differ by a sky-dependent angle.

    Args:
        ra, dec, psi: Jim's sky position and polarization angle, in rad.
        gps_time: Trigger time, see :func:`equatorial_to_ecliptic`.

    Returns:
        The ecliptic polarization angle, in [0, pi).
    """
    rotation = sky_rotation(gps_time)
    lambd, beta = equatorial_to_ecliptic(ra, dec, gps_time)
    u = jnp.array([jnp.sin(lambd), -jnp.cos(lambd), 0.0])
    v = jnp.array([-jnp.sin(beta) * jnp.cos(lambd), -jnp.sin(beta) * jnp.sin(lambd), jnp.cos(beta)])
    e_plus = polarization_tensors(ra, dec, psi, "p", rotation)["p"]
    two_psi = jnp.arctan2(2 * u @ e_plus @ v, u @ e_plus @ u - v @ e_plus @ v)
    return jnp.mod(two_psi / 2, jnp.pi)


@lru_cache(maxsize=64)
def _sky_rotation(gps_time: float) -> tuple[tuple[float, ...], ...]:
    import erfa
    from astropy.time import Time

    tt = Time(gps_time, format="gps").tt
    # Bias-precession matrix (IAU 2006): ICRS -> mean equator and equinox of date
    precession = erfa.pmat06(tt.jd1, tt.jd2)
    return tuple(map(tuple, np.asarray(EQUATORIAL_TO_ECLIPTIC) @ precession.T))


def sky_rotation(gps_time: float | None) -> Float[Array, "3 3"]:
    """Rotation from Jim's equatorial sky frame at ``gps_time`` to the J2000 ecliptic frame.

    Jim's ground-based detectors refer ``ra``, ``dec`` and ``psi`` to the mean equator
    and equinox of date, see the module docstring. This undoes that precession and
    rotates to the ecliptic frame of the LISA orbits and the Earth ephemeris.

    Args:
        gps_time: Trigger time, in GPS seconds. ``None`` treats the sky angles as
            ICRS (J2000) coordinates, without precession.
    """
    if gps_time is None:
        return EQUATORIAL_TO_ECLIPTIC
    return jnp.array(_sky_rotation(float(gps_time)))


def source_direction(
    ra: FloatLike, dec: FloatLike, rotation: Float[Array, "3 3"] = EQUATORIAL_TO_ECLIPTIC
) -> Float[Array, "3"]:
    """Unit vector from the SSB towards the source, in ecliptic coordinates.

    Args:
        ra: Right ascension, in rad.
        dec: Declination, in rad.
        rotation: Equatorial-to-ecliptic rotation, see :func:`sky_rotation`. The
            default treats ``ra`` and ``dec`` as ICRS coordinates.
    """
    n_eq = jnp.array(
        [jnp.cos(dec) * jnp.cos(ra), jnp.cos(dec) * jnp.sin(ra), jnp.sin(dec)]
    )
    return rotation @ n_eq


def polarization_tensors(
    ra: FloatLike,
    dec: FloatLike,
    psi: FloatLike,
    modes: str = "pc",
    rotation: Float[Array, "3 3"] = EQUATORIAL_TO_ECLIPTIC,
) -> dict[str, Float[Array, "3 3"]]:
    """Polarization tensors of the wave in ecliptic coordinates, in Jim's convention.

    Args:
        ra: Right ascension, in rad.
        dec: Declination, in rad.
        psi: Polarization angle, in rad.
        modes: Polarization modes, as for Jim's ground-based detectors.
        rotation: Equatorial-to-ecliptic rotation, see :func:`sky_rotation`.

    Returns:
        A dict mapping each polarization name (``"p"``, ``"c"``) to its 3x3 tensor.
    """
    tensors = {}
    for mode in modes:
        e_eq = Polarization(mode).tensor_from_sky(ra, dec, psi, 0.0)
        tensors[mode] = rotation @ e_eq @ rotation.T
    return tensors
