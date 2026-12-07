# GWResponse: LISA for Jim

`gwresponse` makes LISA a first-class detector in [Jim](https://github.com/GW-JAX-Team/Jim), the JAX-based gravitational-wave inference framework. The LISA TDI channels A, E and T are Jim `Detector`s. Jim's whole pipeline therefore works for space-based data as it does for LIGO/Virgo: data containers, noise simulation, injections, `TransientLikelihoodFD` / `HeterodynedTransientLikelihoodFD`, priors, transforms and samplers. A `MultibandLikelihood` combines LISA with ground-based detectors in one analysis.

The waveform model is **IMRPhenomD** (Jim's `RippleIMRPhenomD`, from [ripple](https://github.com/GW-JAX-Team/ripple)). It is currently the only supported model.

The response follows [arXiv:2003.00357](https://arxiv.org/abs/2003.00357) without the long-wavelength approximation. The single-link responses are evaluated along the time–frequency map t(f) of the signal, with the spacecraft on analytic heliocentric orbits, and combined into first-generation TDI.

## Installation

```bash
git clone https://github.com/KarelPletsStriker/MBresponse.git
cd MBresponse/lisa-response
pip install -e ".[test,examples]"
```

This installs `jimgw` (≥ 0.6.1) and `ripplegw`. JAX runs in 64-bit mode, which Jim requires.

## LISA parameter estimation

The workflow is the same as for ground-based detectors. Only the detectors change:

```python
import jax
from jimgw.core.single_event.likelihood import HeterodynedTransientLikelihoodFD
from jimgw.core.single_event.waveform import RippleIMRPhenomD
from gwresponse import get_LISA

waveform = RippleIMRPhenomD(f_ref=3e-4)
gps = 1.4e9
params = {"M_c": 4e5, "eta": 0.24, "s1_z": 0.3, "s2_z": -0.1, "d_L": 3e4, "iota": 0.5,
          "phase_c": 0.3, "ra": 1.0, "dec": 0.3, "psi": 0.7, "t_c": 100.0}

ifos = get_LISA("AE", trigger_time=gps)  # LISA trails the Earth by 20 deg at gps
for ifo in ifos:
    ifo.load_and_set_psd()               # analytic SciRD noise of the TDI channel
    ifo.simulate_and_set_noise(duration=2**21, sampling_frequency=0.1, trigger_time=gps,
                               f_min=3e-4, f_max=0.05, post_trigger_duration=2e4,
                               rng_key=jax.random.key(1))
    ifo.inject_signal(waveform, params)

likelihood = HeterodynedTransientLikelihoodFD(ifos, waveform, f_min=3e-4, f_max=0.05,
                                              n_bins=500, reference_parameters=params,
                                              phase_marginalization=True)
```

Then pass `likelihood` to `jimgw.core.jim.Jim` with a prior and transforms. [`examples/lisa_injection.py`](examples/lisa_injection.py) is the complete script, mirroring Jim's own `examples/injection.py`. Jim's detector-frame time and sky transforms are specific to ground-based detectors. So for LISA alone, use `get_default_sample_transforms(prior, ifos, detector_frame_time=False, detector_frame_sky=False)`.

## Joint LISA + ground-based likelihood

Jim requires every detector in a likelihood to share one frequency spacing, i.e. data of one duration. LISA data (weeks, sampled at ~0.1 Hz) and LIGO data (seconds, at kHz) cannot share a single `TransientLikelihoodFD`. `MultibandLikelihood` adds the log-likelihoods of one Jim likelihood per band, which is exact for independent noise:

```python
from jimgw.core.single_event.detector import get_H1, get_L1, get_V1
from gwresponse import MultibandLikelihood

likelihood = MultibandLikelihood([
    HeterodynedTransientLikelihoodFD(lisa_ifos, waveform, f_min=0.025, f_max=0.058, ...),
    HeterodynedTransientLikelihoodFD([get_H1(), get_L1(), get_V1()], waveform, f_min=10, f_max=1024, ...),
])
```

All bands see one set of source parameters. [`examples/joint_lisa_ground.py`](examples/joint_lisa_ground.py) analyses a multiband binary (𝓜 = 150 M☉ at 300 Mpc): LISA observes it ~6 weeks before merger with SNR ≈ 21, and HLV observe the merger with SNR ≈ 380.

`MultibandLikelihood` refuses marginalization over `t_c`, `phase_c` or `d_L`. Those parameters are shared, and marginalizing them separately in each band would treat them as independent; Jim's own checks of marginalized parameters also cannot see inside a `MultibandLikelihood`, so it refuses them even for a single band. It also requires one trigger time across bands, one `time_reference` across LISA channels (`"geocenter"` when ground-based detectors are present), and IMRPhenomD for any band containing LISA. Jim's `MultibandedTransientLikelihoodFD` assumes delays no larger than the Earth's radius and should not be used with LISA.

## Compatibility with Jim

Each detector-dependent Jim feature below was run against the LISA detectors (`SpaceBased`). Accuracies are from a noise-free and a noisy injection of an SNR ≈ 1000 massive black hole binary, against the full `TransientLikelihoodFD`.

| Jim feature | Status with LISA | Notes |
|---|---|---|
| **Likelihoods** | | |
| `TransientLikelihoodFD` | ✅ Exact | log L = SNR²/2 at a noise-free injection. |
| `HeterodynedTransientLikelihoodFD` | ✅ Recommended | Within 2e-7 of the full log L at the injection, 1e-3 away from it; ~100× faster. |
| `MultibandedTransientLikelihoodFD` | ⚠️ Approximate, not validated | Its padding assumes delays up to the Earth's radius (21 ms); LISA's are up to ±500 s, so pass `time_offset` explicitly with ≥ 600 s added. Measured offset from the full log L: −2.05 ± 0.08, nearly constant. Prefer the heterodyned likelihood. |
| `ZeroLikelihood` | ✅ | Detector-independent. |
| **Marginalization** | | |
| `phase_marginalization` | ✅ Exact | The phase is a common factor of the response. |
| `distance_marginalization` | ✅ Exact | The response does not depend on distance. |
| `time_marginalization` | ⚠️ Only for \|t_c\| ≲ a few hundred s | Jim evaluates the response once at `t_c = 0` and treats `t_c` as a pure phase shift, ignoring the constellation's motion. Phase error: 1e-3 rad at \|t_c\| = 100 s, 0.04 rad at 1 h, 0.9 rad at 1 day. Prefer sampling `t_c`. |
| Any marginalization inside `MultibandLikelihood` | ❌ Refused by design | `t_c`, `phase_c` and `d_L` are shared by all bands, and Jim cannot see a marginalization inside a combined likelihood. |
| **Detector methods** | | |
| `fd_response`, data and PSD handling, `set_zero_noise`, `simulate_and_set_noise`, `inject_signal`, whitening | ✅ | `inject_signal` also checks the waveform. |
| `td_response` | ❌ Not implemented | The response exists only in the frequency domain; Jim's likelihoods do not need it. |
| `antenna_pattern`, `delay_from_geocenter`, `vertex`, `tensor`, `arms` | ❌ Not defined | They describe a fixed interferometer on the rotating Earth without arm delays. LISA's response depends on frequency and time, so no single antenna pattern or position exists. |
| **Transforms and helpers** | | |
| `get_default_likelihood_transforms`, `get_default_periodic`, priors | ✅ | |
| `get_default_sample_transforms` | ⚠️ Only with `detector_frame_time=False, detector_frame_sky=False` | Its defaults build the transforms below. |
| `SkyFrameToDetectorFrameSkyPositionTransform` | ❌ Needs `vertex` | In a joint analysis, build these from the ground-based detectors only (as `examples/joint_lisa_ground.py` does): all bands share the parameters. A LISA-only run samples `ra`, `dec`, `t_c`, `d_L` directly. |
| `GeocentricArrivalTimeToDetectorArrivalTimeTransform` | ❌ Needs `delay_from_geocenter` | As above. |
| `GeocentricArrivalPhaseToDetectorArrivalPhaseTransform` | ❌ Needs `antenna_pattern` | As above. |
| `DistanceToSNRWeightedDistanceTransform` | ❌ Needs `antenna_pattern` | As above. |
| **Waveforms** | | |
| `RippleIMRPhenomD` | ✅ | The only supported model. |
| Any other waveform | ❌ | Needs its own time–frequency map in `gwresponse.waveform`. A bare Jim likelihood cannot detect the wrong model, so call `check_waveform(waveform)` yourself. |
| **Samplers** | | |
| flowMC via `Jim` | ✅ | Tested end to end on a joint LISA + LIGO likelihood. Batch chains (`chain_batch_size`) to bound memory. |

## Conventions

These conventions are what make LISA and ground-based detectors consistent in one analysis.

| Quantity | Convention |
|---|---|
| Sky position | Jim's equatorial `ra`, `dec`. Jim's ground-based detectors use Greenwich *mean* sidereal time, so their `ra`, `dec` are referred to the mean equator and equinox at the trigger time, not J2000 (0.34° apart in 2024). `SpaceBased` uses the same convention: it undoes the IAU 2006 precession at the trigger time, then rotates to the J2000 ecliptic. Posterior `ra`, `dec` are therefore of date, also for LISA-only runs. `equatorial_to_ecliptic(ra, dec, gps_time)` / `ecliptic_to_equatorial(lambd, beta, gps_time)` convert between them and the J2000 ecliptic (λ, β) of LDC, lisabeta and BBHx; without `gps_time` they treat `ra`, `dec` as ICRS. |
| Polarization `psi` | Jim's own `Polarization` tensors, rotated to the ecliptic frame, so `psi` means the same as for H1/L1/V1. |
| Time `t_c` | Default `time_reference="geocenter"`: arrival time **at the geocentre** relative to the data's trigger time, exactly as in Jim. The time origin is ripple's IMRPhenomD convention, which is LAL's: it is not the amplitude peak, but up to ~30 M away from it (lisabeta's default; its `use_buggy_LAL_tpeak` option reproduces LAL's). Shift `t_c` accordingly when comparing with lisabeta or LDC results. The Roemer delay to the barycentre uses astropy's built-in Earth ephemeris. `time_reference="ssb"` references `t_c` to the barycentre instead. |
| Fourier convention | Jim's, `exp(-2iπft)`. |
| TDI output | Fractional frequency. Michelson X, Y, Z → A = (Z−X)/√2, E = (X−2Y+Z)/√6, T = (X+Y+Z)/√3. The analytic PSDs in `gwresponse.noise` use the same normalization. |
| Polarization for LDC / lisabeta / BBHx | Those codes measure ψ from ecliptic north. `ecliptic_polarization(ra, dec, psi, gps_time)` converts Jim's `psi` to their convention. |
| Orbits | Rigid equal-arm triangle on first-order-in-eccentricity heliocentric orbits (arXiv:2003.00357 eqs. 35–36), with the sidereal-year period, as in lisabeta. Orientation set by `orbit_kappa`, `orbit_lambda`, `orbit_t0`, or by `get_LISA(trigger_time=...)`, which puts LISA 20° behind the Earth. |

## Package layout

| Module | Contents |
|---|---|
| `gwresponse.detector` | `SpaceBased(Detector)`: one TDI channel; `get_LISA()` |
| `gwresponse.likelihood` | `MultibandLikelihood` |
| `gwresponse.waveform` | IMRPhenomD time–frequency map `time_to_merger`; `check_waveform` |
| `gwresponse.noise` | SciRD single-link noises, TDI PSDs (X, A, E, T), Robson et al. reference sensitivity |
| `gwresponse.orbits` | Spacecraft orbits, Earth ephemeris, `lisa_orbit_trailing_earth` |
| `gwresponse.sky` | Frame rotations and polarization tensors |

## Validation

`pytest` runs the test suite (about 6 minutes on a CPU). It checks:

- `time_to_merger` equals −(1/2π) dφ/df of ripple's IMRPhenomD phase to machine precision, on uniform and non-uniform grids.
- The A/E/T noise PSDs equal the combinations of the Michelson auto- and cross-spectra.
- The sky- and polarization-averaged sensitivity of the response plus noise reproduces Robson et al. (2019) eq. 13 (a factor of 2 for one channel against their two-channel curve) to within 1% for 0.1–5 mHz. Above that, Robson's fit of the averaged response is itself approximate (7% off at 10 mHz).
- The Roemer delay matches astropy's barycentric light travel time (< 1 ms for |t_c| ≤ 1 day), and the sky frame matches astropy's mean-equinox-of-date to J2000 ecliptic transformation.
- In the long-wavelength limit, the X channel equals Jim's ground-based antenna-pattern formula for an interferometer with LISA's arms. This ties the LISA response and Jim's detectors to one polarization and sign convention.
- Geocentric and barycentric time references give identical responses after the Roemer delay.
- A zero-noise injection gives log L = SNR²/2 with zero gradient at the truth. The heterodyned likelihood matches the full one. `MultibandLikelihood` adds its bands and rejects invalid set-ups.
- Jim + flowMC run end-to-end on a joint LISA + LIGO likelihood.
- With `pip install -e ".[reference]"`, against the reference implementations:
  - **lisabeta** (the C implementation of arXiv:2003.00357), driven with the same orbit, sky direction and evaluation times: the A, E and T transfer functions for both polarizations agree to 1e-11 (machine precision in practice) over 1e-4–5e-2 Hz and random sky positions, including the mapping of Jim's ψ. t(f) agrees with lisabeta's analytic IMRPhenomD t(f) to 1e-8 relative, and the noise PSDs agree to 1e-10.
  - **lisatools**: the TDI noise PSDs equal its SciRD `scirdv1` model to 1e-8.

[`VALIDATION.md`](VALIDATION.md) lists the remaining cross-checks against BBHx, lisaorbits, LDC's lisagwresponse/pytdi, LAL and astropy.

## Approximations and limitations

- IMRPhenomD (2,2) only. Other models need their own time–frequency map in `gwresponse.waveform`. `inject_signal` and `MultibandLikelihood` reject other waveforms. A bare Jim `TransientLikelihoodFD` cannot, because the detector never sees the waveform: call `check_waveform(waveform)` yourself, as `examples/lisa_injection.py` does.
- The geocentre-to-barycentre delay is expanded to second order in `t_c` about the trigger time: ~0.5 ms error at |t_c| = 1 day, ~0.15 s at 1 week. Keep the trigger time within a day of the merger.
- The orbit is evaluated when the wave reaches LISA, t_f + k·R/c. lisabeta evaluates it at the barycentric time t_f, a leading-order approximation that changes the response by ~3e-3 relative.
- `get_LISA()` without `trigger_time` places LISA at an arbitrary orbital phase and warns.
- First-generation TDI, equal and constant arms, no light-travel time along the orbit within a link, no galactic confusion noise. Keep `f_max` below c/(2L) ≈ 0.06 Hz, the first zero of the TDI response and noise.
- Jim's time marginalization treats `t_c` as a pure phase shift. For LISA this neglects the change in orbital position over the `t_c` range, so prefer sampling `t_c`.
- Not a substitute for a full LISA data model (unequal arms, second-generation TDI, realistic orbits).

## Origin

The LISA response was developed by Mireia Egido for her Bachelor's thesis at the University of Barcelona, with ICE-CSIC, under the supervision of Dr. Carlos F. Sopuerta, and validated against BBHx. It has been rewritten here as a Jim detector. The previous stand-alone `LISA_response` API, the custom IMRPhenomD implementation and its data files have been removed in favour of ripple and Jim. They remain available in the git history.
