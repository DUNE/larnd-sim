#!/usr/bin/env python
"""
Tests for the light truth in calc_light_detector_response.

The truth from the GPU kernel is compared to a plain Python loop. Each
output tick should list the segments whose light reached it, weighted by
sipm_response[itick - jtick] * photons.

Needs a GPU.
"""

import numpy as np
import pytest
from numba import cuda

from larndsim import consts

consts.load_properties(
    'larndsim/detector_properties/2x2.yaml',
    'larndsim/pixel_layouts/multi_tile_layout-2.4.16_v4.yaml',
    'larndsim/bin/response_44_v2a_full.npz',
    'larndsim/simulation_properties/2x2_NuMI_sim.yaml',
)

from larndsim import light_sim  # noqa: E402
from larndsim.consts import sim  # noqa: E402

NTICKS = 64  # shorter than the light window
NTRUE = 8  # truth slots per tick
PHOTONS = 100.0  # big enough that the tail passes MC_TRUTH_THRESHOLD for a while


def sipm_response(nticks=NTICKS):
    """Simple decaying response that eventually drops below threshold."""
    return (0.8 ** np.arange(nticks)).astype('f4')


def empty_input(ndet=1, nticks=NTICKS):
    signal = np.zeros((ndet, nticks), dtype='f4')
    track_id = np.full((ndet, nticks, NTRUE), -1, dtype='i8')
    photons = np.zeros((ndet, nticks, NTRUE), dtype='f8')
    return signal, track_id, photons


def deposit(signal, track_id, photons, idet, itick, segment, n_photons):
    """Put light from one segment at one tick into the first empty truth slot."""
    slot = int(np.argmax(track_id[idet, itick] == -1))
    assert track_id[idet, itick, slot] == -1, 'no free truth slot'
    signal[idet, itick] += n_photons
    track_id[idet, itick, slot] = segment
    photons[idet, itick, slot] = n_photons


def run_kernel(signal, track_id, photons, response):
    ndet, nticks = signal.shape
    gain = np.ones(ndet, dtype='f4')
    out = np.zeros_like(signal)
    out_id = np.full_like(track_id, -1)
    out_photons = np.zeros_like(photons)

    d_out, d_out_id, d_out_photons = (cuda.to_device(a) for a in (out, out_id, out_photons))
    tpb = (1, 64)
    bpg = (ndet, (nticks + tpb[1] - 1) // tpb[1])
    light_sim.calc_light_detector_response[bpg, tpb](
        cuda.to_device(signal),
        cuda.to_device(track_id),
        cuda.to_device(photons),
        d_out,
        d_out_id,
        d_out_photons,
        cuda.to_device(gain),
        cuda.to_device(response),
    )
    return d_out.copy_to_host(), d_out_id.copy_to_host(), d_out_photons.copy_to_host()


def reference_truth(track_id, photons, response):
    """Truth from plain loops, as {segment: photocurrent} for each det and tick."""
    ndet, nticks, _ = track_id.shape
    expected = [[{} for _ in range(nticks)] for _ in range(ndet)]
    for idet in range(ndet):
        for itick in range(nticks):
            for jtick in range(itick + 1):
                w = float(response[itick - jtick])
                for itrue in range(track_id.shape[-1]):
                    seg = int(track_id[idet, jtick, itrue])
                    if seg == -1:
                        break
                    value = w * photons[idet, jtick, itrue]
                    if abs(value) < sim.MC_TRUTH_THRESHOLD:
                        continue
                    expected[idet][itick][seg] = expected[idet][itick].get(seg, 0.0) + value
    return expected


def kernel_truth(out_id, out_photons, idet, itick):
    ids = out_id[idet, itick]
    return {int(s): float(p) for s, p in zip(ids, out_photons[idet, itick]) if s != -1}


def assert_truth_matches(out_id, out_photons, expected):
    for idet, ticks in enumerate(expected):
        for itick, exp in enumerate(ticks):
            got = kernel_truth(out_id, out_photons, idet, itick)
            assert got.keys() == exp.keys(), (
                f'det {idet} tick {itick}: segments {sorted(got)} != {sorted(exp)}'
            )
            for seg in exp:
                assert got[seg] == pytest.approx(exp[seg], rel=1e-5), (
                    f'det {idet} tick {itick} segment {seg}'
                )


def test_pulse_tail_keeps_its_segment():
    """One segment at tick 5. The whole tail should stay assigned to it."""
    signal, track_id, photons = empty_input()
    deposit(signal, track_id, photons, 0, 5, segment=7, n_photons=PHOTONS)
    response = sipm_response()

    _, out_id, out_photons = run_kernel(signal, track_id, photons, response)

    tail = [t for t in range(6, NTICKS) if PHOTONS * response[t - 5] >= sim.MC_TRUTH_THRESHOLD]
    assert len(tail) > 10
    for t in tail:
        assert kernel_truth(out_id, out_photons, 0, t) == pytest.approx(
            {7: PHOTONS * float(response[t - 5])}, rel=1e-5
        )
    assert_truth_matches(out_id, out_photons, reference_truth(track_id, photons, response))


def test_overlapping_segments():
    """Segments 3 and 9 overlap, and each should get its own share."""
    signal, track_id, photons = empty_input()
    deposit(signal, track_id, photons, 0, 2, segment=3, n_photons=PHOTONS)
    deposit(signal, track_id, photons, 0, 6, segment=9, n_photons=PHOTONS / 2)
    deposit(signal, track_id, photons, 0, 6, segment=3, n_photons=PHOTONS / 4)
    response = sipm_response()

    _, out_id, out_photons = run_kernel(signal, track_id, photons, response)

    assert kernel_truth(out_id, out_photons, 0, 10) == pytest.approx(
        {
            3: PHOTONS * float(response[8]) + PHOTONS / 4 * float(response[4]),
            9: PHOTONS / 2 * float(response[4]),
        },
        rel=1e-5,
    )
    assert_truth_matches(out_id, out_photons, reference_truth(track_id, photons, response))


def test_random_deposits_match_reference():
    """Random deposits on three channels. Checks the truth and the waveform."""
    rng = np.random.default_rng(321)
    ndet = 3
    signal, track_id, photons = empty_input(ndet)
    for _ in range(40):
        idet, itick = int(rng.integers(ndet)), int(rng.integers(NTICKS))
        if track_id[idet, itick, 2] != -1:
            continue  # at most three segments per input tick
        deposit(
            signal,
            track_id,
            photons,
            idet,
            itick,
            segment=int(rng.integers(5)),
            n_photons=float(rng.uniform(1, PHOTONS)),
        )
    response = sipm_response()

    out, out_id, out_photons = run_kernel(signal, track_id, photons, response)

    expected = reference_truth(track_id, photons, response)
    assert max(len(e) for ticks in expected for e in ticks) < NTRUE, 'test needs more truth slots'
    assert_truth_matches(out_id, out_photons, expected)

    wvfm = np.stack(
        [np.convolve(signal[i].astype('f8'), response.astype('f8'))[:NTICKS] for i in range(ndet)]
    )
    np.testing.assert_allclose(out, wvfm, rtol=1e-5, atol=1e-3)
