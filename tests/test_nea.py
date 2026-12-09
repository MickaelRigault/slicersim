""" Physical tests of the noise equivalent area (NEA).

The NEA of a normalized PSF ``p`` sampled on pixels is ``(sum p)**2 / sum p**2``.
For a flat noise ``V`` per pixel, the optimal (inverse-variance weighted) extraction
of a point source has a variance ``V * NEA``. These tests check that identity, the
analytic limits of the NEA, and its use for the slicer and MLA spectrographs.
"""
import numpy as np
import pytest

from slicersim import nea
from slicersim.simulation import Simulation


# ============ #
#  Fixtures    #
# ============ #
@pytest.fixture(scope="module")
def simulations():
    """ Slicer and MLA simulations of the same instrument configuration. """
    from slicersim import iotools
    config = iotools.get_config(instrument="lazuli_test.toml")
    return {"slicer": Simulation.from_config(config, slicer=True),
            "mla": Simulation.from_config(config, slicer=False)}


# ================== #
#   nea.py helpers   #
# ================== #
def test_nea_bounds():
    """ Cauchy-Schwarz: 1 <= NEA <= npix, with equality for a delta and a flat profile. """
    rng = np.random.default_rng(1)
    pixels = rng.uniform(0, 1, size=(20, 9, 9))
    nea_pixels = nea.pixels_to_nea(pixels)
    assert (nea_pixels >= 1).all() and (nea_pixels <= 81).all()

    delta = np.zeros((1, 9, 9))
    delta[0, 4, 4] = 3.
    assert np.isclose(nea.pixels_to_nea(delta), 1)
    assert np.isclose(nea.pixels_to_nea(np.ones((1, 9, 9))), 81)
    # NEA does not depend on the PSF amplitude
    assert np.allclose(nea.pixels_to_nea(pixels * 7.3), nea_pixels)


@pytest.mark.parametrize("sigma", [1., 2., 3.])
def test_gaussian_pixel_nea(sigma):
    """ Pixel integration convolves the PSF with a box of variance 1/12 pixel**2.

    Continuous NEA: 2 sqrt(pi) sigma (1D) and 4 pi sigma**2 (2D), with
    sigma**2 -> sigma**2 + 1/12 once integrated over the pixels (the
    convolved profile is close to a Gaussian for sigma >~ 1 pixel).
    """
    grid = "-30:30:61j" # large enough not to truncate the PSF
    sigma_eff2 = sigma**2 + 1 / 12
    nea_1d = nea.get_1dnorm_nea(np.array([sigma]), xx=grid)[0]
    nea_2d = nea.get_2dnorm_nea(np.array([sigma])[:, None, None], xx=grid, yy=grid)[0]

    assert np.isclose(nea_1d, 2 * np.sqrt(np.pi * sigma_eff2), rtol=5e-3)
    assert np.isclose(nea_2d, 4 * np.pi * sigma_eff2, rtol=5e-3)


def test_gaussian_continuous_nea():
    """ On a grid much finer than the PSF, the NEA normalized by the step is the continuous one. """
    sigma = np.array([1.])[:, None, None]
    fine = nea.get_2dnorm_nea(sigma, xx="-8:8:321j", yy="-8:8:321j") # step 0.05
    assert np.isclose(fine[0], 4 * np.pi, rtol=1e-3)

    # without normalization by the step, it is the number of (small) pixels.
    fine_npix = nea.get_2dnorm_nea(sigma, xx="-8:8:321j", yy="-8:8:321j", norm_by_step=False)
    assert np.isclose(fine_npix[0], 4 * np.pi / 0.05**2, rtol=1e-3)


def test_gaussian_unresolved_nea():
    """ An unresolved source has an NEA of 1 at a pixel center, 2 (1D) or 4 (2D) at a pixel corner. """
    sigma = np.array([1e-3])
    assert np.isclose(nea.get_1dnorm_nea(sigma, mean=0)[0], 1)
    assert np.isclose(nea.get_1dnorm_nea(sigma, mean=0.5)[0], 2)
    assert np.isclose(nea.get_2dnorm_nea(sigma[:, None, None], mean=(0, 0))[0], 1)
    assert np.isclose(nea.get_2dnorm_nea(sigma[:, None, None], mean=(0.5, 0.5))[0], 4)


def test_gaussian_nea_isotropic_and_shift():
    """ (n, 1, 1) and (n, 1, 2) sigma agree; an integer pixel shift does not change the NEA. """
    sigma = np.array([0.7, 1.5])
    grid = "-20:20:41j" # large enough not to truncate the PSF
    iso = nea.get_2dnorm_nea(sigma[:, None, None], mean=(0.3, 0.2), xx=grid, yy=grid)
    two = nea.get_2dnorm_nea(np.stack([sigma, sigma], axis=-1)[:, None, :], mean=(0.3, 0.2),
                             xx=grid, yy=grid)
    shifted = nea.get_2dnorm_nea(sigma[:, None, None], mean=(2.3, -1.8), xx=grid, yy=grid)
    assert np.allclose(iso, two)
    assert np.allclose(iso, shifted, rtol=1e-6)


# ================== #
#   Spectrographs    #
# ================== #
@pytest.mark.parametrize("kind", ["slicer", "mla"])
@pytest.mark.parametrize("position", [(0, 0), (1, 0.5), (0.3, -2.7)])
def test_nea_spatial_is_optimal_extraction(simulations, kind, position):
    """ The spatial NEA is the variance of the optimal extraction for a unit variance per spaxel. """
    spectrograph = simulations[kind].spectrograph
    nea_spatial = spectrograph.get_nea_spatial(position=position)
    unit_variance = np.ones((len(spectrograph.lbda), *spectrograph.spx_shape))
    variance = spectrograph.pointsource_variance(unit_variance, position=position, radius=1_000)
    assert nea_spatial.shape == spectrograph.lbda.shape
    assert np.allclose(nea_spatial, variance, rtol=1e-6)


def test_nea_spatial_off_field(simulations):
    """ Near the field edge, flux is lost: the NEA (variance on the total flux) increases. """
    spectrograph = simulations["mla"].spectrograph
    half_size = spectrograph.spx_shape[1] / 2
    center = spectrograph.get_nea_spatial(position=(0.5, 0.5))
    edge = spectrograph.get_nea_spatial(position=(half_size - 0.5, 0.5)) # source on the last spaxel
    assert (edge > center).all()


@pytest.mark.parametrize("kind", ["slicer", "mla"])
def test_nea_spatial_physics(simulations, kind):
    """ Physical behavior of the spatial NEA. """
    spectrograph = simulations[kind].spectrograph
    nea_spatial = spectrograph.get_nea_spatial(position=(0.5, 0.5))

    # at least one spaxel; grows with wavelength (chromatic PSF)
    assert (nea_spatial >= 1).all()
    assert (np.diff(nea_spatial) >= -1e-6).all()
    assert nea_spatial[-1] > nea_spatial[0]

    # only the position within the spaxel matters, not the distance to the field center
    assert np.allclose(spectrograph.get_nea_spatial(position=(5.5, -2.5)), nea_spatial, rtol=1e-6)
    # an undersampled PSF centered on a spaxel corner spreads over more spaxels
    assert spectrograph.get_nea_spatial(position=(0, 0))[0] > nea_spatial[0]

    # a broader PSF has a larger NEA: guiding jitter and Airy wings
    assert (spectrograph.get_nea_spatial(position=(0.5, 0.5), guiding_sigma=0) <= nea_spatial + 1e-6).all()
    assert (spectrograph.get_nea_spatial(position=(0.5, 0.5), profile="airy") > nea_spatial).all()


def test_nea_instrumental_psf(simulations):
    """ The instrumental PSF enters the spatial PSF of a slicer and the cross-dispersion of an MLA. """
    slicer = simulations["slicer"].spectrograph
    mla = simulations["mla"].spectrograph
    for spectrograph in [slicer, mla]:
        assert spectrograph.get_instrumental_psf() > 0

    position = (0.5, 0.5)
    assert (slicer.get_nea_spatial(position=position) >
            slicer.get_nea_spatial(position=position, incl_instrument=False)).all()
    assert np.allclose(mla.get_nea_spatial(position=position),
                       mla.get_nea_spatial(position=position, incl_instrument=False))
    assert (mla.get_nea_pixels() > mla.get_nea_pixels(incl_instrument=False)).all()


def test_instrumental_psf_units(simulations):
    """ The instrumental PSF is in detector pixels; each design converts it explicitly.

    It is the Gaussian sigma sqrt(spotsize**2 - 2**2) / 2 [pixels], with spotsize the
    number of pixels per resolution element. It adds in quadrature:
    - MLA: to the cross-dispersion sigma, in detector pixels;
    - slicer: to the spatial PSF, after conversion to spaxels (1 slice = _ANAMORPHOSE pixels).
    """
    slicer = simulations["slicer"].spectrograph
    mla = simulations["mla"].spectrograph
    for spectrograph in [slicer, mla]:
        spotsize = spectrograph.get_dispersion_resolution()
        assert np.isclose(spectrograph.get_instrumental_psf(), np.sqrt(spotsize**2 - 4) / 2)
        assert spectrograph.get_instrumental_psf(spotsize=1.5) is None # smaller than the footprint

    inst_pixels = mla.get_instrumental_psf()
    added_variance = (mla.get_xdisp_sigma_spectral()**2
                      - mla.get_xdisp_sigma_spectral(incl_instrument=False)**2) # [pixels**2]
    assert np.allclose(added_variance, inst_pixels**2)

    added_variance = (slicer.get_additonal_spatial_scatter(guiding_sigma=0)**2
                      - slicer.get_additonal_spatial_scatter(guiding_sigma=0, incl_instrument=False)**2)
    assert np.allclose(np.sort(added_variance), [0, (slicer.get_instrumental_psf() / slicer._ANAMORPHOSE)**2])


def test_nea_pixels(simulations):
    """ Pixels per spaxel: 1 for a slicer; the cross-dispersion NEA for an MLA. """
    assert simulations["slicer"].spectrograph.get_nea_pixels() == 1

    mla = simulations["mla"].spectrograph
    sigma = mla.get_xdisp_sigma_spectral()
    nea_pixels = mla.get_nea_pixels()
    assert nea_pixels.shape == mla.lbda.shape
    assert (nea_pixels > 1).all()
    # analytic pixel-integrated Gaussian, see test_gaussian_pixel_nea
    assert np.allclose(nea_pixels, 2 * np.sqrt(np.pi * (sigma**2 + 1 / 12)), rtol=1e-2)


def test_mla_nea_pixels_is_optimal_extraction(simulations):
    """ The MLA cross-dispersion extraction variance is the pixel variance times the pixel NEA. """
    simu = simulations["mla"]
    mla, detector = simu.spectrograph, simu.detector
    width = simu._get_xdisp_width()
    no_flux = np.zeros((len(mla.lbda), 1, 1))

    _, pixel_variance = detector.estimate_pixel_signal(no_flux, lbda=mla.lbda)
    _, spaxel_variance = mla.estimate_spx_spectrum(no_flux, detector, width=width)
    assert np.allclose(spaxel_variance, pixel_variance * mla.get_nea_pixels(width=width)[:, None, None])


# ================== #
#   Simulation       #
# ================== #
@pytest.mark.parametrize("kind", ["slicer", "mla"])
@pytest.mark.parametrize("incl_background", [False, True])
def test_nea_variance_matches_simulation(simulations, kind, incl_background):
    """ With no source, the NEA variance is the variance of the simulated extracted spectrum. """
    simu = simulations[kind]
    switch_off = ["pointsource", "host"] + ([] if incl_background else ["background"])
    _, _, variance = simu.get_spectrum(switch_off=switch_off, incl_error=True)
    nea_variance = simu.get_nea_variance(incl_background=incl_background)
    assert np.allclose(nea_variance, variance, rtol=1e-6)


@pytest.mark.parametrize("kind", ["slicer", "mla"])
def test_nea_variance_physics(simulations, kind):
    """ Background adds variance, and the variance scales with the number of ramps. """
    simu = simulations[kind]
    variance = simu.get_nea_variance()
    detector_only = simu.get_nea_variance(incl_background=False)
    assert (variance >= detector_only).all() and (variance > detector_only).any()

    nramps = simu.get_parameter("nramps")
    simu.update(nramps=3 * nramps)
    try:
        assert np.allclose(simu.get_nea_variance(), 3 * variance)
    finally:
        simu.update(nramps=nramps)


def test_slicer_vs_mla_nea(simulations):
    """ Same telescope and detector: a slicer reads fewer pixels per point source than an MLA. """
    slicer, mla = simulations["slicer"], simulations["mla"]
    nea_slicer = slicer.get_nea()
    nea_mla = mla.get_nea()
    assert (nea_mla > nea_slicer).all()

    ratio = mla.get_nea_variance(incl_background=False) / slicer.get_nea_variance(incl_background=False)
    assert (ratio > 1).all()
    # with no incident flux (detector noise only, flat over the pixels), the variance
    # ratio is the NEA ratio. Redward of ~1.2 micron, the thermal emission of the optics
    # follows the MLA cross-dispersion profile and the noise is no longer flat.
    no_flux = slicer.spectrograph.lbda < 11_000
    assert np.allclose(ratio[no_flux], (nea_mla / nea_slicer)[no_flux], rtol=1e-6)
