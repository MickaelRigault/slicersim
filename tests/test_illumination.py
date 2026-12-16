import numpy as np
import pytest

from slicersim import units
from slicersim.illumination import SlicerIllumination
from slicersim.simulation import Simulation


@pytest.fixture
def simu(default_config):
    return Simulation.from_config(default_config)


def get_spaxel_edges(spectrograph):
    """ (x_edges, y_edges) of the spaxels """
    return tuple(map(np.ravel, spectrograph.spaxels["edges"]))


# tests for the func units.parse_unit
def test_parse_unit():
    assert units.parse_unit("e-") == "electron"
    assert units.parse_unit("Photons") == "photon"
    assert units.parse_unit("rate") == "adu/s", "convert_units aliases are kept"
    with pytest.raises(ValueError):
        units.parse_unit("flambdas")

    with pytest.raises(ValueError):
        units.parse_unit("adu", accepted=["photon", "electron"])


# tests for the func units.flambda_to_signal
def test_flambda_to_signal_matches_flambda2photon(simu):
    """ signal density x bin width = spectrograph flambda2photon """
    spectrograph = simu.spectrograph
    signal = units.flambda_to_signal(spectrograph.lbda, 1, spectrograph.telescope.surface,
                                     throughput=spectrograph.get_throughput())
    assert np.allclose(signal * np.diff(spectrograph.lbda_edges), spectrograph.flambda2photon)


# tests for the func utils.integ_in_bins
def test_integ_in_bins():
    from slicersim.utils import integ_in_bins
    x = np.linspace(0, 10, 101)
    assert np.allclose(integ_in_bins([0, 5, 10], x, x), [12.5, 37.5])
    assert np.allclose(integ_in_bins([2, 3.33, 7], x, np.stack([x, 2 * x])).sum(axis=-1), [22.5, 45])


# tests for the func profiles.get_airy_gaussian_density
def test_airy_gaussian_density_normalization():
    from slicersim.profiles import get_airy_density, get_airy_gaussian_density
    rho = np.linspace(0, 200, 40_001)
    for sigma in [0, 0.1, 0.3]:
        density = get_airy_gaussian_density(rho, sigma)
        assert np.isclose(np.trapezoid(density * 2 * np.pi * rho, rho), 1, atol=2e-3), f"{sigma=} not normalized"

    assert np.allclose(get_airy_gaussian_density(rho[:100], 0), get_airy_density(rho[:100]))
    assert get_airy_gaussian_density(0, 0.3) < get_airy_density(0), "the guiding lowers the peak"


# tests for the func profiles.integ_airy_gaussian
@pytest.mark.parametrize("sigma", [0, 0.125, 0.25])
def test_integ_airy_gaussian(sigma):
    from slicersim.profiles import get_airy_gaussian_density, integ_airy_gaussian
    radius, mu = 0.42, (0.3, -0.2)  # wide field at 4000 Å, in spaxels
    x_edges, y_edges = np.arange(-6, 6.1, 1.), np.arange(-3, 3.1, 1.)
    fraction = integ_airy_gaussian(x_edges, y_edges, [radius, 2 * radius], sigma, mu)
    assert fraction.shape == (2, 6, 12)

    # reference: 40x40 points per cell
    nsub = 40
    x = ((np.arange(12 * nsub) + 0.5) / nsub - 6)[None]
    y = ((np.arange(6 * nsub) + 0.5) / nsub - 3)[:, None]
    rho = np.linspace(0, 40, 20_001)
    density = np.interp(np.hypot(x - mu[0], y - mu[1]) / radius, rho, get_airy_gaussian_density(rho, sigma / radius))
    expected = (density / radius**2 / nsub**2).reshape(6, nsub, 12, nsub).sum(axis=(1, 3))
    assert np.abs(fraction[0] - expected).max() < 1e-3 * expected.max()

    # cells are exact integrals: sub-cells add up to their cell
    fine = integ_airy_gaussian(np.arange(-6, 6.01, 0.1), np.arange(-3, 3.01, 0.2), [radius], sigma, mu)
    assert np.allclose(fine.reshape(6, 5, 12, 10).sum(axis=(1, 3)), fraction[0], atol=1e-3 * fraction[0].max())


# tests for the func Spectrograph.get_spatial_psf (cells)
@pytest.mark.parametrize("profile", ["gaussian", "airy"])
def test_get_spatial_psf_cells(simu, profile):
    """ on the spaxel edges, cells give the spaxel PSF; finer cells add up to it """
    spectrograph = simu.spectrograph
    prop = dict(profile=profile, position=(3.3, -0.4), incl_instrument=False)
    psf = spectrograph.get_spatial_psf(**prop)
    x_edges, y_edges = get_spaxel_edges(spectrograph)
    assert np.allclose(spectrograph.get_spatial_psf(x_edges=x_edges, y_edges=y_edges, **prop), psf)

    # one row, oversampled by 5
    lbda = spectrograph.lbda[[10, -10]]
    row = 28
    x_fine = np.linspace(x_edges[0], x_edges[-1], 5 * len(x_edges) - 4)
    y_fine = np.linspace(y_edges[row], y_edges[row + 1], 6)
    fine = spectrograph.get_spatial_psf(x_edges=x_fine, y_edges=y_fine, lbda=lbda, **prop)
    expected = psf[[10, -10], row]
    assert np.allclose(fine.reshape(2, 5, -1, 5).sum(axis=(1, 3)), expected, atol=1e-3 * expected.max())


def test_get_spatial_psf_unknown_profile(simu):
    with pytest.raises(ValueError):
        simu.spectrograph.get_spatial_psf(profile="moffat")


# tests for the func Simulation.get_slicer_signal
def test_get_slicer_signal_shape_and_field(simu):
    x_edges, y_edges = np.linspace(-80, 80, 9), np.linspace(-10, 10, 4)
    signal = simu.get_slicer_signal(x_edges, y_edges, [6000, 7000, 8000], psf_profile="gaussian")
    assert signal.shape == (2, 3, 8)
    assert np.all(signal >= 0)
    assert np.all(signal[:, :, [0, -1]] == 0), "outside of the field, nothing enters the slicer"


def test_get_slicer_signal_additive(simu):
    """ cells are exact integrals: sub-cells (space and wavelength) add up to their cell """
    x_edges, y_edges = get_spaxel_edges(simu.spectrograph)
    lbda_edges = np.linspace(7000, 7100, 9)  # the PSF is that of the cell centre: narrow cells
    signal = simu.get_slicer_signal(x_edges, y_edges, lbda_edges[[0, 4, 8]])
    fine = simu.get_slicer_signal(np.linspace(x_edges[0], x_edges[-1], 3 * len(x_edges) - 2),
                                  np.linspace(y_edges[0], y_edges[-1], 2 * len(y_edges) - 1), lbda_edges)
    ny, nx = simu.spectrograph.spx_shape
    rebinned = fine.reshape(2, 4, ny, 2, nx, 3).sum(axis=(1, 3, 5))
    assert np.allclose(rebinned, signal, rtol=1e-3, atol=1e-3 * signal.max())


def test_get_slicer_signal_matches_scene_cubes(simu):
    """ on the spaxels and spectrograph bins, it is get_scene_cubes without LSF nor instrumental PSF """
    spectrograph = simu.spectrograph
    x_edges, y_edges = get_spaxel_edges(spectrograph)
    cubes = simu.get_scene_cubes(unit="ph", per_ramp=True, apply_lsf=False, incl_instrument=False)
    elements = {"pointsource": "pointsource", "background": "background", "thermal": "thermal_cube"}
    for name, key in elements.items():
        switch_off = [k for k in elements if k != name]
        signal = simu.get_slicer_signal(x_edges, y_edges, spectrograph.lbda_edges, unit="photon",
                                        switch_off=switch_off, psf_profile="gaussian")
        # spectra are integrated within the bins, the cubes take their value at the bin centre
        assert np.isclose(signal.sum(), cubes[key].sum(), rtol=2e-3), f"{name} does not match get_scene_cubes"


def test_get_slicer_signal_host():
    from slicersim.lazuli import LazuliSupernova
    sn = LazuliSupernova(redshift=0.5, host="sersic:bb-5000")
    simu = sn.simulation
    x_edges, y_edges = get_spaxel_edges(simu.spectrograph)
    signal = simu.get_slicer_signal(x_edges, y_edges, simu.spectrograph.lbda_edges, unit="photon",
                                    switch_off=["pointsource", "background", "thermal"], psf_profile="gaussian")
    expected = simu.get_scene_cubes(unit="ph", per_ramp=True, apply_lsf=False, incl_instrument=False)["host_cube"]
    assert np.isclose(signal.sum(), expected.sum(), rtol=2e-3)
    # images (spectra are integrated within the bins, the cubes take their value at the bin centre)
    image, expected_image = (cube_ / cube_.sum(axis=(1, 2), keepdims=True) for cube_ in [signal, expected])
    assert np.abs(image - expected_image).max() < 0.01 * expected_image.max(), "host images differ"


def test_get_slicer_signal_electron(simu):
    """ electrons = photons x QE (narrow wavelength cells) """
    lbda_edges = np.linspace(5000, 15000, 11)[:, None] + [0, 1]  # 1 Å cells
    lbda_edges = lbda_edges.ravel()
    prop = dict(x_edges=[-1, 1], y_edges=[-1, 1], lbda_edges=lbda_edges, switch_off=["thermal"])
    photon = simu.get_slicer_signal(unit="photon", **prop)[::2]
    electron = simu.get_slicer_signal(unit="electron", **prop)[::2]
    qe = simu.detector.get_qe(lbda_edges[::2] + 0.5)
    assert np.allclose(electron, photon * qe[:, None, None], rtol=1e-3)


def test_get_slicer_signal_throughput(simu):
    """ a constant custom throughput replaces that of the spectrograph """
    prop = dict(x_edges=[-1, 1], y_edges=[-1, 1], lbda_edges=np.linspace(5000, 15000, 11), switch_off=["thermal"])
    full = simu.get_slicer_signal(throughput=1, **prop)
    half = simu.get_slicer_signal(throughput=0.5, **prop)
    assert np.allclose(half, full / 2)


# tests for the class SlicerIllumination
def test_illumination_get_signal(simu):
    illum = simu.to_illumination(psf_profile="gaussian")
    assert illum.fields == ["default"] or len(illum.fields) == 1
    ny, nx = simu.spectrograph.spx_shape
    x_edges, y_edges, signal = illum.get_signal(row=3, lbda_edges=[7000, 8000, 9000], oversampling=[2, 4])
    assert signal.shape == (2, 2, 4 * nx)
    assert np.allclose(y_edges, [3 - ny / 2, 3.5 - ny / 2, 4 - ny / 2])
    assert np.allclose(x_edges[[0, -1]], [-nx / 2, nx / 2])

    # same as the spaxel row
    spaxels = simu.get_slicer_signal(*get_spaxel_edges(simu.spectrograph), [7000, 8000, 9000],
                                     psf_profile="gaussian")[:, 3]
    assert np.allclose(signal.reshape(2, 2, nx, 4).sum(axis=(1, 3)), spaxels)

    with pytest.raises(ValueError):
        illum.get_signal(row=ny)


def test_illumination_is_frozen(simu):
    illum = simu.to_illumination(psf_profile="gaussian")
    _, _, before = illum.get_signal(28, lbda_edges=[8000, 8100])
    simu.update(pointsource__position=[10, 3])
    _, _, after = illum.get_signal(28, lbda_edges=[8000, 8100])
    assert np.allclose(after, before), "the illumination changed with the simulation"


def test_lazuli_from_target_both_fields():
    from slicersim.lazuli import Lazuli3DFlat
    flat = Lazuli3DFlat.from_qth()
    field_in, config_in = flat.get_spectrograph_field()

    illum = SlicerIllumination.from_target(flat, switch_off=["thermal"])
    assert illum.fields == ["narrow", "wide"]
    assert illum.psf_profile == "airy", "Airy by default"
    assert flat.get_spectrograph_field() == (field_in, config_in), "original field not restored"
    assert isinstance(flat.to_illumination(), SlicerIllumination)

    # same as the simulation of the wide field
    flat.change_spectrograph("wide")
    _, _, signal = illum.get_signal(10, lbda_edges=[7000, 9000], field="wide", oversampling=1)
    expected = flat.simulation.get_slicer_signal(*get_spaxel_edges(flat.simulation.spectrograph), [7000, 9000],
                                                 switch_off=["thermal"])[:, 10:11]
    assert np.allclose(signal, expected)

    with pytest.raises(ValueError):  # two fields, field must be given
        illum.get_signal(0)


# tests for the func SlicerIllumination.show
def test_show_returns_figure(simu):
    matplotlib = pytest.importorskip("matplotlib")  # not a test dependency
    matplotlib.use("Agg")
    fig = simu.to_illumination(psf_profile="gaussian").show(lbda_range=[6000, 7000])
    assert isinstance(fig, matplotlib.figure.Figure)
