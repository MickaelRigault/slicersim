"""Units of the simulated signals and conversions between them.

slicersim handles the same light in several units along the simulation:

- ``"flambda"``: flux density of the scene, in erg/s/cm^2/Å;
- ``"photon"``: photon signal, in ph/s (per Å for a density);
- ``"electron"``: photo-electron signal, in e-/s (photons times the quantum
  efficiency);
- ``"adu"``: detector signal, in ADU, integrated over the exposure;
- ``"adu/s"`` and ``"adu/frame"``: detector signal per second and per frame.

`parse_unit` turns any accepted alias into one of these names, and
`flambda_to_signal` converts a flux density into a photon or electron
signal. Conversions that depend on the instrument state (integration time,
number of ramps, gain) are done by
`~slicersim.simulation.Simulation.convert_units`.

.. autosummary::

   parse_unit
   get_photon_energy
   flambda_to_signal
"""
import numpy as np

__all__ = ["HC_ERG_ANGSTROM", "UNITS", "flambda_to_signal", "get_photon_energy", "parse_unit"]

#: Planck constant times the speed of light, h*c, in erg.Å.
HC_ERG_ANGSTROM = 1.9864459e-08

#: Accepted unit names, as ``{alias: unit}`` (aliases are lower case).
UNITS = {# flux density [erg/s/cm²/Å]
         "flambda": "flambda", "erg/s/a/cm2": "flambda", "erg/s/cm2/a": "flambda",
         # photons [ph/s]
         "photon": "photon", "photons": "photon", "ph": "photon", "ph/s": "photon", "fphoton": "photon",
         # electrons [e-/s]
         "electron": "electron", "electrons": "electron", "e": "electron", "e-": "electron",
         "e-/s": "electron",
         # detector signal
         "adu": "adu", "default": "adu",
         "adu/s": "adu/s", "rate": "adu/s",
         "adu/frame": "adu/frame", "framerate": "adu/frame"}


def parse_unit(unit, accepted=None):
    """Get the standard name of a unit from any of its aliases.

    Parameters
    ----------
    unit : str
        Unit name or alias (see `UNITS`), case insensitive, e.g. ``"ph"`` or
        ``"Photons"`` for ``"photon"``, ``"e-"`` for ``"electron"``.
    accepted : list of str, optional
        Standard names accepted by the caller (e.g. ``["photon",
        "electron"]``). If None, all of them. Default is None.

    Returns
    -------
    str
        Standard name: ``"flambda"``, ``"photon"``, ``"electron"``,
        ``"adu"``, ``"adu/s"`` or ``"adu/frame"``.

    Raises
    ------
    ValueError
        If ``unit`` is not a known alias, or not among ``accepted``.

    Examples
    --------
    >>> parse_unit("ph")
    'photon'
    >>> parse_unit("e-", accepted=["photon", "electron"])
    'electron'
    """
    unit_ = UNITS.get(str(unit).lower(), None)
    if unit_ is None:
        raise ValueError(f"cannot parse {unit=}, known units: {sorted(set(UNITS.values()))}")

    if accepted is not None and unit_ not in accepted:
        raise ValueError(f"{unit=} ({unit_}) is not accepted here, use one of {accepted}")

    return unit_


def get_photon_energy(lbda):
    """Get the energy of photons.

    Parameters
    ----------
    lbda : float or array_like
        Wavelength(s) in Angstrom.

    Returns
    -------
    float or numpy.ndarray
        Photon energy, h*c/lbda, in erg.
    """
    return HC_ERG_ANGSTROM / np.asarray(lbda)


def flambda_to_signal(lbda, flux, surface, throughput=1, qe=1, dlbda=1):
    """Convert a flux density into a photon or electron signal.

    signal = flux x surface x throughput x qe x dlbda / (h*c/lbda)

    Parameters
    ----------
    lbda : array_like
        Wavelength(s) in Angstrom.
    flux : float or array_like
        Flux density in erg/s/cm^2/Å (per arcsec^2 or per spaxel for an
        extended source), broadcastable with ``lbda``.
    surface : float
        Telescope collecting surface in m^2.
    throughput : float or array_like, optional
        Optical throughput, broadcastable with ``lbda``. Default is 1.
    qe : float or array_like, optional
        Quantum efficiency in e-/ph. Keep 1 to get photons, give the QE to
        get electrons. Default is 1.
    dlbda : float or array_like, optional
        Width of the wavelength bins in Angstrom. Keep 1 to get a signal
        density per Å. Default is 1.

    Returns
    -------
    numpy.ndarray
        Signal in ph/s or e-/s (per Å if ``dlbda=1``), per the same area as
        ``flux``.

    See Also
    --------
    slicersim.spectrograph.Spectrograph.flambda2photon : This conversion on the spectrograph bins.
    """
    # erg/s/cm²/Å * cm² * Å / erg/ph = ph/s
    return np.asarray(flux) * surface * 1e4 * throughput * qe * dlbda / get_photon_energy(lbda)
