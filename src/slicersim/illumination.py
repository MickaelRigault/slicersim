"""Light entering the slicer, the input of the pixel-level simulation.

The pixel-level simulation chain is split at two physical planes:

- **slicersim** describes the light arriving at the entrance of the slicer
  (plane A): scene, telescope PSF and guiding, throughput and, optionally,
  quantum efficiency;
- **slicemapper** carries it from the slicer to the entrance of the detector
  pixels (plane B): slicing, traces, slit width and spectrograph PSF;
- **pyxim** turns it into raw up-the-ramp data.

`SlicerIllumination` is plane A. It holds no data: it keeps a frozen copy of
the simulation of each field and asks it for the signal entering the slicer
within fine cells of one spaxel row (`SlicerIllumination.get_signal`, see
`~slicersim.simulation.Simulation.get_slicer_signal`). slicemapper loops over
its slices, converts each slice into a row, and places the cells on the
detector; the slice numbering therefore lives in slicemapper only.
"""
from copy import deepcopy

import numpy as np

from .profiles import build_pixels
from .units import parse_unit

__all__ = ["SlicerIllumination"]

#: Short labels of the signal units, for plots.
UNIT_LABELS = {"electron": r"e$^-$", "photon": "ph"}

#: Colours of the fields in `SlicerIllumination.show`.
FIELD_COLORS = ["#194D80", "#E09F3E", "#566E3D", "#A22522"]


class SlicerIllumination:
    """Light entering the slicer (plane A of the pixel-level simulation).

    Instances are usually created with `from_target` (all the fields of the
    target, e.g. both Lazuli fields), or with ``target.to_illumination()``
    and ``simulation.to_illumination()``.

    The simulations are deep-copied: later changes of the target do not
    change the illumination.

    Parameters
    ----------
    simulations : slicersim.simulation.Simulation or dict
        A simulation, or ``{field: simulation}`` with one simulation set up
        per field.
    unit : str, optional
        ``"electron"`` (quantum efficiency applied: once projected on pixels,
        the wavelength is lost) or ``"photon"`` (see
        `~slicersim.units.parse_unit`). Default is ``"electron"``.
    throughput : float, callable or None, optional
        Throughput to use instead of that of the spectrograph, e.g. that of
        the internal calibration unit, as a constant or a function of
        wavelength [Å]. It is not applied to the thermal emission.
        Default is None (spectrograph throughput).
    switch_off : list of str, optional
        Scene elements to discard: any of ``"pointsource"``, ``"host"``,
        ``"background"`` and ``"thermal"``. Default is ``[]``.
    psf_profile : str, optional
        Telescope PSF profile, convolved by the guiding jitter: ``"airy"``
        (accurate) or ``"gaussian"`` (faster, e.g. to develop tests).
        Default is ``"airy"``.

    Examples
    --------
    >>> sn = slicersim.LazuliSupernova(redshift=1, host="ngc0628")  # doctest: +SKIP
    >>> illum = SlicerIllumination.from_target(sn)  # doctest: +SKIP
    >>> x_edges, y_edges, signal = illum.get_signal(row=30, field="narrow")  # doctest: +SKIP
    >>> fig = illum.show(lbda_range=[10_000, 12_000])  # doctest: +SKIP
    """

    def __init__(self, simulations, unit="electron", throughput=None, switch_off=[], psf_profile="airy"):
        """Initialize the illumination (see the class docstring for parameters)."""
        if not isinstance(simulations, dict):
            simulations = {simulations.spectrograph.get_fieldname(): simulations}

        self._simulations = {field_: deepcopy(simulation_) for field_, simulation_ in simulations.items()}
        self._unit = parse_unit(unit, accepted=["photon", "electron"])
        self._throughput = throughput
        self._switch_off = list(switch_off)
        self._psf_profile = psf_profile

    @classmethod
    def from_target(cls, target, **kwargs):
        """Build the illumination of all the fields of a target.

        Parameters
        ----------
        target : slicersim.target.VirtualTarget
            The target, e.g. a `~slicersim.lazuli.LazuliSupernova` (both
            fields) or a `~slicersim.lazuli.Lazuli3DFlat`.
        **kwargs
            Goes to the class (``unit``, ``throughput``, ``switch_off``,
            ``psf_profile``).

        Returns
        -------
        SlicerIllumination
            The illumination, with one frozen simulation per field.
        """
        return cls(target._get_field_simulations_(), **kwargs)

    def __str__(self):
        """Short description of the illumination."""
        switched_off = f", without {self.switch_off}" if self.switch_off else ""
        return f"SlicerIllumination: fields {self.fields}, {self.psf_profile} PSF, in {self.unit}/s{switched_off}"

    def __repr__(self):
        """Same as `__str__`."""
        return self.__str__()

    # ================ #
    #   Methods        #
    # ================ #
    # --------- #
    #  GETTER   #
    # --------- #
    def get_signal(self, row, lbda_edges=None, field=None, oversampling=10):
        """Get the signal entering the slicer within fine cells of one spaxel row.

        This is the input of the projection onto the detector: the row (one
        slice) is split into ``oversampling`` cells per spaxel along each
        axis, and each value is the signal [e-/s] that this cell sends into
        the spectrograph within a wavelength cell. It is the sum of all the
        scene elements (point source, host, background, thermal emission),
        with the telescope PSF and guiding, the throughput and, for
        electrons, the quantum efficiency applied. Nothing located after the
        slicer is applied (line spread function, instrumental PSF, binning,
        detector). Values are exact integrals over the cells (see
        `~slicersim.simulation.Simulation.get_slicer_signal`): summed over
        the cells of a spaxel, they give the spaxel signal whatever the
        oversampling.

        Positions are those of the slicersim cubes: spaxels from the field
        centre, ``x`` along the slices and ``y`` across them; row ``r`` is
        centred on ``y = r + 1/2 - ny/2`` (``ny`` rows in the field).

        Parameters
        ----------
        row : int
            Spaxel row (slice) of the field, from 0 to ``ny - 1``.
        lbda_edges : array_like, optional
            Wavelength cell edges in Angstrom. Cells should be much finer
            than a detector pixel along the trace when the spectrum has
            sharp features. If None, the spectrograph bins. Default is None.
        field : str, optional
            Field name (see `fields`). If None and only one field exists,
            that one. Default is None.
        oversampling : int or list of int, optional
            Cells per spaxel, the same along both axes, or
            ``[oversampling_y, oversampling_x]`` (across, along the slice).
            The cell values are exact for any oversampling; it sets how
            finely the light is placed on the detector. 10 keeps the error
            on the detector pixels within ~1% of the peak for a point
            source in the worst case (4000 Å, wide field), 6 within ~2%;
            uniform sources (flats, sky) need 1. Default is 10.

        Returns
        -------
        x_edges : numpy.ndarray
            Cell edges along the slice [spaxels], ``(nx * oversampling_x + 1,)``.
        y_edges : numpy.ndarray
            Cell edges across the slice [spaxels], ``(oversampling_y + 1,)``.
        signal : numpy.ndarray
            Signal in e-/s (or ph/s) within each cell, of shape
            ``(nlbda, oversampling_y, nx * oversampling_x)``.

        Raises
        ------
        ValueError
            If ``row`` is not in the field.

        See Also
        --------
        slicersim.simulation.Simulation.get_slicer_signal : The same for any cells.
        """
        simulation = self.get_simulation(field)
        ny, nx = simulation.spectrograph.spx_shape
        if not 0 <= row < ny:
            raise ValueError(f"{row=} is not in the field (0 to {ny - 1}).")

        if lbda_edges is None:
            lbda_edges = simulation.spectrograph.lbda_edges

        # cells of one row: (1, nx) spaxels centred on y = 0, shifted to the row
        x_edges, y_edges = build_pixels((1, nx), oversampling=oversampling)["edges"]
        x_edges, y_edges = np.ravel(x_edges), np.ravel(y_edges) + row + 0.5 - ny / 2
        return x_edges, y_edges, simulation.get_slicer_signal(x_edges, y_edges, lbda_edges, unit=self.unit,
                                                              throughput=self.throughput,
                                                              switch_off=self.switch_off,
                                                              psf_profile=self.psf_profile, cached=True)

    def get_simulation(self, field=None):
        """Get the (frozen) simulation of a field.

        Parameters
        ----------
        field : str, optional
            Field name. If None and only one field exists, that one.
            Default is None.

        Returns
        -------
        slicersim.simulation.Simulation
            The simulation of that field.

        Raises
        ------
        ValueError
            If ``field`` is None while there are several fields, or unknown.
        """
        if field is None:
            if len(self.fields) > 1:
                raise ValueError(f"several fields exist {self.fields}, field must be given.")
            field = self.fields[0]

        if field not in self.fields:
            raise ValueError(f"unknown {field=}, available: {self.fields}")

        return self._simulations[field]

    # --------- #
    #  Plotting #
    # --------- #
    def show(self, lbda_range=None, fig=None, show_spectrum=True, **kwargs): # pragma: no cover
        """Show the signal entering the slicer: the image of each field and their spectra.

        Each image is the signal per arcsec² within ``lbda_range``. The two
        Lazuli fields follow the instrument layout (narrow field on top of
        the wide one, see `~slicersim.lazuli.VirtualLazuliTarget.show_fields`).
        The panel below shows the signal entering each field per Angstrom,
        ``lbda_range`` shaded.

        Parameters
        ----------
        lbda_range : list of float, optional
            ``[min, max]`` wavelength range of the images, in Angstrom. If
            None, the full range. Default is None.
        fig : matplotlib.figure.Figure, optional
            Figure to draw into. If None, a new one is created. Default is None.
        show_spectrum : bool, optional
            If True, add the spectrum panel. Default is True.
        **kwargs
            Goes to `matplotlib.axes.Axes.imshow` (e.g. ``cmap``, ``norm``;
            default norm: log scale shared by all fields).

        Returns
        -------
        matplotlib.figure.Figure
            The figure.
        """
        import matplotlib.pyplot as plt

        signal_prop = dict(unit=self.unit, throughput=self.throughput, switch_off=self.switch_off,
                           psf_profile=self.psf_profile, cached=True)
        # images and spectra through each field
        images, spectra = [], []
        for field_ in self.fields:
            simulation = self.get_simulation(field_)
            spectrograph = simulation.spectrograph
            if lbda_range is None:
                lbda_range = spectrograph.lbda_edges[[0, -1]]

            x_edges, y_edges = map(np.ravel, spectrograph.spaxels["edges"])
            # per arcsec²: both fields share one colour scale
            images.append(simulation.get_slicer_signal(x_edges, y_edges, lbda_range, **signal_prop)[0]
                          / spectrograph.spx_area)
            spectrum = simulation.get_slicer_signal(x_edges, y_edges, spectrograph.lbda_edges, **signal_prop)
            spectra.append((spectrograph.lbda, spectrum.sum(axis=(1, 2)) / np.diff(spectrograph.lbda_edges)))

        # = axes and figure = #
        if fig is None:
            fig = plt.figure(figsize=[8, 9.5 if show_spectrum else 7])

        bottom = 0.4 if show_spectrum else 0.1
        # one log scale for all fields, over 4 decades at most (at least x2: flats);
        # fainter or empty spaxels are shown at the bottom of the scale (not as holes)
        if "norm" not in kwargs:
            from matplotlib.colors import LogNorm
            signal_max = np.max([image_.max() for image_ in images])
            signal_min = np.min([image_[image_ > 0].min(initial=signal_max) for image_ in images])
            kwargs["norm"] = LogNorm(vmin=np.clip(signal_min, signal_max * 1e-4, signal_max / 2), vmax=signal_max)
            images = [np.clip(image_, kwargs["norm"].vmin, None) for image_ in images]

        if self.fields == ["narrow", "wide"]:  # Lazuli layout
            from .lazuli import VirtualLazuliTarget
            _, axes = VirtualLazuliTarget._get_fieldlayout_(fig=fig, bottom=bottom, top=0.92)
            VirtualLazuliTarget.show_fields(images, axes=axes, **kwargs)
        else:
            axes = np.atleast_1d(fig.subplots(1, len(self.fields), gridspec_kw=dict(bottom=bottom, top=0.92)))
            for ax_, field_, image_ in zip(axes, self.fields, images):
                ax_.imshow(image_, **(dict(origin="lower", cmap="cividis", interpolation="nearest") | kwargs))
                ax_.set_title(f"{field_} field", fontsize="large")

        fig.text(0.5, 0.97, f"signal entering the slicer [{UNIT_LABELS[self.unit]}/s/arcsec$^2$], "
                 f"{lbda_range[0]:.0f}-{lbda_range[1]:.0f} " + r"$\AA$", ha="center", va="top", fontsize="large")

        # signal entering each field
        if show_spectrum:
            ax = fig.add_axes([0.1, 0.07, 0.8, 0.22])
            for index_, (field_, spectrum_) in enumerate(zip(self.fields, spectra)):
                ax.plot(*spectrum_, color=FIELD_COLORS[index_ % len(FIELD_COLORS)], lw=1.5, label=f"{field_} field")

            ax.axvspan(*lbda_range, color="#ADADAD", alpha=0.25, zorder=0)
            ax.set_yscale("log")
            ax.set_xlabel(r"wavelength [$\AA$]", fontsize="large")
            ax.set_ylabel(f"signal [{UNIT_LABELS[self.unit]}/s/" + r"$\AA$]", fontsize="large")
            ax.legend(frameon=False, fontsize="small")

        return fig

    # ============= #
    #   Properties  #
    # ============= #
    @property
    def fields(self):
        """Names of the fields."""
        return list(self._simulations)

    @property
    def unit(self):
        """Signal unit: ``"electron"`` or ``"photon"``."""
        return self._unit

    @property
    def throughput(self):
        """Custom throughput (None: that of the spectrograph)."""
        return self._throughput

    @property
    def switch_off(self):
        """Scene elements discarded."""
        return self._switch_off

    @property
    def psf_profile(self):
        """Telescope PSF profile: ``"airy"`` or ``"gaussian"``."""
        return self._psf_profile
