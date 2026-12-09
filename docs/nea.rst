Noise equivalent area
=====================

This page explains what the noise equivalent area (NEA) is, how
``slicersim`` computes it, how to use it to estimate the noise of a point
source, and why it makes an image slicer more sensitive than a micro-lens
array (MLA) on the same detector.

Summary
-------

- The **NEA** is the effective number of pixels whose noise ends up in the
  optimally extracted flux of a point source. With a flat noise variance
  :math:`V` per pixel, the extracted flux has a variance :math:`V \times
  \mathrm{NEA}`.
- It is computed per wavelength bin, in two steps: the **spatial NEA** (the
  number of spaxels under the PSF), times the **number of detector pixels per
  spaxel** (1 for a slicer, the cross-dispersion NEA of the trace for an MLA).
- On the same detector, an MLA reads 3 to 6 times more pixels per point
  source than a slicer. In detector-limited observations, this gives the
  slicer an SNR 1.6 to 2.3 times larger (see `Slicer vs MLA`_).

Definition
----------

A point source of total flux :math:`F` falls on pixels :math:`i` with
fractions :math:`p_i` of its flux, such that the data are
:math:`d_i = F\,p_i + n_i`, with :math:`n_i` a noise of variance
:math:`V_i`. The optimal (inverse-variance weighted least-square) estimate of
:math:`F` is

.. math::

   \hat F = \frac{\sum_i p_i d_i / V_i}{\sum_i p_i^2 / V_i},
   \qquad
   \mathrm{Var}(\hat F) = \frac{1}{\sum_i p_i^2 / V_i}.

For a flat noise, :math:`V_i = V`, this is

.. math::

   \mathrm{Var}(\hat F) = V \times \mathrm{NEA},
   \qquad
   \mathrm{NEA} = \frac{1}{\sum_i p_i^2}.

The NEA only depends on the shape of the PSF on the pixels. When the pixels
receive the whole flux (:math:`\sum_i p_i = 1`), it is also
:math:`(\sum_i p_i)^2/\sum_i p_i^2`, the usual expression of
:func:`~slicersim.nea.pixels_to_nea`. By the Cauchy-Schwarz inequality,
:math:`1 \le \mathrm{NEA} \le N_\mathrm{pix}`, with :math:`\mathrm{NEA} = 1`
for a source entirely in one pixel.

For a Gaussian PSF of standard deviation :math:`\sigma` (in pixels):

- the **continuous NEA** is :math:`4\pi\sigma^2` in 2D and
  :math:`2\sqrt{\pi}\,\sigma` in 1D;
- the **pixel NEA**, from the PSF integrated over the pixels, is larger. The
  pixel integration convolves the PSF with a box of variance 1/12 pixel²,
  so that :math:`\mathrm{NEA} \simeq 4\pi(\sigma^2 + 1/12)` for
  :math:`\sigma \gtrsim 1` pixel. For an undersampled PSF it also depends on
  where the source falls within its pixel: an unresolved source has
  :math:`\mathrm{NEA} = 1` at a pixel center and 4 at a pixel corner.

The pixel NEA is the one that sets the noise, and the one ``slicersim``
uses.

How ``slicersim`` computes it
-----------------------------

Spatial NEA
^^^^^^^^^^^

:meth:`~slicersim.spectrograph.Spectrograph.get_nea_spatial` takes the
spatial PSF that the simulation uses to project the scene
(:meth:`~slicersim.spectrograph.Spectrograph.get_spatial_psf`), on the
actual spaxel grid and at the source position, and returns
:math:`1/\sum p^2`, in spaxels. As a consequence:

- it is exactly the variance of the optimal point-source extraction
  (:meth:`~slicersim.spectrograph.Spectrograph.pointsource_variance`) for a
  unit variance per spaxel;
- it depends on the position of the source within its spaxel, not on its
  distance to the field center. Positions are given from the grid center;
  for an even number of spaxels (58 for Lazuli), ``(0, 0)`` is a spaxel
  corner and ``(0.5, 0.5)`` a spaxel center;
- near the edges of the field, part of the flux is lost and the NEA
  increases;
- any PSF profile can be used: ``profile="default"`` (Gaussian) or
  ``profile="airy"``. Both include the same guiding jitter and instrumental
  PSF, so they can be compared. The Airy NEA is about 25 % larger than the
  Gaussian one, because of the wings of the Airy pattern that the Gaussian
  (matched on the FWHM) does not have.

Pixels per spaxel
^^^^^^^^^^^^^^^^^

:meth:`~slicersim.spectrograph.SlicerSpectrograph.get_nea_pixels` is the
number of detector pixels per spaxel and wavelength bin:

- **Slicer**: 1. A voxel (spaxel × wavelength bin) is one detector pixel;
  the 2 pixels of the slice width (anamorphosis) are along the dispersion,
  i.e. in the line spread function (see :doc:`anamorphosis`).
- **MLA**: each spaxel is imaged as a spectral trace, spread along the
  cross-dispersion direction by a Gaussian profile
  (:meth:`~slicersim.spectrograph.MLASpectrograph.get_xdisp_profile`,
  stddev :meth:`~slicersim.spectrograph.MLASpectrograph.get_xdisp_sigma_spectral`).
  :meth:`~slicersim.spectrograph.MLASpectrograph.get_nea_pixels` is the NEA
  of this profile over the extraction width (``xdisp_width`` or
  ``xdisp_width_insigma`` in the extraction configuration). It increases with
  wavelength as the trace broadens, and further if the extraction width
  truncates the trace.

The total NEA, in detector pixels, is the product of the two
(:meth:`~slicersim.simulation.Simulation.get_nea`).

Instrumental PSF
^^^^^^^^^^^^^^^^

The PSF of the spectrograph optics
(:meth:`~slicersim.spectrograph.Spectrograph.get_instrumental_psf`) is the
Gaussian sigma :math:`\sqrt{s^2 - 2^2}/2`, in **detector pixels**, where
:math:`s` is the number of pixels per resolution element
(``dispersion_resolution``) and 2 pixels the expected geometric footprint. It
does not enter at the same place, nor in the same unit, for the two designs:

- slicer: it broadens the spatial PSF, in spaxels. A slice width is imaged on
  ``_ANAMORPHOSE = 2`` detector pixels, so the sigma is divided by 2. It
  increases the spatial NEA;
- MLA: it broadens the cross-dispersion trace, which is measured on the
  detector, so it is added in detector pixels to the cross-dispersion sigma.
  It increases the number of pixels per spaxel. The spatial PSF on the
  micro-lenses is not affected.

All NEA methods take ``incl_instrument=True`` by default; set it to False to
see the contribution of the telescope and guiding only.

Variance from the NEA
---------------------

:meth:`~slicersim.simulation.Simulation.get_nea_variance` estimates the
variance of the extracted point-source spectrum as

.. math::

   \mathrm{Var}(\lambda) = \mathrm{NEA}_\mathrm{spatial}(\lambda) \times
   V_\mathrm{spaxel}(\lambda),

where :math:`V_\mathrm{spaxel}`
(:meth:`~slicersim.simulation.Simulation.get_spaxel_variance`) is the
variance of a single extracted spaxel with no source. It is computed with the
same detector chain as the cubes (1 pixel per voxel for a slicer, the optimal
cross-dispersion extraction for an MLA) and includes the ``nramps`` ramps.

It includes the detector noise (dark current, read-out noise, ROIC glow,
thermal dark) and, with ``incl_background=True`` (default), the photon noise
of the background. Including the background is valid because the NEA is
defined per wavelength bin: the background dispersed on a voxel at
:math:`\lambda` adds to the variance of that wavelength bin only, and the
zodiacal background is flat over the extent of the PSF. The host galaxy is
not flat, so it is not included.

For an MLA, the background photons follow the cross-dispersion profile, so
the noise is not flat over the pixels of a trace. This is why the variance
is computed per spaxel with the detector chain, rather than as
:math:`\mathrm{NEA}_\mathrm{pixels} \times V_\mathrm{pixel}`.

With no source, this variance equals the variance of the simulated extracted
spectrum (``get_spectrum(switch_off=["pointsource", "host"])``), for both
spectrographs. The ``spectrum`` option adds an approximate photon noise of
the source itself, which has only been validated for the default Lazuli
configuration.

.. code-block:: python

   import slicersim
   from slicersim import Simulation, get_config

   sim = Simulation.from_config(get_config(instrument="lazuli_cbe.toml"))

   nea = sim.get_nea()                                      # (nlbda,) [pixels]
   nea_airy = sim.get_nea(profile="airy")
   nea_no_inst = sim.get_nea(incl_instrument=False)
   nea_spatial = sim.spectrograph.get_nea_spatial(position=(0.5, 0.5))  # [spaxels]

   variance = sim.get_nea_variance()                        # [ADU²]
   variance_detector = sim.get_nea_variance(incl_background=False)

   sim.show_nea_fwhm()                                      # NEA and FWHM vs wavelength

Slicer vs MLA
-------------

The figure compares the two designs with the same telescope, detector,
read-out mode (``nmd = (16, 8, 0)``, 1 ramp) and spatial sampling (58 × 58
spaxels of 0.04″), from ``lazuli_cbe.toml``, for a source at the default
position ``(1, 0.5)``. Only the way a spaxel is imaged on the detector
differs. (Script: ``docs/gallery/make_nea_slicer_vs_mla.py``.)

.. figure:: gallery/nea_slicer_vs_mla.png
   :alt: Three panels as a function of wavelength. Left: the NEA in detector
         pixels, from 3 to 21 for the slicer and from 8 to 120 for the MLA,
         whose spatial NEA alone is close to the slicer's. Middle: the
         variance ratio MLA / slicer with no source, from 2.7 at 0.4 micron
         to 5.6 at 1.7 micron. Right: the SNR ratio slicer / MLA for Type Ia
         supernovae at redshifts 0.3, 0.8 and 1.5, between 1.2 and 2.3,
         below the detector-limited curve.
   :align: center

   Left: NEA in detector pixels. Middle: variance of the extracted spectrum
   with no source, MLA / slicer. Right: SNR of a Type Ia supernova at peak,
   slicer / MLA, for the same exposure.

.. list-table::
   :header-rows: 1

   * -
     - 0.5 µm
     - 1.0 µm
     - 1.5 µm
   * - NEA slicer [pixels]
     - 3.8
     - 8.7
     - 16.8
   * - NEA MLA [pixels]
     - 10.4
     - 33.3
     - 87.8
   * - MLA pixels per spaxel
     - 3.0
     - 4.1
     - 5.4
   * - variance MLA / slicer (no source)
     - 2.8
     - 3.7
     - 5.1
   * - SNR slicer / MLA, SN Ia z = 0.3
     - 1.25
     - 1.34
     - 1.94
   * - SNR slicer / MLA, SN Ia z = 1.5
     - —
     - 1.75
     - 2.17

The spatial NEAs of the two designs are similar: the MLA's is even slightly
smaller, since the instrumental PSF does not broaden its spatial PSF. The
difference comes from the detector:

- a slicer images each voxel on **one** detector pixel, the slices being
  packed side by side along the pseudo-slit;
- an MLA images each spaxel as a spectral trace that has a finite width in
  the cross-dispersion direction. Each spaxel then costs about
  :math:`2\sqrt{\pi}\,\sigma_\mathrm{xdisp}` pixels (3 to 6 for these
  parameters), and the trace broadens with wavelength.

The read-out noise, dark current and thermal dark are paid per pixel, so the
detector variance of an MLA point source is 3 to 6 times larger. The gain in
SNR depends on the regime:

- **detector limited** (faint sources, high redshift): the SNR ratio tends to
  the square root of the variance ratio, 1.6 to 2.3 (grey dashed curve);
- **photon limited** (bright sources): the source photon noise does not
  depend on the number of pixels, and the ratio tends to 1. The SN Ia at
  z = 0.3 is in between in the optical.

.. note::

   The MLA cross-dispersion parameters of the configuration files
   (``xdisp_sigma``, ``xdisp_sigma_spectral``, ``xdisp_width_insigma``) are
   generic values, not those of an actual MLA design. The comparison also
   keeps the same number of spaxels for the two designs: it does not account
   for the detector area each design needs (an MLA must space its traces to
   limit the cross-talk between them), nor for that cross-talk.
