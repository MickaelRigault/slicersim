r"""Noise Equivalent Area (NEA) of PSF profiles.

The NEA of a PSF sampled on pixels :math:`p_i` is

.. math::

    \mathrm{NEA} = \frac{\left(\sum_i p_i\right)^2}{\sum_i p_i^2}
    \times \Delta,

where :math:`\Delta` is the pixel area (or size in 1D) when the result is
normalized by the sampling step.

Two different quantities can be computed:

- the **pixel NEA**, from a PSF integrated over the actual pixels (e.g.
  `get_1dnorm_nea`, `get_2dnorm_nea` with a grid step of 1 pixel). This is
  the quantity that sets the variance of an optimal extraction, and it
  depends on the pixel size and on the position of the source within its
  pixel;
- the **continuous NEA**, from a PSF evaluated on a grid much finer than
  the pixels (e.g. `get_2dpsf_nea`). It does not depend on the sampling,
  and is smaller than the pixel NEA.

Grids are given as pixel centers, ``"-7:7:15j"`` meaning pixels centered on
-7, ..., 7, with (0, 0) at the center of a pixel. They must be large enough
to contain the PSF (about +/-5 sigma around the source); otherwise the PSF is
truncated and the NEA underestimated.

For the NEA of a simulated instrument, use
`~slicersim.spectrograph.Spectrograph.get_nea_spatial`, computed on the
actual spaxel grid.
"""

import warnings

import numpy as np


def _parse_grid(xx):
    """Parse a grid given as a `numpy.r_` slice string (e.g. ``"-7:7:15j"``) or an array."""
    if isinstance(xx, str):
        start, stop, step = xx.split(":")
        step = complex(step) if step.strip().endswith("j") else float(step)
        return np.r_[float(start):float(stop):step]

    return np.asarray(xx)


# ========================= #
#                           #
#   Generic Astropy PSF     #
#                           #
# ========================= #
def get_2dpsf_nea(name, xx="-7:7:15j", yy="-7:7:15j", norm_by_step=True,
                      position=(0, 0), **kwargs): # pragma: no cover 
    """Get the Noise Equivalent Area (NEA) of an astropy 2D PSF model.

    Parameters
    ----------
    name : str
        Name of the 2D PSF model from astropy, see
        `~slicersim.profiles.get_profilemodel`. Shortcuts:

        - ``"airy"``, ``"airydisk"``: ``"AiryDisk2D"``
        - ``"gaussian"``, ``"gauss"``, ``"normal"``: ``"Gaussian2D"``
        - ``"moffat"``: ``"Moffat2D"``
        - ``"sersic"``: ``"Sersic2D"``
        - ``"ricker"``, ``"mexican"``, ``"mexicanhat"``: ``"RickerWavelet2D"``
        - ``"lorentz"``: ``"Lorentz2D"``
    xx, yy : str or array_like, optional
        Coordinates where the PSF is evaluated. A string is interpreted as a
        `numpy.r_` slice expression. Default is ``"-7:7:15j"``.
    norm_by_step : bool, optional
        If True, multiply the NEA by the pixel area
        ``(xx[1] - xx[0]) * (yy[1] - yy[0])`` (``xx`` and ``yy`` must then be
        regularly spaced), such that the result does not depend on the
        sampling. Default is True.
    position : tuple of float, optional
        ``(x, y)`` location of the PSF centroid. Default is (0, 0).
    **kwargs
        Goes to `~slicersim.profiles.get_profilemodel`, and from there to the
        astropy model initializer, see
        https://docs.astropy.org/en/latest/modeling/predef_models2D.html.
        Models other than ``AiryDisk2D`` and ``Gaussian2D`` require
        ``normalized=False`` (the NEA does not depend on the amplitude).

    Returns
    -------
    numpy.ndarray
        Noise equivalent area, in units of ``xx`` squared if
        ``norm_by_step`` (in pixels of the sampling grid otherwise).

    Notes
    -----
    The model must be evaluated on a stack of PSFs (see Notes of
    `get_2d_nea`), e.g. by giving its size parameter as an array of shape
    ``(n, 1, 1)``.
    """
    from .profiles import get_profilemodel
    psfmodel = get_profilemodel(name, position=position, **kwargs)
    return get_2d_nea(psfmodel, xx=xx, yy=yy, norm_by_step=norm_by_step)

# ========================= #
#                           #
#   Noise Equivalent Area   #
#                           #
# ========================= #
def pixels_to_nea(pixels, norm=1): # pragma: no cover 
    r"""Compute the Noise Equivalent Area (NEA) from sampled pixels.

    .. math::

        \mathrm{NEA} = \mathrm{norm} \times
        \frac{\left(\sum p\right)^2}{\sum p^2}

    The sums ignore NaNs and are done over the last axis if
    ``pixels.ndim == 2`` (1D profiles), or over the last 2 axes otherwise
    (2D profiles).

    Parameters
    ----------
    pixels : numpy.ndarray
        Input pixels, of shape ``(n, nx)`` (1D profiles) or
        ``(..., ny, nx)`` (2D profiles).
    norm : float, optional
        Normalization factor, typically the pixel size (1D) or area (2D).
        Default is 1.

    Returns
    -------
    numpy.ndarray
        Noise Equivalent Area.

    Warns
    -----
    UserWarning
        If ``pixels`` has more than 3 dimensions.
    """
    if np.ndim(pixels) == 2:
        nea = np.nansum(pixels, axis=1)**2 / np.nansum(pixels**2, axis=1) * norm
    else:
        if np.ndim(pixels) > 3:
            warnings.warn("input pixels dimension greater than 3... integration over last 2 used.")
        
        nea = np.nansum(pixels, axis=(-2,-1))**2 / np.nansum(pixels**2, axis=(-2,-1)) * norm
        
    return nea

def get_1d_nea(func, xx="-7:7:15j", norm_by_step=True, **kwargs): # pragma: no cover 
    """Get the Noise Equivalent Area (NEA) of a 1D function.

    Parameters
    ----------
    func : callable
        1D PSF function such that ``pixels = func(xx, **kwargs)`` is an
        array of shape ``(n, len(xx))``.
    xx : str or array_like, optional
        Coordinates where the PSF is evaluated. A string is interpreted as a
        `numpy.r_` slice expression. Default is ``"-7:7:15j"``.
    norm_by_step : bool, optional
        If True, multiply the NEA by the step ``xx[1] - xx[0]`` (``xx`` must
        then be regularly spaced), such that the result does not depend on
        the sampling: ``get_1d_nea(func, xx="-9:9:0.5")`` and
        ``get_1d_nea(func, xx="-9:9:0.05")`` are then equal.
        Default is True.
    **kwargs
        Goes to ``func``.

    Returns
    -------
    numpy.ndarray
        NEA (integrated over ``xx``), of shape ``(n,)``.
    """
    xx = _parse_grid(xx)
    if norm_by_step:
        norm = xx[1]-xx[0]
    else:
        norm = 1
        
    pixels = func(xx, **kwargs)
    return pixels_to_nea(pixels, norm=norm)

def get_2d_nea(func, xx="-7:7:15j", yy="-7:7:15j",
                  norm_by_step=True, **kwargs): # pragma: no cover 
    """Get the Noise Equivalent Area (NEA) of a 2D function.

    Parameters
    ----------
    func : callable
        2D PSF function such that ``pixels = func(x, y, **kwargs)``, where
        ``x`` and ``y`` are the open mesh-grid ``xx[None, :]`` (shape
        ``(1, N)``) and ``yy[:, None]`` (shape ``(M, 1)``), returns an array
        of shape ``(..., M, N)``.
    xx, yy : str or array_like, optional
        Coordinates where the PSF is evaluated. A string is interpreted as a
        `numpy.r_` slice expression. Default is ``"-7:7:15j"``.
    norm_by_step : bool, optional
        If True, multiply the NEA by the pixel area
        ``(xx[1] - xx[0]) * (yy[1] - yy[0])`` (``xx`` and ``yy`` must then be
        regularly spaced), such that the result does not depend on the
        sampling. Default is True.
    **kwargs
        Goes to ``func``.

    Returns
    -------
    numpy.ndarray
        NEA (integrated over ``xx`` and ``yy``), of shape ``(...)``.

    Notes
    -----
    `pixels_to_nea` treats 2D inputs as a set of 1D profiles: ``func`` must
    return an array with at least one leading axis, i.e. of shape
    ``(n, M, N)``, for the NEA to be computed over the 2D images.
    """
    xx = _parse_grid(xx)
    yy = _parse_grid(yy)

    if norm_by_step:
        norm = (xx[1]-xx[0]) * (yy[1]-yy[0])
    else:
        norm = 1

    pixels = func(xx[None,:], yy[:,None], **kwargs)
    return pixels_to_nea(pixels, norm=norm)
        
# ------------------ #
#  Gaussian Shortcut #
# ------------------ #
def get_1dnorm_nea(sigma, xx="-7:7:15j", mean=0): # pragma: no cover 
    """Get the Noise Equivalent Area (NEA) of a 1D Gaussian.

    The Gaussian is integrated over the pixels centered on ``xx`` (see
    `~slicersim.utils.integ_gaussian1D_erf`), and the NEA is normalized by
    the pixel size.

    Parameters
    ----------
    sigma : float or numpy.ndarray
        Standard deviation(s) of the Gaussian, in units of ``xx``.
    xx : str or array_like, optional
        Regularly spaced pixel centers. A string is interpreted as a
        `numpy.r_` slice expression. Default is ``"-7:7:15j"``.
    mean : float, optional
        Mean of the Gaussian. Default is 0.

    Returns
    -------
    numpy.ndarray
        NEA (integrated over ``xx``), in units of ``xx``, one per ``sigma``.
    """
    from .utils import integ_gaussian1D_erf

    def _integ_gaussian1d(xx, sigma, mean):
        step = xx[1] - xx[0]
        x_edges = np.r_[xx - step / 2, xx[-1] + step / 2]
        return integ_gaussian1D_erf(x_edges, np.atleast_1d(sigma)[:, None], mu=mean, normed=True)

    return get_1d_nea(_integ_gaussian1d, xx=xx, sigma=sigma, mean=mean)

def get_2dnorm_nea(sigma, xx="-7:7:15j", yy="-7:7:15j", mean=(0,0),
                  norm_by_step = True): # pragma: no cover 
    """Get the Noise Equivalent Area (NEA) of a 2D Gaussian.

    This is a shortcut for `get_2d_nea` with ``func=get_gaussian2d`` (see
    `~slicersim.profiles.get_gaussian2d`).

    Parameters
    ----------
    sigma : array_like
        Standard deviations of the Gaussian, in units of ``xx``, of shape
        ``(n, 1, 2)`` with the last axis being ``(sigma_y, sigma_x)``, or
        ``(n, 1, 1)`` for an isotropic Gaussian (see Notes of `get_2d_nea`).
    xx, yy : str or array_like, optional
        Regularly spaced pixel centers. A string is interpreted as a
        `numpy.r_` slice expression. Default is ``"-7:7:15j"``.
    mean : tuple of float, optional
        ``(x, y)`` center of the Gaussian. Default is (0, 0).
    norm_by_step : bool, optional
        If True, multiply the NEA by the pixel area (see `get_2d_nea`).
        Default is True.

    Returns
    -------
    numpy.ndarray
        NEA (integrated over ``xx`` and ``yy``), in units of ``xx`` squared,
        of shape ``(n,)``.
    """
    from .profiles import get_gaussian2d
    return get_2d_nea(get_gaussian2d, xx=xx, yy=yy, norm_by_step=norm_by_step,
                      sigma=sigma, mean=mean)
    



