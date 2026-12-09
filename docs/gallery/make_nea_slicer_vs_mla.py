"""Noise equivalent area: image slicer vs micro-lens array (MLA).

Run: python make_nea_slicer_vs_mla.py
Writes nea_slicer_vs_mla.png next to this script.

Both spectrographs use the same telescope, detector, read-out and spatial
sampling (``lazuli_cbe.toml``); only the way a spaxel is imaged on the detector
differs (1 pixel per voxel for the slicer, a cross-dispersed trace for the MLA).
"""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from slicersim import Simulation, get_config

warnings.simplefilter("ignore")
HERE = Path(__file__).parent

BLUE, GOLD, GREY, GREEN, RED = "#194D80", "#E09F3E", "#ADADAD", "#566E3D", "#A22522"

# ------------------------------------------------------------------ #
#  simulations                                                       #
# ------------------------------------------------------------------ #
config = get_config(instrument="lazuli_cbe.toml")
slicer = Simulation.from_config(config, slicer=True)
mla = Simulation.from_config(config, slicer=False)
lbda = slicer.spectrograph.lbda / 1e4 # micron
position = slicer.scene.pointsource.position

nea_slicer = slicer.get_nea()
nea_mla = mla.get_nea()
nea_mla_spatial = mla.spectrograph.get_nea_spatial(position=position)

var_ratio_detector = mla.get_nea_variance(incl_background=False) / slicer.get_nea_variance(incl_background=False)
var_ratio = mla.get_nea_variance() / slicer.get_nea_variance()

snr_ratios = {}
for redshift in [0.3, 0.8, 1.5]:
    slicer.update(pointsource__redshift=redshift)
    mla.update(pointsource__redshift=redshift)
    snr_slicer, snr_mla = slicer.get_snr(), mla.get_snr()
    snr_ratios[redshift] = np.where(snr_slicer > 0.5, snr_slicer / snr_mla, np.nan)

# ------------------------------------------------------------------ #
#  figure                                                            #
# ------------------------------------------------------------------ #
fig, (ax_nea, ax_var, ax_snr) = plt.subplots(ncols=3, figsize=(13, 3.8),
                                             gridspec_kw={"wspace": 0.3})

ax_nea.plot(lbda, nea_slicer, color=BLUE, label="slicer")
ax_nea.plot(lbda, nea_mla, color=GOLD, label="MLA")
ax_nea.plot(lbda, nea_mla_spatial, color=GOLD, ls="--", label="MLA, spatial only")
ax_nea.set_yscale("log")
ax_nea.set_ylabel("NEA [detector pixels]")
ax_nea.set_title("pixels read per point source", fontsize="medium")

ax_var.plot(lbda, var_ratio, color=BLUE, label="detector + zodi")
ax_var.plot(lbda, var_ratio_detector, color=GREY, ls="--", label="detector only")
ax_var.set_ylabel("variance ratio  MLA / slicer")
ax_var.set_title("no source: detector & background", fontsize="medium")
ax_var.set_ylim(bottom=1)

for redshift, color in zip(snr_ratios, [BLUE, GOLD, GREEN]):
    ax_snr.plot(lbda, snr_ratios[redshift], color=color, label=f"SN Ia z={redshift}")
ax_snr.plot(lbda, np.sqrt(var_ratio), color=GREY, ls="--", label="detector limited")
ax_snr.axhline(1, color=GREY, lw=0.8)
ax_snr.set_ylabel("SNR ratio  slicer / MLA")
ax_snr.set_title("same exposure", fontsize="medium")
ax_snr.set_ylim(0.9, 2.6)

for ax in (ax_nea, ax_var, ax_snr):
    ax.set_xlabel(r"wavelength [$\mu$m]")
    ax.legend(fontsize="small", frameon=False)

fig.savefig(HERE / "nea_slicer_vs_mla.png", dpi=150, bbox_inches="tight")
