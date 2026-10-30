#!/usr/bin/env python3
#coding -*-coding:Utf-8 -*

# Import
import sys # basic files tools
import os
import matplotlib as mpl
from matplotlib import pyplot as plt
import numpy as np
from functionsPlots import *


#Define the styple of the plots
#mpl.style.use("seaborn")

params = {
    "backend": "qt5agg",
    "xtick.labelsize": "x-large",
    "ytick.labelsize": "x-large",
    "axes.labelsize": "x-large",
    "axes.titlesize": "x-large",
    "legend.fontsize": "x-large",
    "figure.figsize": (12, 9),
}
mpl.rcParams.update(params)


display_width = 80

lpink = '#dc267f'


                

#############################################################################
""" READ THE FILES """

file_list = os.listdir('Spectra/')
print(len(file_list), ' files to plot')
print('Files to treat: ', file_list)

norm = False

""" LOOP ONTO ALL FILES """
fig, ax = plt.subplots(1, 1, sharex = True)
for fname in file_list:
    freq, intensity = read_spectrum('Spectra/' + fname)
    if norm:
        intensity = intensity / np.max(intensity)
    ax.plot(freq, intensity, label=fname, linewidth=1)
ax.set_xlabel("Frequency /MHz")
ax.set_ylabel("Intensity /mV")
ax.legend()



fig.subplots_adjust(
    left=0.08,
    right=0.98,
    bottom=0.08,
    top=0.98,
    wspace=0.05,
    hspace=0.05,
)
plt.show(block=True)

fig.savefig('plotSpectra.pdf', format="pdf")

    




