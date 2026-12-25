"""
Amplitude spectrum and PSD of every record and channel, full length.
Not part of the main pipeline. Usage: python generate_plots.py
"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import SAMPLING_RATE, SESSIONS
from signal_processing import fft_amp, load_session, psd

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.labelsize': 11,
    'savefig.dpi': 300, 'lines.linewidth': 0.6, 'axes.grid': True,
    'grid.alpha': 0.25,
})
CHANNELS = ['Table', 'Floor 1', 'Floor 2', 'Floor 3']

for date in SESSIONS:
    for name, a in load_session(date).items():
        for spec, func, label in [('amplitude', fft_amp, 'Amplitude (a.u.)'), ('psd', psd, 'PSD')]:
            folder = f'output/{spec}'
            os.makedirs(folder, exist_ok=True)
            fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
            for j, ax in enumerate(axes):
                f, y = func(a[:, j + 1], SAMPLING_RATE)
                if spec == 'amplitude':
                    ax.plot(f, y, color='0.2')
                    ax.set_ylim(bottom=0)
                else:
                    ax.semilogy(f[1:], y[1:], color='0.2')
                ax.set_ylabel(f'{CHANNELS[j]}\n{label}', fontsize=9)
            axes[0].set_xlim([1, 38])
            axes[0].set_title(f'{date} {name} ({len(a) / SAMPLING_RATE:.0f} s)', fontsize=10)
            axes[-1].set_xlabel('Frequency (Hz)')
            fig.tight_layout()
            fig.savefig(f'{folder}/{date}_{name}.png')
            plt.close(fig)
        print(f"  {date} {name}")
