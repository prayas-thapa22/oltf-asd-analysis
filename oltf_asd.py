"""OLTF / ASD analysis: load data, trim the band, and plot the Bode diagram."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# Config
ASD_PATH = Path("ASD.txt")
OLTF_PATH = Path("OLTF.txt")
F_MIN = 100.0  # Hz, lower edge of the common band
F_MAX = 1e4  # Hz, upper edge of the common band
OUT_DIR = Path("figures")

# Loop correction: N = E * |1 + LOOP_SIGN * G|.
# LOOP_SIGN = N = E * |1 - OLTF|.
# Standard feedback theory gives |1 + OLTF| so set LOOP_SIGN = +1 .
LOOP_SIGN = -1


# Loading
def load_asd(path):
    """Return (frequency, ASD) arrays from a two-column text file."""
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def load_oltf(path):
    """Return (frequency, G) with G = real + 1j * imag as a complex array."""
    data = np.loadtxt(path)
    freq = data[:, 0]
    G = data[:, 1] + 1j * data[:, 2]
    return freq, G


# Trimming
def trim(freq, values, fmin, fmax):
    """Keep only the points with fmin <= freq <= fmax."""
    mask = (freq >= fmin) & (freq <= fmax)
    return freq[mask], values[mask]


# Interpolation and loop correction
def interpolate_oltf(oltf_f, G, target_f):
    """Interpolate the complex OLTF onto target_f, part by part."""
    real = np.interp(target_f, oltf_f, G.real)
    imag = np.interp(target_f, oltf_f, G.imag)
    return real + 1j * imag


def undo_loop(asd, G):
    """Recover the external noise N = E * |1 + LOOP_SIGN * G| from the error ASD E."""
    return asd * np.abs(1 + LOOP_SIGN * G)


def cumulative_rms(asd, df):
    """RMS integrated from each frequency up to the top of the band."""
    power = asd**2 * df
    return np.sqrt(np.cumsum(power[::-1])[::-1])


# Plotting
def plot_bode(freq, G):
    """plot two-panel Bode plot (magnitude in dB, phase in degrees)."""
    mag_db = 20 * np.log10(np.abs(G))
    phase_deg = np.degrees(np.angle(G))

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax_mag.semilogx(freq, mag_db)
    ax_mag.set_ylabel("|OLTF| (dB)")
    ax_mag.grid(True, which="both", alpha=0.3)

    ax_phase.semilogx(freq, phase_deg)
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.grid(True, which="both", alpha=0.3)

    fig.suptitle("Open-loop transfer function (Bode plot)")
    fig.tight_layout()
    plt.show(block=False)


def plot_asd_comparison(freq, asd, asd_corrected):
    """Plot the measured and corrected ASD, with their cumulative RMS."""
    df = np.diff(freq, append=freq[-1])
    df[-1] = df[-2]  # last bin has no neighbour, reuse the previous width
    rms = cumulative_rms(asd, df)
    rms_corrected = cumulative_rms(asd_corrected, df)

    fig, (ax_asd, ax_rms) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax_asd.loglog(freq, asd, label="Measured error ASD")
    ax_asd.loglog(freq, asd_corrected, label="External noise ASD")
    ax_asd.set_ylabel("ASD (cts/sqrt(Hz))")
    ax_asd.legend()
    ax_asd.grid(True, which="both", alpha=0.3)

    ax_rms.loglog(freq, rms, label="Measured error")
    ax_rms.loglog(freq, rms_corrected, label="External noise")
    ax_rms.set_ylabel("Cumulative RMS (cts)")
    ax_rms.set_xlabel("Frequency (Hz)")
    ax_rms.legend()
    ax_rms.grid(True, which="both", alpha=0.3)

    fig.suptitle("Error signal and external noise, with cumulative RMS")
    fig.tight_layout()
    plt.show(block=False)
    return rms, rms_corrected


def main():
    asd_f, asd = load_asd(ASD_PATH)
    oltf_f, G = load_oltf(OLTF_PATH)

    asd_f, asd = trim(asd_f, asd, F_MIN, F_MAX)
    oltf_f, G = trim(oltf_f, G, F_MIN, F_MAX)

    print(f"ASD:  {len(asd_f)} points, {asd_f[0]:.1f} to {asd_f[-1]:.1f} Hz")
    print(f"OLTF: {len(oltf_f)} points, {oltf_f[0]:.1f} to {oltf_f[-1]:.1f} Hz")

    plot_bode(oltf_f, G)

    # put the OLTF on the ASD frequency grid, then undo the loop.
    G_on_asd = interpolate_oltf(oltf_f, G, asd_f)
    asd_corrected = undo_loop(asd, G_on_asd)

    factor_100 = np.abs(1 + LOOP_SIGN * G_on_asd[0])
    print(f"Loop factor at {asd_f[0]:.0f} Hz: {factor_100:.3f} ({20 * np.log10(factor_100):.2f} dB)")
    print(f"Corrected ASD: {len(asd_corrected)} points, NaNs: {np.isnan(asd_corrected).any()}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_asd = OUT_DIR / "asd_corrected.txt"
    np.savetxt(out_asd, np.column_stack([asd_f, asd_corrected]))
    print(f"Saved {out_asd}")

    rms, rms_corrected = plot_asd_comparison(asd_f, asd, asd_corrected)
    print(f"Total RMS, measured error: {rms[0]:.3f} cts")
    print(f"Total RMS, external noise: {rms_corrected[0]:.3f} cts")

    plt.show()


if __name__ == "__main__":
    main()
