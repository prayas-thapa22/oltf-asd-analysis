# ASD / OLTF noise budget (QUEST Michelson)

Recovers external noise on QUEST’s Michelson interferometer DARM loop from the measured in-loop error ASD and the open-loop transfer function (OLTF).

## Data

This project uses ASD and OLTF measurements from the QUEST lab. **Those data files are not included and are not available to the public.** Place your own copies as `ASD.txt` and `OLTF.txt` next to `oltf_asd.py` before running.

### Expected formats

**`ASD.txt`** — two columns, no header: frequency (Hz), ASD (cts/√Hz)

```text
100    1.23
101    1.18
102    0.95
```

**`OLTF.txt`** — three columns, no header: frequency (Hz), real part, imaginary part

```text
100.0      0.30    1.70
100.8      0.75    2.40
101.7      0.28    2.20
```

## Setup

```bash
pip install numpy matplotlib
```

## Run

```bash
python oltf_asd.py
```

The script trims both datasets to 100–10⁴ Hz, interpolates the OLTF onto the ASD frequency grid, undoes the closed loop with

```text
N = E × |1 − OLTF|
```

and displays the Bode response plus the measured vs corrected ASD with cumulative RMS. Locally it can also write corrected ASD output under `figures/` (not published).
