"""Local sound measurements for text/image tool channels. No speech or sound classifiers."""
from __future__ import annotations

from io import BytesIO
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks

from robot.audio import RATE

WIDTH, HEIGHT = 840, 270
FFT = 2048
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)
MIN_LEVEL = np.float32(4 / 32768)  # four PCM counts


def db(a):
    return 20 * np.log10(np.maximum(a, 1.e-6))


def dominant(power):
    """Interpolate a local spectral maximum, omitting DC. Not a pitch estimate for broadband sound."""
    i = 1 + int(power[1:].argmax())
    if np.allclose(power[1:], power[i], atol=0):  # silence or a broadband impulse
        return None
    if 1 < i < len(power) - 1:
        a, b, c = np.log(np.maximum(power[i-1:i+2], 1.e-20))
        if 2 * b > a + c:
            i += 0.5 * (c - a) / (2 * b - a - c)
    return round(float(i * RATE / FFT), 1)


def analyze(wav):
    """Return compact numeric cues and a time-aligned waveform and log-frequency spectrogram."""
    with wave.open(BytesIO(wav), "rb") as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, RATE):
            raise ValueError("Expected mono PCM16 at the microphone sample rate")
        raw = reader.readframes(reader.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    amplitude = np.abs(x)
    peak, rms = amplitude.max(), np.sqrt(np.mean(x * x))
    duration = len(x) / RATE
    # Keep at least 50% overlap even on long clips. Pool for display only.
    per_col = int(np.ceil(len(x) / (WIDTH * (FFT // 2))))
    count = WIDTH * per_col
    offsets = ((np.arange(count) + 0.5) * len(x) / count).astype(int)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, FFT // 2), FFT)
    window = np.hanning(FFT).astype(np.float32)
    magnitude = np.abs(np.fft.rfft(frames[offsets] * window)).T * (2 / window.sum())
    power = np.mean(magnitude ** 2, axis=1)
    power[0] = 0
    magnitude = magnitude.reshape(len(FREQ), WIDTH, per_col).max(axis=2)
    stats = {"peak_dbfs": round(float(db(peak)), 1), "rms_dbfs": round(float(db(rms)), 1),
             "clipped_fraction": float(np.mean((x == -1) | (x == 32767 / 32768)))}
    if peak < MIN_LEVEL:
        stats["warning"] = "Near digital silence. Check the input before interpreting this as absence of sound."
    else:
        stats["dominant_hz"] = dominant(power)
        # Fractions of non-DC spectral power. Broad high-frequency energy is useful for rubbing sounds.
        bands = (0, 250, 2000, 6000, 24001)
        stats["power_by_band_hz"] = {
            f"{a}-{min(b, RATE // 2)}": round(float(power[(a <= FREQ) & (FREQ < b)].sum() / power.sum()), 3)
            for a, b in zip(bands, bands[1:])}
        # Find prominent 10 ms bins locally so a loud hit doesn't mask a quiet one.
        step = RATE // 100
        level = db(np.maximum.reduceat(amplitude, np.arange(0, len(x), step)))
        peaks, _ = find_peaks(np.pad(level, 1, mode="minimum"), height=db(MIN_LEVEL), prominence=8, distance=6)
        peaks -= 1
        stats["level_peaks"] = []
        for i in sorted(peaks[np.argsort(level[peaks])[-24:]]):
            # Center the spectrum on the actual sample, independent of the plot resolution.
            start = int(i) * step
            at = start + int(amplitude[start:start+step].argmax())
            spectrum = np.abs(np.fft.rfft(frames[at] * window)) ** 2
            stats["level_peaks"].append({"time_s": round(at / RATE, 5), "dbfs": round(float(level[i]), 1),
                                         "dominant_hz": dominant(spectrum)})
    return stats, plot(x, magnitude, duration, stats)


def plot(x, magnitude, duration, stats):
    left, top = 68, 143
    canvas = Image.new("RGB", (left + WIDTH + 32, top + HEIGHT + 44), "#101827")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)

    def label(xy, text, anchor="lm"):
        draw.text(xy, text, font=font, fill="#e1ecf9", anchor=anchor)

    # Pool bins falling in the same row. Low frequencies may span several rows.
    edges = np.geomspace(50, RATE / 2, HEIGHT + 1)
    bins = np.searchsorted(FREQ, edges)
    rows = np.stack([magnitude[a:b].max(axis=0) if b > a else magnitude[round(hz * FFT / RATE)]
                     for a, b, hz in zip(bins, bins[1:], edges)])
    ceiling = max(-100, int(np.ceil(db(rows.max()))))
    strength = np.clip(1 + db(rows[::-1] / 10**(ceiling / 20)) / 65, 0, 1)
    palette = [(10, 15, 31), (36, 59, 111), (23, 149, 159), (242, 164, 64), (255, 249, 196)]
    colors = np.stack([np.interp(strength, np.linspace(0, 1, len(palette)), channel)
                       for channel in zip(*palette)], axis=-1)
    canvas.paste(Image.fromarray(colors.astype("uint8")), (left, top))
    label((left, 16), f"Waveform     peak {stats['peak_dbfs']} dBFS      RMS {stats['rms_dbfs']} dBFS")
    label((left, top-16), f"Spectrogram    {ceiling-65} to {ceiling} dBFS    brighter = louder")
    label((left-10, 70), "level", "rm")
    edges = np.linspace(0, len(x), WIDTH, endpoint=False).astype(int)
    scale = 35 / max(MIN_LEVEL, float(np.abs(x).max()))
    for i, (lo, hi) in enumerate(zip(np.minimum.reduceat(x, edges), np.maximum.reduceat(x, edges))):
        draw.line((left+i, 70-hi*scale, left+i, 70-lo*scale), fill="#63d7cd")
    for hz in (50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000):
        y = top + HEIGHT * np.log(RATE / 2 / hz) / np.log(RATE / 2 / 50)
        label((left-8, y), f"{hz}", "rm")
        draw.line((left-5, y, left, y), fill="#d4e1e8")
    label((left-8, top), "Hz", "rm")
    for i in range(7):
        col = left + round(i * WIDTH / 6)
        draw.line((col, top+HEIGHT, col, top+HEIGHT+5), fill="#d4e1e8")
        label((col, top+HEIGHT+21), f"{duration*i/6:.2f}s", "mm")
    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
