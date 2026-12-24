#!/usr/bin/env python3
"""bgm_synth.py - procedural royalty-free (self-generated, CC0-equivalent) upbeat BGM.

Generates a ~120 BPM modern groove: kick, clap/snare, hi-hats, bouncy bass, bright plucky
chords over a I-V-vi-IV progression, with fade-in/out. No samples, no voice. Output: 44.1 kHz WAV.

Also prepares an external .wav/.mp3 file (decoded/resampled through ffmpeg) to the target duration.

CLI:
  python3 bgm_synth.py --duration 60 --out bgm.wav [--bpm 120] [--seed 7]
  python3 bgm_synth.py --duration 60 --input track.mp3 --out bgm.wav
"""
from __future__ import annotations

import argparse
import os
import subprocess
import wave

import numpy as np

SR = 44100


def _env(n, attack, decay):
    t = np.arange(n) / SR
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    return a * np.exp(-t / decay)


def kick(dur=0.35):
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.16)
    click = np.random.default_rng(1).standard_normal(n) * np.exp(-t / 0.004) * 0.25
    return np.tanh(1.6 * (body + click)) * 0.95


def clap(rng, dur=0.28):
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    # crude band-pass: difference of smoothed noise
    k1 = np.ones(3) / 3
    k2 = np.ones(24) / 24
    bp = np.convolve(noise, k1, "same") - np.convolve(noise, k2, "same")
    env = np.exp(-t / 0.09)
    for off in (0.011, 0.022):  # clap flam
        i = int(off * SR)
        env[i:] += 0.7 * np.exp(-t[:-i] / 0.012)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.35
    return (bp * env * 0.55 + tone) * 0.8


def hat(rng, open_=False):
    dur = 0.22 if open_ else 0.055
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    hp = np.diff(noise, prepend=0)
    hp = np.diff(hp, prepend=0)
    return hp * np.exp(-t / (0.08 if open_ else 0.018)) * 0.16


def _saw(freq, n, detune=0.0):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for d in (-detune, 0.0, detune) if detune else (0.0,):
        ph = (freq * (1 + d) * t) % 1.0
        s = 2 * ph - 1
        # soften with a few harmonics limit via simple averaging (cheap low-pass)
        out += s
    out /= 3 if detune else 1
    return out


def _lowpass(x, cutoff):
    from scipy.signal import lfilter
    a = np.exp(-2 * np.pi * cutoff / SR)
    return lfilter([1 - a], [1, -a], x)


def bass_note(freq, dur):
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = _saw(freq, n) * 0.6 + np.sin(2 * np.pi * freq * t) * 0.6
    x = _lowpass(x, 420)
    env = np.minimum(1, t / 0.005) * np.exp(-t / (dur * 0.55))
    return np.tanh(1.8 * x) * env * 0.55


def pluck(freq, dur, rng):
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = _saw(freq, n, detune=0.006) * 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * freq * t)) * 0.25
    x = _lowpass(_lowpass(x, 2600), 2600)
    env = np.minimum(1, t / 0.003) * np.exp(-t / 0.13)
    return x * env * 0.22


def pad(freqs, dur):
    n = int(SR * dur)
    t = np.arange(n) / SR
    x = sum(_saw(f, n, detune=0.005) for f in freqs) / len(freqs)
    x = _lowpass(_lowpass(x, 900), 900)
    env = np.minimum(1, t / 0.25) * np.minimum(1, (dur - t) / 0.25)
    return x * env * 0.12


def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _add(buf, sig, start, pan=0.0):
    i = int(round(start * SR))
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sig))
    s = sig[: j - i]
    l = np.cos((pan + 1) * np.pi / 4)
    r = np.sin((pan + 1) * np.pi / 4)
    buf[i:j, 0] += s * l
    buf[i:j, 1] += s * r


def synth(duration, bpm=120.0, seed=7, fade_in=0.6, fade_out=1.8):
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    step = beat / 4  # sixteenth note
    total = duration + 0.5
    buf = np.zeros((int(SR * total) + SR, 2))
    # I - V - vi - IV in C: C, G, Am, F (midi roots)
    prog = [(60, [60, 64, 67]), (55, [59, 62, 67]), (57, [57, 60, 64]), (53, [57, 60, 65])]
    K, C, H, HO = kick(), clap(rng), hat(rng), hat(rng, True)
    n_steps = int(np.ceil(total / step))
    bass_cache, pluck_cache = {}, {}
    for s in range(n_steps):
        t = s * step
        bar = s // 16
        pos = s % 16
        root, chord = prog[bar % 4]
        intro = t < 2 * beat * 2  # first 2 bars: lighter drums
        if pos % 4 == 0:
            _add(buf, K, t)
        if pos in (4, 12):
            _add(buf, C, t)
        if pos % 2 == 0 or not intro:
            _add(buf, H * (1.0 if pos % 2 == 0 else 0.6), t, pan=0.25)
        if pos == 14 and bar % 2 == 1:
            _add(buf, HO, t, pan=-0.3)
        # bouncy bass: eighth notes with octave jumps, syncopated 16th on the "and-a"
        if pos % 2 == 0 or pos in (7, 15):
            m = root - 24 + (12 if pos in (6, 14, 7, 15) else 0)
            key = (m, round(step * 1.8, 4))
            if key not in bass_cache:
                bass_cache[key] = bass_note(midi(m), step * 1.8)
            _add(buf, bass_cache[key] * (0.8 if intro else 1.0), t)
        # plucky chord arpeggio on 16ths, skip a few for groove
        if pos not in (3, 11):
            m = chord[[0, 1, 2, 1, 0, 2, 1, 2][pos % 8]] + 12 + (12 if pos % 8 >= 5 else 0)
            if m not in pluck_cache:
                pluck_cache[m] = pluck(midi(m), 0.5, rng)
            pan = -0.35 + 0.7 * ((pos % 4) / 3)
            _add(buf, pluck_cache[m], t, pan=pan)
        if pos == 0:
            _add(buf, pad([midi(x) for x in chord], beat * 4), t)
    n = int(round(duration * SR))
    buf = buf[:n]
    # simple stereo delay for width on the high parts is skipped; keep it clean
    t = np.arange(n) / SR
    env = np.minimum(1, t / max(fade_in, 1e-3)) * np.minimum(1, (duration - t) / max(fade_out, 1e-3))
    buf *= np.clip(env, 0, 1)[:, None]
    buf = np.tanh(buf * 1.1)
    peak = np.abs(buf).max() or 1.0
    buf = buf / peak * 0.79  # about -2 dBFS, leaves headroom for AAC overshoot
    return buf


def write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


def prepare_external(src, duration, out, fade_out=1.5):
    """Decode any ffmpeg-readable audio, loop if short, trim to duration, fade out."""
    fo = max(0.0, duration - fade_out)
    cmd = ["ffmpeg", "-v", "error", "-y", "-stream_loop", "-1", "-i", src, "-t", f"{duration:.3f}",
           "-af", f"afade=t=in:st=0:d=0.4,afade=t=out:st={fo:.3f}:d={fade_out:.3f}",
           "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", out]
    subprocess.run(cmd, check=True)
    return out


def make_bgm(duration, out, bgm="auto", bpm=120.0):
    if bgm in (None, "auto", "synth"):
        write_wav(out, synth(duration, bpm=bpm))
        return out, "procedural synth (self-generated)"
    if not os.path.exists(bgm):
        raise FileNotFoundError(bgm)
    prepare_external(bgm, duration, out)
    return out, f"external file {bgm}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--bpm", type=float, default=120)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--input")
    ap.add_argument("--out", default="bgm.wav")
    a = ap.parse_args()
    if a.input:
        prepare_external(a.input, a.duration, a.out)
    else:
        write_wav(a.out, synth(a.duration, a.bpm, a.seed))
    print(a.out)


if __name__ == "__main__":
    main()
