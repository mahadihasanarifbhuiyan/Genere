import asyncio
import math
import os
import subprocess
import wave
import numpy as np
import edge_tts

SR = 48000
DUR = 35.0
TOTAL_SAMPLES = int(SR * DUR)

OUT_DIR = r"D:\Genere\Projects\VS1_5_minite_aschi\assets\audio"
os.makedirs(OUT_DIR, exist_ok=True)


def save_wav(path, audio):
    audio = np.clip(audio, -0.99, 0.99)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def load_audio_mono(path):
    tmp = path + ".tmp.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", path, "-ac", "1", "-ar", str(SR),
            "-sample_fmt", "s16", tmp,
        ],
        check=True,
    )
    with wave.open(tmp, "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    os.remove(tmp)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def mix_at(buf, clip, start_sec, gain=1.0):
    i0 = int(start_sec * SR)
    if i0 >= len(buf):
        return
    i1 = min(len(buf), i0 + len(clip))
    if i1 <= i0:
        return
    buf[i0:i1] += clip[: i1 - i0] * gain


def env_ad(n, attack=0.005, decay_power=3.0):
    t = np.linspace(0, 1, n, endpoint=False)
    a_n = max(1, int(attack * SR))
    env = np.ones(n, dtype=np.float32)
    env[:a_n] = np.linspace(0, 1, a_n)
    env[a_n:] = np.linspace(1, 0, n - a_n) ** decay_power
    return env


def sfx_ping():
    n1 = int(0.14 * SR)
    t1 = np.arange(n1) / SR
    a = np.sin(2 * np.pi * 1046.5 * t1) * env_ad(n1, 0.004, 2.5)
    n2 = int(0.28 * SR)
    t2 = np.arange(n2) / SR
    b = np.sin(2 * np.pi * 1568.0 * t2) * env_ad(n2, 0.004, 2.8)
    out = np.zeros(int(0.38 * SR), dtype=np.float32)
    mix_at(out, a, 0.0, 0.45)
    mix_at(out, b, 0.075, 0.50)
    return out


def sfx_pop(freq=520.0):
    n = int(0.09 * SR)
    t = np.arange(n) / SR
    f = freq * (1.0 + 1.4 * np.exp(-t * 45.0))
    phase = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(phase) * env_ad(n, 0.002, 4.0) * 0.45


def sfx_sparkle():
    notes = [1046.5, 1318.5, 1568.0, 2093.0]
    out = np.zeros(int(0.75 * SR), dtype=np.float32)
    for i, f in enumerate(notes):
        n = int(0.28 * SR)
        t = np.arange(n) / SR
        tone = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * env_ad(n, 0.006, 2.6)
        mix_at(out, tone, i * 0.07, 0.25)
    return out


def sfx_snore():
    n = int(1.65 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(7)
    inhale = (t < 0.95).astype(np.float32)
    exhale = (t >= 1.05).astype(np.float32)
    # Vibrating low snore + filtered breath noise
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 24.0 * t)
    buzz = (np.sin(2 * np.pi * (88 + 18 * t) * t) + 0.5 * np.sin(2 * np.pi * 176 * t)) * lfo
    noise = rng.normal(0, 1, n).astype(np.float32)
    # Smooth noise slightly
    kernel = np.ones(18, dtype=np.float32) / 18.0
    noise_lp = np.convolve(noise, kernel, mode="same")
    env_in = np.sin(np.clip(t / 0.95, 0, 1) * np.pi) * inhale
    env_ex = np.sin(np.clip((t - 1.05) / 0.55, 0, 1) * np.pi) * exhale
    return ((buzz * 0.55 + noise_lp * 0.45) * env_in * 0.42 + noise_lp * env_ex * 0.22)


def sfx_tick(high=True):
    n = int(0.045 * SR)
    t = np.arange(n) / SR
    f = 1850.0 if high else 1320.0
    tone = np.sin(2 * np.pi * f * t) * env_ad(n, 0.001, 6.0)
    return tone * 0.35


def sfx_slurp():
    n = int(0.65 * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(13)
    noise = rng.normal(0, 1, n).astype(np.float32)
    sweep = 450.0 + 1800.0 * (t / 0.65) ** 1.4
    mod = np.sin(2 * np.pi * np.cumsum(sweep) / SR)
    env = np.sin(np.pi * (t / 0.65)) ** 0.9
    return (noise * 0.22 * mod + mod * 0.14) * env * 0.75


def sfx_crickets(dur_sec=1.9):
    n = int(dur_sec * SR)
    out = np.zeros(n, dtype=np.float32)
    for start in [0.05, 0.55, 1.15]:
        for k in range(3):
            cn = int(0.065 * SR)
            t = np.arange(cn) / SR
            chirp = np.sin(2 * np.pi * 4350.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 55 * t))
            chirp *= env_ad(cn, 0.005, 1.8)
            mix_at(out, chirp, start + k * 0.085, 0.12)
    return out


def sfx_car_horn():
    out = np.zeros(int(0.85 * SR), dtype=np.float32)
    for start, dur_h in [(0.0, 0.22), (0.30, 0.36)]:
        n = int(dur_h * SR)
        t = np.arange(n) / SR
        w = (
            np.sin(2 * np.pi * 415.0 * t)
            + 0.85 * np.sin(2 * np.pi * 523.0 * t)
            + 0.35 * np.sin(2 * np.pi * 830.0 * t)
        )
        w = np.tanh(w * 0.9) * env_ad(n, 0.015, 0.6)
        mix_at(out, w, start, 0.22)
    return out


def sfx_whoosh(dur_sec=0.45):
    n = int(dur_sec * SR)
    t = np.arange(n) / SR
    rng = np.random.default_rng(21)
    noise = rng.normal(0, 1, n).astype(np.float32)
    k = np.ones(14, dtype=np.float32) / 14.0
    filt = np.convolve(noise, k, mode="same")
    env = np.sin(np.pi * (t / dur_sec)) ** 1.3
    return filt * env * 0.65


def sfx_dun_dun():
    out = np.zeros(int(1.6 * SR), dtype=np.float32)
    for start, f1, dur_c in [(0.0, 110.0, 0.42), (0.48, 82.41, 0.95)]:
        n = int(dur_c * SR)
        t = np.arange(n) / SR
        chord = (
            np.sin(2 * np.pi * f1 * t)
            + 0.7 * np.sin(2 * np.pi * f1 * 1.498 * t)
            + 0.5 * np.sin(2 * np.pi * f1 * 2.0 * t)
            + 0.35 * np.sin(2 * np.pi * f1 * 2.378 * t)
        )
        chord = np.tanh(chord * 0.8) * env_ad(n, 0.012, 1.8)
        mix_at(out, chord, start, 0.34)
    return out


def sfx_scratch():
    n = int(0.32 * SR)
    t = np.arange(n) / SR
    f = 2200.0 * np.exp(-t * 8.5) + 180.0 * np.sin(2 * np.pi * 18.0 * t)
    phase = 2 * np.pi * np.cumsum(f) / SR
    w = np.tanh(2.2 * np.sin(phase)) * env_ad(n, 0.005, 1.2)
    return w * 0.34


def sfx_thud():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 135.0 * np.exp(-t * 14.0) + 42.0
    phase = 2 * np.pi * np.cumsum(f) / SR
    boom = np.sin(phase) * env_ad(n, 0.003, 3.0)
    rng = np.random.default_rng(5)
    click = rng.normal(0, 1, int(0.05 * SR)).astype(np.float32) * env_ad(int(0.05 * SR), 0.001, 5.0)
    out = boom * 0.72
    mix_at(out, click, 0.0, 0.25)
    return out


def make_cheerful_music():
    """Light playful marimba/ukulele-like loop at 126 BPM."""
    music = np.zeros(TOTAL_SAMPLES, dtype=np.float32)
    beat = 60.0 / 126.0
    # C - G - Am - F playful progression
    chords = [
        [261.63, 329.63, 392.00, 523.25],
        [196.00, 246.94, 293.66, 392.00],
        [220.00, 261.63, 329.63, 440.00],
        [174.61, 220.00, 261.63, 349.23],
    ]
    melody = [523.25, 659.25, 783.99, 659.25, 587.33, 659.25, 523.25, 440.00]
    t_cur = 0.0
    idx = 0
    while t_cur < DUR:
        ch = chords[(idx // 4) % len(chords)]
        # Soft bass on beat
        bn = int(beat * 0.9 * SR)
        bt = np.arange(bn) / SR
        bass = np.sin(2 * np.pi * (ch[0] * 0.5) * bt) * env_ad(bn, 0.008, 2.2)
        mix_at(music, bass, t_cur, 0.14)
        # Offbeat pluck chord
        pn = int(beat * 0.45 * SR)
        pt = np.arange(pn) / SR
        pluck = sum(np.sin(2 * np.pi * f * pt) for f in ch[1:]) * (1.0 / 3.0) * env_ad(pn, 0.004, 3.2)
        mix_at(music, pluck, t_cur + beat * 0.5, 0.09)
        # Playful marimba top note
        mn = int(beat * 0.65 * SR)
        mt = np.arange(mn) / SR
        mf = melody[idx % len(melody)]
        mar = (np.sin(2 * np.pi * mf * mt) + 0.18 * np.sin(4 * np.pi * mf * mt)) * env_ad(mn, 0.003, 3.6)
        mix_at(music, mar, t_cur, 0.08)
        t_cur += beat
        idx += 1

    # Duck/shape music envelope to follow comedy beats!
    env = np.ones(TOTAL_SAMPLES, dtype=np.float32) * 0.55
    def ramp(t0, t1, v0, v1):
        i0, i1 = max(0, int(t0 * SR)), min(TOTAL_SAMPLES, int(t1 * SR))
        if i1 > i0:
            env[i0:i1] = np.linspace(v0, v1, i1 - i0)
    env[: int(2.8 * SR)] = 0.0
    ramp(2.8, 3.2, 0.0, 0.72)
    env[int(3.2 * SR): int(17.8 * SR)] = 0.55
    ramp(17.8, 18.0, 0.55, 0.0)   # Silence for crickets!
    env[int(18.0 * SR): int(22.9 * SR)] = 0.0
    ramp(22.9, 23.2, 0.0, 0.55)
    env[int(23.2 * SR): int(29.8 * SR)] = 0.52
    ramp(29.8, 30.0, 0.52, 0.0)   # Stop for dun dun & scratch!
    env[int(30.0 * SR):] = 0.0
    return music * env


TTS_LINES = [
    ("vo_1", "bn-BD-PradeepNeural", "-6Hz", "+6%",  "দোস্ত, পাঁচ মিনিটে আসছি!", 0.45),
    ("vo_2", "bn-BD-PradeepNeural", "+8Hz", "+10%", "বাহ! আজ তো সময়মতো!", 3.35),
    ("vo_3", "bn-BD-PradeepNeural", "-12Hz", "-12%", "রাস্তায় আছি!", 7.35),
    ("vo_4", "bn-BD-PradeepNeural", "+2Hz", "+10%", "ত্রিশ মিনিট পর... সাত কাপ চা!", 12.60),
    ("vo_5", "bn-BD-PradeepNeural", "+12Hz", "+18%", "কই তুই?!", 20.15),
    ("vo_6", "bn-BD-PradeepNeural", "-10Hz", "-4%", "এই তো, মোড়ে! জ্যাম!", 23.85),
    ("vo_7", "bn-BD-PradeepNeural", "+4Hz", "+4%",  "বিল তুই দিবি!", 29.05),
    ("vo_8", "bn-BD-PradeepNeural", "-4Hz", "+20%", "পাঁচ মিনিট দাঁড়া, টাকা নিয়ে আসছি!", 32.15),
]


async def synth_all_tts():
    for name, voice, pitch, rate, text, _ in TTS_LINES:
        out_mp3 = os.path.join(OUT_DIR, f"{name}.mp3")
        comm = edge_tts.Communicate(text=text, voice=voice, pitch=pitch, rate=rate)
        await comm.save(out_mp3)


async def main():
    await synth_all_tts()

    mix = make_cheerful_music()

    # Mix TTS lines
    print("=== TTS durations ===")
    for name, _, _, _, text, start in TTS_LINES:
        path = os.path.join(OUT_DIR, f"{name}.mp3")
        clip = load_audio_mono(path)
        dur = len(clip) / SR
        print(f"  {name}: start={start:.2f}s dur={dur:.2f}s end={start+dur:.2f}s | {text}")
        gain = 1.05 if name == "vo_5" else 0.92
        mix_at(mix, clip, start, gain)

    # Mix comic SFX
    mix_at(mix, sfx_ping(), 0.22, 0.85)           # Scene 1 message ping
    mix_at(mix, sfx_sparkle(), 5.35, 0.65)        # Scene 2 happy thumbs-up chime
    mix_at(mix, sfx_snore(), 9.35, 0.90)          # Scene 3 loud snore
    # Scene 4 rapid clock ticks (accelerating)
    t_tick = 12.05
    step = 0.26
    hi = True
    while t_tick < 15.15:
        mix_at(mix, sfx_tick(hi), t_tick, 0.55)
        hi = not hi
        t_tick += step
        step = max(0.11, step * 0.92)
    # 7 cup pops
    for i in range(7):
        mix_at(mix, sfx_pop(460.0 + i * 55.0), 14.35 + i * 0.24, 0.52)
    mix_at(mix, sfx_slurp(), 16.55, 0.85)         # Scene 4 tea slurp
    mix_at(mix, sfx_crickets(1.9), 18.05, 0.95)   # Scene 5 crickets
    mix_at(mix, sfx_whoosh(0.28), 20.02, 0.50)    # Scene 5 fist raise punch
    mix_at(mix, sfx_car_horn(), 23.02, 0.72)      # Scene 6 car horns
    mix_at(mix, sfx_pop(680.0), 25.95, 0.45)      # Scene 6 foam drip pop
    mix_at(mix, sfx_sparkle(), 27.15, 0.80)       # Scene 7 fresh arrival sparkle
    mix_at(mix, sfx_whoosh(0.55), 28.25, 0.78)    # Scene 7 bill unroll whoosh
    mix_at(mix, sfx_dun_dun(), 30.25, 0.95)       # Scene 7 dramatic dun dun
    mix_at(mix, sfx_scratch(), 31.95, 0.95)       # Scene 8 record scratch
    mix_at(mix, sfx_whoosh(0.32), 33.45, 0.75)    # Scene 8 dash away
    mix_at(mix, sfx_thud(), 33.75, 0.95)          # Scene 8 faint thud
    mix_at(mix, sfx_ping(), 34.48, 0.88)          # Scene 8 fresh loop ping!

    raw_wav = os.path.join(OUT_DIR, "master_raw.wav")
    save_wav(raw_wav, mix)

    # Normalize to -14.1 LUFS, -1.0 dBTP, 48 kHz stereo
    norm_wav = os.path.join(OUT_DIR, "master_14lufs.wav")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", raw_wav,
            "-af", "loudnorm=I=-14.1:TP=-1.0:LRA=11",
            "-ac", "2", "-ar", "48000",
            norm_wav,
        ],
        check=True,
    )
    print(f"Saved normalized master audio: {norm_wav}")


if __name__ == "__main__":
    asyncio.run(main())
