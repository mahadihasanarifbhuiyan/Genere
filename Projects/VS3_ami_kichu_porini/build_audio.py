import os
import subprocess
import wave

import numpy as np

SR = 48000
DURATION = 35.0
COUNT = int(SR * DURATION)
OUT_DIR = os.path.join(os.path.dirname(__file__), "assets", "audio")


def envelope(count, attack=0.005, power=2.8):
    env = np.ones(count, dtype=np.float32)
    attack_count = min(count, max(1, int(attack * SR)))
    env[:attack_count] = np.linspace(0, 1, attack_count, endpoint=False)
    if count > attack_count:
        env[attack_count:] = np.linspace(1, 0, count - attack_count) ** power
    return env


def mix_at(buffer, clip, seconds, gain=1.0):
    start = max(0, int(seconds * SR))
    end = min(len(buffer), start + len(clip))
    if end > start:
        buffer[start:end] += clip[: end - start] * gain


def tone(frequency, duration, level=0.12, harmonics=()):
    count = int(duration * SR)
    time = np.arange(count, dtype=np.float32) / SR
    signal = np.sin(2 * np.pi * frequency * time)
    for multiple, amount in harmonics:
        signal += amount * np.sin(2 * np.pi * frequency * multiple * time)
    return signal * envelope(count, 0.006, 2.8) * level


def sweep(start_hz, end_hz, duration, level=0.2):
    count = int(duration * SR)
    time = np.arange(count, dtype=np.float32) / SR
    frequencies = np.linspace(start_hz, end_hz, count, dtype=np.float32)
    phase = 2 * np.pi * np.cumsum(frequencies) / SR
    return np.sin(phase) * envelope(count, 0.004, 1.8) * level


def noise_burst(duration, level=0.12, seed=3):
    count = int(duration * SR)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, count).astype(np.float32)
    kernel = np.ones(24, dtype=np.float32) / 24
    smooth = np.convolve(noise, kernel, mode="same")
    time = np.arange(count, dtype=np.float32) / SR
    fade = np.sin(np.pi * np.clip(time / max(duration, 0.01), 0, 1)) ** 1.2
    return smooth * fade * level


def violin(duration=1.5, base_hz=196.0, level=0.13):
    count = int(duration * SR)
    time = np.arange(count, dtype=np.float32) / SR
    vibrato = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * time)
    phase = 2 * np.pi * np.cumsum(base_hz * vibrato) / SR
    signal = np.sin(phase) + 0.32 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
    return signal * envelope(count, 0.08, 0.8) * level


def make_music():
    music = np.zeros(COUNT, dtype=np.float32)
    beat = 60.0 / 118.0
    chords = [
        [261.63, 329.63, 392.00],
        [196.00, 246.94, 293.66],
        [220.00, 261.63, 329.63],
        [174.61, 220.00, 261.63],
    ]
    melody = [523.25, 659.25, 587.33, 783.99, 659.25, 523.25, 440.00, 587.33]
    index = 0
    position = 0.6
    while position < DURATION:
        chord = chords[(index // 4) % len(chords)]
        chase = position >= 29.0
        level = 1.25 if chase else 1.0
        if not (18.0 <= position < 20.4):
            bass = tone(chord[0] * 0.5, beat * 0.82, 0.06 * level)
            pluck = tone(melody[index % len(melody)], beat * 0.45, 0.045 * level, ((2, 0.16),))
            mix_at(music, bass, position, 0.65)
            mix_at(music, pluck, position + beat * 0.5, 0.72)
        if chase and index % 2 == 0:
            mix_at(music, noise_burst(0.08, 0.06, 100 + index), position, 0.6)
        position += beat
        index += 1
    fade_start = int(34.55 * SR)
    music[fade_start:] *= np.linspace(1, 0, COUNT - fade_start, dtype=np.float32)
    return music


def save_stereo(path, mono):
    audio = np.clip(mono, -0.98, 0.98)
    stereo = np.column_stack((audio, audio))
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(SR)
        file.writeframes(pcm.tobytes())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    mix = make_music()

    mix_at(mix, violin(2.2, 196.0, 0.16), 0.0, 0.9)
    mix_at(mix, noise_burst(0.22, 0.23, 12), 0.12, 0.7)
    for frequency, offset in ((880, 3.3), (1108.7, 3.42), (1318.5, 3.56)):
        mix_at(mix, tone(frequency, 0.34, 0.13, ((2, 0.12),)), offset, 0.8)

    for index in range(10):
        mix_at(mix, tone(980 if index % 2 else 760, 0.055, 0.1), 8.25 + index * 0.46, 0.7)
    for index in range(17):
        mix_at(mix, noise_burst(0.08, 0.12, 30 + index), 9.0 + index * 0.22, 0.7)
    mix_at(mix, sweep(1400, 420, 0.42, 0.28), 11.85, 0.8)

    mix_at(mix, sweep(850, 90, 0.55, 0.42), 13.16, 1.0)
    mix_at(mix, tone(72, 0.38, 0.38, ((2, 0.42), (3, 0.15))), 13.38, 1.0)
    for index in range(5):
        mix_at(mix, noise_burst(0.2, 0.17, 50 + index), 14.0 + index * 0.56, 0.75)

    for index in range(4):
        mix_at(mix, noise_burst(0.18, 0.1, 70 + index), 18.35 + index * 0.3, 0.5)
    for index in range(4):
        mix_at(mix, tone(92, 0.24, 0.28, ((2, 0.35),)), 20.7 + index * 0.46, 0.95)
    mix_at(mix, sweep(1450, 360, 0.5, 0.24), 21.2, 0.8)

    mix_at(mix, violin(2.8, 220.0, 0.15), 23.1, 0.9)
    mix_at(mix, tone(1174.7, 0.14, 0.18), 24.0, 0.7)
    mix_at(mix, tone(1046.5, 0.12, 0.17), 26.45, 0.75)

    mix_at(mix, sweep(1800, 220, 0.5, 0.4), 29.0, 0.9)
    for index in range(8):
        mix_at(mix, noise_burst(0.16, 0.18, 110 + index), 29.2 + index * 0.54, 0.8)
    mix_at(mix, tone(68, 0.42, 0.5, ((2, 0.45), (3, 0.14))), 32.58, 1.0)
    mix_at(mix, noise_burst(0.16, 0.3, 125), 32.58, 0.8)
    mix_at(mix, violin(2.0, 196.0, 0.14), 33.0, 0.85)

    raw_path = os.path.join(OUT_DIR, "master_raw.wav")
    output_path = os.path.join(OUT_DIR, "master_14lufs.wav")
    save_stereo(raw_path, mix)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", raw_path,
            "-af", "loudnorm=I=-14.1:TP=-1.0:LRA=11",
            "-ar", str(SR), "-ac", "2", output_path,
        ],
        check=True,
    )
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
