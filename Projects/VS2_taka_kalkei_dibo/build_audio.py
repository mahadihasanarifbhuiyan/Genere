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


def note(frequency, duration, level=0.12, harmonics=()):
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


def sad_violin(duration=1.5):
    count = int(duration * SR)
    time = np.arange(count, dtype=np.float32) / SR
    vibrato = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * time)
    phase = 2 * np.pi * np.cumsum(196.0 * vibrato) / SR
    tone = np.sin(phase) + 0.32 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
    return tone * envelope(count, 0.08, 0.8) * 0.14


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
    position = 3.0
    while position < DURATION:
        chord = chords[(index // 4) % len(chords)]
        if not (18.0 <= position < 20.8):
            bass = note(chord[0] * 0.5, beat * 0.82, 0.075)
            pluck = note(melody[index % len(melody)], beat * 0.45, 0.05, ((2, 0.16),))
            mix_at(music, bass, position, 0.65)
            mix_at(music, pluck, position + beat * 0.5, 0.7)
            if 23.0 <= position < 28.0:
                tick = note(1050 if index % 2 else 780, 0.06, 0.045)
                mix_at(music, tick, position, 0.55)
        position += beat
        index += 1
    fade_start = int(34.15 * SR)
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

    mix_at(mix, sad_violin(2.2), 0.05, 0.9)
    mix_at(mix, noise_burst(0.55, 0.32, 12), 3.28, 1.0)
    mix_at(mix, note(880, 0.13, 0.25), 3.5, 1.0)
    mix_at(mix, noise_burst(0.32, 0.35, 18), 7.12, 0.9)
    mix_at(mix, sweep(920, 420, 0.32, 0.28), 8.82, 1.0)

    for index in range(18):
        mix_at(mix, note(1800 if index % 2 else 1300, 0.045, 0.18), 12.15 + index * 0.25, 1.0)
    for index in range(6):
        mix_at(mix, noise_burst(0.65, 0.14, 30 + index), 12.45 + index * 0.82, 0.72)

    mix_at(mix, sweep(95, 38, 1.25, 0.5), 18.28, 1.0)
    mix_at(mix, noise_burst(1.05, 0.28, 66), 18.16, 1.0)
    mix_at(mix, note(74, 0.48, 0.46, ((2, 0.42), (3, 0.15))), 18.32, 1.0)

    for index in range(10):
        mix_at(mix, noise_burst(0.2, 0.13, 80 + index), 23.0 + index * 0.45, 0.7)
    mix_at(mix, sweep(1900, 380, 0.52, 0.28), 24.9, 1.0)
    mix_at(mix, note(1046, 0.09, 0.24), 25.55, 1.0)

    mix_at(mix, sweep(2100, 180, 0.42, 0.44), 31.12, 1.0)
    mix_at(mix, sweep(130, 46, 0.48, 0.56), 32.7, 1.0)
    mix_at(mix, noise_burst(0.12, 0.25, 101), 32.68, 0.8)
    mix_at(mix, sad_violin(2.1), 32.9, 0.85)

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
