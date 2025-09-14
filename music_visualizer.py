import numpy as np
import matplotlib.pyplot as plt
import librosa
import sys

CHUNK = 2048  # samples per visual frame

def load_audio_librosa(path):
    y, sr = librosa.load(path, sr=44100, mono=True)
    y = y / np.max(np.abs(y))  # Normalize
    return y, sr

def visualize_audio_stream(samples, rate, chunk=CHUNK):
    L = len(samples)
    ptr = 0
    T = 1/rate
    plt.ion()
    plt.figure(figsize=(10,6))
    while ptr+chunk <= L:
        chunk_samples = samples[ptr:ptr+chunk]
        plt.clf()
        # Waveform
        plt.subplot(2,1,1)
        plt.plot(np.arange(chunk)*T+ptr*T, chunk_samples, color="#148ed6")
        plt.xlim(ptr*T, (ptr+chunk)*T)
        plt.ylim(-1.1,1.1)
        plt.title("Waveform")
        # FFT
        plt.subplot(2,1,2)
        fft = np.abs(np.fft.rfft(chunk_samples))
        fft = fft/np.max(fft) if np.max(fft)!=0 else fft
        freqs = np.linspace(0, rate/2, len(fft))
        plt.plot(freqs, fft, color="#e92664")
        plt.title("FFT Spectrum")
        plt.xlabel("Frequency (Hz)")
        plt.tight_layout()
        plt.pause(0.03)
        ptr += chunk
    plt.ioff()
    plt.show()

def main_mp3_viz(filename):
    print(f"Loading {filename}")
    samples, sr = load_audio_librosa(filename)
    print(f"Loaded audio ({len(samples)/sr:.2f} seconds at {sr} Hz)")
    visualize_audio_stream(samples, sr)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python music_visualizer.py <music.mp3>")
    else:
        main_mp3_viz(sys.argv[1])
