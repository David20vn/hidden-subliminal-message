# 🎧 Audio Voice Hiding using Fourier Modulation

This project demonstrates how a voice signal can be hidden inside a music signal using **Amplitude Modulation (DSB-SC)** and later recovered using **coherent demodulation and filtering**.

It is an academic project focused on concepts such as:

* Fourier Transform
* Frequency spectrum analysis
* Amplitude Modulation
* Bandwidth and filtering
* Signal mixing and recovery

---

## Features

Load two WAV audio files:

* A **song** (carrier signal)
* A **voice recording** (message signal)

Automatically:

* Convert stereo to mono
* Normalize signals
* Adjust lengths
* Modulate voice to a higher frequency band
* Mix both signals

Recover the hidden voice using:

* Coherent demodulation
* Low-pass filtering

Generate:

* Mixed audio file
* Recovered voice audio
* Frequency spectrum plots

---

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

Place your `.wav` files in the project folder.

Example:

```bash
python modular_y_ocultar_voz.py --song song.wav --voice voice.wav --fc 8000 --voice_gain 0.03 --show_time
```

---

## Output Files

The program will generate:

* `mezcla_modulada.wav` → song with hidden voice
* `voz_recuperada.wav` → recovered voice

---

## Important Notes

* Use WAV format only
* Recommended sampling rate: **44100 Hz**
* Voice gain should be small (0.01 – 0.05) to remain hidden
* Carrier frequency must satisfy:

```
fc + voice_bandwidth < sampling_rate / 2
```

---

## Academic Purpose

This project was created to demonstrate practical applications of:

* Spectral translation
* Signal multiplexing concepts
* Analog communication systems

---

## Author

David Vásquez Naranjo
Systems Engineering Student

---

