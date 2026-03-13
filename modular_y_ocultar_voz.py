#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modular_y_ocultar_voz.py

Código completo en Python para:
 - cargar dos archivos WAV (canción + voz)
 - ajustar longitudes y muestreo
 - normalizar señales
 - modular la voz (DSB-SC) hacia una portadora fc para "esconderla" en el espectro
 - mezclar la voz modulada con la canción
 - intentar recuperar la voz mediante demodulación coherente y filtrado (LPF)
 - guardar archivos WAV: mezcla y voz recuperada
 - mostrar gráficas: dominio del tiempo y espectros (FFT)

Librerías usadas:
 - numpy
 - scipy
 - matplotlib
 - soundfile

Ejemplo de uso:
 python modular_y_ocultar_voz.py --song cancion.wav --voice voz.wav --fc 8000 --voice_gain 0.03

Autor: Asistente (ejemplo educativo)
Fecha: 2026

NOTAS IMPORTANTES:
 - El método usado aquí es DSB-SC (Double-SideBand Suppressed-Carrier).
   Para recuperar la voz se realiza demodulación coherente (multiplicar por la misma portadora)
   y luego aplicar un filtro pasa-bajos para extraer la componente base (la voz).
 - Para que la modulación funcione correctamente, la frecuencia de muestreo (sr) debe ser > 2*(fc + BW_voz).
   El script comprueba esto y ajusta fc automáticamente si es necesario.
"""
import argparse
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import rfft, rfftfreq, irfft

# -------------------------
# Utilidades
# -------------------------

def to_mono(x: np.ndarray) -> np.ndarray:
    """Convierte a mono si es estéreo (media entre canales)."""
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1)

def resample_if_needed(sig: np.ndarray, src_sr: int, tgt_sr: int) -> np.ndarray:
    """Re-muestrea si src_sr != tgt_sr usando scipy.signal.resample."""
    if src_sr == tgt_sr:
        return sig
    duration = sig.shape[0] / src_sr
    tgt_len = int(round(duration * tgt_sr))
    return signal.resample(sig, tgt_len)

def pad_or_trim(sig: np.ndarray, target_len: int) -> np.ndarray:
    """Recorta o rellena con ceros hasta target_len."""
    cur = sig.shape[0]
    if cur == target_len:
        return sig
    if cur < target_len:
        return np.concatenate([sig, np.zeros(target_len - cur, dtype=sig.dtype)])
    else:
        return sig[:target_len]

def normalize(sig: np.ndarray, eps=1e-12) -> np.ndarray:
    """Normaliza máximo absoluto a 1 (si no es todo ceros)."""
    m = np.max(np.abs(sig))
    if m < eps:
        return sig
    return sig / m

def compute_spectrum(sig: np.ndarray, sr: int):
    """Retorna frecuencias (rfft) y magnitud (abs) y los coeficientes complejos."""
    N = sig.shape[0]
    fft_vals = rfft(sig)
    freqs = rfftfreq(N, 1.0 / sr)
    mag = np.abs(fft_vals)
    return freqs, mag, fft_vals

def plot_time(sig_list, sr, titles, samples_plot=2000):
    """Dibuja fragmentos en dominio del tiempo para señales en sig_list."""
    n = len(sig_list)
    plt.figure(figsize=(12, 3 * n))
    t = np.arange(min(len(sig_list[0]), samples_plot)) / sr
    for i, sig in enumerate(sig_list):
        ax = plt.subplot(n, 1, i + 1)
        ax.plot(t, sig[:len(t)])
        ax.set_title(titles[i])
        ax.set_xlabel("Tiempo (s)")
        ax.set_ylabel("Amplitud")
        ax.grid(True)
    plt.tight_layout()

def plot_spectra(freqs_list, mags_list, titles, sr, show_db=True, xlimit=None):
    """Dibuja varios espectros (en dB o lineal)."""
    n = len(freqs_list)
    plt.figure(figsize=(12, 3 * n))
    for i in range(n):
        freqs = freqs_list[i]
        mag = mags_list[i]
        ax = plt.subplot(n, 1, i + 1)
        if show_db:
            ax.plot(freqs, 20 * np.log10(mag + 1e-12))
            ax.set_ylabel("Magnitud (dB)")
        else:
            ax.plot(freqs, mag)
            ax.set_ylabel("Magnitud")
        ax.set_title(titles[i])
        ax.set_xlabel("Frecuencia (Hz)")
        ax.grid(True)
        if xlimit is None:
            ax.set_xlim(0, sr/2)
        else:
            ax.set_xlim(0, xlimit)
    plt.tight_layout()

# -------------------------
# Modulación / Demodulación
# -------------------------

def modulate_dsb_sc(baseband: np.ndarray, sr: int, fc: float):
    """
    Modula la señal baseband multiplicándola por cos(2π f_c t).
    Retorna la señal modulada en tiempo.
    """
    N = baseband.shape[0]
    t = np.arange(N) / sr
    carrier = np.cos(2.0 * np.pi * fc * t)
    return baseband * carrier

def demodulate_coherent(mixed: np.ndarray, sr: int, fc: float, lpf_cutoff_hz: float, lpf_order=6):
    """
    Demodulación coherente:
     - multiplicar por la misma portadora (cos)
     - aplicar filtro pasa-bajos (Butterworth) para extraer la componente base
    Devuelve la señal demodulada y la señal tras multiplicar por la portadora (antes de filtrar).
    """
    N = mixed.shape[0]
    t = np.arange(N) / sr
    carrier = np.cos(2.0 * np.pi * fc * t)
    multiplied = mixed * carrier  # contiene 0.5*baseband + componentes a 2*fc
    # diseño filtro pasa bajos
    nyq = 0.5 * sr
    Wn = lpf_cutoff_hz / nyq
    if Wn >= 1.0:
        raise ValueError("La frecuencia de corte del LPF es >= Nyquist. Elija sr mayor o cutoff menor.")
    b, a = signal.butter(lpf_order, Wn, btype='low')
    recovered = signal.filtfilt(b, a, multiplied)
    # el término útil es aproximadamente 0.5 * baseband (DSB-SC demodulado)
    recovered = recovered * 2.0  # compensar la 0.5 (aproximación)
    return recovered, multiplied

# -------------------------
# Flujo principal
# -------------------------

def main():
    parser = argparse.ArgumentParser(description="Modular la voz (DSB-SC) y ocultarla en una canción; luego intentar recuperarla.")
    parser.add_argument('--song', required=True, help='Archivo WAV de la canción (audio principal).')
    parser.add_argument('--voice', required=True, help='Archivo WAV de la voz (mensaje a ocultar).')
    parser.add_argument('--voice_gain', type=float, default=0.03, help='Ganancia aplicada a la voz (antes de modular). Ej: 0.03')
    parser.add_argument('--fc', type=float, default=8000.0, help='Frecuencia de la portadora (Hz) para modular la voz.')
    parser.add_argument('--out_mix', default='mezcla_modulada.wav', help='Nombre del WAV de salida con la mezcla.')
    parser.add_argument('--out_recovered', default='voz_recuperada.wav', help='Nombre del WAV de salida con la voz recuperada.')
    parser.add_argument('--voice_bw', type=float, default=4000.0, help='Ancho de banda estimado de la voz (Hz). Usado para chequear fc y para LPF.')
    parser.add_argument('--show_time', action='store_true', help='Mostrar también señales en dominio del tiempo.')
    args = parser.parse_args()

    # Lectura
    print("Leyendo archivos...")
    song, sr_song = sf.read(args.song)
    voice, sr_voice = sf.read(args.voice)

    # Mono
    song = to_mono(song.astype(np.float64))
    voice = to_mono(voice.astype(np.float64))

    # Si tasas distintas, re-muestrear la voz a sr_song (dejamos la canción como referencia)
    if sr_song != sr_voice:
        print(f"Resampleando voz de {sr_voice} Hz a {sr_song} Hz...")
        voice = resample_if_needed(voice, sr_voice, sr_song)
    sr = sr_song

    # Chequeo de fc vs Nyquist: necesitamos fc + voice_bw < sr/2
    max_allowed_fc = 0.5 * sr - args.voice_bw - 100  # margen de 100Hz
    if args.fc > max_allowed_fc:
        print(f"Advertencia: fc={args.fc} Hz es muy alta para sr={sr} Hz con bw={args.voice_bw} Hz.")
        print(f"Ajustando fc a {max_allowed_fc:.1f} Hz para evitar aliasing.")
        fc = max(1000.0, max_allowed_fc)  # nunca menor a 1kHz por seguridad
    else:
        fc = args.fc

    # Ajustar longitudes
    maxlen = max(song.shape[0], voice.shape[0])
    song = pad_or_trim(song, maxlen)
    voice = pad_or_trim(voice, maxlen)

    # Normalizar por separado
    song_n = normalize(song)
    voice_n = normalize(voice)

    # Escalar la voz (ganancia controlable)
    voice_scaled = voice_n * args.voice_gain

    # Modular la voz
    print(f"Modulando la voz con fc = {fc:.1f} Hz (DSB-SC)...")
    voice_mod = modulate_dsb_sc(voice_scaled, sr, fc)

    # Mezclar: canción + voz_modulada
    mixed = song_n + voice_mod
    # evitar clipping: escalar si es necesario
    peak = np.max(np.abs(mixed))
    if peak > 1.0:
        mixed = mixed / peak

    # Guardar mezcla
    print(f"Guardando mezcla en '{args.out_mix}' ...")
    sf.write(args.out_mix, mixed.astype(np.float32), sr)

    # Calcular espectros
    freqs_song, mag_song, fft_song = compute_spectrum(song_n, sr)
    freqs_voice, mag_voice, fft_voice = compute_spectrum(voice_n, sr)
    freqs_voice_mod, mag_voice_mod, fft_voice_mod = compute_spectrum(voice_mod, sr)
    freqs_mixed, mag_mixed, fft_mixed = compute_spectrum(mixed, sr)

    # Mostrar gráficos (tiempo + espectros)
    titles_time = ['Canción (fragmento)', 'Voz original (fragmento)', 'Voz modulada (fragmento)', 'Mezcla (fragmento)']
    if args.show_time:
        # Mostrar fragmentos en tiempo (primeros 2000 muestras o menos)
        plot_time([song_n, voice_scaled, voice_mod, mixed], sr, titles_time, samples_plot=min(2000, mixed.shape[0]))

    # Espectros: mostrar voz, voz modulada, canción, mezcla
    plot_spectra(
        [freqs_voice, freqs_voice_mod, freqs_song, freqs_mixed],
        [mag_voice, mag_voice_mod, mag_song, mag_mixed],
        ['Espectro - Voz original', f'Espectro - Voz modulada (fc={fc:.1f} Hz)', 'Espectro - Canción', 'Espectro - Mezcla'],
        sr,
        show_db=True,
        xlimit=min(sr/2, fc + args.voice_bw * 1.5)  # foco inicial en región relevante
    )

    # -------------------------
    # Recuperación de la voz
    # -------------------------
    # Demodulación coherente (multiplicar por la misma portadora)
    # Luego filtro pasa-bajos con cutoff = voice_bw/2 or voice_bw (usamos voice_bw)
    lpf_cutoff = args.voice_bw  # ejemplo: si voice_bw=4000 Hz, usamos cutoff 4000 Hz
    print(f"Demodulando coherentemente y aplicando LPF con cutoff {lpf_cutoff} Hz...")
    recovered, multiplied = demodulate_coherent(mixed, sr, fc, lpf_cutoff_hz=lpf_cutoff, lpf_order=6)
    # Normalizar recovered para guardar
    recovered_n = normalize(recovered)

    # Guardar voz recuperada
    print(f"Guardando voz recuperada en '{args.out_recovered}' ...")
    sf.write(args.out_recovered, recovered_n.astype(np.float32), sr)

    # Espectro de la señal multiplicada y de la recuperada
    freqs_mult, mag_mult, fft_mult = compute_spectrum(multiplied, sr)
    freqs_rec, mag_rec, fft_rec = compute_spectrum(recovered_n, sr)

    # Mostrar espectros de multiplicado y recuperado
    plot_spectra(
        [freqs_mult, freqs_rec],
        [mag_mult, mag_rec],
        ['Espectro - Señal tras multiplicar por portadora (antes LPF)', 'Espectro - Voz recuperada (después LPF)'],
        sr,
        show_db=True,
        xlimit=min(sr/2, args.voice_bw * 2)
    )

    plt.show()

    print("Proceso completado.")
    print(f"Archivos generados: '{args.out_mix}', '{args.out_recovered}'")
    print("Consejos:")
    print(" - Ajusta --voice_gain para hacer la voz más o menos audible en la mezcla.")
    print(" - Ajusta --fc (asegúrate que fc + voice_bw < sr/2).")
    print(" - Si la voz no se recupera bien, intenta usar portadora con fase correcta (aquí asumimos fase 0) y/o mejorar la precisión del LPF.")

if __name__ == "__main__":
    main()