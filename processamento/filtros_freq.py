import numpy as np


def _filtrar_canal_freq(img_2d, tipo_filtro, d0, ordem=2):
  m, n = img_2d.shape
  p, q = 2 * m, 2 * n

  img_pad = np.zeros((p, q), dtype=np.float64)
  img_pad[:m, :n] = img_2d.astype(np.float64)

  f_shift = np.fft.fftshift(np.fft.fft2(img_pad))

  u = np.arange(p) - (p / 2.0)
  v = np.arange(q) - (q / 2.0)
  V, U = np.meshgrid(v, u)
  d_uv = np.sqrt(U**2 + V**2)
  d_uv_safe = np.where(d_uv == 0, 1e-6, d_uv)

  if tipo_filtro == "pb_gauss":
    h = np.exp(-(d_uv**2) / (2.0 * (d0**2)))
  elif tipo_filtro == "pa_gauss":
    h = 1.0 - np.exp(-(d_uv**2) / (2.0 * (d0**2)))
  elif tipo_filtro == "pb_butter":
    h = 1.0 / (1.0 + (d_uv / d0) ** (2 * ordem))
  elif tipo_filtro == "pa_butter":
    h = 1.0 / (1.0 + (d0 / d_uv_safe) ** (2 * ordem))
  else:
    h = np.ones((p, q), dtype=np.float64)

  g_ishift = np.fft.ifftshift(f_shift * h)
  img_filtrada_pad = np.real(np.fft.ifft2(g_ishift))
  return np.clip(img_filtrada_pad[:m, :n], 0, 255).astype(np.uint8)


def _aplicar_filtro_frequencia(img, tipo_filtro, d0, ordem=2):
  if img.ndim == 3:
    canais = [
        _filtrar_canal_freq(img[:, :, c], tipo_filtro, d0, ordem)
        for c in range(3)
    ]
    return np.stack(canais, axis=2)
  return _filtrar_canal_freq(img, tipo_filtro, d0, ordem)


def passa_baixa_gaussiano(img, d0):
  return _aplicar_filtro_frequencia(img, "pb_gauss", d0)


def passa_alta_gaussiano(img, d0):
  return _aplicar_filtro_frequencia(img, "pa_gauss", d0)


def passa_baixa_butterworth(img, d0, ordem):
  return _aplicar_filtro_frequencia(img, "pb_butter", d0, ordem)


def passa_alta_butterworth(img, d0, ordem):
  return _aplicar_filtro_frequencia(img, "pa_butter", d0, ordem)