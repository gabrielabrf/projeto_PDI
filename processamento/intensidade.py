import numpy as np


def limiarizar(img_cinza, k):
  """Limiarização binária com limiar k (exclusiva para escala de cinza)."""
  return np.where(img_cinza >= k, 255, 0).astype(np.uint8)


def logaritmica(img, c):
  """Transformação logarítmica: s = c * log(1 + r) (suporta cinza e RGB)."""
  r_norm = img.astype(np.float64) / 255.0
  s = c * np.log1p(r_norm)
  return np.clip(s * 255.0, 0, 255).astype(np.uint8)


def potencia(img, c, gamma):
  """Transformação de potência (gama): s = c * (r ^ gamma) (suporta cinza e RGB)."""
  r_norm = img.astype(np.float64) / 255.0
  s = c * np.power(r_norm, gamma)
  return np.clip(s * 255.0, 0, 255).astype(np.uint8)


def equalizar_histograma(img_cinza):
  """Equaliza o histograma via CDF (exclusiva para escala de cinza)."""
  hist, _ = np.histogram(img_cinza.flatten(), bins=256, range=[0, 256])
  cdf = hist.cumsum()

  cdf_mascarada = np.ma.masked_equal(cdf, 0)
  cdf_min = cdf_mascarada.min()
  total_pixels = img_cinza.size

  if total_pixels == cdf_min:
    return img_cinza.copy()

  lut = np.round(((cdf_mascarada - cdf_min) / (total_pixels - cdf_min)) * 255)
  lut = np.ma.filled(lut, 0).astype(np.uint8)

  return lut[img_cinza]


def fatiamento(img_cinza, a, b, preservar_fundo=True):
  """Realça intensidades na faixa [A, B] (exclusiva para escala de cinza)."""
  mascara = (img_cinza >= a) & (img_cinza <= b)
  if preservar_fundo:
    saida = np.where(mascara, 255, img_cinza)
  else:
    saida = np.where(mascara, 255, 0)
  return saida.astype(np.uint8)