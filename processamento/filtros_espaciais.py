import numpy as np
from scipy.ndimage import convolve, maximum_filter, median_filter, minimum_filter


def _aplicar_por_canal(func):
  """Permite que funções 2D sejam aplicadas automaticamente em imagens RGB (3D)."""

  def wrapper(img, *args, **kwargs):
    if img.ndim == 3:
      canais = [func(img[:, :, c], *args, **kwargs) for c in range(3)]
      return np.stack(canais, axis=2)
    return func(img, *args, **kwargs)

  return wrapper


def _criar_kernel_gaussiano(tam_janela, sigma):
  raio = tam_janela // 2
  eixo = np.arange(-raio, raio + 1)
  x, y = np.meshgrid(eixo, eixo)
  kernel = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
  return kernel / np.sum(kernel)


@_aplicar_por_canal
def media_gaussiana(img_cinza, tam_janela, sigma):
  kernel = _criar_kernel_gaussiano(tam_janela, sigma)
  saida = convolve(img_cinza.astype(np.float64), kernel, mode="reflect")
  return np.clip(saida, 0, 255).astype(np.uint8)


@_aplicar_por_canal
def mediana(img_cinza, tam_janela):
  return median_filter(img_cinza, size=tam_janela, mode="reflect").astype(
      np.uint8
  )


@_aplicar_por_canal
def minimo(img_cinza, tam_janela):
  return minimum_filter(img_cinza, size=tam_janela, mode="reflect").astype(
      np.uint8
  )


@_aplicar_por_canal
def maximo(img_cinza, tam_janela):
  return maximum_filter(img_cinza, size=tam_janela, mode="reflect").astype(
      np.uint8
  )


@_aplicar_por_canal
def mascara_agucamento(img_cinza, tam_janela, ganho_k):
  f = img_cinza.astype(np.float64)
  kernel_media = np.ones((tam_janela, tam_janela), dtype=np.float64) / (
      tam_janela**2
  )
  f_borrada = convolve(f, kernel_media, mode="reflect")
  g = f + ganho_k * (f - f_borrada)
  return np.clip(g, 0, 255).astype(np.uint8)


def realce_laplaciano(img, tam_janela=3):
  """Retorna (imagem_realcada, laplaciano_ajustado) para cinza ou RGB."""

  def _lap_2d(canal):
    f = canal.astype(np.float64)
    if tam_janela == 3:
      kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)
    else:
      kernel = np.ones((tam_janela, tam_janela), dtype=np.float64)
      centro = tam_janela // 2
      kernel[centro, centro] = -(tam_janela**2 - 1)

    lap = convolve(f, kernel, mode="reflect")
    realcada = np.clip(f - lap, 0, 255).astype(np.uint8)

    lap_min, lap_max = lap.min(), lap.max()
    if lap_max > lap_min:
      lap_ajust = ((lap - lap_min) / (lap_max - lap_min) * 255.0).astype(
          np.uint8
      )
    else:
      lap_ajust = np.zeros_like(canal, dtype=np.uint8)
    return realcada, lap_ajust

  if img.ndim == 3:
    res = [_lap_2d(img[:, :, c]) for c in range(3)]
    realcada_rgb = np.stack([r[0] for r in res], axis=2)
    lap_rgb = np.stack([r[1] for r in res], axis=2)
    return realcada_rgb, lap_rgb
  return _lap_2d(img)


@_aplicar_por_canal
def gradiente_sobel(img_cinza, tam_janela=3):
  f = img_cinza.astype(np.float64)
  if tam_janela == 3:
    gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
  else:
    gx_kernel = np.array(
        [
            [-2, -1, 0, 1, 2],
            [-3, -2, 0, 2, 3],
            [-4, -3, 0, 3, 4],
            [-3, -2, 0, 2, 3],
            [-2, -1, 0, 1, 2],
        ],
        dtype=np.float64,
    )
    gy_kernel = gx_kernel.T

  gx = convolve(f, gx_kernel, mode="reflect")
  gy = convolve(f, gy_kernel, mode="reflect")
  magnitude = np.hypot(gx, gy)
  if magnitude.max() > 0:
    magnitude = (magnitude / magnitude.max()) * 255.0
  return np.clip(magnitude, 0, 255).astype(np.uint8)


@_aplicar_por_canal
def mediana_adaptativa(img_cinza, s_max):
  saida = img_cinza.copy()
  processado = np.zeros(img_cinza.shape, dtype=bool)
  z_xy = img_cinza

  for s in range(3, s_max + 1, 2):
    z_min = minimum_filter(img_cinza, size=s, mode="reflect")
    z_max = maximum_filter(img_cinza, size=s, mode="reflect")
    z_med = median_filter(img_cinza, size=s, mode="reflect")

    cond_a = (z_med > z_min) & (z_med < z_max) & (~processado)
    cond_b = (z_xy > z_min) & (z_xy < z_max)

    saida[cond_a & cond_b] = z_xy[cond_a & cond_b]
    saida[cond_a & (~cond_b)] = z_med[cond_a & (~cond_b)]

    processado |= cond_a
    if s == s_max:
      restantes = ~processado
      saida[restantes] = z_med[restantes]

  return saida.astype(np.uint8)