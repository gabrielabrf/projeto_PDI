import numpy as np


def limiarizar(img_cinza, k):
    """Limiarização binária com limiar k."""
    return np.where(img_cinza >= k, 255, 0).astype(np.uint8)


def logaritmica(img_cinza, c):
    """Transformação logarítmica: s = c * log(1 + r).

    Nota: normaliza r para [0, 1] ou aplica diretamente dependendo da escala de c.
    """
    r = img_cinza.astype(np.float64)
    # Normaliza para [0, 1] para que o ganho c tenha comportamento previsível
    r_norm = r / 255.0
    s = c * np.log1p(r_norm)
    # Escala de volta para [0, 255]
    s_scaled = (s / np.max(s) * 255.0) if np.max(s) > 0 else s
    return np.clip(s_scaled, 0, 255).astype(np.uint8)


def potencia(img_cinza, c, gamma):
    """Transformação de potência (gama): s = c * (r ^ gamma)."""
    r_norm = img_cinza.astype(np.float64) / 255.0
    s = c * np.power(r_norm, gamma)
    return np.clip(s * 255.0, 0, 255).astype(np.uint8)


def equalizar_histograma(img_cinza):
    """Equaliza o histograma via Função de Distribuição Acumulada (CDF)."""
    hist, _ = np.histogram(img_cinza.flatten(), bins=256, range=[0, 256])
    cdf = hist.cumsum()

    # Ignora zeros para encontrar o mínimo positivo da CDF
    cdf_mascarada = np.ma.masked_equal(cdf, 0)
    cdf_min = cdf_mascarada.min()
    total_pixels = img_cinza.size

    if total_pixels == cdf_min:
        return img_cinza.copy()

    # Mapeamento: h(v) = round(((cdf(v) - cdf_min) / (M*N - cdf_min)) * 255)
    lut = np.round(((cdf_mascarada - cdf_min) / (total_pixels - cdf_min)) * 255)
    lut = np.ma.filled(lut, 0).astype(np.uint8)

    return lut[img_cinza]


def fatiamento(img_cinza, a, b, preservar_fundo=True):
    """Realça intensidades na faixa [A, B] para 255.

    Se preservar_fundo=False, zera o restante; se True, mantém os valores originais.
    """
    mascara = (img_cinza >= a) & (img_cinza <= b)
    if preservar_fundo:
        saida = np.where(mascara, 255, img_cinza)
    else:
        saida = np.where(mascara, 255, 0)
    return saida.astype(np.uint8)