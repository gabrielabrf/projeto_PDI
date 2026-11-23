import numpy as np


def ruido_gaussiano(img_cinza, media, desvio_padrao):
    """Adiciona ruído Gaussiano N(media, desvio_padrao^2) à imagem."""
    rng = np.random.default_rng()
    ruido = rng.normal(loc=media, scale=desvio_padrao, size=img_cinza.shape)
    saida = img_cinza.astype(np.float64) + ruido
    return np.clip(saida, 0, 255).astype(np.uint8)


def ruido_sal(img_cinza, prob_sal):
    """Adiciona ruído impulsivo apenas de sal (valor 255)."""
    rng = np.random.default_rng()
    saida = img_cinza.copy()
    mascara_sal = rng.random(img_cinza.shape) < prob_sal
    saida[mascara_sal] = 255
    return saida


def ruido_pimenta(img_cinza, prob_pimenta):
    """Adiciona ruído impulsivo apenas de pimenta (valor 0)."""
    rng = np.random.default_rng()
    saida = img_cinza.copy()
    mascara_pimenta = rng.random(img_cinza.shape) < prob_pimenta
    saida[mascara_pimenta] = 0
    return saida


def ruido_sal_pimenta(img_cinza, prob_sal, prob_pimenta):
    """Adiciona ruído sal (255) e pimenta (0) de forma mutuamente exclusiva."""
    rng = np.random.default_rng()
    saida = img_cinza.copy()
    aleatorio = rng.random(img_cinza.shape)

    # Pixels < prob_sal viram 255; pixels entre prob_sal e (prob_sal + prob_pimenta) viram 0
    saida[aleatorio < prob_sal] = 255
    saida[(aleatorio >= prob_sal) & (aleatorio < (prob_sal + prob_pimenta))] = 0
    return saida