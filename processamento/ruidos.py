import numpy as np


def ruido_gaussiano(img, media, desvio_padrao):
  rng = np.random.default_rng()
  ruido = rng.normal(loc=media, scale=desvio_padrao, size=img.shape)
  saida = img.astype(np.float64) + ruido
  return np.clip(saida, 0, 255).astype(np.uint8)


def ruido_sal(img, prob_sal):
  rng = np.random.default_rng()
  saida = img.copy()
  mascara_sal = rng.random(img.shape[:2]) < prob_sal
  saida[mascara_sal] = 255
  return saida


def ruido_pimenta(img, prob_pimenta):
  rng = np.random.default_rng()
  saida = img.copy()
  mascara_pimenta = rng.random(img.shape[:2]) < prob_pimenta
  saida[mascara_pimenta] = 0
  return saida


def ruido_sal_pimenta(img, prob_sal, prob_pimenta):
  rng = np.random.default_rng()
  saida = img.copy()

  # Normaliza caso a soma ultrapasse 1.0 por segurança
  soma = prob_sal + prob_pimenta
  if soma > 1.0:
    prob_sal = prob_sal / soma
    prob_pimenta = prob_pimenta / soma

  aleatorio = rng.random(img.shape[:2])
  saida[aleatorio < prob_sal] = 255
  saida[(aleatorio >= prob_sal) & (aleatorio < (prob_sal + prob_pimenta))] = 0
  return saida