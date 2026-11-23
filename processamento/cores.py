import numpy as np


def decompor_rgb(img_rgb):
    """Retorna os 3 canais R, G e B como matrizes 2D em escala de cinza (uint8)."""
    r = img_rgb[:, :, 0].astype(np.uint8)
    g = img_rgb[:, :, 1].astype(np.uint8)
    b = img_rgb[:, :, 2].astype(np.uint8)
    return r, g, b


def decompor_hsv(img_rgb):
    """Converte RGB (0-255) para HSV seguindo as equações matemáticas padrão

    e retorna H, S, V escalonados para [0, 255] (uint8) para visualização em cinza.
    """
    img_norm = img_rgb.astype(np.float64) / 255.0
    r, g, b = img_norm[:, :, 0], img_norm[:, :, 1], img_norm[:, :, 2]

    c_max = np.max(img_norm, axis=2)
    c_min = np.min(img_norm, axis=2)
    delta = c_max - c_min

    # Canal H (Matiz - Hue): calculado em graus [0, 360) e normalizado para [0, 1]
    h = np.zeros_like(c_max)
    mask = delta > 0

    idx_r = mask & (c_max == r)
    idx_g = mask & (c_max == g)
    idx_b = mask & (c_max == b)

    h[idx_r] = (60 * (((g[idx_r] - b[idx_r]) / delta[idx_r]) % 6)) / 360.0
    h[idx_g] = (60 * (((b[idx_g] - r[idx_g]) / delta[idx_g]) + 2)) / 360.0
    h[idx_b] = (60 * (((r[idx_b] - g[idx_b]) / delta[idx_b]) + 4)) / 360.0

    # Canal S (Saturação)
    s = np.zeros_like(c_max)
    mask_v = c_max > 0
    s[mask_v] = delta[mask_v] / c_max[mask_v]

    # Canal V (Valor / Brilho)
    v = c_max

    # Escalonamento para 8 bits [0, 255]
    h_uint8 = np.clip(h * 255, 0, 255).astype(np.uint8)
    s_uint8 = np.clip(s * 255, 0, 255).astype(np.uint8)
    v_uint8 = np.clip(v * 255, 0, 255).astype(np.uint8)

    return h_uint8, s_uint8, v_uint8