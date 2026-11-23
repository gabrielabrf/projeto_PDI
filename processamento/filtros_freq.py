import numpy as np


def _aplicar_filtro_frequencia(img_cinza, tipo_filtro, d0, ordem=2):
    """Aplica filtragem no domínio da frequência usando FFT 2D com padding."""
    m, n = img_cinza.shape
    p, q = 2 * m, 2 * n

    # 1. Padding com zeros para (2M, 2N)
    img_pad = np.zeros((p, q), dtype=np.float64)
    img_pad[:m, :n] = img_cinza.astype(np.float64)

    # 2. FFT 2D e centralização do espectro
    f_transform = np.fft.fft2(img_pad)
    f_shift = np.fft.fftshift(f_transform)

    # 3. Grade de distâncias D(u, v) até o centro (P/2, Q/2)
    u = np.arange(p) - (p / 2.0)
    v = np.arange(q) - (q / 2.0)
    V, U = np.meshgrid(v, u)
    d_uv = np.sqrt(U**2 + V**2)

    # Evita divisão por zero em D(u,v) = 0 para Butterworth passa-alta
    d_uv_safe = np.where(d_uv == 0, 1e-6, d_uv)

    # 4. Construção da função de transferência H(u, v)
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

    # 5. Multiplicação no domínio da frequência e Transformada Inversa
    g_shift = f_shift * h
    g_ishift = np.fft.ifftshift(g_shift)
    img_filtrada_pad = np.real(np.fft.ifft2(g_ishift))

    # 6. Recorta de volta para o tamanho original (M, N)
    resultado = img_filtrada_pad[:m, :n]
    return np.clip(resultado, 0, 255).astype(np.uint8)


def passa_baixa_gaussiano(img_cinza, d0):
    return _aplicar_filtro_frequencia(img_cinza, "pb_gauss", d0)


def passa_alta_gaussiano(img_cinza, d0):
    return _aplicar_filtro_frequencia(img_cinza, "pa_gauss", d0)


def passa_baixa_butterworth(img_cinza, d0, ordem):
    return _aplicar_filtro_frequencia(img_cinza, "pb_butter", d0, ordem)


def passa_alta_butterworth(img_cinza, d0, ordem):
    return _aplicar_filtro_frequencia(img_cinza, "pa_butter", d0, ordem)