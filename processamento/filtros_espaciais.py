import numpy as np
from scipy.ndimage import convolve, maximum_filter, median_filter, minimum_filter


def _criar_kernel_gaussiano(tam_janela, sigma):
    """Gera uma máscara Gaussiana 2D normalizada de tamanho tam_janela x tam_janela."""
    raio = tam_janela // 2
    eixo = np.arange(-raio, raio + 1)
    x, y = np.meshgrid(eixo, eixo)
    kernel = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return kernel / np.sum(kernel)


def media_gaussiana(img_cinza, tam_janela, sigma):
    """Filtro de média gaussiana com janela e desvio padrão ajustáveis."""
    kernel = _criar_kernel_gaussiano(tam_janela, sigma)
    saida = convolve(img_cinza.astype(np.float64), kernel, mode="reflect")
    return np.clip(saida, 0, 255).astype(np.uint8)


def mediana(img_cinza, tam_janela):
    return median_filter(img_cinza, size=tam_janela, mode="reflect").astype(np.uint8)


def minimo(img_cinza, tam_janela):
    return minimum_filter(img_cinza, size=tam_janela, mode="reflect").astype(np.uint8)


def maximo(img_cinza, tam_janela):
    return maximum_filter(img_cinza, size=tam_janela, mode="reflect").astype(np.uint8)


def mascara_agucamento(img_cinza, tam_janela, ganho_k):
    """High-boost / Máscara de aguçamento: g = f + k * (f - f_suavizada)."""
    f = img_cinza.astype(np.float64)
    # Usa média simples ou gaussiana leve para obter a versão borrada
    kernel_media = np.ones((tam_janela, tam_janela), dtype=np.float64) / (tam_janela**2)
    f_borrada = convolve(f, kernel_media, mode="reflect")

    mascara = f - f_borrada
    g = f + ganho_k * mascara
    return np.clip(g, 0, 255).astype(np.uint8)


def realce_laplaciano(img_cinza, tam_janela=3):
    """Calcula o Laplaciano (com centro negativo) e retorna:

    (imagem_realcada, laplaciano_ajustado_para_exibicao).
    """
    f = img_cinza.astype(np.float64)

    if tam_janela == 3:
        kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)
    else:
        # Generalização Laplaciana para janelas maiores (ex: 5x5)
        kernel = np.ones((tam_janela, tam_janela), dtype=np.float64)
        centro = tam_janela // 2
        kernel[centro, centro] = -(tam_janela**2 - 1)

    laplaciano = convolve(f, kernel, mode="reflect")

    # Como o centro do kernel é negativo, subtrai-se o Laplaciano da imagem original
    realcada = f - laplaciano
    realcada_uint8 = np.clip(realcada, 0, 255).astype(np.uint8)

    # Normaliza o Laplaciano para [0, 255] para visualização clara na área acessória
    lap_min, lap_max = laplaciano.min(), laplaciano.max()
    if lap_max > lap_min:
        lap_ajustado = ((laplaciano - lap_min) / (lap_max - lap_min) * 255.0).astype(np.uint8)
    else:
        lap_ajustado = np.zeros_like(img_cinza, dtype=np.uint8)

    return realcada_uint8, lap_ajustado


def gradiente_sobel(img_cinza, tam_janela=3):
    """Calcula a magnitude do gradiente de Sobel G = sqrt(Gx^2 + Gy^2)."""
    f = img_cinza.astype(np.float64)

    if tam_janela == 3:
        gx_kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
        gy_kernel = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    else:
        # Kernel de Sobel estendido 5x5
        gx_kernel = np.array([
            [-2, -1, 0, 1, 2],
            [-3, -2, 0, 2, 3],
            [-4, -3, 0, 3, 4],
            [-3, -2, 0, 2, 3],
            [-2, -1, 0, 1, 2],
        ], dtype=np.float64)
        gy_kernel = gx_kernel.T

    gx = convolve(f, gx_kernel, mode="reflect")
    gy = convolve(f, gy_kernel, mode="reflect")

    magnitude = np.hypot(gx, gy)
    if magnitude.max() > 0:
        magnitude = (magnitude / magnitude.max()) * 255.0
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def mediana_adaptativa(img_cinza, s_max):
    """Implementação vetorizada por estágios do Filtro Adaptativo de Mediana (Gonzalez & Woods).

    Estágio A: z_min < z_med < z_max -> vai para Estágio B; senão aumenta janela.
    Estágio B: z_min < z_xy < z_max -> mantém z_xy; senão retorna z_med.
    """
    saida = img_cinza.copy()
    processado = np.zeros(img_cinza.shape, dtype=bool)
    z_xy = img_cinza

    for s in range(3, s_max + 1, 2):
        z_min = minimum_filter(img_cinza, size=s, mode="reflect")
        z_max = maximum_filter(img_cinza, size=s, mode="reflect")
        z_med = median_filter(img_cinza, size=s, mode="reflect")

        # Condição Estágio A: mediana não é impulso
        cond_a = (z_med > z_min) & (z_med < z_max) & (~processado)

        # Condição Estágio B: pixel original não é impulso
        cond_b = (z_xy > z_min) & (z_xy < z_max)

        # Onde A é verdadeiro e B é verdadeiro -> mantém pixel original
        saida[cond_a & cond_b] = z_xy[cond_a & cond_b]
        # Onde A é verdadeiro e B é falso -> substitui pela mediana
        saida[cond_a & (~cond_b)] = z_med[cond_a & (~cond_b)]

        processado |= cond_a

        # Se atingiu o tamanho máximo S_max, os pixels restantes recebem z_med
        if s == s_max:
            restantes = ~processado
            saida[restantes] = z_med[restantes]

    return saida.astype(np.uint8)