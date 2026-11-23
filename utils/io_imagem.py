import io
import numpy as np
from PIL import Image


def carregar_imagem_png(arquivo_carregado):
    """Carrega um arquivo .png e retorna (matriz_numpy, tipo_imagem).

    tipo_imagem pode ser 'cinza' (8 bits) ou 'rgb' (24 bits).
    """
    imagem_pil = Image.open(arquivo_carregado)

    if imagem_pil.mode in ("L", "P", "1"):
        imagem_pil = imagem_pil.convert("L")
        matriz = np.array(imagem_pil, dtype=np.uint8)
        return matriz, "cinza"
    else:
        imagem_pil = imagem_pil.convert("RGB")
        matriz = np.array(imagem_pil, dtype=np.uint8)
        return matriz, "rgb"


def preparar_para_download(matriz_saida):
    """Normaliza/clampa valores entre 0 e 255, converte para uint8

    e retorna os bytes prontos para download em .png.
    """
    matriz_clip = np.clip(matriz_saida, 0, 255).astype(np.uint8)
    imagem_pil = Image.fromarray(matriz_clip)

    buffer = io.BytesIO()
    imagem_pil.save(buffer, format="PNG")
    return buffer.getvalue()