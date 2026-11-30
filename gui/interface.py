import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import streamlit as st
from processamento import (
    cores,
    filtros_espaciais,
    filtros_freq,
    intensidade,
    ruidos,
)
from utils.io_imagem import carregar_imagem_png, preparar_para_download

# Mapeamento exato das operações permitidas por tipo de imagem:
# "rgb"   -> exclusiva de imagem colorida
# "cinza" -> exclusiva de escala de cinza (ex: equalização de histograma)
# "ambos" -> funciona tanto em escala de cinza quanto em RGB
GRUPOS_OPERACOES = {
    " Decomposição": [
        ("Decomposição RGB", "rgb"),
        ("Decomposição HSV", "rgb"),
    ],
    " Processamento de Intensidade": [
        ("Limiarização", "cinza"),
        ("Transformação logarítmica", "ambos"),
        ("Transformação de potência", "ambos"),
        ("Equalização de histograma", "cinza"),
        ("Fatiamento por intensidade", "cinza"),
    ],
    " Filtros Espaciais": [
        ("Filtro de média gaussiana", "ambos"),
        ("Filtro de mediana", "ambos"),
        ("Filtro de mínimo", "ambos"),
        ("Filtro de máximo", "ambos"),
        ("Máscara de aguçamento", "ambos"),
        ("Laplaciano", "ambos"),
        ("Gradiente de Sobel", "ambos"),
        ("Filtro adaptativo de mediana", "ambos"),
    ],
    " Filtros no Domínio da Frequência": [
        ("Passa-baixa Gaussiano", "ambos"),
        ("Passa-alta Gaussiano", "ambos"),
        ("Passa-baixa Butterworth", "ambos"),
        ("Passa-alta Butterworth", "ambos"),
    ],
    " Ruídos": [
        ("Ruído Gaussiano", "ambos"),
        ("Ruído Sal", "ambos"),
        ("Ruído Pimenta", "ambos"),
        ("Ruído Sal e Pimenta", "ambos"),
    ],
}


def _injetar_css_pixellab():
    st.markdown(
        """
        <style>
        /* Remove espaçamento excessivo do topo */
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 1rem;
            max-width: 100%;
        }
        /* Barra de Título Superior */
        .pixellab-header {
            background: linear-gradient(90deg, #162231 0%, #1b2a3c 100%);
            border: 1px solid #26384d;
            border-radius: 10px;
            padding: 12px 20px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .pixellab-title {
            font-size: 1.25rem;
            font-weight: 600;
            color: #f0f6fc;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        /* Cartões escuros (Cards) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #141d29;
            border: 1px solid #243447 !important;
            border-radius: 10px;
            padding: 10px;
        }
        /* Caixa de informação de arquivo e badge */
        .file-box {
            background-color: #141d29;
            border: 1px solid #283a4f;
            border-radius: 8px;
            padding: 9px 14px;
            color: #c9d1d9;
            font-size: 0.92rem;
        }
        .badge-tipo {
            background-color: #16384d;
            border: 1px solid #1ca3c8;
            color: #58d5f7;
            border-radius: 8px;
            padding: 9px 14px;
            font-weight: 600;
            font-size: 0.9rem;
            text-align: center;
        }
        /* Destaque da operação selecionada no painel direito */
        .op-ativa-box {
            background-color: #1b2d42;
            border: 1px solid #2c4a6b;
            border-radius: 8px;
            padding: 10px 14px;
            color: #ffffff;
            font-weight: 500;
            margin-bottom: 12px;
        }
        /* Botões do menu lateral */
        .stButton > button {
            border-radius: 7px;
            text-align: left;
            justify-content: flex-start;
            font-size: 0.88rem;
            padding: 0.38rem 0.75rem;
            border: 1px solid transparent;
        }
        /* Botão Primário (Ciano PixelLab) */
        .stButton > button[kind="primary"], .stDownloadButton > button {
            background: linear-gradient(180deg, #22b2da 0%, #1589ab 100%) !important;
            color: #ffffff !important;
            border: 1px solid #38c6ed !important;
            font-weight: 600 !important;
            justify-content: center !important;
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {
            filter: brightness(1.1);
        }
        /* Tabela de informações técnicas */
        .info-row {
            display: flex;
            justify-content: space-between;
            padding: 6px 0;
            border-bottom: 1px solid #1f2d3d;
            font-size: 0.88rem;
        }
        .info-label { color: #8b949e; }
        .info-val { color: #f0f6fc; font-weight: 500; }
        </style>
        """,
        unsafe_allow_html=True,
    )


import matplotlib.ticker as ticker

def _plotar_histograma_escuro(matriz, cor_fill, titulo):
    """Gera gráfico de histograma estilizado no tema escuro do PixelLab."""
    fig, ax = plt.subplots(figsize=(5.5, 2.3), dpi=110)
    fig.patch.set_facecolor("#141d29")
    ax.set_facecolor("#141d29")

    max_y = 1

    if matriz.ndim == 3:
        canais_info = [
            (0, "#ff5555", "R"),
            (1, "#50fa7b", "G"),
            (2, "#58d5f7", "B"),
        ]
        for idx, cor, nome in canais_info:
            hist, bins = np.histogram(matriz[:, :, idx].ravel(), bins=256, range=(0, 256))
            ax.fill_between(bins[:-1], hist, color=cor, alpha=0.25)
            ax.plot(bins[:-1], hist, color=cor, linewidth=1.1, label=nome)
            max_y = max(max_y, hist.max())
        ax.legend(loc="upper right", frameon=False, labelcolor="#c9d1d9", fontsize=7)
    else:
        hist, bins = np.histogram(matriz.ravel(), bins=256, range=(0, 256))
        ax.fill_between(bins[:-1], hist, color=cor_fill, alpha=0.85)
        ax.plot(bins[:-1], hist, color=cor_fill, linewidth=1)
        max_y = max(max_y, hist.max())

    ax.set_xlim(0, 255)
    ax.set_xticks([0, 50, 100, 150, 200, 255])
    ax.tick_params(colors="#8b949e", labelsize=8)
    ax.grid(axis="y", color="#243447", linestyle="-", linewidth=0.6, alpha=0.7)

    if max_y >= 1000:
        ax.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x/1000:g}k" if x >= 1000 else f"{int(x)}")
        )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#30445c")

    plt.tight_layout(pad=0.4)
    return fig


def renderizar_interface():
    _injetar_css_pixellab()

    # =========================================================================
    # CABEÇALHO SUPERIOR (PixelLab + Barra de Arquivo + Botão Salvar)
    # =========================================================================
    st.markdown(
        """
        <div class="pixellab-header">
            <div class="pixellab-title">
                <span style="background:#1ca3c8; padding:4px 8px; border-radius:6px; font-size:1rem;"></span>
                <span>PixelLab — Processamento Digital de Imagens</span>
            </div>
            <div style="color:#8b949e; font-size:0.85rem;">UFPB • CI • DSC</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Linha de controles de arquivo
    col_up, col_nome, col_badge, col_save = st.columns([1.4, 2.5, 1.3, 1.5], vertical_alignment="center")

    with col_up:
        arquivo = st.file_uploader(" Abrir imagem PNG", type=["png"], label_visibility="collapsed")

    if arquivo is None:
        with col_nome:
            st.markdown('<div class="file-box">Nenhum arquivo selecionado...</div>', unsafe_allow_html=True)
        with col_badge:
            st.markdown('<div class="badge-tipo">Aguardando PNG</div>', unsafe_allow_html=True)
        st.info(" Clique em **Browse files** acima para carregar uma imagem `.png` (8 bits escala de cinza ou 24 bits RGB).")
        return

    img_entrada, tipo_img = carregar_imagem_png(arquivo)

    # Gerencia estado da operação selecionada e valida compatibilidade ao trocar de imagem
    if "operacao_ativa" not in st.session_state:
        st.session_state.operacao_ativa = "Decomposição RGB" if tipo_img == "rgb" else "Filtro de média gaussiana"

    # Filtra apenas operações compatíveis com o tipo atual (rgb, cinza ou ambos)
    ops_validas = [
        op
        for ops_grupo in GRUPOS_OPERACOES.values()
        for op, suporte in ops_grupo
        if suporte in ("ambos", tipo_img)
    ]
    if st.session_state.operacao_ativa not in ops_validas:
        st.session_state.operacao_ativa = ops_validas[0]

    with col_nome:
        st.markdown(f'<div class="file-box"> {arquivo.name}</div>', unsafe_allow_html=True)
    with col_badge:
        texto_badge = "RGB • 24 bits" if tipo_img == "rgb" else "Cinza • 8 bits"
        st.markdown(f'<div class="badge-tipo">{texto_badge}</div>', unsafe_allow_html=True)

    # Placeholder para o botão de download (será preenchido após calcular img_saida)
    slot_download = col_save.empty()

    # =========================================================================
    # GRADE PRINCIPAL: [Menu Lateral] | [Imagens + Histogramas] | [Parâmetros + Info]
    # =========================================================================
    col_menu, col_centro, col_direita = st.columns([1.25, 3.3, 1.45], gap="medium")

    # -------------------------------------------------------------------------
    # 1. MENU LATERAL COM GRUPOS E DESABILITAÇÃO INTELIGENTE
    # -------------------------------------------------------------------------
    with col_menu:
        with st.container(border=True):
            for nome_grupo, ops_grupo in GRUPOS_OPERACOES.items():
                with st.expander(nome_grupo, expanded=True):
                    for op, suporte in ops_grupo:
                        compativel = suporte in ("ambos", tipo_img)
                        selecionada = st.session_state.operacao_ativa == op
                        if st.button(
                            op,
                            key=f"btn_{op}",
                            use_container_width=True,
                            type="primary" if selecionada else "secondary",
                            disabled=not compativel,  # Bloqueia apenas operações incompatíveis
                        ):
                            st.session_state.operacao_ativa = op
                            st.rerun()

    op_atual = st.session_state.operacao_ativa
    img_saida = img_entrada.copy()
    dados_acessorios = None

    # Cálculo dinâmico do raio máximo na frequência (espectro com padding 2M x 2N tem raio = hypot(M, N))
    max_d0 = max(10, int(np.hypot(img_entrada.shape[0], img_entrada.shape[1])))
    default_d0 = min(30, max_d0)

    # -------------------------------------------------------------------------
    # 2. PAINEL DIREITO: PARÂMETROS DA OPERAÇÃO + INFORMAÇÕES DA IMAGEM
    # -------------------------------------------------------------------------
    with col_direita:
        with st.container(border=True):
            st.markdown("####  Parâmetros da operação")
            st.markdown(f'<div class="op-ativa-box">{op_atual}</div>', unsafe_allow_html=True)

            # --- DECOMPOSIÇÃO ---
            if op_atual == "Decomposição RGB":
                st.caption("Extrai os 3 canais de cor em matrizes de intensidade de 8 bits.")
                r, g, b = cores.decompor_rgb(img_entrada)
                img_saida = r
                dados_acessorios = {
                    "tipo": "canais",
                    "itens": [("Canal R (Vermelho)", r), ("Canal G (Verde)", g), ("Canal B (Azul)", b)],
                }

            elif op_atual == "Decomposição HSV":
                st.caption("Converte RGB para Matiz (H), Saturação (S) e Valor (V).")
                h, s, v = cores.decompor_hsv(img_entrada)
                img_saida = h
                dados_acessorios = {
                    "tipo": "canais",
                    "itens": [("Canal H (Matiz)", h), ("Canal S (Saturação)", s), ("Canal V (Brilho)", v)],
                }

            # --- INTENSIDADE ---
            elif op_atual == "Limiarização":
                k = st.slider("Limiar (k)", 0, 255, 127)
                img_saida = intensidade.limiarizar(img_entrada, k)

            elif op_atual == "Transformação logarítmica":
                c = st.slider("Ganho (c)", 0.1, 100.0, 30.0, step=0.5)
                img_saida = intensidade.logaritmica(img_entrada, c)

            elif op_atual == "Transformação de potência":
                c = st.slider("Ganho (c)", 0.1, 10.0, 1.0, step=0.1)
                gamma = st.slider("Gama (γ)", 0.05, 5.0, 1.0, step=0.05)
                img_saida = intensidade.potencia(img_entrada, c, gamma)

            elif op_atual == "Equalização de histograma":
                st.caption("Redistribui as intensidades via Função de Distribuição Acumulada (CDF).")
                img_saida = intensidade.equalizar_histograma(img_entrada)

            elif op_atual == "Fatiamento por intensidade":
                a, b = st.slider("Faixa de interesse [A, B]", 0, 255, (80, 180))
                preservar = st.checkbox("Preservar fundo original", value=True)
                img_saida = intensidade.fatiamento(img_entrada, a, b, preservar)

            # --- FILTROS ESPACIAIS ---
            elif op_atual == "Filtro de média gaussiana":
                sigma = st.slider("Desvio padrão (σ)", 0.1, 10.0, 1.5, step=0.1)
                tam = st.selectbox("Janela de convolução", [3, 5, 7, 9, 11, 15], index=1, format_func=lambda x: f"{x} × {x}")
                img_saida = filtros_espaciais.media_gaussiana(img_entrada, tam, sigma)

            elif op_atual == "Filtro de mediana":
                tam = st.selectbox("Janela de convolução", [3, 5, 7, 9, 11, 15], index=0, format_func=lambda x: f"{x} × {x}")
                img_saida = filtros_espaciais.mediana(img_entrada, tam)

            elif op_atual == "Filtro de mínimo":
                tam = st.selectbox("Janela de convolução", [3, 5, 7, 9, 11, 15], index=0, format_func=lambda x: f"{x} × {x}")
                img_saida = filtros_espaciais.minimo(img_entrada, tam)

            elif op_atual == "Filtro de máximo":
                tam = st.selectbox("Janela de convolução", [3, 5, 7, 9, 11, 15], index=0, format_func=lambda x: f"{x} × {x}")
                img_saida = filtros_espaciais.maximo(img_entrada, tam)

            elif op_atual == "Máscara de aguçamento":
                tam = st.selectbox("Janela de suavização", [3, 5, 7, 9], index=0, format_func=lambda x: f"{x} × {x}")
                ganho = st.slider("Ganho do aguçamento (k)", 0.1, 5.0, 1.0, step=0.1)
                img_saida = filtros_espaciais.mascara_agucamento(img_entrada, tam, ganho)

            elif op_atual == "Laplaciano":
                tam = st.selectbox("Janela do operador", [3, 5], index=0, format_func=lambda x: f"{x} × {x}")
                img_saida, lap_ajustado = filtros_espaciais.realce_laplaciano(img_entrada, tam)
                dados_acessorios = {"tipo": "laplaciano", "img": lap_ajustado}

            elif op_atual == "Gradiente de Sobel":
                tam = st.selectbox("Janela do operador", [3, 5, 7, 9, 11, 15], index=0, format_func=lambda x: f"{x} × {x}")
                img_saida = filtros_espaciais.gradiente_sobel(img_entrada, tam)

            elif op_atual == "Filtro adaptativo de mediana":
                s_max = st.selectbox("Janela máxima (S_max)", [5, 7, 9, 11, 15], index=1, format_func=lambda x: f"{x} × {x}")
                img_saida = filtros_espaciais.mediana_adaptativa(img_entrada, s_max)

            # --- FILTROS NA FREQUÊNCIA ---
            elif op_atual == "Passa-baixa Gaussiano":
                d0 = st.slider(f"Frequência de corte D0 (1 a {max_d0})", 1, max_d0, default_d0)
                img_saida = filtros_freq.passa_baixa_gaussiano(img_entrada, d0)

            elif op_atual == "Passa-alta Gaussiano":
                d0 = st.slider(f"Frequência de corte D0 (1 a {max_d0})", 1, max_d0, default_d0)
                img_saida = filtros_freq.passa_alta_gaussiano(img_entrada, d0)

            elif op_atual == "Passa-baixa Butterworth":
                d0 = st.slider(f"Frequência de corte D0 (1 a {max_d0})", 1, max_d0, default_d0)
                ordem = st.slider("Ordem do filtro (n)", 1, 10, 2)
                img_saida = filtros_freq.passa_baixa_butterworth(img_entrada, d0, ordem)

            elif op_atual == "Passa-alta Butterworth":
                d0 = st.slider(f"Frequência de corte D0 (1 a {max_d0})", 1, max_d0, default_d0)
                ordem = st.slider("Ordem do filtro (n)", 1, 10, 2)
                img_saida = filtros_freq.passa_alta_butterworth(img_entrada, d0, ordem)

            # --- RUÍDOS ---
            elif op_atual == "Ruído Gaussiano":
                media = st.slider("Média (distribuição)", -50.0, 50.0, 0.0, step=1.0)
                desvio = st.slider("Intensidade (desvio σ)", 1.0, 100.0, 20.0, step=1.0)
                img_saida = ruidos.ruido_gaussiano(img_entrada, media, desvio)

            elif op_atual == "Ruído Sal":
                prob = st.slider("Probabilidade de Sal (0.00 a 0.50)", 0.00, 0.50, 0.05, step=0.01)
                img_saida = ruidos.ruido_sal(img_entrada, prob)

            elif op_atual == "Ruído Pimenta":
                prob = st.slider("Probabilidade de Pimenta (0.00 a 0.50)", 0.00, 0.50, 0.05, step=0.01)
                img_saida = ruidos.ruido_pimenta(img_entrada, prob)

            elif op_atual == "Ruído Sal e Pimenta":
                densidade = st.slider("Densidade total do ruído (0% a 100%)", 0.00, 1.00, 0.10, step=0.01)
                proporcao_sal = st.slider("Proporção Sal vs. Pimenta (% de Sal)", 0.0, 1.0, 0.5, step=0.05)
                p_sal = densidade * proporcao_sal
                p_pim = densidade * (1.0 - proporcao_sal)
                st.caption(
                    f"Distribuição: **{p_sal*100:.1f}% Sal** (branco) | "
                    f"**{p_pim*100:.1f}% Pimenta** (preto)"
                )
                img_saida = ruidos.ruido_sal_pimenta(img_entrada, p_sal, p_pim)

            st.write("")
            # Botão visual de aplicar processo (força reprocessamento/novo ruído aleatório)
            st.button(" Aplicar processo", type="primary", use_container_width=True)

        # Cartão de Informações Técnicas da Imagem (Canto Inferior Direito)
        with st.container(border=True):
            st.markdown("####  Informações da imagem")
            altura, largura = img_entrada.shape[:2]
            canais_str = "RGB (3)" if tipo_img == "rgb" else "Monocromático (1)"
            profundidade_str = "24 bits" if tipo_img == "rgb" else "8 bits"

            st.markdown(
                f"""
                <div class="info-row"><span class="info-label">Dimensões:</span><span class="info-val">{largura} × {altura} px</span></div>
                <div class="info-row"><span class="info-label">Canais:</span><span class="info-val">{canais_str}</span></div>
                <div class="info-row"><span class="info-label">Profundidade:</span><span class="info-val">{profundidade_str}</span></div>
                <div class="info-row" style="border-bottom:none;"><span class="info-label">Formato:</span><span class="info-val">PNG</span></div>
                """,
                unsafe_allow_html=True,
            )

    # Preenche o botão de download no cabeçalho com a imagem processada atual
    bytes_png = preparar_para_download(img_saida)
    slot_download.download_button(
        label=" Salvar resultado PNG",
        data=bytes_png,
        file_name=f"pixellab_{op_atual.lower().replace(' ', '_')}.png",
        mime="image/png",
        use_container_width=True,
    )

    # -------------------------------------------------------------------------
    # 3. ÁREA CENTRAL: IMAGENS LADO A LADO + HISTOGRAMAS / DADOS ACESSÓRIOS
    # -------------------------------------------------------------------------
    with col_centro:
        # Linha Superior: Imagem Original vs Imagem Processada
        c_orig, c_proc = st.columns(2)
        with c_orig:
            with st.container(border=True):
                st.markdown("Imagem original")
                st.image(img_entrada, use_container_width=True, clamp=True)

        with c_proc:
            with st.container(border=True):
                st.markdown("Imagem processada")
                st.image(img_saida, use_container_width=True, clamp=True)

        # Linha Inferior: Histogramas Original e Processado (sempre visíveis)
        h_orig, h_proc = st.columns(2)
        with h_orig:
            with st.container(border=True):
                st.markdown("Histograma original")
                fig_orig = _plotar_histograma_escuro(img_entrada, "#1f77f2", "Original")
                st.pyplot(fig_orig, use_container_width=True)
                plt.close(fig_orig)

        with h_proc:
            with st.container(border=True):
                st.markdown("Histograma processado")
                fig_proc = _plotar_histograma_escuro(img_saida, "#28c7b7", "Processado")
                st.pyplot(fig_proc, use_container_width=True)
                plt.close(fig_proc)

        # Área Acessória Extra (quando a operação gera múltiplas imagens: RGB, HSV ou Laplaciano)
        if dados_acessorios is not None:
            with st.container(border=True):
                if dados_acessorios["tipo"] == "canais":
                    st.markdown("Decomposição dos Canais (Escala de Cinza)")
                    cols_canais = st.columns(3)
                    for idx, (titulo_c, mat_c) in enumerate(dados_acessorios["itens"]):
                        with cols_canais[idx]:
                            st.caption(titulo_c)
                            st.image(mat_c, use_container_width=True, clamp=True)

                elif dados_acessorios["tipo"] == "laplaciano":
                    st.markdown("Imagem Acessória: Laplaciano Ajustado")
                    st.image(dados_acessorios["img"], width=320, clamp=True)