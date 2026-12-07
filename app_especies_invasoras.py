# -*- coding: utf-8 -*-
"""
app_especies_invasoras.py
Web App em Streamlit (tema azul escuro / azul claro) para classificação
das 9 espécies marinhas da costa portuguesa, destaque da espécie identificada
e orientações/medidas recomendadas por espécie.
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
ARTEFACTOS_DIR = BASE_DIR / "artefactos_meta3"
RELATORIOS_DIR = BASE_DIR / "relatorios_meta3"
DATASET_DIR = BASE_DIR / "dataset_meta3"

st.set_page_config(
    page_title="Monitorização Marinha — Espécies Invasoras (Fase III)",
    page_icon="🌊",
    layout="wide",
)

# ------------------------------------------------------------------------------
# Paleta Azul Escuro / Azul Claro e Estilos Visuais
# ------------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #07192f 0%, #0c2748 45%, #10325c 100%);
            color: #e8f3ff;
        }
        [data-testid="stSidebar"] {
            background-color: #061426;
            border-right: 1px solid rgba(125, 211, 252, 0.22);
        }
        [data-testid="stSidebar"] * {
            color: #dff2ff;
        }
        h1, h2, h3, h4 {
            color: #e0f2fe !important;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(14, 58, 107, 0.92), rgba(2, 132, 199, 0.35));
            border: 1px solid #38bdf8;
            border-radius: 14px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(2, 12, 27, 0.45);
        }
        .especie-card {
            background: linear-gradient(135deg, #0b2d54 0%, #0f4c81 65%, #0284c7 100%);
            border: 2px solid #7dd3fc;
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 10px 28px rgba(3, 105, 161, 0.38);
        }
        .especie-label {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #bae6fd;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        .especie-nome {
            font-size: 2.1rem;
            font-weight: 800;
            color: #ffffff;
            line-height: 1.15;
            margin: 0.1rem 0 0.5rem 0;
        }
        .confianca-pill {
            display: inline-block;
            background-color: rgba(7, 25, 47, 0.72);
            border: 1px solid #7dd3fc;
            color: #e0f2fe;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
        }
        .medidas-box {
            background-color: rgba(11, 45, 84, 0.88);
            border-left: 5px solid #38bdf8;
            border-top: 1px solid rgba(125, 211, 252, 0.25);
            border-right: 1px solid rgba(125, 211, 252, 0.25);
            border-bottom: 1px solid rgba(125, 211, 252, 0.25);
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
            color: #e6f4ff;
        }
        .medidas-titulo {
            font-size: 1.05rem;
            font-weight: 700;
            color: #7dd3fc;
            margin-bottom: 0.45rem;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #0284c7, #0ea5e9);
            color: #ffffff;
            border: none;
            font-weight: 700;
            border-radius: 10px;
            padding: 0.55rem 1.2rem;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #0369a1, #0284c7);
            color: #ffffff;
        }
        [data-testid="stMetric"] {
            background-color: rgba(10, 38, 72, 0.78);
            border: 1px solid rgba(125, 211, 252, 0.28);
            padding: 0.75rem 1rem;
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------------------
# Guias de Medidas / Avisos por Espécie (Costa Portuguesa)
# ------------------------------------------------------------------------------
MEDIDAS_POR_ESPECIE = {
    "peixe_leao": {
        "nome_formatado": "Peixe-Leão (Pterois miles / P. volitans)",
        "severidade": "warning",
        "resumo": "Espécie não indígena/invasora com espinhos venenosos e elevado impacto ecológico nos recifes e comunidades costeiras.",
        "medidas": [
            "Não tocar nem manusear diretamente o exemplar (os espinhos dorsais, pélvicos e anais contêm toxina).",
            "Se for mergulhador ou pescador, utilizar luvas/pinças adequadas e evitar contacto com feridas abertas.",
            "Registar a localização GPS, profundidade e data/hora e comunicar o avistamento às autoridades marítimas ou redes de monitorização de espécies não indígenas (ex.: IPMA / observatórios costeiros).",
            "Não devolver vivo ao meio se capturado de forma legal/segura, seguindo sempre a legislação marítima em vigor.",
        ],
    },
    "peixe_escorpiao_vermelho": {
        "nome_formatado": "Peixe-Escorpião Vermelho",
        "severidade": "warning",
        "resumo": "Peixe de fundo/rocha associado a risco de picada dolorosa por espinhos com glândulas de veneno.",
        "medidas": [
            "Manter distância e evitar manusear com as mãos nuas ou desembaraçar redes/anzóis sem proteção.",
            "Em caso de picada, procurar assistência médica e aplicar os protocolos de primeiros socorros adequados (lavagem e imersão em água quente tolerável, conforme orientação clínica).",
            "Registar o local e contexto da observação para acompanhamento da biodiversidade local.",
        ],
    },
    "peixe_balao_comum": {
        "nome_formatado": "Peixe-Balão Comum",
        "severidade": "warning",
        "resumo": "Espécie de tetraodontídeo frequentemente associada a biotoxinas (como tetrodotoxina) e conflitos com artes de pesca.",
        "medidas": [
            "Não consumir nem destinar a alimentação humana devido ao risco de biotoxinas marinhas.",
            "Manusear com precaução ao soltar de redes ou linhas, evitando ferimentos ou contacto prolongado.",
            "Reportar o registo com fotografia e localização para monitorização de ocorrências na costa.",
        ],
    },
    "peixe_balao_lebre": {
        "nome_formatado": "Peixe-Balão Lebre (Lagocephalus sceleratus)",
        "severidade": "error",
        "resumo": "Espécie não indígena de alto risco toxicológico (potencial presença de tetrodotoxina) e impacto nas pescarias.",
        "medidas": [
            "Risco elevado se ingerido: proibido o consumo e não deve ser comercializado.",
            "Evitar contacto direto sem proteção e registar imediatamente o local, data e captura/avistamento.",
            "Comunicar às entidades competentes de pescas e conservação marinha (ex.: DGRM / IPMA).",
        ],
    },
    "peixe_balao_pintas": {
        "nome_formatado": "Peixe-Balão de Pintas",
        "severidade": "warning",
        "resumo": "Espécie de peixe-balão com potencial risco toxicológico e interação frequente com equipamentos de pesca.",
        "medidas": [
            "Não ingerir nem usar para consumo alimentar.",
            "Ter atenção à dentition forte e espinhos/pele ao libertar de artes de pesca.",
            "Documentar a observação (local, hora, fotografia) para o registo de ocorrências costeiras.",
        ],
    },
    "peixe_coelho": {
        "nome_formatado": "Peixe-Coelho (Siganus spp.)",
        "severidade": "warning",
        "resumo": "Peixe herbívoro não indígena com potencial de sobrepastoreio de macroalgas e espinhos com algum veneno.",
        "medidas": [
            "Evitar o manuseamento sem proteção devido aos raios espinhosos das barbatanas.",
            "Registar o avistamento (coordenadas, habitat e número de indivíduos) para monitorização de espécies exóticas.",
            "Seguir as normas locais de pesca e reporte de espécies não indígenas.",
        ],
    },
    "peixe_corneta": {
        "nome_formatado": "Peixe-Corneta (Fistularia commersonii)",
        "severidade": "info",
        "resumo": "Predador marinho não indígena detetado em águas quentes/temperadas que pode alterar cadeias tróficas costeiras.",
        "medidas": [
            "Não exige medidas de perigo por veneno como os peixes-escorpião, mas convém manusear com cuidado devido à mandíbula alongada.",
            "Registar localização, data e estimativa de tamanho/abundância para acompanhamento científico.",
            "Partilhar o registo com plataformas/entidades de monitorização da biodiversidade marinha.",
        ],
    },
    "peixe_agulha": {
        "nome_formatado": "Peixe-Agulha",
        "severidade": "info",
        "resumo": "Peixe alongado de superfície/costa; a identificação visual pode confundir-se com outras espécies alongadas.",
        "medidas": [
            "Manusear com atenção ao bico/mandíbula fina para evitar pequenos cortes.",
            "Confirmar a identificação com fotografia nítida de perfil e da barbatana dorsal/caudal.",
            "Registar a observação no diário de amostragem/monitorização.",
        ],
    },
    "robalo": {
        "nome_formatado": "Robalo (Dicentrarchus labrax)",
        "severidade": "info",
        "resumo": "Espécie autóctone/comercial da costa portuguesa (não é espécie invasora, mas pode surgir como classe de comparação no modelo).",
        "medidas": [
            "Não se trata de uma espécie invasora: respeitar os tamanhos mínimos de captura, épocas/limites legais e normas da pesca recreativa ou profissional.",
            "Verificar se a confiança do modelo é elevada, uma vez que espécies autóctones podem gerar falsos positivos se o modelo estiver focado em classes invasoras.",
        ],
    },
}


def obter_medidas_especie(nome_classe: str) -> dict:
    chave = nome_classe.strip().lower()
    if chave in MEDIDAS_POR_ESPECIE:
        return MEDIDAS_POR_ESPECIE[chave]
    return {
        "nome_formatado": nome_classe.replace("_", " ").title(),
        "severidade": "info",
        "resumo": "Espécie identificada pelo modelo de classificação visual.",
        "medidas": [
            "Confirmar visualmente a identificação com fotografia de boa qualidade e registo de localização.",
            "Consultar os protocolos locais de biodiversidade marinha e segurança antes de qualquer manuseamento.",
        ],
    }


@st.cache_resource
def carregar_modelo_e_classes(artefactos_dir: Path = ARTEFACTOS_DIR):
    model_path = artefactos_dir / "modelo_invasoras_fase3.keras"
    mapping_path = artefactos_dir / "class_mapping.json"
    meta_path = artefactos_dir / "metadata.json"

    if not model_path.exists() or not mapping_path.exists():
        return None, None, None

    model = tf.keras.models.load_model(str(model_path), safe_mode=False)

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    class_names = mapping.get("class_names")
    if not class_names:
        idx_to_cls = mapping.get("index_to_class", {})
        class_names = [idx_to_cls[str(i)] for i in range(len(idx_to_cls))]

    img_h = int(metadata.get("img_height", 224))
    img_w = int(metadata.get("img_width", 224))
    return model, class_names, (img_h, img_w)


def preparar_imagem_para_inferencia(img_pil: Image.Image, img_size: tuple[int, int]) -> np.ndarray:
    img_rgb = img_pil.convert("RGB").resize((img_size[1], img_size[0]), Image.Resampling.BILINEAR)
    arr = np.asarray(img_rgb, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def prever_imagem(model: tf.keras.Model, img_pil: Image.Image, class_names: list[str], img_size: tuple[int, int]):
    x = preparar_imagem_para_inferencia(img_pil, img_size)
    probs = model.predict(x, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    top_class = class_names[top_idx]
    top_conf = float(probs[top_idx])

    df_probs = (
        pd.DataFrame({
            "Classe": class_names,
            "Espécie": [obter_medidas_especie(c)["nome_formatado"] for c in class_names],
            "Probabilidade": probs.astype(float),
        })
        .sort_values(by="Probabilidade", ascending=False)
        .reset_index(drop=True)
    )
    return top_class, top_conf, df_probs


def main():
    st.markdown(
        """
        <div class="hero-banner">
            <h1 style="margin:0;">🌊 Identificação de Espécies Marinhas — Costa Portuguesa</h1>
            <p style="margin:0.35rem 0 0 0; color:#bae6fd;">
                Sistema de apoio à identificação visual (Fase III) • Destaque da espécie mais provável, probabilidades e medidas recomendadas
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, class_names, img_size = carregar_modelo_e_classes()
    if model is None:
        st.error(
            f"Não foram encontrados os artefactos em `{ARTEFACTOS_DIR}`. "
            "Garante que `modelo_invasoras_fase3.keras` e `class_mapping.json` estão presentes."
        )
        return

    if "historico_previsoes" not in st.session_state:
        st.session_state.historico_previsoes = []

    with st.sidebar:
        st.header("Painel do Modelo")
        st.write(f"**Nº de classes:** {len(class_names)}")
        st.write(f"**Resolução:** {img_size[1]}×{img_size[0]} px")
        with st.expander("Espécies configuradas"):
            for i, nome in enumerate(class_names):
                st.write(f"{i + 1}. {obter_medidas_especie(nome)['nome_formatado']}")

        if st.button("Limpar histórico", use_container_width=True):
            st.session_state.historico_previsoes = []
            st.session_state.pop("ultima_pred", None)
            st.rerun()

    tab_ident, tab_rel = st.tabs(["🎯 Identificação e Medidas", "📊 Avaliação da Fase III"])

    with tab_ident:
        col_esq, col_dir = st.columns([1, 1.35], gap="large")

        with col_esq:
            st.subheader("Imagem de Entrada")
            uploaded_file = st.file_uploader(
                "Carregar imagem (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )

            img_selecionada = None
            origem_nome = None

            if uploaded_file is not None:
                img_selecionada = Image.open(uploaded_file)
                origem_nome = uploaded_file.name
            else:
                test_root = DATASET_DIR / "test"
                if test_root.exists():
                    st.markdown("**Ou escolher exemplo do conjunto de teste:**")
                    cls_escolhida = st.selectbox("Classe de referência", class_names)
                    pasta_cls = test_root / cls_escolhida
                    if pasta_cls.is_dir():
                        imgs = sorted([
                            f for f in os.listdir(pasta_cls)
                            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                        ])
                        if imgs:
                            img_escolhida = st.selectbox("Imagem", imgs[:30])
                            img_selecionada = Image.open(pasta_cls / img_escolhida)
                            origem_nome = f"{cls_escolhida}/{img_escolhida}"

            if img_selecionada is not None:
                st.image(img_selecionada, caption=f"Fonte: {origem_nome}", use_container_width=True)
                if st.button("Identificar Espécie", type="primary", use_container_width=True):
                    top_class, top_conf, df_probs = prever_imagem(
                        model, img_selecionada, class_names, img_size
                    )
                    st.session_state.ultima_pred = (origem_nome, top_class, top_conf, df_probs)
                    st.session_state.historico_previsoes.insert(0, {
                        "Imagem": origem_nome,
                        "Espécie Identificada": obter_medidas_especie(top_class)["nome_formatado"],
                        "Probabilidade (%)": round(top_conf * 100, 2),
                    })

        with col_dir:
            if "ultima_pred" in st.session_state:
                _, top_class, top_conf, df_probs = st.session_state.ultima_pred
                info_esp = obter_medidas_especie(top_class)

                # 1. Destaque principal da espécie identificada
                st.markdown(
                    f"""
                    <div class="especie-card">
                        <div class="especie-label">Espécie mais provável identificada</div>
                        <div class="especie-nome">{info_esp["nome_formatado"]}</div>
                        <span class="confianca-pill">Probabilidade principal: {top_conf * 100:.2f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # 2. Aviso de medidas a tomar
                if info_esp["severidade"] == "error":
                    st.error(f"**Alerta de precaução:** {info_esp['resumo']}")
                elif info_esp["severidade"] == "warning":
                    st.warning(f"**Aviso de atenção:** {info_esp['resumo']}")
                else:
                    st.info(f"**Nota informativa:** {info_esp['resumo']}")

                bullets_html = "".join([f"<li>{m}</li>" for m in info_esp["medidas"]])
                st.markdown(
                    f"""
                    <div class="medidas-box">
                        <div class="medidas-titulo">🛡️ Medidas Recomendadas a Tomar</div>
                        <ul style="margin:0; padding-left:1.2rem; line-height:1.55;">
                            {bullets_html}
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # 3. Probabilidades das classes (mantidas visíveis e organizadas)
                st.subheader("Distribuição de Probabilidades por Classe")
                chart_df = df_probs.set_index("Espécie")[["Probabilidade"]]
                st.bar_chart(chart_df, color="#38bdf8", height=240)

                df_display = df_probs[["Espécie", "Classe", "Probabilidade"]].copy()
                df_display["Probabilidade (%)"] = (df_display["Probabilidade"] * 100).round(2)
                st.dataframe(
                    df_display[["Espécie", "Probabilidade (%)"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.markdown(
                    """
                    <div class="medidas-box">
                        <div class="medidas-titulo">A aguardar imagem para identificação</div>
                        Seleciona ou carrega uma imagem à esquerda e clica em <b>Identificar Espécie</b>
                        para ver a espécie mais provável em destaque, as medidas recomendadas e as probabilidades.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if st.session_state.historico_previsoes:
            st.divider()
            st.subheader("Histórico da Sessão")
            st.dataframe(
                pd.DataFrame(st.session_state.historico_previsoes),
                use_container_width=True,
                hide_index=True,
            )

    with tab_rel:
        st.subheader("Métricas e Gráficos da Fase III")
        metricas_path = ARTEFACTOS_DIR / "metricas_teste.json"
        if metricas_path.exists():
            with open(metricas_path, "r", encoding="utf-8") as f:
                m_teste = json.load(f)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy (Teste)", f"{m_teste.get('accuracy', 0):.4f}")
            c2.metric("Precision (Macro)", f"{m_teste.get('precision_macro', 0):.4f}")
            c3.metric("Recall (Macro)", f"{m_teste.get('recall_macro', 0):.4f}")
            c4.metric("F1-Score (Macro)", f"{m_teste.get('f1_macro', 0):.4f}")

        graficos = [
            ("04_avaliacao_final_teste.png", "Matriz de Confusão e Métricas no Teste"),
            ("03_impacto_fracao_treino.png", "Impacto da Fração do Conjunto de Treino"),
            ("02_comparacao_metodos_otimizacao.png", "Comparação entre Métodos de Otimização"),
            ("01_sensibilidade_hiperparametros.png", "Sensibilidade aos Hiperparâmetros"),
        ]
        for fname, titulo in graficos:
            caminho_g = RELATORIOS_DIR / fname
            if caminho_g.exists():
                st.markdown(f"#### {titulo}")
                st.image(str(caminho_g), use_container_width=True)


if __name__ == "__main__":
    main()
