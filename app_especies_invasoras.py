# -*- coding: utf-8 -*-
"""
app_especies_invasoras.py
Web App em Streamlit para classificação das 9 classes de espécies invasoras
da costa marinha portuguesa usando o modelo persistido da Fase III.
"""

import os
import json
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

ARTEFACTOS_DIR = "./artefactos_meta3"
RELATORIOS_DIR = "./relatorios_meta3"
DATASET_DIR = "./dataset_meta3"

st.set_page_config(
    page_title="Espécies Invasoras — Costa Marinha Portuguesa (Fase III)",
    page_icon="🐠",
    layout="wide",
)


@st.cache_resource
def carregar_modelo_e_classes(artefactos_dir: str = ARTEFACTOS_DIR):
    model_path = os.path.join(artefactos_dir, "modelo_invasoras_fase3.keras")
    mapping_path = os.path.join(artefactos_dir, "class_mapping.json")
    meta_path = os.path.join(artefactos_dir, "metadata.json")

    if not os.path.exists(model_path) or not os.path.exists(mapping_path):
        return None, None, None

    model = tf.keras.models.load_model(model_path, safe_mode=False)

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    metadata = {}
    if os.path.exists(meta_path):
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

    df_probs = pd.DataFrame({
        "Espécie": class_names,
        "Probabilidade": probs.astype(float),
    }).sort_values(by="Probabilidade", ascending=False).reset_index(drop=True)

    return top_class, top_conf, df_probs


def main():
    st.title("🐠 Classificador de Espécies Invasoras — Costa Marinha Portuguesa")
    st.caption("Fase III • Inteligência Computacional • Transfer Learning & Avaliação")

    model, class_names, img_size = carregar_modelo_e_classes()
    if model is None:
        st.error(
            f"Não foram encontrados os artefactos do modelo em `{ARTEFACTOS_DIR}`. "
            "Executa primeiro o treino/otimização para gerar `modelo_invasoras_fase3.keras` e `class_mapping.json`."
        )
        return

    if "historico_previsoes" not in st.session_state:
        st.session_state.historico_previsoes = []

    with st.sidebar:
        st.header("Informações do Modelo")
        st.write(f"**Classes:** {len(class_names)}")
        st.write(f"**Resolução de entrada:** {img_size[1]}×{img_size[0]}")
        with st.expander("Lista de Espécies (Ordem do Modelo)"):
            for i, nome in enumerate(class_names):
                st.write(f"{i}: `{nome}`")

        if st.button("Limpar histórico da sessão"):
            st.session_state.historico_previsoes = []
            st.rerun()

    tab_pred, tab_rel = st.tabs(["🔍 Classificação de Imagem", "📊 Resultados & Gráficos (Fase III)"])

    with tab_pred:
        col_esq, col_dir = st.columns([1, 1.2], gap="large")

        with col_esq:
            st.subheader("1. Selecionar ou Carregar Imagem")
            uploaded_file = st.file_uploader(
                "Carrega uma fotografia (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )

            img_selecionada = None
            origem_nome = None

            if uploaded_file is not None:
                img_selecionada = Image.open(uploaded_file)
                origem_nome = uploaded_file.name
            else:
                test_root = os.path.join(DATASET_DIR, "test")
                if os.path.exists(test_root):
                    st.markdown("**Ou escolhe uma imagem do conjunto de teste:**")
                    cls_escolhida = st.selectbox("Classe de referência", class_names)
                    pasta_cls = os.path.join(test_root, cls_escolhida)
                    if os.path.isdir(pasta_cls):
                        imgs = sorted([
                            f for f in os.listdir(pasta_cls)
                            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                        ])
                        if imgs:
                            img_escolhida = st.selectbox("Ficheiro de teste", imgs[:30])
                            caminho_teste = os.path.join(pasta_cls, img_escolhida)
                            img_selecionada = Image.open(caminho_teste)
                            origem_nome = f"{cls_escolhida}/{img_escolhida}"

            if img_selecionada is not None:
                st.image(img_selecionada, caption=f"Imagem: {origem_nome}", use_container_width=True)

        with col_dir:
            st.subheader("2. Resultado da Previsão")
            if img_selecionada is not None:
                if st.button("Classificar Espécie", type="primary"):
                    top_class, top_conf, df_probs = prever_imagem(
                        model, img_selecionada, class_names, img_size
                    )
                    st.session_state.ultima_pred = (origem_nome, top_class, top_conf, df_probs)
                    st.session_state.historico_previsoes.insert(0, {
                        "Imagem": origem_nome,
                        "Espécie Prevista": top_class,
                        "Confiança": round(top_conf, 4),
                    })

                if "ultima_pred" in st.session_state:
                    _, top_class, top_conf, df_probs = st.session_state.ultima_pred
                    st.success(f"**Espécie prevista:** `{top_class}`")
                    st.metric("Confiança do Modelo", f"{top_conf * 100:.2f}%")

                    st.markdown("**Probabilidades por Classe:**")
                    st.bar_chart(df_probs.set_index("Espécie")["Probabilidade"])
                    st.dataframe(
                        df_probs.style.format({"Probabilidade": "{:.4f}"}),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.info("Carrega uma imagem à esquerda para iniciar a classificação.")

        if st.session_state.historico_previsoes:
            st.divider()
            st.subheader("Histórico da Sessão")
            st.dataframe(pd.DataFrame(st.session_state.historico_previsoes), use_container_width=True, hide_index=True)

    with tab_rel:
        st.subheader("Relatórios Exportados e Gráficos da Fase III")
        metricas_path = os.path.join(ARTEFACTOS_DIR, "metricas_teste.json")
        if os.path.exists(metricas_path):
            with open(metricas_path, "r", encoding="utf-8") as f:
                m_teste = json.load(f)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy (Teste)", f"{m_teste.get('accuracy', 0):.4f}")
            c2.metric("Precision (Macro)", f"{m_teste.get('precision_macro', 0):.4f}")
            c3.metric("Recall (Macro)", f"{m_teste.get('recall_macro', 0):.4f}")
            c4.metric("F1-Score (Macro)", f"{m_teste.get('f1_macro', 0):.4f}")

        graficos = [
            ("01_sensibilidade_hiperparametros.png", "Sensibilidade aos Hiperparâmetros"),
            ("02_comparacao_metodos_otimizacao.png", "Comparação entre Métodos de Otimização"),
            ("03_impacto_fracao_treino.png", "Impacto da Fração do Conjunto de Treino"),
            ("04_avaliacao_final_teste.png", "Matriz de Confusão e Métricas no Teste"),
        ]
        for fname, titulo in graficos:
            caminho_g = os.path.join(RELATORIOS_DIR, fname)
            if os.path.exists(caminho_g):
                st.markdown(f"#### {titulo}")
                st.image(caminho_g, use_container_width=True)


if __name__ == "__main__":
    main()