import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import time

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

sns.set(style="whitegrid")

# ------------------------
# CONFIGURAÇÕES GLOBAIS
# ------------------------
st.set_page_config(page_title="Dashboard NPS", layout="wide")
st.title("Dashboard NPS - Francisco Molina")

# Arquivo CSV (mesmo caminho do seu app atual)
CSV_PATH = "mvw_nps.csv"
TARGET_COL = "nota_media"
NUMERIC_FEATURES = ["respondentes", "participantes", "taxa_resposta", "desvio_padrao"]
CATEGORICAL_FEATURES = ["categoria", "tematica", "diretoria"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ------------------------
# Helpers para compatibilidade OHE / imports opcionais
# ------------------------

def make_onehot():
    """Cria OneHotEncoder compatível com várias versões do sklearn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore")

# tentar importar xgboost e imblearn/SMOTE dinamicamente
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

# ------------------------
# Carregar e limpar dados
# ------------------------
@st.cache_data
def load_data(path=CSV_PATH):
    df = pd.read_csv(path)

    # Se o CSV tem exatamente as colunas esperadas, renomeia (compatibilidade)
    expected_cols = [
        "id","cod_acao","origem","curso","tipo","categoria","modalidade","tematica",
        "diretoria","id_turma","turma","dt_inicio","dt_termino","criterio","participantes",
        "nota_minima","nota_max","nota_media","desvio_padrao","respondentes"
    ]
    if len(df.columns) == len(expected_cols):
        df.columns = expected_cols

    df.columns = [c.strip() for c in df.columns]

    # limpeza básica
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].fillna("").astype(str).str.strip()

    for col in ["nota_media", "nota_minima", "desvio_padrao", "respondentes", "participantes"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "dt_inicio" in df.columns:
        df["dt_inicio"] = pd.to_datetime(df["dt_inicio"], errors="coerce")
    else:
        df["dt_inicio"] = pd.NaT

    if "criterio" in df.columns:
        df = df[df["criterio"].str.contains("De 0 a 10", na=False)].copy()

    # taxa de resposta
    df["taxa_resposta"] = df["respondentes"] / df["participantes"]
    df["taxa_resposta"] = df["taxa_resposta"].fillna(0)

    # filtra respondentes
    if "respondentes" in df.columns:
        df = df[df["respondentes"].notna() & (df["respondentes"] >= 1)].copy()

    # coluna ano para filtro
    df["ano"] = df["dt_inicio"].dt.year.fillna(0).astype(int)

    return df

# carrega df
df = load_data()

# ------------------------
# Sidebar - filtros e opções ML
# ------------------------
st.sidebar.header("Filtros de Dados")

min_date = df["dt_inicio"].min()
max_date = df["dt_inicio"].max()
date_range = st.sidebar.date_input("Período (dt_inicio)", (min_date, max_date))

# filtros possíveis
tematicas = sorted([x for x in df["tematica"].unique() if x])
categorias = sorted([x for x in df["categoria"].unique() if x])
diretorias = sorted([x for x in df["diretoria"].unique() if x])
modalidades = sorted([x for x in df["modalidade"].unique() if x])
cursos = sorted([x for x in df["curso"].unique() if x])
anos = sorted([int(x) for x in df["ano"].unique() if (pd.notna(x) and int(x) > 0)])

tematica_sel = st.sidebar.multiselect("Temática", tematicas)
categoria_sel = st.sidebar.multiselect("Categoria", categorias)
diretoria_sel = st.sidebar.multiselect("Diretoria", diretorias)
modalidade_sel = st.sidebar.multiselect("Modalidade", modalidades)
curso_sel = st.sidebar.multiselect("Curso", cursos)
ano_sel = st.sidebar.multiselect("Ano de Início", anos)

st.sidebar.markdown("---")
model_choice = st.sidebar.selectbox("Modelo (Regressor)", [
    "RandomForestRegressor",
    "GradientBoostingRegressor",
    "HistGradientBoostingRegressor",
    "ExtraTreesRegressor",
    "XGBoost (se disponível)",
    "Ridge",
    "Lasso",
    "SVR",
    "KNeighborsRegressor",
    "LinearRegression"
])

outlier_remove = st.sidebar.checkbox("Remover outliers (IsolationForest)", value=True)
contamination = st.sidebar.slider("Contaminação (IsolationForest)", 0.01, 0.2, 0.03, step=0.01)

use_smote = False
if IMBLEARN_AVAILABLE:
    use_smote = st.sidebar.selectbox("SMOTE (aplicável para classificação) - ignorado para regressão", ["Não", "Sim"]) == "Sim"
else:
    st.sidebar.info("imblearn.SMOTE não disponível (instale imbalanced-learn para usar)")

n_iter = st.sidebar.number_input("Nº iterações RandomizedSearchCV", min_value=5, max_value=200, value=20)

metric_choice = st.sidebar.selectbox("Métrica de avaliação", ["R2", "RMSE", "MAE"]) 
save_model = st.sidebar.checkbox("Salvar pipeline treinado em disco (joblib)", value=True)

st.sidebar.markdown("---")
st.sidebar.caption("Se xgboost/shap/imblearn não estiverem instalados, o app funciona com fallback.")

# ------------------------
# Aplicar filtros
# ------------------------

df_f = df.copy()
if date_range and len(date_range) == 2:
    start = pd.Timestamp(date_range[0])
    end = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    df_f = df_f[(df_f["dt_inicio"] >= start) & (df_f["dt_inicio"] <= end)]

if tematica_sel:
    df_f = df_f[df_f["tematica"].isin(tematica_sel)]
if categoria_sel:
    df_f = df_f[df_f["categoria"].isin(categoria_sel)]
if diretoria_sel:
    df_f = df_f[df_f["diretoria"].isin(diretoria_sel)]
if modalidade_sel:
    df_f = df_f[df_f["modalidade"].isin(modalidade_sel)]
if curso_sel:
    df_f = df_f[df_f["curso"].isin(curso_sel)]
if ano_sel:
    df_f = df_f[df_f["ano"].isin(ano_sel)]

# remove duplicados
df_f = df_f.drop_duplicates(subset=["curso", "dt_inicio"])

st.write(f"Total de cursos filtrados: **{len(df_f)}**")

# garantir colunas
for c in NUMERIC_FEATURES:
    if c not in df_f.columns:
        df_f[c] = np.nan
for c in CATEGORICAL_FEATURES:
    if c not in df_f.columns:
        df_f[c] = ""

# proteger caso poucos dados
if df_f.empty:
    st.warning("⚠ Nenhum dado após os filtros. Ajuste os filtros para obter resultados.")

# ------------------------
# Fabrica de modelos
# ------------------------

def get_model_by_name(name):
    if name == "RandomForestRegressor":
        return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    if name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(n_estimators=200, random_state=42)
    if name == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(random_state=42)
    if name == "ExtraTreesRegressor":
        return ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    if name == "XGBoost (se disponível)":
        if XGB_AVAILABLE:
            return XGBRegressor(n_estimators=300, random_state=42, n_jobs=-1, objective="reg:squarederror")
        else:
            st.sidebar.warning("xgboost não encontrado; usando RandomForest como fallback.")
            return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    if name == "Ridge":
        return Ridge()
    if name == "Lasso":
        return Lasso()
    if name == "SVR":
        return SVR()
    if name == "KNeighborsRegressor":
        return KNeighborsRegressor(n_neighbors=5)
    if name == "LinearRegression":
        return LinearRegression()
    return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)

# ------------------------
# Pré-processador
# ------------------------

onehot = make_onehot()
numeric_transformer = Pipeline(steps=[
    ("imputer_num", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
cat_transformer = Pipeline(steps=[
    ("imputer_cat", SimpleImputer(strategy="most_frequent")),
    ("onehot", onehot)
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, NUMERIC_FEATURES),
    ("cat", cat_transformer, CATEGORICAL_FEATURES)
], remainder="drop")

# ------------------------
# Treinar quando o usuário pedir
# ------------------------

st.sidebar.markdown("---")
if st.sidebar.button("Treinar modelo com as opções selecionadas"):
    # checar dados
    if df_f.empty or df_f[TARGET_COL].dropna().shape[0] < 20:
        st.error("Poucos dados após os filtros. Ajuste filtros ou aumente o período.")
    else:
        # remover outliers opcional
        df_train = df_f.copy()
        if outlier_remove:
            try:
                iso = IsolationForest(contamination=contamination, random_state=42)
                df_iso = df_train[NUMERIC_FEATURES].copy()
                for c in NUMERIC_FEATURES:
                    df_iso[c] = pd.to_numeric(df_iso[c], errors="coerce").fillna(df_iso[c].median())
                mask = iso.fit_predict(df_iso)
                removed = (mask == -1).sum()
                df_train = df_train[mask == 1].copy()
                st.info(f"Outliers removidos: {removed}")
            except Exception as e:
                st.sidebar.error(f"Erro na remoção de outliers: {e}")

        # preparar X,y
        df_train = df_train.dropna(subset=[TARGET_COL]).copy()
        X = df_train[ALL_FEATURES].copy()
        y = df_train[TARGET_COL].copy()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model_obj = get_model_by_name(model_choice)
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("var", VarianceThreshold(threshold=0.0)),
            ("model", model_obj)
        ])


        pipeline.fit(X_train, y_train)

        # salvar, avaliar e armazenar
        y_pred = pipeline.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        mae = mean_absolute_error(y_test, y_pred)

        metric_val = r2 if metric_choice == "R2" else (rmse if metric_choice == "RMSE" else mae)
        st.sidebar.success(f"{metric_choice}: {metric_val:.4f}")

        st.write("## Resultado do Treinamento")
        st.write(f"R²: {r2:.4f} — RMSE: {rmse:.4f} — MAE: {mae:.4f}")

        if save_model:
            fname = f"pipeline_ml_{model_choice.replace(' ', '_')}.joblib"
            joblib.dump(pipeline, fname)
            st.sidebar.success(f"Pipeline salvo em: {fname}")

        st.session_state["trained_pipeline"] = pipeline
        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test
        st.success("Pipeline treinado e salvo na sessão.")

# carregar pipeline salvo ou em sessão
pipeline = st.session_state.get("trained_pipeline", None)
if pipeline is None:
    fallback_name = f"pipeline_ml_{model_choice.replace(' ', '_')}.joblib"
    if os.path.exists(fallback_name):
        try:
            pipeline = joblib.load(fallback_name)
            st.sidebar.info(f"Pipeline carregado de {fallback_name}")
            st.session_state["trained_pipeline"] = pipeline
        except Exception as e:
            st.sidebar.error(f"Erro ao carregar pipeline salvo: {e}")

# ------------------------
# Predição e cálculo de Residuo
# ------------------------

def safe_predict_and_residual(df_input, pipeline):
    dfp = df_input.copy()
    for c in NUMERIC_FEATURES:
        if c not in dfp.columns:
            dfp[c] = np.nan
    for c in CATEGORICAL_FEATURES:
        if c not in dfp.columns:
            dfp[c] = ""

    Xp = dfp[ALL_FEATURES].copy()
    for c in NUMERIC_FEATURES:
        Xp[c] = pd.to_numeric(Xp[c], errors="coerce")
        med = Xp[c].median()
        if pd.isna(med):
            med = 0.0
        Xp[c] = Xp[c].fillna(med)
    for c in CATEGORICAL_FEATURES:
        Xp[c] = Xp[c].astype(str).fillna("").str.strip()

    if pipeline is None:
        dfp["NPS_Previsto"] = np.nan
        dfp["Residuo"] = np.nan
        return dfp

    try:
        preds = pipeline.predict(Xp)
        dfp["NPS_Previsto"] = preds
        dfp["Residuo"] = dfp[TARGET_COL] - dfp["NPS_Previsto"]
    except Exception as e:
        st.sidebar.error(f"Erro na predição em massa: {e}")
        dfp["NPS_Previsto"] = np.nan
        dfp["Residuo"] = np.nan
    return dfp

# aplicar predição

if not df_f.empty:
    df_pred = safe_predict_and_residual(df_f, pipeline)
else:
    df_pred = df_f.copy()

# quantidade ofertada
if "curso" in df_pred.columns:
    df_pred["quantidade_ofertada"] = df_pred.groupby("curso")["curso"].transform("count")
else:
    df_pred["quantidade_ofertada"] = 0

# falha na entrega (critério)
falha_entrega = df_pred[
    (df_pred["Residuo"] < -0.5) &
    (df_pred[TARGET_COL] < 9.0)
].copy()

# ------------------------
# Exibição
# ------------------------

st.subheader("📌 Indicadores gerais")
st.markdown("""
Apresenta métricas descritivas calculadas diretamente dos dados filtrados.
Mostra estatísticas como média, mediana, respondentes e desvio padrão, permitindo uma visão geral da qualidade do NPS.
""")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Média NPS", round(df_pred[TARGET_COL].mean() if TARGET_COL in df_pred.columns else np.nan, 3))
col2.metric("Mediana NPS", round(df_pred[TARGET_COL].median() if TARGET_COL in df_pred.columns else np.nan, 3))
resp_mean = df_pred["respondentes"].mean() if "respondentes" in df_pred.columns else 0
resp_mean = 0 if pd.isna(resp_mean) else int(resp_mean)
col3.metric("Respondentes médios", resp_mean)
col4.metric("Mediana do desvio", round(df_pred["desvio_padrao"].median() if "desvio_padrao" in df_pred.columns else np.nan, 3))

st.markdown("""
**Distribuições e Quadrantes**
Este bloco apresenta a distribuição estatística do NPS e do desvio padrão, além dos quadrantes que ajudam a identificar padrões de consistência e variabilidade.
""")
with st.expander("Distribuições e Quadrantes"):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    if TARGET_COL in df_pred.columns:
        sns.histplot(df_pred[TARGET_COL].dropna(), kde=True, ax=ax[0])
    ax[0].set_title("Distribuição NPS")
    if "desvio_padrao" in df_pred.columns:
        sns.histplot(df_pred["desvio_padrao"].dropna(), kde=True, ax=ax[1])
    ax[1].set_title("Distribuição Desvio")
    st.pyplot(fig)

    df_q = df_pred[df_pred.get("respondentes", 0) >= 5]
    if not df_q.empty:
        med_nota = df_q[TARGET_COL].median()
        med_dp = df_q["desvio_padrao"].median()
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.scatter(df_q[TARGET_COL], df_q["desvio_padrao"], s=np.clip(df_q["respondentes"], 20, 200), alpha=0.6)
        ax2.axvline(med_nota, linestyle="--", color="red")
        ax2.axhline(med_dp, linestyle="--", color="red")
        ax2.set_xlabel("NPS"); ax2.set_ylabel("Desvio"); ax2.set_title("Quadrantes")
        st.pyplot(fig2)

# seção ML
st.header("✨ Insights de ML e Explicabilidade")
st.markdown("""
Esta seção mostra informações derivadas do modelo de Machine Learning, incluindo a importância das variáveis e explicabilidade local via SHAP.
""")
colA, colB = st.columns([1, 1])

with colA:
    st.subheader("Feature Importance (top)")
    st.markdown("""
    Mostra as variáveis que mais influenciam as previsões do modelo, calculadas diretamente pelo algoritmo.
    """)
    if pipeline is not None:
        try:
            model = pipeline.named_steps.get("model", None)
            pre = pipeline.named_steps.get("preprocessor", pipeline.named_steps.get("preprocessor", None))
            if model is not None and hasattr(model, "feature_importances_") and pre is not None:
                ohe = pre.named_transformers_["cat"].named_steps["onehot"] if "cat" in pre.named_transformers_ else None
                if ohe is None:
                    # tentar caminhos alternativos
                    ohe = pre.named_transformers_.get("cat")
                if hasattr(ohe, "get_feature_names_out"):
                    ohe_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
                else:
                    ohe_names = [f"{c}_*" for c in CATEGORICAL_FEATURES]
                feat_names = NUMERIC_FEATURES + ohe_names
                importances = model.feature_importances_
                df_imp = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False).head(20)
                fig, ax = plt.subplots(figsize=(7, 6))
                sns.barplot(x="importance", y="feature", data=df_imp, ax=ax)
                ax.set_title("Top features")
                st.pyplot(fig)
            else:
                st.info("Feature importance só disponível para modelos baseados em árvores.")
        except Exception as e:
            st.error(f"Erro ao gerar feature importance: {e}")
    else:
        st.info("Treine ou carregue um pipeline para visualizar importância.")

with colB:
    st.subheader("SHAP (explicabilidade local)")
    st.markdown("""
    Explica individualmente o impacto de cada variável sobre as previsões do modelo, revelando como cada característica contribui para o resultado.
    """)

    if not SHAP_AVAILABLE:
        st.info("SHAP não instalado. Para instalar: pip install shap")
    else:
        if pipeline is None:
            st.info("Treine um pipeline para usar SHAP.")
        else:
            try:
                # extrair modelo e preprocessor
                model = pipeline.named_steps["model"]
                pre = pipeline.named_steps["preprocessor"]

                # pegar amostra
                X_sample = df_pred[ALL_FEATURES].head(200).copy()
                X_trans = pre.transform(X_sample)

                # escolher explicador correto
                if hasattr(model, "feature_importances_"):
                    explainer = shap.TreeExplainer(model, feature_perturbation="interventional", model_output="raw")
                else:
                    explainer = shap.Explainer(model, X_trans)

                shap_vals = explainer(X_trans)

                # gerar gráfico corretamente
                fig = plt.figure(figsize=(7, 5))
                shap.plots.bar(shap_vals, max_display=10, show=False)
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Erro ao rodar SHAP: {e}")

# seção risco e relatório bimestral
st.header("- Análise de Risco e Relatório Bimestral -")
df_risco = df_pred.dropna(subset=['NPS_Previsto']).copy()
if not df_risco.empty:
    df_risco = df_risco.sort_values("Residuo")
    st.subheader("Cursos com maior Residuo negativo (pior que o previsto)")
    st.markdown("""
    Lista os cursos cujo desempenho real ficou significativamente abaixo da previsão do modelo, indicando potenciais problemas.
    """)
    st.dataframe(df_risco[["curso", TARGET_COL, "NPS_Previsto", "Residuo", "diretoria"]].head(15))
else:
    st.info("Sem previsões válidas para análise de risco.")

    st.subheader(" - Falha na Entrega (ML - Resíduo) - ")
    st.markdown("""
    Identifica cursos que apresentam resíduo muito negativo e nota real baixa, sugerindo falhas relevantes na entrega.
    """)
if not falha_entrega.empty:
    cols = ["curso", "tematica", "diretoria", TARGET_COL, "NPS_Previsto", "Residuo", "desvio_padrao", "respondentes", "quantidade_ofertada", "dt_inicio"]
    cols = [c for c in cols if c in falha_entrega.columns]
    st.dataframe(falha_entrega[cols].sort_values("Residuo").reset_index(drop=True))
else:
    st.info("Nenhuma falha na entrega detectada com os critérios atuais.")

# relatório bimestral

def gerar_bimestral(df_filt, meses=2):
    if df_filt.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    max_data = df_filt["dt_inicio"].max()
    limite = max_data - pd.DateOffset(months=meses)
    df_bi = df_filt[df_filt["dt_inicio"] >= limite].copy()
    if df_bi.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    med_nota = df_bi[TARGET_COL].median()
    med_dp = df_bi["desvio_padrao"].median()

    controversos = df_bi[(df_bi[TARGET_COL] > med_nota) & (df_bi["desvio_padrao"] > med_dp)]
    detratores = df_bi[(df_bi[TARGET_COL] > 8.5) & (df_bi["nota_minima"] == 0) & (df_bi["respondentes"] >= 10)]

    iso = IsolationForest(contamination=0.03, random_state=42)
    df_iso = df_bi.dropna(subset=[TARGET_COL, "desvio_padrao", "respondentes", 'NPS_Previsto']).copy()
    if not df_iso.empty:
        df_iso["outlier"] = iso.fit_predict(df_iso[[TARGET_COL, "desvio_padrao", "respondentes", 'NPS_Previsto']])
        outliers = df_iso[df_iso["outlier"] == -1]
    else:
        outliers = pd.DataFrame()

    falha_entrega_local = df_bi[(df_bi['Residuo'] < -0.5) & (df_bi[TARGET_COL] < 9.0)]

    return controversos, detratores, outliers, falha_entrega_local

st.subheader("Gerar relatório bimestral")
meses = st.number_input("Meses", 1, 12, 2)
if st.button("Gerar relatório bimestral completo"):
    controversos, detratores, outliers, falha = gerar_bimestral(df_pred, meses)
    cols = ["curso", "tematica", "diretoria", TARGET_COL, "NPS_Previsto", "Residuo", "desvio_padrao", "respondentes", "quantidade_ofertada", "dt_inicio"]
    cols = [c for c in cols if c in df_pred.columns]

    st.subheader("🔶 Cursos Controversos")
    st.markdown("""
    Cursos bem avaliados mas com grande divergência entre participantes, indicando inconsistência na experiência.
    """)
    st.dataframe(controversos[cols] if not controversos.empty else controversos)

    st.subheader("🚨 Detratores Extremos")
    st.markdown("""
    Cursos que apresentam avaliações muito baixas de forma consistente, apontando problemas estruturais.
    """)
    st.dataframe(detratores[cols] if not detratores.empty else detratores)

    st.subheader("⚠️ Outliers detectados")
    st.markdown("""
    Cursos identificados como muito diferentes dos demais por padrões estatísticos ou pelo modelo.
    """)
    st.dataframe(outliers[cols] if not outliers.empty else outliers)

    st.subheader("📉 Falha na Entrega (ML - Resíduo)")
    st.markdown("""
    Versão do relatório bimestral destacando cursos com desempenho muito abaixo do esperado.
    """)
    st.dataframe(falha[cols] if not falha.empty else falha)

st.markdown("---")
st.caption("Versão ML evoluída — Streamlit + Scikit-learn. Desenvolvido para EVG.")
