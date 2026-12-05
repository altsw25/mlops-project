import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний модели цен")

st.sidebar.header("Данные")
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv")
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv")
use_sample = st.sidebar.checkbox("Использовать примеры из sample_data/")

if use_sample:
    base = pd.read_csv("sample_data/predictions_base.csv")
    new = pd.read_csv("sample_data/predictions_new.csv")
else:
    base = pd.read_csv(base_file) if base_file else None
    new = pd.read_csv(new_file) if new_file else None

if base is None:
    st.info("Загрузите CSV с колонкой `prediction` или включите примеры в боковой панели.")
    st.stop()

if "prediction" not in base.columns:
    st.error("В CSV нет колонки `prediction`.")
    st.stop()


def summary(df):
    return df["prediction"].describe()[["count", "mean", "std", "min", "50%", "max"]]


st.subheader("Базовая выборка")
c1, c2, c3 = st.columns(3)
c1.metric("Число объектов", len(base))
c2.metric("Средняя цена", f"{base['prediction'].mean():.1f}")
c3.metric("Медиана", f"{base['prediction'].median():.1f}")

col_a, col_b = st.columns(2)
col_a.plotly_chart(px.histogram(base, x="prediction", nbins=40,
                                title="Распределение предсказаний"), use_container_width=True)
col_b.plotly_chart(px.box(base, y="prediction", title="Boxplot предсказаний"),
                   use_container_width=True)
st.dataframe(summary(base).to_frame("значение"))

if new is not None:
    st.subheader("Сравнение базовой и новой выборок")
    both = pd.concat([base.assign(sample="base"), new.assign(sample="new")])
    st.plotly_chart(px.histogram(both, x="prediction", color="sample", nbins=40,
                                 barmode="overlay", opacity=0.6,
                                 title="Распределения: base vs new"), use_container_width=True)
    comp = pd.DataFrame({"base": summary(base), "new": summary(new)})
    comp["разница"] = comp["new"] - comp["base"]
    st.dataframe(comp)
    ks = stats.ks_2samp(base["prediction"], new["prediction"])
    st.write(f"Тест Колмогорова-Смирнова: статистика {ks.statistic:.3f}, p-value {ks.pvalue:.4g}")
    if ks.pvalue < 0.05:
        st.warning("Распределения значимо отличаются (возможен дрейф).")
    else:
        st.success("Значимых различий не обнаружено.")
