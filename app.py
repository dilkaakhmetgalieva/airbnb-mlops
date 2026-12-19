import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Airbnb", layout="wide")
st.title("Мониторинг предсказаний Airbnb")

file1 = st.sidebar.file_uploader("Baseline CSV", type="csv")
file2 = st.sidebar.file_uploader("New CSV", type="csv")

baseline = pd.read_csv(
    file1 if file1 is not None else "predictions/baseline.csv"
)

current = pd.read_csv(
    file2 if file2 is not None else "predictions/new.csv"
)

for df in [baseline, current]:
    if "predicted_price" not in df.columns:
        st.error("Не найден столбец predicted_price")
        st.stop()

    if (
        df.empty
        or not pd.api.types.is_numeric_dtype(df["predicted_price"])
        or df["predicted_price"].isna().any()
        or df["predicted_price"].isin([float("inf"), float("-inf")]).any()
    ):
        st.error("Некорректные данные")
        st.stop()

st.subheader("Новые предсказания")

col1, col2, col3 = st.columns(3)

col1.metric("Количество", len(current))
col2.metric("Среднее", round(current["predicted_price"].mean(), 2))
col3.metric("Медиана", round(current["predicted_price"].median(), 2))

st.subheader("Сравнение статистик")

summary = pd.DataFrame({
    "Baseline": baseline["predicted_price"].describe(),
    "New": current["predicted_price"].describe(),
})

st.dataframe(summary.round(2))

data = pd.concat([
    baseline.assign(sample="Baseline"),
    current.assign(sample="New"),
], ignore_index=True)

st.subheader("Распределение предсказаний")

limit = data["predicted_price"].quantile(0.99)

fig = px.histogram(
    data[data["predicted_price"] <= limit],
    x="predicted_price",
    color_discrete_sequence=["steelblue", "orange"],
    color="sample",
    barmode="overlay",
    histnorm="probability",
    opacity=0.6,
    nbins=40,
)

st.plotly_chart(fig)
st.caption("Гистограмма построена до 99-го перцентиля.")

st.subheader("Разброс предсказаний")

fig = px.box(
    data,
    x="sample",
    y="predicted_price",
    color="sample",
    points="outliers",
    color_discrete_sequence=["steelblue", "orange"],
)

fig.update_yaxes(range=[0, limit])

st.plotly_chart(fig)
st.caption("Отображаемый диапазон ограничен 99-м перцентилем.")