import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(uploaded):
    frame = pd.read_csv(uploaded)
    if "predicted_price" not in frame.columns:
        raise ValueError("Нужна колонка predicted_price.")
    if frame.empty:
        raise ValueError("В файле нет строк с прогнозами.")

    prices = pd.to_numeric(frame["predicted_price"], errors="coerce")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Все значения predicted_price должны быть положительными числами.")
    return prices


st.set_page_config(page_title="Прогнозы Airbnb", layout="wide")
st.title("Прогнозы цен Airbnb")

reference_name = "Базовая выборка"
current_name = "Новая выборка"

if st.toggle("Показать демоданные"):
    rng = np.random.default_rng(42)
    reference = pd.Series(rng.lognormal(mean=4.8, sigma=0.45, size=300).round(2))
    current = pd.Series(rng.lognormal(mean=4.98, sigma=0.55, size=180).round(2))
    st.caption("Синтетические цены для примера работы дашборда.")
else:
    st.write("Загрузите два CSV с колонкой `predicted_price`.")
    left, right = st.columns(2)
    reference_file = left.file_uploader(reference_name, type="csv", key="reference")
    current_file = right.file_uploader(current_name, type="csv", key="current")
    if reference_file is None or current_file is None:
        st.stop()

    samples = {}
    for label, uploaded in [(reference_name, reference_file), (current_name, current_file)]:
        try:
            samples[label] = read_predictions(uploaded)
        except ValueError as error:
            st.error(f"{label}. {error}")
            st.stop()
    reference = samples[reference_name]
    current = samples[current_name]

st.subheader("Сводка по прогнозам")
left, right = st.columns(2)
for column, label, prices in [(left, reference_name, reference), (right, current_name, current)]:
    with column:
        st.markdown(f"**{label}**")
        count, mean, median = st.columns(3)
        count.metric("Объекты", len(prices))
        mean.metric("Среднее", f"{prices.mean():.2f}")
        median.metric("Медиана", f"{prices.median():.2f}")

st.subheader("Распределение прогнозов")
st.caption("Общие интервалы цен. Высота столбца показывает долю объектов в своей выборке.")
_, bins = pd.cut(pd.concat([reference, current]), bins=10, retbins=True)
distribution = pd.DataFrame({
    reference_name: pd.cut(reference, bins).value_counts(normalize=True, sort=False) * 100,
    current_name: pd.cut(current, bins).value_counts(normalize=True, sort=False) * 100,
})
distribution.index = [
    f"{i:02}. {item.left:.2f} до {item.right:.2f}"
    for i, item in enumerate(distribution.index, 1)
]
st.bar_chart(distribution, stack=False, x_label="Интервал цены", y_label="Доля объектов, %")

st.subheader("Квантили прогнозов")
st.caption("50-й процентиль показывает медиану, 90-й отделяет верхние 10% прогнозов.")
percentiles = [10, 25, 50, 75, 90, 95]
quantiles = [value / 100 for value in percentiles]
comparison = pd.DataFrame({
    reference_name: reference.quantile(quantiles).to_numpy(),
    current_name: current.quantile(quantiles).to_numpy(),
}, index=percentiles)
st.line_chart(comparison, x_label="Процентиль", y_label="Прогноз цены")
