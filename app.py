import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.pickle"
PREDICTION_COLUMN = "predicted_selling_price"
NUMERIC_INPUTS = ("year", "km_driven", "seats")
PALETTE = {"accent": "#166c61", "negative": "#a84b2f", "grid": "#d8e0de"}


@st.cache_resource
def load_model(path):
    with path.open("rb") as file:
        return pickle.load(file)


def predict_csv(upload, bundle):
    frame = pd.read_csv(upload, encoding="utf-8-sig")
    features = bundle["features"]
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(f"Не хватает столбцов: {', '.join(missing)}.")
    if frame.empty:
        raise ValueError("Добавьте хотя бы одну строку с признаками автомобиля.")

    inputs = frame.loc[:, features].copy()
    for column in NUMERIC_INPUTS:
        values = inputs[column]
        parsed = pd.to_numeric(values, errors="coerce")
        invalid = values.notna() & ~np.isfinite(parsed)
        if invalid.any():
            rows = ", ".join(str(index + 1) for index in invalid[invalid].index[:5])
            raise ValueError(
                f"Столбец {column} должен содержать конечные числа. Проверьте строки данных {rows}."
            )
        inputs[column] = parsed

    predictions = bundle["pipeline"].predict(inputs)
    if not np.isfinite(predictions).all():
        raise ValueError(
            "Для некоторых строк модель вернула некорректный результат. Проверьте значения признаков."
        )
    frame[PREDICTION_COLUMN] = predictions
    return frame


def show_prediction(bundle):
    st.write(
        "Загрузите UTF-8 CSV с запятыми и исходными столбцами из примера. Каждая строка описывает один автомобиль."
    )
    st.download_button(
        "Скачать пример CSV",
        bundle["sample"].to_csv(index=False).encode("utf-8-sig"),
        file_name="cars_example.csv",
        mime="text/csv",
        on_click="ignore",
    )
    uploaded = st.file_uploader("Автомобили для оценки", type="csv")
    if uploaded is None:
        return

    try:
        result = predict_csv(uploaded, bundle)
    except UnicodeDecodeError:
        st.error("Сохраните файл в кодировке UTF-8.")
        return
    except pd.errors.EmptyDataError:
        st.error("CSV пуст. Скачайте пример и заполните хотя бы одну строку.")
        return
    except pd.errors.ParserError:
        st.error(
            "Проверьте разделитель и кавычки. CSV должен использовать запятые между столбцами."
        )
        return
    except (ValueError, TypeError, OverflowError) as error:
        st.error(f"Не удалось рассчитать цену. {error}")
        return

    st.metric("Оценено автомобилей", f"{len(result):,}".replace(",", " "))
    if result[PREDICTION_COLUMN].le(0).any():
        st.warning(
            "Модель выдала неположительные цены. Проверьте исходные строки и характеристики автомобилей."
        )
    st.dataframe(
        result,
        width="stretch",
        hide_index=True,
        column_config={
            PREDICTION_COLUMN: st.column_config.NumberColumn(
                "Прогноз цены, ₹", format="%.0f"
            )
        },
        column_order=[
            PREDICTION_COLUMN,
            *[column for column in result if column != PREDICTION_COLUMN],
        ],
    )
    st.download_button(
        "Скачать прогнозы CSV",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="cars_predictions.csv",
        mime="text/csv",
        on_click="ignore",
    )


def show_eda(eda):
    st.caption(
        "Графики построены по обучающей выборке. Цена указана в индийских рупиях."
    )
    prices = eda.loc[eda["selling_price"] > 0, "selling_price"]
    price_format = FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", " "))

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение цен")
        fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
        ax.hist(
            prices,
            bins=np.geomspace(prices.min(), prices.max(), 28),
            color=PALETTE["accent"],
        )
        ax.set(xscale="log", xlabel="Цена, ₹ (лог. шкала)", ylabel="Автомобили")
        ax.xaxis.set_major_formatter(price_format)
        ax.grid(axis="y", color=PALETTE["grid"], alpha=0.55)
        ax.set_axisbelow(True)
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Медианная цена по году")
        summary = eda.groupby("year")["selling_price"].agg(["median", "size"])
        summary = summary.loc[summary["size"] >= 10]
        fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
        ax.plot(
            summary.index,
            summary["median"],
            marker="o",
            markersize=4,
            color=PALETTE["accent"],
        )
        ax.set(xlabel="Год выпуска", ylabel="Медианная цена, ₹")
        ax.yaxis.set_major_formatter(price_format)
        ax.grid(axis="y", color=PALETTE["grid"], alpha=0.55)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "На графике годы, для которых в выборке есть хотя бы 10 автомобилей."
        )

    st.subheader("Пробег и цена")
    fuel_options = sorted(eda["fuel"].dropna().unique())
    selected = st.multiselect("Тип топлива", fuel_options, default=fuel_options)
    if not selected:
        st.info("Выберите хотя бы один тип топлива.")
        return

    visible = eda.loc[eda["fuel"].isin(selected) & (eda["selling_price"] > 0)]
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    for fuel, group in visible.groupby("fuel", sort=True):
        ax.scatter(
            group["km_driven"], group["selling_price"], s=10, alpha=0.32, label=fuel
        )
    ax.set(yscale="log", xlabel="Пробег, км", ylabel="Цена, ₹ (лог. шкала)")
    ax.yaxis.set_major_formatter(price_format)
    ax.xaxis.set_major_formatter(price_format)
    ax.grid(color=PALETTE["grid"], alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def show_coefficients(coefficients):
    st.caption(
        "Вес показывает, как меняется выход линейной модели при изменении преобразованного признака "
        "на единицу при прочих равных. Масштаб признака влияет на величину веса."
    )
    limits = sorted({min(limit, len(coefficients)) for limit in (10, 20, 35)})
    count = st.selectbox(
        "Число признаков с наибольшим |весом|",
        limits,
        index=limits.index(min(20, len(coefficients))),
    )
    most_influential = coefficients.loc[coefficients.abs().nlargest(count).index][::-1]
    colors = [
        PALETTE["accent"] if weight >= 0 else PALETTE["negative"]
        for weight in most_influential
    ]
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.30 * count)), layout="constrained")
    ax.barh(most_influential.index, most_influential, color=colors)
    ax.axvline(0, color="#343e3b", linewidth=0.8)
    ax.set_xlabel("Коэффициент в шкале модели")
    ax.grid(axis="x", color=PALETTE["grid"], alpha=0.55)
    ax.set_axisbelow(True)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Все коэффициенты"):
        st.dataframe(
            coefficients.to_frame("Вес").sort_values("Вес", key=abs, ascending=False),
            width="stretch",
        )


def main():
    st.set_page_config(page_title="Оценка автомобиля", page_icon="🚘", layout="wide")
    st.title("Оценка стоимости автомобиля")
    try:
        bundle = load_model(MODEL_PATH)
    except FileNotFoundError:
        st.error(
            "Файл модели отсутствует. Запустите ноутбук до ячейки экспорта модели."
        )
        st.stop()

    st.caption(f"Модель: {bundle['model_name']}")
    prediction_tab, eda_tab, coefficients_tab = st.tabs(
        ["Прогноз цены", "Данные", "Коэффициенты"]
    )
    with prediction_tab:
        show_prediction(bundle)
    with eda_tab:
        show_eda(bundle["eda"])
    with coefficients_tab:
        show_coefficients(bundle["coefficients"])


if __name__ == "__main__":
    main()
