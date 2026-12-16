from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "worldskills_output" / "module_b" / "model.joblib"
ID_COLUMN = "sample_id"


def predict_csv(upload, model):
    data = pd.read_csv(upload, dtype={ID_COLUMN: "string"})
    features = list(model.feature_names_in_)
    missing = [column for column in [ID_COLUMN, *features] if column not in data]
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки {', '.join(missing)}.")
    if data.empty:
        raise ValueError("В CSV нет строк с данными.")

    sample_ids = data[ID_COLUMN].str.strip()
    if sample_ids.isna().any() or sample_ids.eq("").any() or not sample_ids.is_unique:
        raise ValueError("У каждого осколка должен быть заполненный уникальный sample_id.")

    measurements = data[features].apply(pd.to_numeric)
    predictions = model.predict(measurements)
    return pd.DataFrame({ID_COLUMN: sample_ids, "predict": predictions})


def show_predictions(model):
    if model is None:
        st.info("Выполните модуль B, чтобы получить model.joblib.")
        return

    columns = ", ".join([ID_COLUMN, *model.feature_names_in_])
    st.caption(f"Колонки в CSV — {columns}. Разделитель — запятая.")
    upload = st.file_uploader("Загрузите CSV с измерениями", type="csv")
    if upload is None:
        return

    try:
        result = predict_csv(upload, model)
    except ValueError as error:
        st.error(str(error))
        return

    st.dataframe(result, hide_index=True)
    st.download_button(
        "Скачать прогнозы",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions.csv",
        mime="text/csv",
    )


def main():
    st.set_page_config(page_title="Классификация осколков")
    st.title("Классификация осколков стекла")
    model = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None
    about, prediction = st.tabs(["О данных и модели", "Получить прогноз"])

    with about:
        st.write(
            "По химическому составу и показателю преломления определяем тип изделия, "
            "от которого остался осколок."
        )
        st.write(
            "Модуль B сохраняет лучший по кросс-валидации классификатор. "
            "Модель заполняет пропуски медианами обучающей выборки."
        )
        if model is not None:
            classifier = model.named_steps["classifier"]
            st.write(f"Классификатор — {type(classifier).__name__}.")
            st.write(f"Классы — {', '.join(model.classes_)}.")

    with prediction:
        show_predictions(model)


if __name__ == "__main__":
    main()
