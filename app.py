from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "worldskills_output" / "module_b" / "model.joblib"


def predict_csv(upload, model):
    data = pd.read_csv(upload)
    features = list(model.feature_names_in_)
    missing = [column for column in features if column not in data]
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки {', '.join(missing)}.")
    if data.empty:
        raise ValueError("В CSV нет строк с данными.")

    measurements = data[features].apply(pd.to_numeric)
    predictions = model.predict(measurements)
    sample_ids = [f"{number:03d}" for number in range(1, len(data) + 1)]
    return pd.DataFrame({"sample_id": sample_ids, "predict": predictions})


def show_predictions(model):
    if model is None:
        st.info("Выполните модуль B, чтобы получить model.joblib.")
        return

    columns = ", ".join(model.feature_names_in_)
    st.caption(f"Колонки в CSV — {columns}. Разделитель — запятая.")
    st.caption("В результате sample_id показывает номер записи в загруженном CSV.")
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
