import html
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Конфигурация страницы
st.set_page_config(
    page_title="CSV Анализатор",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# CSS-стили
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1f77b4; margin-bottom: 0.2rem; }
    .sub-header  { font-size: 1.1rem; color: #666; margin-bottom: 1.5rem; }
    .stat-card   { background: #f0f4f8; border-radius: 10px; padding: 1rem 1.5rem;
                   margin-bottom: 0.5rem; border-left: 4px solid #1f77b4; }
    .stat-value  { font-size: 1.6rem; font-weight: 700; color: #1f77b4; }
    .stat-label  { font-size: 0.85rem; color: #888; text-transform: uppercase; letter-spacing: 0.05em; }
    .section-title { font-size: 1.3rem; font-weight: 600; color: #333;
                     border-bottom: 2px solid #1f77b4; padding-bottom: 0.3rem;
                     margin-top: 1.5rem; margin-bottom: 1rem; }
    .info-box    { background: #e8f4fd; border-radius: 8px; padding: 0.8rem 1.2rem;
                   color: #1565c0; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ

# Определяет разделитель по первым строкам файла.
def _detect_separator(sample: str) -> str:
    candidates = ["\t", ";", ",", "|"]
    lines = [ln for ln in sample.splitlines()[:10] if ln.strip()]
    if not lines:
        return ","

    best_sep, best_score = ",", -1
    for sep in candidates:
        counts = [line.count(sep) for line in lines]
        median_count = sorted(counts)[len(counts) // 2]
        if median_count == 0:
            continue
        uniformity = sum(1 for c in counts if c == median_count) / len(counts)
        score = median_count * uniformity
        if score > best_score:
            best_score = score
            best_sep   = sep
    return best_sep


# Раскодирует HTML-entities (&quot; → ", &amp; → & и т.д.) в строковых столбцах - файлы с hubofdata часто содержат &quot; вместо кавычек
def _decode_html_entities(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            try:
                df[col] = df[col].apply(lambda v: html.unescape(v) if isinstance(v, str) else v)
            except Exception:
                pass
    return df


# Убирает лишние пробелы из названий столбцов
def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    return df


# Автоматически распознаёт столбцы с датами
def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    date_keywords = ["date", "time", "дата", "время", "timestamp", "dt", "год", "year", "month"]
    for col in df.columns:
        col_lower = col.lower()
        has_date_keyword = any(kw in col_lower for kw in date_keywords)
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            threshold = 0.5 if has_date_keyword else 0.85
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() >= threshold:
                    df[col] = parsed
            except Exception:
                pass
    return df


# Загружает CSV из байтов:
@st.cache_data(show_spinner="Загружаем и обрабатываем файл…")
def load_csv(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """
    1. Определяет разделитель через _detect_separator
    2. Перебирает кодировки
    3. Раскодирует HTML-entities
    4. Парсит даты.
    Результат кешируется по (file_bytes, filename)
    """
    encodings = ["utf-8", "utf-8-sig", "cp1251", "latin-1"]

    # Читаем первые 4 КБ для определения разделителя
    detected_sep = None
    for enc in encodings:
        try:
            sample = file_bytes[:4096].decode(enc, errors="replace")
            detected_sep = _detect_separator(sample)
            break
        except Exception:
            continue

    # Сначала пробуем определённый разделитель, затем остальные как fallback
    primary_sep   = [detected_sep] if detected_sep else []
    fallback_seps = [s for s in ["\t", ";", ",", "|"] if s != detected_sep]
    separators    = primary_sep + fallback_seps

    last_error = None
    for enc in encodings:
        for sep in separators:
            try:
                df = pd.read_csv(
                    io.BytesIO(file_bytes),
                    encoding=enc,
                    sep=sep,
                    engine="python",
                    on_bad_lines="warn",
                )
                # Успех: хотя бы 2 столбца и хотя бы 1 строка данных
                if df.shape[0] > 0 and df.shape[1] >= 2:
                    df = _decode_html_entities(df)
                    df = _parse_dates(df)
                    df = _clean_column_names(df)
                    return df
            except Exception as e:
                last_error = e
                continue

    # Последний шанс: принимаем даже 1 столбец
    for enc in encodings:
        for sep in separators:
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, sep=sep,
                                 engine="python", on_bad_lines="warn")
                if df.shape[0] > 0:
                    df = _decode_html_entities(df)
                    df = _parse_dates(df)
                    df = _clean_column_names(df)
                    return df
            except Exception as e:
                last_error = e

    raise ValueError(f"Не удалось прочитать файл '{filename}'. Ошибка: {last_error}")


# Вычисляет статистику числового столбца. Результат кешируется
@st.cache_data(show_spinner=False)
def compute_statistics(series: pd.Series) -> dict:
    clean = series.dropna()
    return {
        "Среднее":         round(float(clean.mean()),   4),
        "Медиана":         round(float(clean.median()), 4),
        "Стд. отклонение": round(float(clean.std()),    4),
        "Минимум":         round(float(clean.min()),    4),
        "Максимум":        round(float(clean.max()),    4),
        "Кол-во значений": int(clean.count()),
        "Пропуски":        int(series.isna().sum()),
    }


# Разбивает столбцы по типу: числовые, даты, категориальные
def get_column_types(df: pd.DataFrame) -> dict:
    numeric_cols     = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols    = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number, "datetime", "datetimetz"]).columns.tolist()
    return {"numeric": numeric_cols, "datetime": datetime_cols, "categorical": categorical_cols}


# Конвертирует Plotly-фигуру в PNG для скачивания
def fig_to_bytes(fig: go.Figure) -> bytes:
    return fig.to_image(format="png", width=1200, height=700, scale=2)



# ИНИЦИАЛИЗАЦИЯ СОСТОЯНИЯ СЕАНСА
for _key, _val in [("df", None), ("filename", None), ("last_fig", None)]:
    if _key not in st.session_state:
        st.session_state[_key] = _val


# ЗАГОЛОВОК
st.markdown('<div class="main-header">📊 CSV Анализатор</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Загрузите CSV-файл для интерактивного анализа данных</div>',
            unsafe_allow_html=True)

# БОКОВАЯ ПАНЕЛЬ
with st.sidebar:
    st.header("⚙️ Настройки")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Загрузить CSV-файл",
        type=["csv", "tsv", "txt"],
        help="Поддерживаются разделители: , ; Tab |  Кодировки: UTF-8, CP1251, Latin-1",
    )

    # если файл удалён, то сбрасываем всё состояние и перерисовываем
    if uploaded_file is None:
        if st.session_state["df"] is not None:
            st.session_state["df"]       = None
            st.session_state["filename"] = None
            st.session_state["last_fig"] = None
            load_csv.clear()
            st.rerun()
    else:
        # Новый файл — сбрасываем предыдущий
        if st.session_state["filename"] != uploaded_file.name:
            st.session_state["filename"] = uploaded_file.name
            st.session_state["df"]       = None
            st.session_state["last_fig"] = None
            load_csv.clear()

        try:
            df_loaded = load_csv(uploaded_file.getvalue(), uploaded_file.name)
            st.session_state["df"] = df_loaded
            st.success(f"✅ **{uploaded_file.name}**")
            st.caption(f"Строк: {df_loaded.shape[0]:,} | Столбцов: {df_loaded.shape[1]}")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Неожиданная ошибка: {e}")

    st.markdown("---")
    st.markdown("**Поддерживаемые форматы:**")
    st.caption("• CSV (запятая, точка с запятой)")
    st.caption("• TSV (Tab-разделённый)")
    st.caption("• HTML-entities (&quot; и др.) раскодируются")


# ОСНОВНАЯ ЧАСТЬ
df: pd.DataFrame | None = st.session_state.get("df")

if df is None:
    st.markdown(
        '<div class="info-box">👆 Загрузите CSV-файл через боковую панель, чтобы начать анализ.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

col_types        = get_column_types(df)
numeric_cols     = col_types["numeric"]
datetime_cols    = col_types["datetime"]
categorical_cols = col_types["categorical"]
all_cols         = df.columns.tolist()


# ВКЛАДКИ
tab_data, tab_stats, tab_charts, tab_dist = st.tabs([
    "📋 Данные", "📈 Статистика", "📉 Графики", "🔍 Распределение",
])


# ВКЛАДКА 1: Данные

with tab_data:
    st.markdown('<div class="section-title">Содержимое файла</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Строк",             f"{df.shape[0]:,}")
    c2.metric("Столбцов",          df.shape[1])
    c3.metric("Числовых",          len(numeric_cols))
    c4.metric("Столбцов с датами", len(datetime_cols))
    st.markdown("---")

    selected_cols = st.multiselect(
        "Выберите столбцы для отображения (по умолчанию — все)",
        options=all_cols, default=all_cols, key="table_cols",
    )
    if not selected_cols:
        st.warning("Выберите хотя бы один столбец.")
    else:
        st.dataframe(df[selected_cols], use_container_width=True, height=420)

    with st.expander("📌 Типы данных столбцов"):
        dtype_df = pd.DataFrame({
            "Столбец":           df.dtypes.index,
            "Тип данных":        df.dtypes.values.astype(str),
            "Непустых значений": df.count().values,
            "Пропусков (%)":     (df.isna().mean() * 100).round(1).values,
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)



# ВКЛАДКА 2: Статистика

with tab_stats:
    st.markdown('<div class="section-title">Статистический анализ</div>', unsafe_allow_html=True)

    if not numeric_cols:
        st.warning("В загруженном файле не найдено числовых столбцов.")
    else:
        stat_col = st.selectbox("Выберите числовой столбец", options=numeric_cols, key="stat_col")

        if stat_col:
            stats = compute_statistics(df[stat_col])

            c1, c2, c3 = st.columns(3)
            for col_ui, label, key in [
                (c1, "Среднее",         "Среднее"),
                (c2, "Медиана",         "Медиана"),
                (c3, "Стд. отклонение", "Стд. отклонение"),
            ]:
                with col_ui:
                    st.markdown(
                        f'<div class="stat-card">'
                        f'<div class="stat-label">{label}</div>'
                        f'<div class="stat-value">{stats[key]:,}</div>'
                        f'</div>', unsafe_allow_html=True,
                    )

            c4, c5, c6 = st.columns(3)
            for col_ui, label, key in [
                (c4, "Минимум",  "Минимум"),
                (c5, "Максимум", "Максимум"),
                (c6, "Пропуски", "Пропуски"),
            ]:
                with col_ui:
                    st.markdown(
                        f'<div class="stat-card">'
                        f'<div class="stat-label">{label}</div>'
                        f'<div class="stat-value">{stats[key]:,}</div>'
                        f'</div>', unsafe_allow_html=True,
                    )

        st.markdown("---")
        st.markdown('<div class="section-title">Сводная статистика (все числовые)</div>',
                    unsafe_allow_html=True)
        summary = df[numeric_cols].describe().round(4).T.reset_index()
        summary.rename(columns={"index": "Столбец"}, inplace=True)
        st.dataframe(summary, use_container_width=True, hide_index=True)

    if categorical_cols:
        st.markdown("---")
        st.markdown('<div class="section-title">Анализ категориального столбца</div>',
                    unsafe_allow_html=True)
        cat_col = st.selectbox("Выберите текстовый столбец", options=categorical_cols, key="cat_col")
        if cat_col:
            vc = df[cat_col].value_counts().reset_index()
            vc.columns = [cat_col, "Количество"]
            vc["Доля (%)"] = (vc["Количество"] / len(df) * 100).round(2)
            col_l, col_r = st.columns([1, 2])
            with col_l:
                st.dataframe(vc.head(20), use_container_width=True, hide_index=True)
                st.caption(f"Уникальных значений: {df[cat_col].nunique()}")
            with col_r:
                fig_cat = px.bar(vc.head(15), x=cat_col, y="Количество",
                                 title=f"Топ-15: {cat_col}", color="Количество",
                                 color_continuous_scale="Blues")
                fig_cat.update_layout(showlegend=False)
                st.plotly_chart(fig_cat, use_container_width=True)



# ВКЛАДКА 3: Графики

with tab_charts:
    st.markdown('<div class="section-title">Построение графика</div>', unsafe_allow_html=True)

    if not numeric_cols:
        st.warning("Для построения графика необходим хотя бы один числовой столбец (ось Y).")
    else:
        col_left, col_right = st.columns([1, 3])

        with col_left:
            chart_type = st.radio(
                "Тип графика",
                options=["Линейный", "Диаграмма рассеяния"],
                key="chart_type",
            )

            # Ось X: любой столбец (числа, даты, категории)
            x_col = st.selectbox("Ось X", options=all_cols, key="x_col")

            # ось Y — строго только числовые столбцы
            y_cols = st.multiselect(
                "Ось Y (только числовые)",
                options=numeric_cols,
                default=[numeric_cols[0]] if numeric_cols else [],
                key="y_cols",
            )

            color_col = st.selectbox(
                "Раскраска по столбцу (опционально)",
                options=["—"] + categorical_cols,
                key="color_col",
            )
            color_col = None if color_col == "—" else color_col

            build_btn = st.button("🔨 Построить график", type="primary", use_container_width=True)

        with col_right:
            if build_btn:
                if not y_cols:
                    st.warning("Выберите хотя бы один числовой столбец для оси Y.")
                else:
                    try:
                        # Собираем нужные столбцы, убираем NaN по X
                        plot_cols = list({x_col} | set(y_cols) | ({color_col} if color_col else set()))
                        plot_df   = df[plot_cols].dropna(subset=[x_col])

                        is_x_date    = pd.api.types.is_datetime64_any_dtype(df[x_col])
                        is_x_numeric = pd.api.types.is_numeric_dtype(df[x_col])
                        is_x_string  = (
                            pd.api.types.is_string_dtype(df[x_col])
                            or df[x_col].dtype == object
                        )

                        # Для линейного сортируем по числовому/датовому X
                        if chart_type == "Линейный" and (is_x_date or is_x_numeric):
                            plot_df = plot_df.sort_values(by=x_col)

                        use_trendline = is_x_numeric and chart_type == "Диаграмма рассеяния"

                        def _melt(d: pd.DataFrame) -> pd.DataFrame:
                            """Переводим несколько Y в длинный формат для plotly."""
                            id_cols = [x_col] + ([color_col] if color_col else [])
                            return d.melt(id_vars=id_cols, value_vars=y_cols,
                                          var_name="Показатель", value_name="Значение")

                        if chart_type == "Линейный":
                            if len(y_cols) == 1:
                                fig = px.line(plot_df, x=x_col, y=y_cols[0], color=color_col,
                                              title=f"Линейный: {y_cols[0]} от {x_col}",
                                              labels={x_col: x_col, y_cols[0]: y_cols[0]},
                                              markers=True)
                            else:
                                fig = px.line(_melt(plot_df), x=x_col, y="Значение",
                                              color="Показатель",
                                              title=f"Линейный: {', '.join(y_cols)} от {x_col}",
                                              markers=True)
                        else:
                            if len(y_cols) == 1:
                                fig = px.scatter(
                                    plot_df, x=x_col, y=y_cols[0], color=color_col,
                                    title=f"Рассеяние: {y_cols[0]} от {x_col}",
                                    labels={x_col: x_col, y_cols[0]: y_cols[0]},
                                    opacity=0.7,
                                    trendline="ols" if use_trendline else None,
                                )
                            else:
                                fig = px.scatter(
                                    _melt(plot_df), x=x_col, y="Значение",
                                    color="Показатель",
                                    title=f"Рассеяние: {', '.join(y_cols)} от {x_col}",
                                    opacity=0.7,
                                    trendline="ols" if use_trendline else None,
                                )

                        fig.update_layout(
                            xaxis_title=x_col,
                            yaxis_title=", ".join(y_cols),
                            hovermode="x unified" if chart_type == "Линейный" else "closest",
                            legend_title_text="",
                            height=500,
                        )
                        if is_x_date:
                            fig.update_xaxes(tickformat="%Y-%m-%d", tickangle=30)
                        # Поворачиваем подписи если категорий много
                        if is_x_string and df[x_col].nunique() > 10:
                            fig.update_xaxes(tickangle=45)

                        st.session_state["last_fig"] = fig
                        st.plotly_chart(fig, use_container_width=True)

                    except Exception as e:
                        st.error(f"Ошибка при построении графика: {e}")

            elif st.session_state.get("last_fig") is not None:
                st.plotly_chart(st.session_state["last_fig"], use_container_width=True)
            else:
                st.markdown(
                    '<div class="info-box">Выберите столбцы и нажмите «Построить график».</div>',
                    unsafe_allow_html=True,
                )

        # Кнопка скачивания
        if st.session_state.get("last_fig") is not None:
            st.markdown("---")
            try:
                png_bytes = fig_to_bytes(st.session_state["last_fig"])
                st.download_button("⬇️ Скачать график (PNG)", data=png_bytes,
                                   file_name="chart.png", mime="image/png")
            except Exception:
                st.caption("Для скачивания установите kaleido: `pip install kaleido`")


# ВКЛАДКА 4: Распределение

with tab_dist:
    st.markdown('<div class="section-title">График распределения</div>', unsafe_allow_html=True)

    if not numeric_cols:
        st.warning("Нет числовых столбцов для анализа распределения.")
    else:
        dist_col = st.selectbox("Выберите столбец", options=numeric_cols, key="dist_col")
        dist_type = st.radio(
            "Тип графика",
            options=["Гистограмма", "Кривая плотности (KDE)", "Box plot)"],
            horizontal=True, key="dist_type",
        )

        if dist_col:
            if dist_type == "Гистограмма":
                bins = st.slider("Детализация гистограммы (bins)", 5, 100, 30, key="hist_bins")
                fig_dist = px.histogram(df, x=dist_col, nbins=bins,
                                        title=f"Гистограмма: {dist_col}",
                                        color_discrete_sequence=["#1f77b4"], marginal="rug")
                fig_dist.update_layout(xaxis_title=dist_col, yaxis_title="Частота")

            elif dist_type == "Кривая плотности (KDE)":
                fig_dist = px.histogram(df, x=dist_col, histnorm="probability density",
                                        title=f"Кривая плотности: {dist_col}",
                                        color_discrete_sequence=["#1f77b4"], marginal="violin")
                fig_dist.update_layout(xaxis_title=dist_col, yaxis_title="Плотность")

            else:
                fig_dist = px.box(df, y=dist_col, title=f"Box plot: {dist_col}",
                                  points="outliers", color_discrete_sequence=["#1f77b4"])
                fig_dist.update_layout(yaxis_title=dist_col)

            st.plotly_chart(fig_dist, use_container_width=True)

    # Корреляция строится по нажатию кнопки
    st.markdown("---")
    st.markdown('<div class="section-title">Корреляционная матрица</div>', unsafe_allow_html=True)

    if len(numeric_cols) < 2:
        st.info("Для корреляционной матрицы нужно минимум 2 числовых столбца.")
    else:
        corr_cols = st.multiselect(
            "Выберите столбцы для корреляции",
            options=numeric_cols,
            default=[],
            key="corr_cols",
        )

        if st.button("📊 Построить корреляционную матрицу", key="btn_corr"):
            if len(corr_cols) < 2:
                st.warning("Выберите хотя бы 2 столбца.")
            else:
                corr_matrix = df[corr_cols].corr()
                fig_corr = px.imshow(
                    corr_matrix,
                    title="Тепловая карта корреляций (Пирсон)",
                    color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, text_auto=".2f", aspect="auto",
                )
                fig_corr.update_layout(height=500)
                st.plotly_chart(fig_corr, use_container_width=True)
        else:
            if len(corr_cols) == 0:
                st.markdown(
                    '<div class="info-box">Выберите столбцы и нажмите кнопку для построения.</div>',
                    unsafe_allow_html=True,
                )

    # Scatter matrix строится по нажатию кнопки
    st.markdown("---")
    st.markdown('<div class="section-title">Матрица диаграмм рассеяния</div>', unsafe_allow_html=True)

    if len(numeric_cols) < 2:
        st.info("Нужно минимум 2 числовых столбца.")
    else:
        scatter_cols = st.multiselect(
            "Выберите 2–5 числовых столбцов",
            options=numeric_cols,
            default=[],
            key="scatter_matrix_cols",
        )
        color_scatter = st.selectbox(
                    "Раскраска (опционально)",
                    options=["—"] + categorical_cols,
                    key="scatter_matrix_color",
                )
        if st.button("📊 Построить матрицу рассеяния", key="btn_splom"):
            if not (2 <= len(scatter_cols) <= 5):
                st.warning("Выберите от 2 до 5 столбцов.")
            else:
                
                color_scatter = None if color_scatter == "—" else color_scatter
                fig_splom = px.scatter_matrix(
                    df, dimensions=scatter_cols, color=color_scatter,
                    title="Матрица диаграмм рассеяния", opacity=0.5,
                )
                fig_splom.update_traces(diagonal_visible=False)
                fig_splom.update_layout(height=600)
                st.plotly_chart(fig_splom, use_container_width=True)
        else:
            if len(scatter_cols) == 0:
                st.markdown(
                    '<div class="info-box">Выберите столбцы и нажмите кнопку для построения.</div>',
                    unsafe_allow_html=True,
                )