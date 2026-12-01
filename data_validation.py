"""

Модуль декларативной валидации и качественного аудита данных
для пайплайна MLOps на датасете Daily Climate (Дели, 2013–2017).

Содержит:
    1. Схему валидации Pandera (структура колонок, типы, диапазоны).
    2. Функцию очистки данных от физических выбросов.
    3. Функцию валидации DataFrame по схеме.
    4. Функцию аудита качества данных через Great Expectations.

Датасет: data.csv
Колонки:
    date          — дата наблюдения (строка ISO YYYY-MM-DD)
    meantemp      — среднесуточная температура, °C  (физически: -20 .. 60)
    humidity      — относительная влажность, %       (физически: 0 .. 100)
    wind_speed    — средняя скорость ветра, км/ч     (физически: 0 .. 200)
    meanpressure  — среднесуточное давление, hPa     (физически: 800 .. 1100)
"""

from __future__ import annotations

import pandas as pd
import pandera as pa
from pandera import Column, Check

try:
    import great_expectations as ge
    _GE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _GE_AVAILABLE = False


# ---------------------------------------------------------------------------
# 1. ДЕКЛАРАТИВНАЯ СХЕМА ВАЛИДАЦИИ PANDERA
# ---------------------------------------------------------------------------
# Описываем ожидаемую структуру DataFrame: имена колонок, типы данных и
# допустимые диапазоны значений, соответствующие физическому смыслу признаков.

climate_schema = pa.DataFrameSchema(
    {
        "date": Column(str, nullable=False),
        "meantemp": Column(
            float,
            checks=[
                Check.ge(-20.0),     # температура не ниже -20 °C
                Check.le(60.0),      # температура не выше  60 °C
            ],
            nullable=False,
        ),
        "humidity": Column(
            float,
            checks=[
                Check.ge(0.0),       # влажность не может быть отрицательной
                Check.le(100.0),     # влажность не может превышать 100 %
            ],
            nullable=False,
        ),
        "wind_speed": Column(
            float,
            checks=[
                Check.ge(0.0),       # скорость ветра неотрицательна
                Check.le(200.0),     # физический предел для ветра на земле
            ],
            nullable=False,
        ),
        "meanpressure": Column(
            float,
            checks=[
                Check.ge(800.0),     # атмосферное давление у поверхности
                Check.le(1100.0),    # верхняя граница физически возможного
            ],
            nullable=False,
        ),
    },
    strict=True,           # запрещаем лишние колонки
    coerce=False,          # не приводим типы автоматически
    add_missing_columns=False,
)


# ---------------------------------------------------------------------------
# 2. ФУНКЦИЯ ОЧИСТКИ ДАННЫХ ОТ ФИЗИЧЕСКИХ ВЫБРОСОВ
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляет строки с физически невозможными значениями признаков.

    В исходном датасете Daily Climate встречаются выбросы в колонке
    meanpressure (например, -3.04 hPa или 7679.33 hPa), возникающие из-за
    ошибок регистрации оборудования. Эти строки необходимо отбросить до
    передачи данных в ML-модель.
    """
    cleaned = df.copy()
    cleaned = cleaned[
        (cleaned["meanpressure"].between(800.0, 1100.0))
        & (cleaned["meantemp"].between(-20.0, 60.0))
        & (cleaned["humidity"].between(0.0, 100.0))
        & (cleaned["wind_speed"].between(0.0, 200.0))
    ]
    return cleaned.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. ФУНКЦИЯ ВАЛИДАЦИИ ДАННЫХ ПО СХЕМЕ PANDERA
# ---------------------------------------------------------------------------
def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Проверяет DataFrame по схеме climate_schema.

    Returns:
        pd.DataFrame — валидированный DataFrame (тот же объект, если прошёл).

    Raises:
        pandera.errors.SchemaError — при нарушении структуры, типов или
        диапазонов значений.
    """
    return climate_schema.validate(df)


# ---------------------------------------------------------------------------
# 4. АУДИТ КАЧЕСТВА ДАННЫХ С GREAT EXPECTATIONS
# ---------------------------------------------------------------------------
def validate_with_great_expectations(df: pd.DataFrame) -> bool:
    """
    Проверяет качественные правила (Expectations) с помощью Great Expectations.

    Правила:
        1. Колонка "date" существует.
        2. Колонка "meantemp" существует и не содержит пропусков.
        3. Колонка "humidity" существует и не содержит пропусков.
        4. Колонка "wind_speed" существует и не содержит пропусков.
        5. Колонка "meanpressure" существует и не содержит пропусков.
        6. Значения meantemp лежат в физически допустимом диапазоне [-20, 60].
        7. Значения humidity лежат в диапазоне [0, 100].
        8. Значения meanpressure лежат в диапазоне [800, 1100].

    Returns:
        bool — True, если все Expectations выполнены успешно.
    """
    if not _GE_AVAILABLE:
        raise RuntimeError(
            "Great Expectations не установлен. Выполните: pip install great_expectations"
        )

    ge_df = ge.from_pandas(df)

    # 1. Проверка существования всех ожидаемых колонок
    res_date = ge_df.expect_column_to_exist("date")
    res_temp = ge_df.expect_column_to_exist("meantemp")
    res_hum = ge_df.expect_column_to_exist("humidity")
    res_wind = ge_df.expect_column_to_exist("wind_speed")
    res_press = ge_df.expect_column_to_exist("meanpressure")

    # 2. Проверка отсутствия пропусков (Null-значений) в числовых колонках
    res_temp_not_null = ge_df.expect_column_values_to_not_be_null("meantemp")
    res_hum_not_null = ge_df.expect_column_values_to_not_be_null("humidity")
    res_wind_not_null = ge_df.expect_column_values_to_not_be_null("wind_speed")
    res_press_not_null = ge_df.expect_column_values_to_not_be_null("meanpressure")

    # 3. Проверка значений в физически допустимых интервалах
    res_temp_range = ge_df.expect_column_values_to_be_between(
        "meantemp", min_value=-20.0, max_value=60.0
    )
    res_hum_range = ge_df.expect_column_values_to_be_between(
        "humidity", min_value=0.0, max_value=100.0
    )
    res_wind_range = ge_df.expect_column_values_to_be_between(
        "wind_speed", min_value=0.0, max_value=200.0
    )
    res_press_range = ge_df.expect_column_values_to_be_between(
        "meanpressure", min_value=800.0, max_value=1100.0
    )

    # Все правила должны быть успешными
    checks = [
        res_date, res_temp, res_hum, res_wind, res_press,
        res_temp_not_null, res_hum_not_null, res_wind_not_null, res_press_not_null,
        res_temp_range, res_hum_range, res_wind_range, res_press_range,
    ]
    return all(c.success for c in checks)


# ---------------------------------------------------------------------------
# 5. УТИЛИТА ДЛЯ ТЕСТОВ: ЗАГРУЗКА ИСХОДНОГО ДАТАСЕТА
# ---------------------------------------------------------------------------
def load_raw_data(path: str = "data.csv") -> pd.DataFrame:
    """Загружает исходный датафрейм из CSV-файла."""
    return pd.read_csv(path)


if __name__ == "__main__":
    # Демонстрация работы модуля при запуске как скрипта
    raw = load_raw_data()
    print(f"Исходный датасет: {len(raw)} строк")
    print(f"Описательная статистика:\n{raw.describe().round(2)}\n")

    cleaned = clean_data(raw)
    print(f"После очистки: {len(cleaned)} строк "
          f"(удалено {len(raw) - len(cleaned)} строк с выбросами)")

    try:
        validated = validate_data(cleaned)
        print(f"Pandera: валидация пройдена ({len(validated)} строк)")
    except pa.errors.SchemaError as e:
        print(f"Pandera: валидация НЕ пройдена:\n{e}")

    if _GE_AVAILABLE:
        ge_ok = validate_with_great_expectations(cleaned)
        print(f"Great Expectations: все правила {'успешны' if ge_ok else 'нарушены'}")
