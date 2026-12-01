"""

Автоматические юнит-тесты для MLOps-пайплайна на датасете Daily Climate.

Содержит три группы тестов:
    1. Тесты валидации схемы (Pandera) — корректные и некорректные данные.
    2. Тесты качественного аудита (Great Expectations).
    3. Тесты на обнаружение статистического дрейфа данных (KS-тест
       Колмогорова-Смирнова): отсутствие дрейфа и обнаружение искусственного дрейфа.

Запуск:
    pytest -v
"""

from __future__ import annotations

import pandas as pd
import pytest
import pandera as pa
from scipy.stats import ks_2samp

from data_validation import (
    load_raw_data,
    clean_data,
    validate_data,
    validate_with_great_expectations,
)


# ---------------------------------------------------------------------------
# ФИКСТУРЫ: загружаем и подготавливаем данные один раз для всех тестов
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """Исходный сырой датасет с выбросами."""
    return load_raw_data()


@pytest.fixture(scope="module")
def cleaned_df(raw_df) -> pd.DataFrame:
    """Очищенный от физических выбросов датасет."""
    return clean_data(raw_df)


# ---------------------------------------------------------------------------
# 1. ТЕСТЫ ВАЛИДАЦИИ СХЕМЫ (PANDERA)
# ---------------------------------------------------------------------------
def test_valid_data_pandera(cleaned_df):
    """Очищенный датасет должен проходить валидацию Pandera."""
    validated_df = validate_data(cleaned_df)
    assert not validated_df.empty
    assert list(validated_df.columns) == [
        "date", "meantemp", "humidity", "wind_speed", "meanpressure",
    ]


def test_invalid_data_pandera_negative_humidity():
    """Отрицательная влажность должна вызывать SchemaError."""
    invalid_df = pd.DataFrame({
        "date": ["2017-01-02"],
        "meantemp": [25.0],
        "humidity": [-10.0],          # Отрицательная влажность!
        "wind_speed": [5.0],
        "meanpressure": [1010.0],
    })
    with pytest.raises(pa.errors.SchemaError):
        validate_data(invalid_df)


def test_invalid_data_pandera_pressure_out_of_range():
    """Давление вне физического диапазона должно вызывать SchemaError."""
    invalid_df = pd.DataFrame({
        "date": ["2017-01-02"],
        "meantemp": [25.0],
        "humidity": [60.0],
        "wind_speed": [5.0],
        "meanpressure": [5000.0],     # Нереалистичное атмосферное давление!
    })
    with pytest.raises(pa.errors.SchemaError):
        validate_data(invalid_df)


def test_invalid_data_pandera_extra_column(cleaned_df):
    """Лишняя колонка должна вызывать SchemaError (strict=True)."""
    df_with_extra = cleaned_df.copy()
    df_with_extra["unexpected_column"] = 42
    # Pandera может бросать как SchemaError (одиночная ошибка),
    # так и SchemaErrors (множественные ошибки) — ловим оба.
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        validate_data(df_with_extra)


# ---------------------------------------------------------------------------
# 2. ТЕСТЫ GREAT EXPECTATIONS
# ---------------------------------------------------------------------------
def test_great_expectations_checks(cleaned_df):
    """Все Expectations должны быть успешны для очищенного датасета."""
    assert validate_with_great_expectations(cleaned_df) is True


def test_great_expectations_fails_on_nulls():
    """Пропуски в числовой колонке должны приводить к неудаче Expectations."""
    df_with_nulls = pd.DataFrame({
        "date": ["2017-01-01", "2017-01-02"],
        "meantemp": [25.0, None],              # Пропуск!
        "humidity": [60.0, 65.0],
        "wind_speed": [5.0, 6.0],
        "meanpressure": [1010.0, 1012.0],
    })
    assert validate_with_great_expectations(df_with_nulls) is False


# ---------------------------------------------------------------------------
# 3. ТЕСТЫ НА ОБНАРУЖЕНИЕ ДРЕЙФА ДАННЫХ (KS-ТЕСТ)
# ---------------------------------------------------------------------------
# Порог p-value: если p < DRIFT_PVALUE_THRESHOLD — дрейф обнаружен.
DRIFT_PVALUE_THRESHOLD = 0.05


def test_data_drift_detection_no_drift(cleaned_df):
    """
    Случайное разбиение одного источника данных не должно показывать дрейф.

    Разбиваем очищенный датасет на две половины с фиксированным seed и
    проверяем, что распределения всех числовых признаков совпадают.
    """
    numeric_cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    reference = cleaned_df[numeric_cols].sample(
        frac=0.5, random_state=42
    )
    current = cleaned_df[numeric_cols].drop(reference.index)

    for col in numeric_cols:
        result = ks_2samp(reference[col], current[col])
        assert result.pvalue > 0.01, (
            f"Ложно обнаружен дрейф в колонке '{col}': p-value={result.pvalue:.4f}"
        )


def test_simulated_drift_failure_temperature(cleaned_df):
    """
    Искусственный дрейф: умножение meantemp на 3 должно обнаруживаться KS-тестом.

    Если модель обучалась на нормальных температурах (6..39 °C), а на инференсе
    приходит датасет с температурами в 3 раза выше (18..117 °C), распределение
    существенно смещается и p-value падает ниже порога.
    """
    numeric_cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    reference = cleaned_df[numeric_cols].sample(
        frac=0.5, random_state=42
    )
    current_drifted = cleaned_df[numeric_cols].drop(reference.index).copy()
    current_drifted["meantemp"] = current_drifted["meantemp"] * 3.0

    result = ks_2samp(reference["meantemp"], current_drifted["meantemp"])
    assert result.pvalue < DRIFT_PVALUE_THRESHOLD, (
        f"Дрейф meantemp не обнаружен: p-value={result.pvalue:.4f} "
        f"(порог {DRIFT_PVALUE_THRESHOLD})"
    )


def test_simulated_drift_failure_pressure(cleaned_df):
    """
    Искусственный дрейф: добавление 200 hPa к meanpressure должно
    обнаруживаться KS-тестом (имитация систематического смещения датчика).
    """
    numeric_cols = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    reference = cleaned_df[numeric_cols].sample(
        frac=0.5, random_state=42
    )
    current_drifted = cleaned_df[numeric_cols].drop(reference.index).copy()
    current_drifted["meanpressure"] = current_drifted["meanpressure"] + 200.0

    result = ks_2samp(reference["meanpressure"], current_drifted["meanpressure"])
    assert result.pvalue < DRIFT_PVALUE_THRESHOLD, (
        f"Дрейф meanpressure не обнаружен: p-value={result.pvalue:.4f}"
    )
