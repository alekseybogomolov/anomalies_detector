#!/usr/bin/env python3
"""
Скрипт для детекции аномалий в данных утилизации RAM.
Использует несколько методов: STL декомпозицию, Pelt change point detection,
изоляционный лес и кастомные детекторы.

Принимает CSV файл и создает anomalies.csv с результатами.
"""

import pandas as pd
import numpy as np
import ruptures as rpt
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import STL, seasonal_decompose
import joblib
import os
import argparse
from typing import Tuple, Dict, List
import warnings
import time
warnings.filterwarnings('ignore')


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Обрабатывает пропуски в данных аналогично методу из ноутбука.
    
    Args:
        df: DataFrame с колонкой ram_utils и timestamp
        
    Returns:
        Очищенный DataFrame
    """
    df_clean = df.copy()
    
    # Убеждаемся что timestamp в формате datetime
    if 'timestamp' in df_clean.columns:
        df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'])
        df_clean.set_index('timestamp', inplace=True)
    
    nan_indices = df_clean['ram_utils'][df_clean['ram_utils'].isna()].index
    
    if len(nan_indices) == 0:
        return df_clean
    
    # Группируем последовательные пропуски
    groups = []
    current_group = []
    
    for idx in nan_indices:
        if not current_group or idx == current_group[-1] + pd.Timedelta(minutes=1):
            current_group.append(idx)
        else:
            groups.append(current_group)
            current_group = [idx]
    if current_group:
        groups.append(current_group)
    
    # Заполняем пропуски
    for group in groups:
        group_len = len(group)
        
        if group_len == 1:
            # Единичный пропуск — среднее из соседних значений
            idx = group[0]
            idx_pos = df_clean.index.get_loc(idx)
            
            if 0 < idx_pos < len(df_clean) - 1:
                left = df_clean['ram_utils'].iloc[idx_pos - 1]
                right = df_clean['ram_utils'].iloc[idx_pos + 1]
                df_clean.at[idx, 'ram_utils'] = (left + right) / 2.0
        
        elif group_len > 1:
            # Множественные пропуски — интерполяция
            start_idx = group[0]
            end_idx = group[-1]
            
            start_pos = df_clean.index.get_loc(start_idx)
            end_pos = df_clean.index.get_loc(end_idx)
            
            if start_pos >= 3 and end_pos + 3 < len(df_clean):
                before = df_clean['ram_utils'].iloc[start_pos-3:start_pos]
                after = df_clean['ram_utils'].iloc[end_pos+1:end_pos+4]
                
                mean_before = before.mean()
                mean_after = after.mean()
                
                # Равномерная интерполяция
                interpolated = np.linspace(mean_before, mean_after, group_len)
                
                for idx, val in zip(group, interpolated):
                    df_clean.at[idx, 'ram_utils'] = val
    
    return df_clean


def detect_ram_anomalies(df_raw: pd.DataFrame, iso_model_path: str, stl_params_path: str, result_stl, changepoints: List[int] = None):
    """
    Детектирует аномалии в данных RAM используя различные методы.
    """
    df = df_raw.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    diff = df['ram_utils'].diff()
    
    # Спайки
    window_spike = 60
    df['rolling_mean'] = df['ram_utils'].rolling(window=window_spike, center=True).mean()
    df['rolling_std'] = df['ram_utils'].rolling(window=window_spike, center=True).std()
    condition_std = abs(df['ram_utils'] - df['rolling_mean']) > 3 * df['rolling_std']
    condition_diff = diff.abs() > 5.6
    df['spike_anomaly'] = condition_std | condition_diff

    # Плато
    window_flat = 60
    flatline_mask = (df['ram_utils'].rolling(window=window_flat).std() < 0.05) | (diff == 0)
    df['flatline'] = flatline_mask | flatline_mask.shift(-1, fill_value=False)
    
    # Индикатор сезонного сдвига
    signal_hourly = df['ram_utils'].resample('H').mean()
    seasonal_pattern = result_stl.seasonal.values[:24*7]
    hour_of_week = signal_hourly.index.dayofweek * 24 + signal_hourly.index.hour
    seasonal_component_for_signal = seasonal_pattern[hour_of_week % len(seasonal_pattern)]
    deseasonalized_signal = signal_hourly - seasonal_component_for_signal
    deseasonalized_signal.dropna(inplace=True)
    
    WINDOW_SIZE = 24
    N_STD = 3.0
    mean_current = deseasonalized_signal.rolling(window=WINDOW_SIZE).mean()
    mean_historical = deseasonalized_signal.rolling(window=WINDOW_SIZE).mean().shift(WINDOW_SIZE)
    std_historical = deseasonalized_signal.rolling(window=WINDOW_SIZE).std().shift(WINDOW_SIZE)
    epsilon = 1e-6
    z_score = (mean_current - mean_historical) / (std_historical + epsilon)
    hourly_level_shifts = z_score[z_score.abs() > N_STD]
    df['level_shift_anomaly'] = df.index.floor('H').isin(hourly_level_shifts.index)
   
    # Pelt change points как long level shifts
    df['long_level_shift'] = False
    if changepoints and len(changepoints) > 0:
        
        cp_hours = []
        signal_hourly = df['ram_utils'].resample('H').mean()
        print(f"\nPELT обнаружил {len(changepoints)} точек изменения:")
        for i, cp in enumerate(changepoints):
            hour_idx = cp  # changepoints уже в часовых индексах после агрегации
            if hour_idx < len(signal_hourly):
                cp_timestamp = signal_hourly.index[hour_idx] if hour_idx < len(signal_hourly.index) else signal_hourly.index[-1]
                cp_hours.append(cp_timestamp)
                print(f"  Точка {i+1}: {cp_timestamp} (индекс: {hour_idx})")
        
        # Маркируем интервалы между парами точек изменения
        # Первая точка = старт аномалии, вторая точка = конец аномалии
        for i in range(0, len(cp_hours) - 1, 2):
            if i + 1 < len(cp_hours):
                start_time = cp_hours[i]
                end_time = cp_hours[i + 1]
                print(f"  Аномальный интервал: {start_time} -> {end_time}")
                mask = (df.index >= start_time) & (df.index <= end_time)
                df.loc[mask, 'long_level_shift'] = True
    
    # Isolation Forest
    iso_forest = joblib.load(iso_model_path)
    predictions_iso = iso_forest.predict(df[['ram_utils']])
    df['anomaly_iso'] = predictions_iso == -1

    # STL декомпозиция
    stl_params = joblib.load(stl_params_path)
    threshold = stl_params['threshold']
    df_hourly = df['ram_utils'].resample('H').mean().dropna()
    if not df_hourly.empty:
        stl = STL(df_hourly, period=24*7, robust=True)
        result_stl = stl.fit()
        residuals = result_stl.resid
        hourly_anomalies = residuals[abs(residuals) > threshold]
        df['anomaly_stl'] = df.index.floor('H').isin(hourly_anomalies.index)
        print(f"STL нашел: {len(hourly_anomalies)} аномальных часов.")
    else:
        df['anomaly_stl'] = False
        print("STL не применялся: недостаточно данных для ресемплинга.")

    df['is_anomaly'] = (
        df['spike_anomaly'] |
        df['level_shift_anomaly'] |
        df['flatline'] |
        df['anomaly_iso'] |
        df['anomaly_stl'] |
        df['long_level_shift']
    )

    weights = {
        "spike_anomaly": 2, "flatline": 1,
        "level_shift_anomaly": 2,
        "anomaly_iso": 1, "anomaly_stl": 2,
        "long_level_shift": 2
    }
    df['severity'] = sum(df[col] * w for col, w in weights.items())
    
    stats = {
        "spikes": df['spike_anomaly'].sum(),
        "level_shifts": df['level_shift_anomaly'].sum(),
        "flatlines": df['flatline'].sum(),
        "isolation_forest": df['anomaly_iso'].sum(),
        "stl_decomposition": df['anomaly_stl'].sum(),
        "long_level_shift": df['long_level_shift'].sum(),
        "total_combined": df['is_anomaly'].sum(),
        "max_severity": df['severity'].max() if df['severity'].any() else 0
    }
    
    return df, stats


def detect_pelt_changepoints(signal: np.ndarray, penalty: float = 4) -> List[int]:
    """
    Детектирует точки изменения используя алгоритм Pelt.
    
    Args:
        signal: Временной ряд
        penalty: Штраф за добавление точки изменения
        
    Returns:
        Список индексов точек изменения
    """
    algo = rpt.Pelt(model='rbf').fit(signal)
    changepoints = algo.predict(pen=penalty)
    return changepoints[:-1]  # Убираем последнюю точку (конец ряда)


def apply_stl_pelt_processing(df_clean: pd.DataFrame) -> Tuple[np.ndarray, List[int], object]:
    """
    Применяет STL декомпозицию и Pelt change point detection как во вложении.
    
    """
    # Обработка сигнала как во вложении
    signal = df_clean['ram_utils'].values
    signal = signal.reshape(-1, 60).mean(axis=1)  
    time_index = pd.date_range(start='2024-04-01', periods=len(signal), freq='H')
    signal_series = pd.Series(signal, index=time_index)
    
    # STL декомпозиция
    decomposition = seasonal_decompose(signal_series, model='additive', period=24*7)
    deseasonalized_signal = (decomposition.observed - decomposition.seasonal).dropna()
    time_index = deseasonalized_signal.index
    signal_values = deseasonalized_signal.values
    
    # Pelt change point detection
    changepoints = detect_pelt_changepoints(signal_values, penalty=4)
    
    return signal_values, changepoints, decomposition


def extract_anomaly_segments(df: pd.DataFrame) -> List[Dict]:
    """
    Извлекает сегменты аномалий из DataFrame.
    
    Args:
        df: DataFrame с детектированными аномалиями
        
    Returns:
        Список словарей с сегментами аномалий
    """
    anomaly_segments = []
    
    # Группируем последовательные аномалии
    anomaly_mask = df['is_anomaly']
    
    if not anomaly_mask.any():
        return anomaly_segments
    
    # Находим группы последовательных аномалий
    anomaly_changes = anomaly_mask != anomaly_mask.shift()
    groups = anomaly_changes.cumsum()
    
    for group_id in groups[anomaly_mask].unique():
        group_data = df[groups == group_id]
        
        if group_data['is_anomaly'].any():
            start_ts = group_data.index.min()
            end_ts = group_data.index.max()
            severity = group_data['severity'].max()
            
            # Определяем тип аномалии по наиболее значимому индикатору
            anomaly_type = "unknown"
            max_weight = 0
            
            if group_data['spike_anomaly'].any() and 2 > max_weight:
                anomaly_type = "spike"
                max_weight = 2
            if group_data['level_shift_anomaly'].any() and 2 > max_weight:
                anomaly_type = "level_shift"
                max_weight = 2
            if group_data['anomaly_stl'].any() and 2 > max_weight:
                anomaly_type = "stl_anomaly"
                max_weight = 2
            if group_data['long_level_shift'].any() and 2 > max_weight:
                anomaly_type = "long_level_shift"
                max_weight = 2
            if group_data['flatline'].any() and 1 > max_weight:
                anomaly_type = "flatline"
                max_weight = 1
            if group_data['anomaly_iso'].any() and 1 > max_weight:
                anomaly_type = "isolation_forest"
                max_weight = 1
            
            anomaly_segments.append({
                'start_ts': start_ts,
                'end_ts': end_ts,
                'severity': severity,
                'type': anomaly_type
            })
    
    return anomaly_segments


def segments_from_mask(df: pd.DataFrame, mask_col: str, type_name: str, weight: int) -> List[Dict]:
    """
    Формирует список сегментов по одному индикатору, сохраняя даже пересекающиеся интервалы
    между разными типами. Сегментация выполняется только по непрерывным True-блокам mask_col.

    Args:
        df: DataFrame с индексом DatetimeIndex и бинарной колонкой mask_col
        mask_col: имя колонки-бинарной маски (True/False)
        type_name: название типа аномалии для вывода
        weight: вес/severity для данного типа

    Returns:
        Список словарей сегментов: start_ts, end_ts, severity, type
    """
    segments: List[Dict] = []
    mask = df[mask_col].fillna(False)
    if not mask.any():
        return segments

    # Границы непрерывных участков True внутри данного индикатора
    change_ids = (mask != mask.shift()).cumsum()
    for group_id in change_ids[mask].unique():
        group_df = df[change_ids == group_id]
        segments.append({
            'start_ts': group_df.index.min(),
            'end_ts': group_df.index.max(),
            'severity': int(weight),
            'type': type_name,
        })

    return segments

def main():
    start_time = time.perf_counter()
    parser = argparse.ArgumentParser(description='Детекция аномалий в данных RAM')
    parser.add_argument('input_csv', help='Путь к входному CSV файлу')
    parser.add_argument('--iso_model', default='models/isolation_forest.joblib', 
                       help='Путь к обученной модели Isolation Forest')
    parser.add_argument('--stl_params', default='models/stl_params.joblib',
                       help='Путь к параметрам STL')
    parser.add_argument('--output', default='anomalies.csv',
                       help='Путь к выходному файлу')
    
    args = parser.parse_args()
    
    # Загружаем данные
    print(f"Загружаем данные из {args.input_csv}")
    df = pd.read_csv(args.input_csv)
    
    # Предобработка данных (удаление пропусков)
    print("Предобработка данных...")
    df_clean = preprocess_data(df)
    print(f"Обработано {len(df) - df_clean['ram_utils'].isna().sum()} из {len(df)} записей")
    
    # Применяем STL+Pelt обработку
    print("Применяем STL декомпозицию и Pelt change point detection...")
    signal_values, changepoints, stl_result = apply_stl_pelt_processing(df_clean)
    print(f"Найдено {len(changepoints)} точек изменения")
    
    # Проверяем наличие файлов моделей
    if not os.path.exists(args.iso_model):
        print(f"Создаем модель Isolation Forest...")
        iso_forest = IsolationForest(n_estimators=200, contamination=0.002, random_state=29)
        iso_forest.fit(df_clean[['ram_utils']].dropna())
        joblib.dump(iso_forest, args.iso_model)
    
    if not os.path.exists(args.stl_params):
        print("Создаем параметры STL...")
        # Вычисляем threshold для STL на основе данных
        df_hourly = df_clean['ram_utils'].resample('H').mean().dropna()
        if not df_hourly.empty:
            stl = STL(df_hourly, period=24*7, robust=True)
            result_stl = stl.fit()
            residuals = result_stl.resid
            threshold = np.std(residuals) * 3
      
        
        stl_params = {'threshold': threshold}
        joblib.dump(stl_params, args.stl_params)
    
    # Детектируем аномалии
    print("Детектируем аномалии...")
    df_anomalies, stats = detect_ram_anomalies(
        df_clean, args.iso_model, args.stl_params, stl_result, changepoints
    )
    
    # Выводим статистику
    print("\nСтатистика аномалий:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Извлекаем сегменты по КАЖДОМУ индикатору отдельно (сохраняем пересечения типов)
    per_type_segments: List[Dict] = []
    weights = {
        "spike_anomaly": 2, "flatline": 1,
        "level_shift_anomaly": 2,
        "anomaly_iso": 1, "anomaly_stl": 2,
        "long_level_shift": 2
    }

    per_type_segments += segments_from_mask(df_anomalies, 'spike_anomaly', 'spike', weights['spike_anomaly'])
    per_type_segments += segments_from_mask(df_anomalies, 'level_shift_anomaly', 'level_shift', weights['level_shift_anomaly'])
    per_type_segments += segments_from_mask(df_anomalies, 'flatline', 'flatline', weights['flatline'])
    per_type_segments += segments_from_mask(df_anomalies, 'anomaly_iso', 'isolation_forest', weights['anomaly_iso'])
    per_type_segments += segments_from_mask(df_anomalies, 'anomaly_stl', 'stl_anomaly', weights['anomaly_stl'])
    per_type_segments += segments_from_mask(df_anomalies, 'long_level_shift', 'long_level_shift', weights['long_level_shift'])

    # Создаем результирующий DataFrame из всех типов (включая пересечения)
    if per_type_segments:
        result_df = pd.DataFrame(per_type_segments)
        result_df = result_df.sort_values(['start_ts', 'end_ts', 'type']).reset_index(drop=True)
        result_df['start_ts'] = result_df['start_ts'].dt.strftime('%Y-%m-%d %H:%M:%S')
        result_df['end_ts'] = result_df['end_ts'].dt.strftime('%Y-%m-%d %H:%M:%S')
    else:
        result_df = pd.DataFrame(columns=['start_ts', 'end_ts', 'severity', 'type'])
    
    # Сохраняем результат
    result_df.to_csv(args.output, index=False)
    print(f"\nРезультаты сохранены в {args.output}")
    print(f"Найдено {len(result_df)} сегментов аномалий")
    elapsed = time.perf_counter() - start_time
    print(f"\nВремя выполнения скрипта: {elapsed:.3f} сек")


if __name__ == "__main__":
    main()
