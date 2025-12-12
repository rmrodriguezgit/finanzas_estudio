"""
backend/candle_patterns.py - Patrones avanzados de velas japonesas
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional


class CandlePatternDetector:
    """
    Detector avanzado de patrones de velas japonesas.
    """
    
    def __init__(self, df: pd.DataFrame):
        """
        Inicializar con datos OHLC.
        
        Args:
            df: DataFrame con ['Open', 'High', 'Low', 'Close']
        """
        self.df = df.copy()
        self.patterns = []
    
    def detect_all_patterns(self) -> List[Dict]:
        """
        Detectar todos los patrones de velas.
        
        Returns:
            Lista de patrones detectados
        """
        patterns = []
        
        # Requerir suficientes datos
        if len(self.df) < 3:
            return patterns
        
        for i in range(2, len(self.df)):
            patterns.extend(self._detect_single_candle_patterns(i))
            patterns.extend(self._detect_double_candle_patterns(i))
            patterns.extend(self._detect_triple_candle_patterns(i))
        
        # Filtrar duplicados y ordenar por fecha
        unique_patterns = {}
        for pattern in patterns:
            key = f"{pattern['date']}_{pattern['pattern']}"
            if key not in unique_patterns:
                unique_patterns[key] = pattern
        
        return sorted(unique_patterns.values(), key=lambda x: x['date'])
    
    def _detect_single_candle_patterns(self, index: int) -> List[Dict]:
        """Detectar patrones de vela simple."""
        patterns = []
        candle = self._get_candle_data(index)
        
        # Doji
        if self._is_doji(candle):
            patterns.append(self._create_pattern_record(index, 'DOJI', 'Indecisión'))
        
        # Hammer
        if self._is_hammer(candle):
            patterns.append(self._create_pattern_record(index, 'HAMMER', 'Reversión alcista'))
        
        # Hanging Man (Martillo en tendencia alcista)
        if self._is_hanging_man(candle):
            patterns.append(self._create_pattern_record(index, 'HANGING_MAN', 'Posible reversión bajista'))
        
        # Shooting Star
        if self._is_shooting_star(candle):
            patterns.append(self._create_pattern_record(index, 'SHOOTING_STAR', 'Reversión bajista'))
        
        # Inverted Hammer
        if self._is_inverted_hammer(candle):
            patterns.append(self._create_pattern_record(index, 'INVERTED_HAMMER', 'Posible reversión alcista'))
        
        # Spinning Top
        if self._is_spinning_top(candle):
            patterns.append(self._create_pattern_record(index, 'SPINNING_TOP', 'Indecisión'))
        
        # Marubozu (sin sombras)
        if self._is_marubozu(candle):
            pattern_type = 'MARUBOZU_BULLISH' if candle['is_bullish'] else 'MARUBOZU_BEARISH'
            patterns.append(self._create_pattern_record(index, pattern_type, 'Fuerte impulso'))
        
        return patterns
    
    def _detect_double_candle_patterns(self, index: int) -> List[Dict]:
        """Detectar patrones de dos velas."""
        patterns = []
        
        if index < 1:
            return patterns
        
        curr_candle = self._get_candle_data(index)
        prev_candle = self._get_candle_data(index - 1)
        
        # Bullish Engulfing
        if self._is_bullish_engulfing(prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'BULLISH_ENGULFING', 'Fuerte reversión alcista'))
        
        # Bearish Engulfing
        if self._is_bearish_engulfing(prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'BEARISH_ENGULFING', 'Fuerte reversión bajista'))
        
        # Tweezer Bottom
        if self._is_tweezer_bottom(prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'TWEEZER_BOTTOM', 'Soporte y posible reversión'))
        
        # Tweezer Top
        if self._is_tweezer_top(prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'TWEEZER_TOP', 'Resistencia y posible reversión'))
        
        # Piercing Line
        if self._is_piercing_line(prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'PIERCING_LINE', 'Reversión alcista'))
        
        # Dark Cloud Cover
        if self._is_dark_cloud_cover(prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'DARK_CLOUD_COVER', 'Reversión bajista'))
        
        return patterns
    
    def _detect_triple_candle_patterns(self, index: int) -> List[Dict]:
        """Detectar patrones de tres velas."""
        patterns = []
        
        if index < 2:
            return patterns
        
        curr_candle = self._get_candle_data(index)
        prev_candle = self._get_candle_data(index - 1)
        prev_prev_candle = self._get_candle_data(index - 2)
        
        # Morning Star
        if self._is_morning_star(prev_prev_candle, prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'MORNING_STAR', 'Fuerte reversión alcista'))
        
        # Evening Star
        if self._is_evening_star(prev_prev_candle, prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'EVENING_STAR', 'Fuerte reversión bajista'))
        
        # Three White Soldiers
        if self._is_three_white_soldiers(prev_prev_candle, prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'THREE_WHITE_SOLDIERS', 'Fuerte tendencia alcista'))
        
        # Three Black Crows
        if self._is_three_black_crows(prev_prev_candle, prev_candle, curr_candle):
            patterns.append(self._create_pattern_record(index, 'THREE_BLACK_CROWS', 'Fuerte tendencia bajista'))
        
        return patterns
    
    # ============================================================================
    # FUNCIONES AUXILIARES
    # ============================================================================
    
    def _get_candle_data(self, index: int) -> Dict:
        """Obtener datos de una vela específica."""
        return {
            'open': self.df['Open'].iloc[index],
            'high': self.df['High'].iloc[index],
            'low': self.df['Low'].iloc[index],
            'close': self.df['Close'].iloc[index],
            'body': abs(self.df['Close'].iloc[index] - self.df['Open'].iloc[index]),
            'upper_shadow': self.df['High'].iloc[index] - max(self.df['Open'].iloc[index], self.df['Close'].iloc[index]),
            'lower_shadow': min(self.df['Open'].iloc[index], self.df['Close'].iloc[index]) - self.df['Low'].iloc[index],
            'range': self.df['High'].iloc[index] - self.df['Low'].iloc[index],
            'is_bullish': self.df['Close'].iloc[index] > self.df['Open'].iloc[index]
        }
    
    def _create_pattern_record(self, index: int, pattern_name: str, description: str) -> Dict:
        """Crear registro de patrón detectado."""
        return {
            'date': self.df.index[index],
            'pattern': pattern_name,
            'description': description,
            'price': self.df['Close'].iloc[index],
            'open': self.df['Open'].iloc[index],
            'high': self.df['High'].iloc[index],
            'low': self.df['Low'].iloc[index],
            'close': self.df['Close'].iloc[index]
        }
    
    # ============================================================================
    # DETECCIÓN DE PATRONES INDIVIDUALES
    # ============================================================================
    
    def _is_doji(self, candle: Dict, threshold: float = 0.05) -> bool:
        """Doji: cuerpo muy pequeño."""
        return candle['range'] > 0 and (candle['body'] / candle['range']) <= threshold
    
    def _is_hammer(self, candle: Dict) -> bool:
        """Martillo: sombra inferior larga, cuerpo pequeño, sin sombra superior."""
        return (candle['lower_shadow'] > 2 * candle['body'] and
                candle['upper_shadow'] <= candle['body'] * 0.1 and
                candle['body'] > 0)
    
    def _is_hanging_man(self, candle: Dict) -> bool:
        """Hombre Colgado: igual que martillo pero en tendencia alcista."""
        return self._is_hammer(candle) and not candle['is_bullish']
    
    def _is_shooting_star(self, candle: Dict) -> bool:
        """Estrella Fugaz: sombra superior larga, cuerpo pequeño."""
        return (candle['upper_shadow'] > 2 * candle['body'] and
                candle['lower_shadow'] <= candle['body'] * 0.1 and
                candle['body'] > 0)
    
    def _is_inverted_hammer(self, candle: Dict) -> bool:
        """Martillo Invertido: similar a estrella fugaz pero en tendencia bajista."""
        return self._is_shooting_star(candle) and candle['is_bullish']
    
    def _is_spinning_top(self, candle: Dict) -> bool:
        """Spinning Top: cuerpo pequeño, sombras moderadas."""
        return (0.2 < (candle['body'] / candle['range']) <= 0.4 and
                candle['upper_shadow'] > 0 and
                candle['lower_shadow'] > 0)
    
    def _is_marubozu(self, candle: Dict, shadow_threshold: float = 0.01) -> bool:
        """Marubozu: sin sombras o sombras muy pequeñas."""
        return (candle['upper_shadow'] / candle['range'] <= shadow_threshold and
                candle['lower_shadow'] / candle['range'] <= shadow_threshold and
                candle['body'] > 0)
    
    def _is_bullish_engulfing(self, prev: Dict, curr: Dict) -> bool:
        """Engulfing Alcista."""
        return (not prev['is_bullish'] and  # Vela anterior bajista
                curr['is_bullish'] and      # Vela actual alcista
                curr['open'] < prev['close'] and
                curr['close'] > prev['open'])
    
    def _is_bearish_engulfing(self, prev: Dict, curr: Dict) -> bool:
        """Engulfing Bajista."""
        return (prev['is_bullish'] and      # Vela anterior alcista
                not curr['is_bullish'] and  # Vela actual bajista
                curr['open'] > prev['close'] and
                curr['close'] < prev['open'])
    
    def _is_tweezer_bottom(self, prev: Dict, curr: Dict) -> bool:
        """Tweezer Bottom: mínimos iguales o muy cercanos."""
        return (abs(prev['low'] - curr['low']) / prev['low'] <= 0.001 and
                prev['is_bullish'] != curr['is_bullish'])  # Velas opuestas
    
    def _is_tweezer_top(self, prev: Dict, curr: Dict) -> bool:
        """Tweezer Top: máximos iguales o muy cercanos."""
        return (abs(prev['high'] - curr['high']) / prev['high'] <= 0.001 and
                prev['is_bullish'] != curr['is_bullish'])  # Velas opuestas
    
    def _is_piercing_line(self, prev: Dict, curr: Dict) -> bool:
        """Piercing Line."""
        return (not prev['is_bullish'] and  # Vela anterior bajista
                curr['is_bullish'] and      # Vela actual alcista
                curr['open'] < prev['low'] and
                curr['close'] > (prev['open'] + prev['close']) / 2 and
                curr['close'] < prev['open'])
    
    def _is_dark_cloud_cover(self, prev: Dict, curr: Dict) -> bool:
        """Dark Cloud Cover."""
        return (prev['is_bullish'] and      # Vela anterior alcista
                not curr['is_bullish'] and  # Vela actual bajista
                curr['open'] > prev['high'] and
                curr['close'] < (prev['open'] + prev['close']) / 2 and
                curr['close'] > prev['close'])
    
    def _is_morning_star(self, first: Dict, second: Dict, third: Dict) -> bool:
        """Morning Star."""
        return (not first['is_bullish'] and  # Primera bajista
                second['body'] < first['body'] * 0.5 and  # Segunda pequeña
                third['is_bullish'] and  # Tercera alcista
                third['close'] > (first['open'] + first['close']) / 2)
    
    def _is_evening_star(self, first: Dict, second: Dict, third: Dict) -> bool:
        """Evening Star."""
        return (first['is_bullish'] and  # Primera alcista
                second['body'] < first['body'] * 0.5 and  # Segunda pequeña
                not third['is_bullish'] and  # Tercera bajista
                third['close'] < (first['open'] + first['close']) / 2)
    
    def _is_three_white_soldiers(self, first: Dict, second: Dict, third: Dict) -> bool:
        """Three White Soldiers."""
        return (first['is_bullish'] and second['is_bullish'] and third['is_bullish'] and
                second['open'] > first['open'] and second['close'] > first['close'] and
                third['open'] > second['open'] and third['close'] > second['close'])
    
    def _is_three_black_crows(self, first: Dict, second: Dict, third: Dict) -> bool:
        """Three Black Crows."""
        return (not first['is_bullish'] and not second['is_bullish'] and not third['is_bullish'] and
                second['open'] < first['open'] and second['close'] < first['close'] and
                third['open'] < second['open'] and third['close'] < second['close'])