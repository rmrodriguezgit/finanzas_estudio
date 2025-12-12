# 📈 Sistema de Finanzas Cuantitativas

Aplicación web Flask para análisis financiero cuantitativo, basada en temario educativo.

## 🚀 Características Principales

- **Unidad 1**: Explorador de datos financieros en tiempo real
- **Unidad 2**: Simulador de estrategias (Buy & Hold vs DCA)
- **Unidad 3**: Constructor y analizador de portafolios

## 📊 Unidad 4: Análisis Técnico Implementado

### Indicadores Disponibles:
1. **Medias Móviles** (SMA, EMA, Golden/Death Cross)
2. **RSI** (Índice de Fuerza Relativa)
3. **MACD** (Convergencia/Divergencia)
4. **Bandas de Bollinger**
5. **Retrocesos de Fibonacci**
6. **Soportes y Resistencias**
7. **Patrones de Velas Japonesas**

## 🔮 Unidad 6: Series Temporales y Predicción Implementada

### Modelos Disponibles:
1. **ARIMA + Monte Carlo** - Modelo estadístico con simulación de riesgo
2. **LSTM + Monte Carlo** - Red neuronal recurrente con análisis de incertidumbre
3. **Prophet** - Modelo de Facebook para series con estacionalidad
4. **Modelos Naive** - Benchmarks de referencia

### Características:
- **Backtesting automático** de todos los modelos
- **Comparación de métricas** (RMSE, MAE, MAPE, R²)
- **Intervalos de confianza** para cada pronóstico
- **Simulación Monte Carlo** para análisis de riesgo
- **Importancia de características** para modelos multivariados
- **Recomendaciones de trading** basadas en consenso

### API Endpoints (Unidad 6):
- `POST /api/time-series/explore` - Análisis exploratorio
- `POST /api/time-series/forecast` - Pronóstico completo
- `POST /api/time-series/compare` - Comparación de modelos
- `POST /api/time-series/monte-carlo` - Simulación Monte Carlo
- `POST /api/time-series/predict` - Pronóstico con modelo específico

### Métricas de Riesgo Implementadas:
- **Value at Risk (VaR)** - Pérdida máxima esperada
- **Conditional VaR (CVaR)** - Pérdida esperada en el peor caso
- **Intervalos de confianza** a múltiples niveles
- **Distribución de probabilidades** de resultados

### API Endpoints (Unidad 4):
- `POST /api/technical/analyze` - Análisis técnico completo
- `POST /api/technical/indicators` - Indicadores específicos
- `POST /api/technical/candlestick` - Análisis de patrones de velas
- **API REST**: Endpoints para integración con otras aplicaciones
- **Interfaz Web**: Dashboard interactivo con visualizaciones
- **Caché Inteligente**: Optimización de rendimiento

## 🛠️ Instalación Rápida

### Opción 1: Script automático (recomendado)
```bash
python run.py