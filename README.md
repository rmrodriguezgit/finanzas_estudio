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