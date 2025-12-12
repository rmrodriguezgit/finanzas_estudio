"""
app.py - Aplicación principal Flask
"""

import os
from flask import Flask, render_template, jsonify, send_from_directory
from flask_cors import CORS
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import configurations
from config import config_by_name

# Import backend blueprint
from backend import api_blueprint


def create_app(config_name=None):
    """
    Factory function para crear la aplicación Flask.
    
    Args:
        config_name: Nombre de la configuración a usar
        
    Returns:
        Instancia de la aplicación Flask
    """
    if config_name is None:
        config_name = os.environ.get('FLASK_ENV', 'development')
    
    app = Flask(__name__, 
                static_folder='frontend/static',
                template_folder='frontend/templates')
    
    # Load configuration
    app.config.from_object(config_by_name[config_name])
    
    # Enable CORS
    CORS(app)
    
    # Register blueprints
    app.register_blueprint(api_blueprint)
    
    # Register routes
    register_routes(app)
    
    # Register error handlers
    register_error_handlers(app)
    
    # Create necessary directories
    create_directories(app)
    
    return app


def register_routes(app):
    """
    Registrar rutas principales de la aplicación.
    """
    
    @app.route('/')
    def index():
        """Página principal del dashboard."""
        units = [
            {"id": 1, "name": "Fundamentos y Datos", "status": "active", 
             "status_color": "success", "status_text": "Completo", 
             "progress": 100, "description": "Descarga y limpieza de datos"},
            {"id": 2, "name": "Estrategias", "status": "active",
             "status_color": "success", "status_text": "Completo",
             "progress": 100, "description": "Buy & Hold vs DCA"},
            {"id": 3, "name": "Portafolios", "status": "active",
             "status_color": "warning", "status_text": "Parcial",
             "progress": 80, "description": "Análisis básico implementado"},
            {"id": 4, "name": "Análisis Técnico", "status": "coming",
             "status_color": "secondary", "status_text": "Próximo",
             "progress": 10, "description": "En desarrollo"},
            {"id": 5, "name": "FOREX y Derivados", "status": "active",
             "status_color": "info", "status_text": "Nuevo",
             "progress": 60, "description": "Mercado FX y pricing derivados"},
            {"id": 6, "name": "Series Temporales", "status": "coming",
             "status_color": "secondary", "status_text": "Próximo",
             "progress": 0, "description": "Planificado"}
        ]
        return render_template('index.html', units=units)
    
    @app.route('/data-explorer')
    def data_explorer():
        """Explorador de datos (Unidad 1)."""
        return render_template('data_explorer.html')
    
    @app.route('/strategy-simulator')
    def strategy_simulator_page():
        """Simulador de estrategias (Unidad 2)."""
        return render_template('strategy_simulator.html')
    
    @app.route('/portfolio-builder')
    def portfolio_builder():
        """Constructor de portafolios (Unidad 3)."""
        return render_template('portfolio_builder.html')
    
    @app.route('/api/status')
    def api_status():
        """Endpoint de estado simple."""
        return jsonify({
            'status': 'operational',
            'service': 'quant-finance-app',
            'version': '1.0.0',
            'endpoints': [
                '/api/stock/<ticker>',
                '/api/strategies/compare',
                '/api/portfolio/analyze'
            ]
        })
    
    @app.route('/exports/<path:filename>')
    def download_export(filename):
        """
        Servir archivos exportados.
        
        Args:
            filename: Nombre del archivo a descargar
            
        Returns:
            Archivo para descargar
        """
        exports_dir = os.path.join(app.config['BASE_DIR'], 'exports')
        return send_from_directory(exports_dir, filename, as_attachment=True)
    """
    Agregar en la función register_routes del app.py existente
    """

    @app.route('/technical-analysis')
    def technical_analysis_page():
        """Página de análisis técnico (Unidad 4)."""
        return render_template('technical_analysis.html')

    @app.route('/candle-patterns')
    def candle_patterns_page():
        """Página de patrones de velas (detalle Unidad 4)."""
        return render_template('candle_patterns.html')
    
    """
    Agregar en la función register_routes del app.py existente
    """

    @app.route('/time-series')
    def time_series_page():
        """Página de series temporales (Unidad 6)."""
        return render_template('time_series.html')

    @app.route('/arima-analysis')
    def arima_analysis_page():
        """Página de análisis ARIMA detallado."""
        return render_template('arima_details.html')

    @app.route('/forex')
    def forex_derivatives_page():
        """Página Unidad 5: FOREX y Derivados."""
        return render_template('forex_derivatives.html')

def register_error_handlers(app):
    """
    Registrar manejadores de errores.
    """
    
    @app.errorhandler(404)
    def not_found(error):
        return render_template('404.html'), 404
    
    @app.errorhandler(500)
    def internal_error(error):
        app.logger.error(f"Server Error: {error}")
        return jsonify({
            'error': 'Internal server error',
            'message': 'An unexpected error occurred'
        }), 500
    
    @app.errorhandler(413)
    def too_large(error):
        return jsonify({
            'error': 'File too large',
            'message': f'File size exceeds {app.config["MAX_CONTENT_LENGTH"]} bytes'
        }), 413


def create_directories(app):
    """
    Crear directorios necesarios si no existen.
    """
    directories = [
        app.config['DATA_CACHE_DIR'],
        os.path.join(app.config['BASE_DIR'], 'exports'),
        os.path.join(app.config['BASE_DIR'], 'logs')
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            app.logger.info(f"Created directory: {directory}")


# Create app instance
app = create_app()

if __name__ == '__main__':
    # Get configuration
    config_name = os.environ.get('FLASK_ENV', 'development')
    config = config_by_name[config_name]
    
    # Run server
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', 6000))
    
    print("\n" + "="*60)
    print("🚀 FINANZAS CUANTITATIVAS - APLICACIÓN FLASK")
    print("="*60)
    print(f"📊 Entorno: {config_name}")
    print(f"🔗 URL: http://{host}:{port}")
    print(f"📈 API Base: http://{host}:{port}/api")
    print("\n📋 ENDPOINTS DISPONIBLES:")
    print(f"  • Dashboard:          http://{host}:{port}/")
    print(f"  • Explorador Datos:   http://{host}:{port}/data-explorer")
    print(f"  • Simulador:          http://{host}:{port}/strategy-simulator")
    print(f"  • Portafolios:        http://{host}:{port}/portfolio-builder")
    print(f"  • API Stock:          http://{host}:{port}/api/stock/AAPL")
    print(f"  • API Estrategias:    http://{host}:{port}/api/strategies/compare")
    print(f"  • API Portafolio:     http://{host}:{port}/api/portfolio/analyze")
    print(f"  • Estado API:         http://{host}:{port}/api/health")
    # En la sección de ENDPOINTS DISPONIBLES, agregar:
    print(f"  • Análisis Técnico:    http://{host}:{port}/technical-analysis")
    print(f"  • API Análisis Técnico: http://{host}:{port}/api/technical/analyze")
    # En la sección de ENDPOINTS DISPONIBLES, agregar:
    print(f"  • Series Temporales:    http://{host}:{port}/time-series")
    print(f"  • API Series Temporales: http://{host}:{port}/api/time-series/forecast")
    print(f"  • API Monte Carlo:       http://{host}:{port}/api/time-series/monte-carlo")
    print("\n⚡ Comandos útiles:")
    print("  • pip install -r requirements.txt  # Instalar dependencias")
    print("  • python app.py                     # Iniciar servidor")
    print("  • CTRL+C                            # Detener servidor")
    print("="*60 + "\n")
    
    # Run the app
    app.run(host=host, port=port, debug=config.DEBUG)
