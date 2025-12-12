"""
backend/__init__.py - Inicialización del módulo backend
"""

from flask import Blueprint

# Crear blueprint principal para API
api_blueprint = Blueprint('api', __name__, url_prefix='/api')

# Importar rutas después de crear el blueprint para evitar circular imports
from backend import api_routes
from backend import time_series_api
