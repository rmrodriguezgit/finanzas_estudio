#!/usr/bin/env python3
"""
run.py - Script de inicio rápido para desarrollo
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def check_dependencies():
    """Verificar que todas las dependencias estén instaladas."""
    print("🔍 Verificando dependencias...")
    
    required_packages = [
        'flask',
        'pandas',
        'numpy',
        'yfinance',
        'plotly'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Faltan paquetes: {', '.join(missing_packages)}")
        print("📦 Instalando dependencias...")
        
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
            print("✅ Dependencias instaladas correctamente")
        except subprocess.CalledProcessError:
            print("❌ Error instalando dependencias")
            print("   Ejecuta manualmente: pip install -r requirements.txt")
            return False
    
    return True

def setup_environment():
    """Configurar variables de entorno."""
    print("⚙️ Configurando entorno...")
    
    env_file = Path('.env')
    
    if not env_file.exists():
        print("📝 Creando archivo .env...")
        env_content = """# Entorno de desarrollo
FLASK_ENV=development
FLASK_APP=app.py
SECRET_KEY=dev-key-change-in-production

# Configuración de datos
CACHE_DURATION=3600
MAX_TICKERS_PER_REQUEST=5

# Configuración del servidor
PORT=5000
HOST=0.0.0.0
"""
        
        with open('.env', 'w') as f:
            f.write(env_content)
        print("✅ Archivo .env creado")
    
    # Cargar variables de entorno
    from dotenv import load_dotenv
    load_dotenv()
    
    return True

def create_directories():
    """Crear directorios necesarios."""
    print("📁 Creando estructura de directorios...")
    
    directories = [
        'data_cache',
        'exports',
        'logs',
        'notebooks'
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"  ✅ {directory}/")
    
    return True

def run_tests():
    """Ejecutar tests básicos."""
    print("🧪 Ejecutando tests...")
    
    try:
        result = subprocess.run([sys.executable, '-m', 'pytest', 'tests/', '-v'], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Todos los tests pasaron")
            return True
        else:
            print("❌ Algunos tests fallaron")
            print(result.stdout)
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"❌ Error ejecutando tests: {e}")
        return False

def run_server(port=5000, host='0.0.0.0'):
    """Ejecutar servidor Flask."""
    print(f"🚀 Iniciando servidor en http://{host}:{port}")
    print("="*60)
    
    os.environ['FLASK_ENV'] = 'development'
    
    try:
        from app import app
        app.run(host=host, port=port, debug=True)
    except KeyboardInterrupt:
        print("\n👋 Servidor detenido")
    except Exception as e:
        print(f"❌ Error iniciando servidor: {e}")
        return False
    
    return True

def main():
    """Función principal."""
    parser = argparse.ArgumentParser(description='Script de inicio para Finanzas Cuantitativas')
    parser.add_argument('--test', action='store_true', help='Ejecutar tests y salir')
    parser.add_argument('--setup', action='store_true', help='Solo configuración')
    parser.add_argument('--port', type=int, default=5000, help='Puerto del servidor')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host del servidor')
    
    args = parser.parse_args()
    
    print("="*60)
    print("📈 SISTEMA DE FINANZAS CUANTITATIVAS")
    print("="*60)
    
    # Verificar que estamos en el directorio correcto
    if not os.path.exists('app.py'):
        print("❌ Error: Debes ejecutar este script desde el directorio raíz del proyecto")
        print("   Directorio actual:", os.getcwd())
        return
    
    # Paso 1: Verificar dependencias
    if not check_dependencies():
        return
    
    # Paso 2: Configurar entorno
    if not setup_environment():
        return
    
    # Paso 3: Crear directorios
    if not create_directories():
        return
    
    # Si solo queremos configuración
    if args.setup:
        print("✅ Configuración completada")
        return
    
    # Paso 4: Ejecutar tests si se solicita
    if args.test:
        run_tests()
        return
    
    # Paso 5: Iniciar servidor
    run_server(args.port, args.host)

if __name__ == '__main__':
    main()