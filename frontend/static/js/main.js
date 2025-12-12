/**
 * main.js - Funcionalidades JavaScript globales
 */

// API Helper Functions
const API = {
    baseUrl: '/api',
    
    async get(endpoint) {
        const response = await fetch(`${this.baseUrl}/${endpoint}`);
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        return response.json();
    },
    
    async post(endpoint, data) {
        const response = await fetch(`${this.baseUrl}/${endpoint}`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(data)
        });
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        return response.json();
    },
    
    async healthCheck() {
        try {
            const data = await this.get('health');
            return data.status === 'healthy';
        } catch (error) {
            console.warn('API health check failed:', error);
            return false;
        }
    }
};

// UI Helper Functions
const UI = {
    showLoading(elementId) {
        const element = document.getElementById(elementId);
        if (element) {
            element.innerHTML = `
                <div class="text-center py-4">
                    <div class="spinner-border text-primary"></div>
                    <p class="mt-2 text-muted">Cargando...</p>
                </div>
            `;
        }
    },
    
    showError(elementId, message) {
        const element = document.getElementById(elementId);
        if (element) {
            element.innerHTML = `
                <div class="alert alert-danger">
                    <i class="fas fa-exclamation-triangle"></i> ${message}
                </div>
            `;
        }
    },
    
    formatCurrency(amount) {
        return new Intl.NumberFormat('es-ES', {
            style: 'currency',
            currency: 'USD',
            minimumFractionDigits: 2
        }).format(amount);
    },
    
    formatPercent(value) {
        return new Intl.NumberFormat('es-ES', {
            style: 'percent',
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        }).format(value / 100);
    },
    
    formatDate(dateString) {
        const date = new Date(dateString);
        return date.toLocaleDateString('es-ES', {
            year: 'numeric',
            month: 'short',
            day: 'numeric'
        });
    }
};

// Chart Helper Functions
const ChartHelper = {
    colors: {
        primary: '#0d6efd',
        success: '#198754',
        warning: '#ffc107',
        danger: '#dc3545',
        info: '#0dcaf0',
        secondary: '#6c757d'
    },
    
    createLineChart(elementId, data, options = {}) {
        const ctx = document.getElementById(elementId);
        if (!ctx) return null;
        
        const defaultOptions = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                },
                tooltip: {
                    mode: 'index',
                    intersect: false
                }
            },
            scales: {
                x: {
                    grid: {
                        display: false
                    }
                },
                y: {
                    beginAtZero: options.beginAtZero || false,
                    grid: {
                        borderDash: [2, 2]
                    }
                }
            }
        };
        
        const mergedOptions = {...defaultOptions, ...options};
        
        return new Chart(ctx, {
            type: 'line',
            data: data,
            options: mergedOptions
        });
    },
    
    createBarChart(elementId, data, options = {}) {
        const ctx = document.getElementById(elementId);
        if (!ctx) return null;
        
        const defaultOptions = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                }
            },
            scales: {
                x: {
                    grid: {
                        display: false
                    }
                },
                y: {
                    beginAtZero: true,
                    grid: {
                        borderDash: [2, 2]
                    }
                }
            }
        };
        
        const mergedOptions = {...defaultOptions, ...options};
        
        return new Chart(ctx, {
            type: 'bar',
            data: data,
            options: mergedOptions
        });
    }
};

// Portfolio Helper Functions
const PortfolioHelper = {
    calculatePortfolioValue(portfolio, prices) {
        let totalValue = 0;
        
        portfolio.forEach(item => {
            const price = prices[item.ticker] || 0;
            totalValue += (item.weight / 100) * price;
        });
        
        return totalValue;
    },
    
    validatePortfolio(portfolio) {
        const errors = [];
        const totalWeight = portfolio.reduce((sum, item) => sum + item.weight, 0);
        
        if (Math.abs(totalWeight - 100) > 0.01) {
            errors.push(`Los pesos deben sumar 100% (actual: ${totalWeight.toFixed(2)}%)`);
        }
        
        portfolio.forEach(item => {
            if (item.weight < 0) {
                errors.push(`El peso de ${item.ticker} no puede ser negativo`);
            }
            
            if (item.weight > 100) {
                errors.push(`El peso de ${item.ticker} no puede ser mayor a 100%`);
            }
        });
        
        return {
            isValid: errors.length === 0,
            errors: errors
        };
    }
};

// Toast Notification System
const Toast = {
    container: null,
    
    init() {
        // Create toast container if it doesn't exist
        if (!document.getElementById('toast-container')) {
            const container = document.createElement('div');
            container.id = 'toast-container';
            container.className = 'toast-container position-fixed bottom-0 end-0 p-3';
            container.style.zIndex = '1060';
            document.body.appendChild(container);
        }
        this.container = document.getElementById('toast-container');
    },
    
    show(message, type = 'info', duration = 5000) {
        this.init();
        
        const toastId = 'toast-' + Date.now();
        const bgClass = {
            'success': 'bg-success',
            'error': 'bg-danger',
            'warning': 'bg-warning',
            'info': 'bg-info'
        }[type] || 'bg-info';
        
        const icon = {
            'success': 'check-circle',
            'error': 'exclamation-triangle',
            'warning': 'exclamation-circle',
            'info': 'info-circle'
        }[type] || 'info-circle';
        
        const toastHTML = `
            <div id="${toastId}" class="toast align-items-center text-white ${bgClass} border-0" role="alert">
                <div class="d-flex">
                    <div class="toast-body">
                        <i class="fas fa-${icon} me-2"></i>${message}
                    </div>
                    <button type="button" class="btn-close btn-close-white me-2 m-auto" 
                            data-bs-dismiss="toast"></button>
                </div>
            </div>
        `;
        
        this.container.insertAdjacentHTML('beforeend', toastHTML);
        const toastElement = document.getElementById(toastId);
        const toast = new bootstrap.Toast(toastElement, {delay: duration});
        toast.show();
        
        // Remove toast from DOM after it's hidden
        toastElement.addEventListener('hidden.bs.toast', function() {
            toastElement.remove();
        });
    }
};

// Initialize when DOM is loaded
document.addEventListener('DOMContentLoaded', function() {
    // Initialize toast system
    Toast.init();
    
    // Add active class to current nav item
    const currentPath = window.location.pathname;
    document.querySelectorAll('.nav-link').forEach(link => {
        if (link.getAttribute('href') === currentPath) {
            link.classList.add('active');
        }
    });
    
    // Add tooltips to all elements with title attribute
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function(tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
    
    // API health check on page load
    API.healthCheck().then(isHealthy => {
        if (!isHealthy) {
            Toast.show('La API no está disponible. Algunas funciones pueden no trabajar.', 'warning');
        }
    });
    
    // Add smooth scrolling to anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function(e) {
            e.preventDefault();
            const targetId = this.getAttribute('href');
            if (targetId === '#') return;
            
            const targetElement = document.querySelector(targetId);
            if (targetElement) {
                targetElement.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });
});

// Export helpers for use in other scripts
window.API = API;
window.UI = UI;
window.ChartHelper = ChartHelper;
window.PortfolioHelper = PortfolioHelper;
window.Toast = Toast;