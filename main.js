// API base URL
const API_URL = window.location.origin;

// DOM Elements
const symbolSelect = document.getElementById('symbol-select');
const horizonSelect = document.getElementById('horizon-select');
const modelSelect = document.getElementById('model-select');
const loadDataBtn = document.getElementById('load-data-btn');
const predictBtn = document.getElementById('predict-btn');
const compareBtn = document.getElementById('compare-btn');
const statusBar = document.getElementById('status-bar');
const metricsPanel = document.getElementById('metrics-panel');
const comparisonPanel = document.getElementById('comparison-panel');

// State
let currentSymbol = 'AAPL';
let historicalData = null;
let predictionData = null;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    loadSymbols();
    setupEventListeners();
});

// Load available symbols
async function loadSymbols() {
    try {
        const response = await fetch(`${API_URL}/api/symbols`);
        const result = await response.json();
        
        if (result.success) {
            symbolSelect.innerHTML = '';
            result.data.forEach(symbol => {
                const option = document.createElement('option');
                option.value = symbol.value;
                option.textContent = symbol.label;
                symbolSelect.appendChild(option);
            });
            currentSymbol = symbolSelect.value;
        }
    } catch (error) {
        showStatus('Error loading symbols', 'error');
        console.error(error);
    }
}

// Setup event listeners
function setupEventListeners() {
    loadDataBtn.addEventListener('click', loadHistoricalData);
    predictBtn.addEventListener('click', generateForecast);
    compareBtn.addEventListener('click', compareModels);
    symbolSelect.addEventListener('change', () => {
        currentSymbol = symbolSelect.value;
    });
}

// Load historical data
async function loadHistoricalData() {
    try {
        showStatus('Loading historical data...', 'loading');
        loadDataBtn.disabled = true;
        
        const response = await fetch(`${API_URL}/api/historical`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                symbol: currentSymbol,
                period: '3mo'
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            historicalData = result.data;
            plotCandlestick(result.data.candlestick);
            showStatus(`Historical data loaded for ${currentSymbol}`, 'success');
            predictBtn.disabled = false;
        } else {
            showStatus(`Error: ${result.error}`, 'error');
        }
    } catch (error) {
        showStatus('Error loading data', 'error');
        console.error(error);
    } finally {
        loadDataBtn.disabled = false;
    }
}

// Generate forecast
async function generateForecast() {
    try {
        showStatus('Generating forecast...', 'loading');
        predictBtn.disabled = true;
        
        const response = await fetch(`${API_URL}/api/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                symbol: currentSymbol,
                model: modelSelect.value,
                horizon: horizonSelect.value
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            predictionData = result.data;
            plotForecast(result.data);
            displayMetrics(result.data.prediction_summary);
            showStatus(`Forecast generated using ${modelSelect.value} model`, 'success');
        } else {
            showStatus(`Error: ${result.error}`, 'error');
        }
    } catch (error) {
        showStatus('Error generating forecast', 'error');
        console.error(error);
    } finally {
        predictBtn.disabled = false;
    }
}

// Compare models
async function compareModels() {
    try {
        showStatus('Comparing models...', 'loading');
        compareBtn.disabled = true;
        
        const response = await fetch(`${API_URL}/api/compare`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                symbol: currentSymbol,
                horizon: horizonSelect.value
            })
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayComparison(result.data.comparisons);
            showStatus('Model comparison complete', 'success');
        } else {
            showStatus(`Error: ${result.error}`, 'error');
        }
    } catch (error) {
        showStatus('Error comparing models', 'error');
        console.error(error);
    } finally {
        compareBtn.disabled = false;
    }
}

// Plot candlestick chart
function plotCandlestick(data) {
    const trace = {
        x: data.map(d => d.x),
        open: data.map(d => d.open),
        high: data.map(d => d.high),
        low: data.map(d => d.low),
        close: data.map(d => d.close),
        type: 'candlestick',
        name: currentSymbol,
        increasing: { line: { color: '#26a69a' } },
        decreasing: { line: { color: '#ef5350' } }
    };
    
    const layout = {
        title: {
            text: `${currentSymbol} - Historical Price Data`,
            font: { size: 20, color: '#333' }
        },
        xaxis: {
            title: 'Date',
            rangeslider: { visible: false },
            type: 'date'
        },
        yaxis: {
            title: 'Price (USD)',
            autorange: true
        },
        plot_bgcolor: '#f8f9fa',
        paper_bgcolor: 'white',
        margin: { l: 60, r: 40, t: 80, b: 60 }
    };
    
    const config = {
        responsive: true,
        displayModeBar: true,
        displaylogo: false
    };
    
    Plotly.newPlot('main-chart', [trace], layout, config);
}

// Plot forecast with historical data
function plotForecast(data) {
    const historicalTrace = {
        x: data.historical.map(d => d.x),
        open: data.historical.map(d => d.open),
        high: data.historical.map(d => d.high),
        low: data.historical.map(d => d.low),
        close: data.historical.map(d => d.close),
        type: 'candlestick',
        name: 'Historical',
        increasing: { line: { color: '#26a69a' } },
        decreasing: { line: { color: '#ef5350' } }
    };
    
    const predictionTrace = {
        x: data.predictions.map(d => d.x),
        y: data.predictions.map(d => d.y),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Forecast',
        line: {
            color: '#667eea',
            width: 3,
            dash: 'dash'
        },
        marker: {
            size: 8,
            color: '#764ba2'
        }
    };
    
    const layout = {
        title: {
            text: `${currentSymbol} - Price Forecast (${data.model_type} Model)`,
            font: { size: 20, color: '#333' }
        },
        xaxis: {
            title: 'Date/Time',
            rangeslider: { visible: false },
            type: 'date'
        },
        yaxis: {
            title: 'Price (USD)',
            autorange: true
        },
        plot_bgcolor: '#f8f9fa',
        paper_bgcolor: 'white',
        margin: { l: 60, r: 40, t: 80, b: 60 },
        hovermode: 'x unified',
        showlegend: true,
        legend: {
            x: 0.01,
            y: 0.99,
            bgcolor: 'rgba(255, 255, 255, 0.8)',
            bordercolor: '#ccc',
            borderwidth: 1
        }
    };
    
    const config = {
        responsive: true,
        displayModeBar: true,
        displaylogo: false
    };
    
    Plotly.newPlot('main-chart', [historicalTrace, predictionTrace], layout, config);
}

// Display prediction metrics
function displayMetrics(summary) {
    metricsPanel.style.display = 'block';
    
    const changeClass = summary.change >= 0 ? 'positive' : 'negative';
    const changeSymbol = summary.change >= 0 ? '▲' : '▼';
    
    const html = `
        <div class="metric-card">
            <div class="metric-label">Current Price</div>
            <div class="metric-value">${summary.current_price.toFixed(2)}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Predicted Price</div>
            <div class="metric-value">${summary.predicted_price.toFixed(2)}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Price Change</div>
            <div class="metric-value ${changeClass}">
                ${changeSymbol} ${Math.abs(summary.change).toFixed(2)}
            </div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Percent Change</div>
            <div class="metric-value ${changeClass}">
                ${changeSymbol} ${Math.abs(summary.change_percent).toFixed(2)}%
            </div>
        </div>
    `;
    
    document.getElementById('metrics-content').innerHTML = html;
}

// Display model comparison
function displayComparison(comparisons) {
    comparisonPanel.style.display = 'block';
    
    // Find best model (lowest RMSE)
    let bestModel = null;
    let bestRMSE = Infinity;
    
    for (const [model, metrics] of Object.entries(comparisons)) {
        if (metrics.rmse < bestRMSE) {
            bestRMSE = metrics.rmse;
            bestModel = model;
        }
    }
    
    let tableHTML = `
        <div class="comparison-table">
            <table>
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>RMSE</th>
                        <th>MAE</th>
                        <th>MAPE (%)</th>
                        <th>R² Score</th>
                        <th>Direction Accuracy (%)</th>
                    </tr>
                </thead>
                <tbody>
    `;
    
    for (const [model, metrics] of Object.entries(comparisons)) {
        const isBest = model === bestModel;
        const rowClass = isBest ? 'best-model' : '';
        
        tableHTML += `
            <tr class="${rowClass}">
                <td><strong>${model.toUpperCase()}</strong> ${isBest ? '🏆' : ''}</td>
                <td>${metrics.rmse.toFixed(4)}</td>
                <td>${metrics.mae.toFixed(4)}</td>
                <td>${metrics.mape.toFixed(2)}</td>
                <td>${metrics.r2.toFixed(4)}</td>
                <td>${metrics.direction_accuracy.toFixed(2)}</td>
            </tr>
        `;
    }
    
    tableHTML += `
                </tbody>
            </table>
        </div>
    `;
    
    document.getElementById('comparison-content').innerHTML = tableHTML;
}

// Show status message
function showStatus(message, type = 'info') {
    statusBar.textContent = message;
    statusBar.className = `status-bar ${type}`;
}

// Format number as currency
function formatCurrency(value) {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD'
    }).format(value);
}

// Format percentage
function formatPercent(value) {
    return `${value >= 0 ? '+' : ''}${value.toFixed(2)}%`;
}