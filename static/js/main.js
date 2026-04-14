let forecastChart, valChart, cmpChart;

function toastOK(msg) {
  Swal.fire({ icon: 'success', title: msg, timer: 1200, showConfirmButton: false });
}
function toastErr(msg) {
  Swal.fire({ icon: 'error', title: msg || 'Error', timer: 1500, showConfirmButton: false });
}

async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

function round2(x) {
  return (x === null || x === undefined || isNaN(x)) ? null : Math.round(x * 100) / 100;
}

function renderChartsAndTable(data) {

  /* ================= HISTORY + FORECAST ================= */
  const histDates = data.history.dates;
  const histVals  = data.history.values;

  const fDates   = data.forecast.rf.dates;
  const rfVals   = data.forecast.rf.values;
  const sxVals   = data.forecast.sarimax.values;
  const lstmVals = data.forecast.lstm?.values || [];

  const ctx1 = document.getElementById('chartForecast').getContext('2d');
  if (forecastChart) forecastChart.destroy();

  const labelsForecast = [...histDates, ...fDates];
  const padHist = Array(histVals.length).fill(null);

  forecastChart = new Chart(ctx1, {
    type: 'line',
    data: {
      labels: labelsForecast,
      datasets: [
        {
          label: 'History',
          data: [...histVals, ...Array(fDates.length).fill(null)],
          borderColor: '#3b82f6',
          borderWidth: 2
        },
        {
          label: 'RF Forecast',
          data: [...padHist, ...rfVals],
          borderColor: '#f176ba',
          borderWidth: 2
        },
        {
          label: 'SARIMAX Forecast',
          data: [...padHist, ...sxVals],
          borderColor: '#fb923c',
          borderWidth: 2
        },
        {
          label: 'LSTM Forecast',
          data: [...padHist, ...lstmVals],
          borderColor: '#fde047',
          borderWidth: 2
        }
      ]
    },
    options: { responsive: true }
  });

  /* ================= 30-DAY FORECAST TABLE (FIX) ================= */
  const tb = $('#tblForecast tbody');
  tb.empty();

  for (let i = 0; i < fDates.length; i++) {
    tb.append(`
      <tr>
        <td>${fDates[i]}</td>
        <td>${rfVals[i] ?? ''}</td>
        <td>${sxVals[i] ?? ''}</td>
        <td>${lstmVals[i] ?? ''}</td>
      </tr>
    `);
  }

  if ($.fn.DataTable.isDataTable('#tblForecast')) {
    $('#tblForecast').DataTable().destroy();
  }
  $('#tblForecast').DataTable();

  /* ================= VALIDATION GRAPH ================= */
  const v = data.backtest;
  const ctx2 = document.getElementById('chartVal').getContext('2d');
  if (valChart) valChart.destroy();

  valChart = new Chart(ctx2, {
    type: 'line',
    data: {
      labels: v.dates,
      datasets: [
        { label: 'Actual', data: v.y_true, borderColor: '#2563eb', borderWidth: 2 },
        { label: 'RF', data: v.rf_pred, borderColor: '#f783bfe6', borderWidth: 2 },
        { label: 'SARIMAX', data: v.sarimax_pred, borderColor: '#f97316', borderWidth: 2 },
        v.lstm_pred ? { label: 'LSTM', data: v.lstm_pred, borderColor: '#facc15', borderWidth: 2 } : null
      ].filter(Boolean)
    },
    options: { responsive: true }
  });

  /* ================= METRICS COMPARISON ================= */
  const m = v.metrics || {};
  const models = [];
  const accData = [];
  const meta = [];

  if (m.RandomForest) {
    models.push('RandomForest');
    accData.push(round2(100 - m.RandomForest.MAPE * 100));
    meta.push(m.RandomForest);
  }
  if (m.SARIMAX) {
    models.push('SARIMAX');
    accData.push(round2(100 - m.SARIMAX.MAPE * 100));
    meta.push(m.SARIMAX);
  }
  if (m.LSTM) {
    models.push('LSTM');
    accData.push(round2(100 - m.LSTM.MAPE * 100));
    meta.push(m.LSTM);
  }

  const ctx3 = document.getElementById('chartCompare').getContext('2d');
  if (cmpChart) cmpChart.destroy();

  cmpChart = new Chart(ctx3, {
    type: 'bar',
    data: {
      labels: models,
      datasets: [{
        label: 'Accuracy (%)',
        data: accData,
        backgroundColor: ['#ec8abb', '#fb923c', '#fde047']
      }]
    },
    options: {
      responsive: true,
      scales: { y: { beginAtZero: true, max: 100 } },
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const mm = meta[ctx.dataIndex];
              return [
                `Accuracy: ${ctx.parsed.y}%`,
                `MAE: ${round2(mm.MAE)}`,
                `RMSE: ${round2(mm.RMSE)}`,
                `MAPE: ${round2(mm.MAPE * 100)}%`
              ];
            }
          }
        }
      }
    }
  });
}

/* ================= ACTIONS ================= */
async function loadForecast() {
  const site = $('#siteSelect').val();
  if (!site) return toastErr('Please choose a site');
  Swal.showLoading();
  try {
    const data = await fetchJSON(`/api/forecast?site=${encodeURIComponent(site)}`);
    Swal.close();
    renderChartsAndTable(data);
    toastOK('Forecast loaded');
  } catch {
    Swal.close();
    toastErr('Failed to load forecast');
  }
}

async function trainAll() {
  Swal.fire({ title: 'Training all sites...', allowOutsideClick: false, didOpen: () => Swal.showLoading() });
  try {
    const res = await fetchJSON('/api/train_all', { method: 'POST' });
    Swal.close();
    toastOK(`Trained ${res.trained_sites}`);
  } catch {
    Swal.close();
    toastErr('Training failed');
  }
}

function exportCSV() {
  const site = $('#siteSelect').val();
  if (!site) return toastErr('Please choose a site');
  window.location = `/api/export_csv?site=${encodeURIComponent(site)}`;
}

/* ================= EVENTS ================= */
$(document).on('click', '#btnLoad', loadForecast);
$(document).on('click', '#btnTrainAll', trainAll);
$(document).on('click', '#btnExport', exportCSV);