// ── DropSight.AI — Main JS (v4 clean rewrite) ──────────────────
const API = '';
let METRICS = null;

// ═══════════════════════════════════════════════════════════════
// PAGE NAVIGATION
// ═══════════════════════════════════════════════════════════════
function showPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-link').forEach(a => {
    a.classList.toggle('active', a.dataset.page === name);
  });
  const pg = document.getElementById('page-' + name);
  if (pg) pg.classList.add('active');

  if (name === 'dashboard') loadDashboard();
  if (name === 'models')    loadModels();
  if (name === 'analytics') loadAnalytics();
  if (name === 'students')  loadStudents(1);
}

// ═══════════════════════════════════════════════════════════════
// UTILS
// ═══════════════════════════════════════════════════════════════
function setText(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function destroyChart(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  if (el._chartInstance) {
    el._chartInstance.destroy();
    el._chartInstance = null;
  }
  return el;
}

function makeChart(id, config) {
  const el = destroyChart(id);
  if (!el) return;
  el._chartInstance = new Chart(el, config);
}

const GRID_COLOR  = 'rgba(255,255,255,0.06)';
const TICK_COLOR  = '#7c82a0';
const LEGEND_FONT = { family: 'DM Sans', size: 12 };

function baseScales(yLabel = '') {
  return {
    y: {
      title: { display: !!yLabel, text: yLabel, color: TICK_COLOR },
      ticks: { color: TICK_COLOR },
      grid:  { color: GRID_COLOR }
    },
    x: {
      ticks: { color: TICK_COLOR },
      grid:  { color: 'transparent' }
    }
  };
}

// ═══════════════════════════════════════════════════════════════
// DASHBOARD
// ═══════════════════════════════════════════════════════════════
async function loadDashboard() {
  try {
    const [mRes, sRes] = await Promise.all([
      fetch('/api/metrics'),
      fetch('/api/dataset_stats')
    ]);
    METRICS      = await mRes.json();
    const STATS  = await sRes.json();

    const ens = METRICS.models['Proposed Ensemble'];
    setText('stat-total-val',   STATS.total_students.toLocaleString());
    setText('stat-dropout-val', STATS.dropout_count.toLocaleString());
    setText('stat-safe-val',    STATS.safe_count.toLocaleString());
    setText('stat-acc-val',     ens.accuracy + '%');
    setText('stat-auc-val',     ens.auc + '%');

    // Model comparison bar chart
    const modelNames = Object.keys(METRICS.models);
    makeChart('chart-comparison', {
      type: 'bar',
      data: {
        labels: modelNames,
        datasets: [
          { label: 'Accuracy', data: modelNames.map(n => METRICS.models[n].accuracy),  backgroundColor: 'rgba(108,99,255,0.85)', borderRadius: 6 },
          { label: 'F1-Score', data: modelNames.map(n => METRICS.models[n].f1),        backgroundColor: 'rgba(61,224,192,0.85)',  borderRadius: 6 },
          { label: 'AUC-ROC',  data: modelNames.map(n => METRICS.models[n].auc),       backgroundColor: 'rgba(168,85,247,0.85)', borderRadius: 6 },
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { ...baseScales(), y: { min: 50, max: 100, ticks: { color: TICK_COLOR, callback: v => v + '%' }, grid: { color: GRID_COLOR } } },
        plugins: { legend: { labels: { color: '#e8eaf6', font: LEGEND_FONT } }, tooltip: { callbacks: { label: c => ` ${c.dataset.label}: ${c.raw}%` } } }
      }
    });

    // Donut chart
    makeChart('chart-donut', {
      type: 'doughnut',
      data: {
        labels: ['Safe Students', 'At-Risk (Dropout)'],
        datasets: [{ data: [STATS.safe_count, STATS.dropout_count], backgroundColor: ['rgba(34,197,94,0.75)', 'rgba(255,77,109,0.75)'], borderColor: ['#22c55e','#ff4d6d'], borderWidth: 2, hoverOffset: 8 }]
      },
      options: {
        responsive: true, maintainAspectRatio: false, cutout: '68%',
        plugins: { legend: { position: 'bottom', labels: { color: '#e8eaf6', padding: 16, font: LEGEND_FONT } }, tooltip: { callbacks: { label: c => ` ${c.label}: ${c.raw.toLocaleString()}` } } }
      }
    });

  } catch (e) {
    console.error('Dashboard load error:', e);
  }
}

// ═══════════════════════════════════════════════════════════════
// MODELS PAGE
// ═══════════════════════════════════════════════════════════════
async function loadModels() {
  if (!METRICS) {
    try {
      const r = await fetch('/api/metrics');
      METRICS = await r.json();
    } catch(e) { console.error(e); return; }
  }
  renderModels();
}

function renderModels() {
  if (!METRICS) return;

  // Weights
  setText('w-lr',  METRICS.weights.lr.toFixed(3));
  setText('w-rf',  METRICS.weights.rf.toFixed(3));
  setText('w-xgb', METRICS.weights.xgb.toFixed(3));

  // Metrics table
  const tbody = document.getElementById('metrics-tbody');
  if (tbody) {
    tbody.innerHTML = '';
    ['Logistic Regression','Random Forest','XGBoost','Proposed Ensemble'].forEach(name => {
      const d = METRICS.models[name];
      const isP = name === 'Proposed Ensemble';
      const best = (key) => {
        const mx = Math.max(...Object.values(METRICS.models).map(m => m[key]));
        return d[key] === mx ? 'val-good' : '';
      };
      const tr = document.createElement('tr');
      if (isP) tr.className = 'proposed';
      tr.innerHTML = `
        <td>${isP ? '⚗️ ' : ''}${name}${isP ? ' ★' : ''}</td>
        <td class="${best('accuracy')}">${d.accuracy}%</td>
        <td class="${best('precision')}">${d.precision}%</td>
        <td class="${best('recall')}">${d.recall}%</td>
        <td class="${best('f1')}">${d.f1}%</td>
        <td class="${best('auc')}">${d.auc}%</td>`;
      tbody.appendChild(tr);
    });
  }

  // Confusion matrices
  const cmGrid = document.getElementById('cm-grid');
  if (cmGrid) {
    cmGrid.innerHTML = '';
    ['Logistic Regression','Random Forest','XGBoost','Proposed Ensemble'].forEach(name => {
      const cm = METRICS.models[name].confusion_matrix;
      const [tn,fp,fn,tp] = [cm[0][0],cm[0][1],cm[1][0],cm[1][1]];
      const div = document.createElement('div');
      div.className = 'cm-card';
      div.innerHTML = `
        <div class="cm-title">${name}</div>
        <div class="cm-matrix">
          <div class="cm-cell tn">${tn}<span class="cm-cell-label">TN</span></div>
          <div class="cm-cell fp">${fp}<span class="cm-cell-label">FP</span></div>
          <div class="cm-cell fn">${fn}<span class="cm-cell-label">FN</span></div>
          <div class="cm-cell tp">${tp}<span class="cm-cell-label">TP</span></div>
        </div>`;
      cmGrid.appendChild(div);
    });
  }

  // ROC curves
  const rocColors = { lr: '#6c63ff', rf: '#22c55e', xgb: '#f59e0b', ensemble: '#3de0c0' };
  const rocLabels = { lr: 'Logistic Regression', rf: 'Random Forest', xgb: 'XGBoost', ensemble: 'Proposed Ensemble' };
  makeChart('chart-roc', {
    type: 'line',
    data: {
      datasets: [
        { label: 'Random baseline', data: [{x:0,y:0},{x:1,y:1}], borderColor: 'rgba(255,255,255,0.18)', borderDash:[5,5], pointRadius:0, fill:false },
        ...Object.entries(METRICS.roc_data).map(([k,v]) => ({
          label: `${rocLabels[k]} (AUC: ${METRICS.models[rocLabels[k]]?.auc || ''}%)`,
          data: v.fpr.map((f,i) => ({x:f, y:v.tpr[i]})).filter((_,i) => i % 4 === 0),
          borderColor: rocColors[k], backgroundColor: 'transparent',
          pointRadius: 0, borderWidth: 2.5, fill: false
        }))
      ]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { type:'linear', min:0, max:1, title:{display:true,text:'False Positive Rate',color:TICK_COLOR}, ticks:{color:TICK_COLOR}, grid:{color:GRID_COLOR} },
        y: { min:0, max:1, title:{display:true,text:'True Positive Rate',color:TICK_COLOR}, ticks:{color:TICK_COLOR}, grid:{color:GRID_COLOR} }
      },
      plugins: { legend: { labels: { color:'#e8eaf6', font:LEGEND_FONT } } }
    }
  });

  // Feature importance
  const fi = METRICS.feature_importance;
  const fiNames = Object.keys(fi).map(k => k.replace(/_enc$/,'').replace(/_/g,' '));
  const fiVals  = Object.values(fi).map(v => +(v * 100).toFixed(2));
  makeChart('chart-fi', {
    type: 'bar',
    data: {
      labels: fiNames,
      datasets: [{ label:'Importance (%)', data:fiVals, backgroundColor: fiVals.map((_,i) => `hsl(${250-i*12},80%,65%)`), borderRadius:5 }]
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      scales: {
        x: { ticks:{color:TICK_COLOR, callback:v=>v+'%'}, grid:{color:GRID_COLOR} },
        y: { ticks:{color:'#e8eaf6', font:{size:11}}, grid:{color:'transparent'} }
      },
      plugins: { legend:{ display:false } }
    }
  });
}

// ═══════════════════════════════════════════════════════════════
// ANALYTICS PAGE
// ═══════════════════════════════════════════════════════════════
async function loadAnalytics() {
  // Show loading state
  ['chart-income','chart-semester','chart-gpa','chart-backlogs'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.parentElement.style.opacity = '0.5';
  });

  try {
    const res = await fetch('/api/dataset_stats');
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const S = await res.json();

    // Restore opacity
    ['chart-income','chart-semester','chart-gpa','chart-backlogs'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.parentElement.style.opacity = '1';
    });

    // 1. Dropout by Family Income
    makeChart('chart-income', {
      type: 'bar',
      data: {
        labels: S.income_stats.map(r => r.family_income),
        datasets: [{
          label: 'Dropout Rate (%)',
          data: S.income_stats.map(r => r.rate),
          backgroundColor: ['rgba(255,77,109,0.8)','rgba(255,182,39,0.8)','rgba(34,197,94,0.8)'],
          borderRadius: 8
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: baseScales('Dropout Rate (%)'),
        plugins: { legend:{display:false}, tooltip:{ callbacks:{ label: c => ` ${c.raw}% dropout rate` } } }
      }
    });

    // 2. Dropout by Semester
    makeChart('chart-semester', {
      type: 'line',
      data: {
        labels: S.semester_stats.map(r => 'Sem ' + r.semester),
        datasets: [{
          label: 'Dropout Rate (%)',
          data: S.semester_stats.map(r => r.rate),
          borderColor: '#6c63ff',
          backgroundColor: 'rgba(108,99,255,0.12)',
          pointBackgroundColor: '#6c63ff',
          pointRadius: 5,
          fill: true,
          tension: 0.4
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: baseScales('Dropout Rate (%)'),
        plugins: { legend:{display:false} }
      }
    });

    // 3. GPA Distribution
    function binCount(data, bins) {
      return bins.slice(0,-1).map((low,i) => data.filter(v => v >= low && v < bins[i+1]).length);
    }
    const bins = [0,1,2,3,4,5,6,7,8,9,10];
    const binLabels = bins.slice(0,-1).map((b,i) => `${b}–${bins[i+1]}`);

    makeChart('chart-gpa', {
      type: 'bar',
      data: {
        labels: binLabels,
        datasets: [
          { label:'Dropout',  data: binCount(S.dropout_gpa,    bins), backgroundColor:'rgba(255,77,109,0.75)',  borderRadius:4 },
          { label:'Retained', data: binCount(S.no_dropout_gpa, bins), backgroundColor:'rgba(61,224,192,0.55)',  borderRadius:4 }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: baseScales('Count'),
        plugins: { legend:{ labels:{ color:'#e8eaf6', font:LEGEND_FONT } } }
      }
    });

    // 4. Dropout by Backlogs
    makeChart('chart-backlogs', {
      type: 'bar',
      data: {
        labels: S.backlog_stats.map(r => r.backlogs + ' backlog(s)'),
        datasets: [{
          label: 'Dropout Rate (%)',
          data: S.backlog_stats.map(r => r.dropout),
          backgroundColor: S.backlog_stats.map(r =>
            r.dropout < 25 ? 'rgba(34,197,94,0.8)' :
            r.dropout < 50 ? 'rgba(255,182,39,0.8)' : 'rgba(255,77,109,0.8)'
          ),
          borderRadius: 8
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: baseScales('Dropout Rate (%)'),
        plugins: { legend:{display:false}, tooltip:{ callbacks:{ label: c => ` ${c.raw}% dropout rate` } } }
      }
    });

  } catch (e) {
    console.error('Analytics load error:', e);
    document.querySelectorAll('#page-analytics .chart-wrap').forEach(w => {
      w.innerHTML = `<div style="color:var(--danger);padding:2rem;text-align:center">⚠ Failed to load data. Make sure Flask is running.</div>`;
    });
  }
}

// ═══════════════════════════════════════════════════════════════
// PREDICT PAGE
// ═══════════════════════════════════════════════════════════════
async function runPrediction() {
  const btn = document.querySelector('.predict-btn');
  btn.innerHTML = '⏳ Analyzing...';
  btn.disabled = true;

  const payload = {
    age:                   document.getElementById('f-age').value,
    gender:                document.getElementById('f-gender').value,
    family_income:         document.getElementById('f-income').value,
    parent_education:      document.getElementById('f-edu').value,
    distance_from_college: document.getElementById('f-dist').value,
    semester:              document.getElementById('f-sem').value,
    gpa:                   document.getElementById('f-gpa').value,
    attendance_rate:       document.getElementById('f-att').value,
    backlogs:              document.getElementById('f-backlogs').value,
    previous_failures:     document.getElementById('f-failures').value,
    study_hours_per_week:  document.getElementById('f-study').value,
    lab_performance:       document.getElementById('f-lab').value,
    assignment_completion: document.getElementById('f-assign').value,
    mental_health_score:   document.getElementById('f-mh').value,
    peer_support:          document.getElementById('f-peer').value,
    scholarship:           document.getElementById('f-scholarship').checked ? '1' : '0',
    part_time_job:         document.getElementById('f-job').checked ? '1' : '0',
    extracurricular:       document.getElementById('f-extra').checked ? '1' : '0',
    internet_access:       document.getElementById('f-internet').checked ? '1' : '0',
    first_gen_student:     document.getElementById('f-firstgen').checked ? '1' : '0',
  };

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    showResult(data);
  } catch (e) {
    alert('Prediction error: ' + e.message);
  } finally {
    btn.innerHTML = '<span class="btn-icon">◈</span> Analyze & Predict';
    btn.disabled = false;
  }
}

function showResult(data) {
  document.getElementById('result-placeholder').style.display = 'none';
  const rc = document.getElementById('result-content');
  rc.style.display = 'block';

  const prob = data.dropout_probability;
  setText('res-prob', prob + '%');
  const chip = document.getElementById('res-chip');
  chip.textContent = data.risk_level + ' Risk';
  chip.className = 'risk-chip ' + data.risk_level.toLowerCase();

  drawGauge('chart-gauge', prob);

  // Per-model prob bars
  const probDiv = document.getElementById('prob-bars');
  probDiv.innerHTML = '';
  const barColors = { logistic_regression:'#6c63ff', random_forest:'#22c55e', xgboost:'#f59e0b', proposed_ensemble:'#3de0c0' };
  const barLabels = { logistic_regression:'Logistic Regression', random_forest:'Random Forest', xgboost:'XGBoost', proposed_ensemble:'Proposed Ensemble' };
  Object.entries(data.individual_probabilities).forEach(([key, val]) => {
    probDiv.innerHTML += `
      <div class="prob-bar-row">
        <div class="prob-bar-label"><span>${barLabels[key]}</span><span>${val}%</span></div>
        <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${val}%;background:${barColors[key]}"></div></div>
      </div>`;
  });

  // Risk factors
  const fl = document.getElementById('factors-list');
  fl.innerHTML = '';
  if (!data.contributing_factors.length) {
    fl.innerHTML = '<span style="color:var(--muted);font-size:0.85rem">No major risk factors detected.</span>';
  } else {
    data.contributing_factors.forEach(f => {
      fl.innerHTML += `<span class="factor-tag ${f.impact}">⚠ ${f.factor}</span>`;
    });
  }

  setText('rec-text', data.recommendation);
}

function drawGauge(id, pct) {
  const canvas = document.getElementById(id);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const cx = W / 2, cy = H - 14, r = 80;
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, 0, false);
  ctx.strokeStyle = 'rgba(255,255,255,0.08)'; ctx.lineWidth = 14; ctx.lineCap = 'round'; ctx.stroke();
  const angle = Math.PI + (pct / 100) * Math.PI;
  const color = pct < 30 ? '#22c55e' : pct < 60 ? '#f59e0b' : '#ff4d6d';
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, angle, false);
  ctx.strokeStyle = color; ctx.lineWidth = 14; ctx.stroke();
  ctx.save(); ctx.translate(cx, cy); ctx.rotate(angle);
  ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(r-16, 0);
  ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
  ctx.restore();
  ctx.beginPath(); ctx.arc(cx, cy, 5, 0, 2*Math.PI); ctx.fillStyle = '#fff'; ctx.fill();
}

function resetForm() {
  document.getElementById('result-placeholder').style.display = 'block';
  document.getElementById('result-content').style.display = 'none';
}

// ═══════════════════════════════════════════════════════════════
// STUDENTS PAGE
// ═══════════════════════════════════════════════════════════════
let stuPage    = 1;
let stuSortBy  = 'id';
let stuSortDir = 'asc';
let stuTimer   = null;

function debounceStudents() {
  clearTimeout(stuTimer);
  stuTimer = setTimeout(() => loadStudents(1), 350);
}

function sortStudents(col) {
  stuSortDir = (stuSortBy === col && stuSortDir === 'asc') ? 'desc' : 'asc';
  stuSortBy  = col;
  document.querySelectorAll('.sort-arrow').forEach(el => { el.classList.remove('active'); el.textContent = '↕'; });
  const arrow = document.getElementById('sarr-' + col);
  if (arrow) { arrow.classList.add('active'); arrow.textContent = stuSortDir === 'asc' ? '↑' : '↓'; }
  loadStudents(1);
}

async function loadStudents(page) {
  stuPage = page || 1;
  const tbody = document.getElementById('stu-tbody');
  if (tbody) tbody.innerHTML = '<tr><td colspan="12" class="table-loading">Loading…</td></tr>';

  const params = new URLSearchParams({
    page:     stuPage,
    per_page: document.getElementById('stu-perpage')?.value  || 20,
    search:   document.getElementById('stu-search')?.value   || '',
    dropout:  document.getElementById('stu-dropout')?.value  || '',
    income:   document.getElementById('stu-income')?.value   || '',
    gender:   document.getElementById('stu-gender')?.value   || '',
    sort_by:  stuSortBy,
    sort_dir: stuSortDir
  });

  try {
    const res  = await fetch('/api/students?' + params);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    renderStudentTable(data);
    renderPagination(data);

    setText('stu-total-label', data.total.toLocaleString() + ' students found');
    const atRisk = data.students.filter(s => s.dropout === 1).length;
    const safe   = data.students.filter(s => s.dropout === 0).length;
    setText('stu-risk-label', atRisk + ' at-risk on this page');
    setText('stu-safe-label', safe   + ' safe on this page');
  } catch(e) {
    if (tbody) tbody.innerHTML = `<tr><td colspan="12" class="table-loading" style="color:var(--danger)">⚠ Error: ${e.message}</td></tr>`;
    console.error('Students load error:', e);
  }
}

function renderStudentTable(data) {
  const tbody = document.getElementById('stu-tbody');
  if (!tbody) return;
  if (!data.students.length) {
    tbody.innerHTML = '<tr><td colspan="12" class="table-loading">No students match the filters.</td></tr>';
    return;
  }
  tbody.innerHTML = data.students.map(s => {
    const gpaColor  = s.gpa >= 7 ? '#22c55e' : s.gpa >= 5 ? '#f59e0b' : '#ff4d6d';
    const attColor  = s.attendance_rate >= 75 ? '#22c55e' : s.attendance_rate >= 55 ? '#f59e0b' : '#ff4d6d';
    const incCls    = s.family_income === 'Low' ? 'badge-low' : s.family_income === 'Medium' ? 'badge-medium' : 'badge-high';
    const blColor   = s.backlogs > 2 ? 'var(--danger)' : s.backlogs > 0 ? 'var(--warn)' : 'var(--muted)';
    const flColor   = s.previous_failures > 1 ? 'var(--danger)' : s.previous_failures > 0 ? 'var(--warn)' : 'var(--muted)';
    const mhColor   = s.mental_health_score < 40 ? 'var(--danger)' : s.mental_health_score < 60 ? 'var(--warn)' : 'var(--success)';
    const gpaFill   = Math.round((s.gpa / 10) * 100);
    return `<tr>
      <td><span style="font-family:var(--font-mono);color:var(--muted);font-size:0.78rem">#${s.id}</span></td>
      <td>${s.age}</td>
      <td>${s.gender}</td>
      <td>
        <div class="gpa-bar">
          <span style="color:${gpaColor};font-weight:700">${s.gpa}</span>
          <div class="gpa-bar-track"><div class="gpa-bar-fill" style="width:${gpaFill}%;background:${gpaColor}"></div></div>
        </div>
      </td>
      <td><span style="color:${attColor};font-weight:600">${s.attendance_rate}%</span></td>
      <td><span style="color:${blColor}">${s.backlogs}</span></td>
      <td><span style="color:${flColor}">${s.previous_failures}</span></td>
      <td><span class="badge ${incCls}">${s.family_income}</span></td>
      <td><span style="color:${mhColor}">${s.mental_health_score}</span></td>
      <td>${s.study_hours_per_week} hrs</td>
      <td><span class="badge ${s.scholarship ? 'badge-yes' : 'badge-no'}">${s.scholarship ? 'Yes' : 'No'}</span></td>
      <td><span class="badge ${s.dropout ? 'badge-danger' : 'badge-success'}">${s.dropout ? '⚠ At-Risk' : '✓ Safe'}</span></td>
    </tr>`;
  }).join('');
}

function renderPagination(data) {
  const pg = document.getElementById('stu-pagination');
  if (!pg) return;
  const { page, total_pages } = data;
  if (total_pages <= 1) { pg.innerHTML = ''; return; }
  let html = `<button class="pg-btn" onclick="loadStudents(${page-1})" ${page===1?'disabled':''}>‹ Prev</button>`;
  let start = Math.max(1, page-2), end = Math.min(total_pages, start+4);
  start = Math.max(1, end-4);
  if (start > 1) html += `<button class="pg-btn" onclick="loadStudents(1)">1</button><span class="pg-info">…</span>`;
  for (let i = start; i <= end; i++) html += `<button class="pg-btn ${i===page?'active':''}" onclick="loadStudents(${i})">${i}</button>`;
  if (end < total_pages) html += `<span class="pg-info">…</span><button class="pg-btn" onclick="loadStudents(${total_pages})">${total_pages}</button>`;
  html += `<button class="pg-btn" onclick="loadStudents(${page+1})" ${page===total_pages?'disabled':''}>Next ›</button>`;
  html += `<span class="pg-info">Page ${page} of ${total_pages}</span>`;
  pg.innerHTML = html;
}

// ═══════════════════════════════════════════════════════════════
// INIT
// ═══════════════════════════════════════════════════════════════
document.addEventListener('DOMContentLoaded', () => {
  loadDashboard();
});
