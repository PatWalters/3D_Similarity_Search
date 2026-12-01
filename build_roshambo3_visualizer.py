#!/usr/bin/env python3
"""
Build a self-contained interactive HTML visualizer for the ROSHAMBO3 lead-molecule
virtual screening results (211 fragment-to-lead queries × top 10 Enamine Hit Locator
Library hits = 2,110 3D-aligned compound hits).

Features:
- Pre-rendered RDKit Kekulé 2D SVG depictions for every fragment, lead query,
  and Enamine hit (strictly no client-side JS structure drawers or aromatic circles).
- Interactive, drag-resizable 3Dmol.js viewer pane (plus resizable left sidebar and
  fullscreen/expand toggle) with automatic ResizeObserver canvas resizing and padded
  zoom fitting so the entire ligand and hit overlay are always completely visible.
"""

import argparse
from pathlib import Path


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ROSHAMBO3 Lead Screening Explorer — Enamine Hit Locator Library (4.6M Conformers)</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #263349;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #f97316;
    --good: #22c55e;
    --card-bg: #ffffff;
    --card-text: #0f172a;
    --left-width: 310px;
    --right-width: 560px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  body.resizing {
    user-select: none;
    cursor: col-resize !important;
  }
  header {
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 10px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    flex-shrink: 0;
  }
  .title-block h1 {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
  }
  .title-block p {
    font-size: 0.78rem;
    color: var(--muted);
    margin-top: 2px;
  }
  .stats-pills {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .pill {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.76rem;
    color: var(--muted);
  }
  .pill strong { color: var(--accent); font-weight: 600; }

  .workspace {
    display: flex;
    flex: 1;
    min-height: 0;
    width: 100%;
    overflow: hidden;
  }

  /* Resizable Splitters */
  .splitter {
    width: 7px;
    background: var(--border);
    cursor: col-resize;
    flex-shrink: 0;
    position: relative;
    transition: background 0.15s;
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 20;
  }
  .splitter:hover, .splitter.dragging {
    background: var(--accent);
  }
  .splitter::after {
    content: "⋮";
    color: var(--text);
    font-size: 13px;
    line-height: 1;
    opacity: 0.75;
    pointer-events: none;
  }

  /* Left Sidebar: Query List */
  .sidebar {
    width: var(--left-width);
    min-width: 220px;
    max-width: 520px;
    flex-shrink: 0;
    background: var(--panel);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .sidebar-controls {
    padding: 10px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .sidebar-controls input, .sidebar-controls select {
    width: 100%;
    padding: 6px 9px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--bg);
    color: var(--text);
    font-size: 0.8rem;
  }
  .filter-row {
    display: flex;
    gap: 6px;
  }
  .filter-row select { flex: 1; }
  .query-list {
    overflow-y: auto;
    flex: 1;
  }
  .query-item {
    padding: 9px 12px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background 0.12s;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .query-item:hover { background: var(--panel-alt); }
  .query-item.active {
    background: #1d4ed8;
    border-left: 4px solid var(--accent);
  }
  .q-main {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
  }
  .q-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .q-sub {
    font-size: 0.72rem;
    color: var(--muted);
  }
  .query-item.active .q-sub { color: #dbeafe; }
  .q-score-badge {
    background: #0f172a;
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 3px 7px;
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--good);
    flex-shrink: 0;
  }

  /* Center Panel: Query + Top 10 Hit Cards (RDKit Kekulé 2D Depictions) */
  .center-panel {
    flex: 1;
    min-width: 280px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow-y: auto;
    padding: 14px;
    gap: 14px;
  }
  .query-header-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    display: grid;
    grid-template-columns: 1fr auto auto;
    gap: 14px;
    align-items: center;
  }
  @media (max-width: 1350px) {
    .query-header-card {
      grid-template-columns: 1fr;
    }
  }
  .qh-info h2 {
    font-size: 1.0rem;
    font-weight: 700;
    color: var(--accent);
    margin-bottom: 4px;
  }
  .qh-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
    font-size: 0.78rem;
    color: var(--muted);
  }
  .qh-meta span {
    background: var(--panel-alt);
    padding: 2px 8px;
    border-radius: 4px;
    border: 1px solid var(--border);
  }
  .qh-meta a {
    color: var(--accent);
    text-decoration: none;
    font-weight: 600;
  }
  .qh-meta a:hover { text-decoration: underline; }
  .smiles-box {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.72rem;
    background: var(--bg);
    padding: 5px 8px;
    border-radius: 4px;
    border: 1px solid var(--border);
    color: #cbd5e1;
    word-break: break-all;
    margin-top: 4px;
  }
  .svg-card-2d {
    background: var(--card-bg);
    color: var(--card-text);
    border-radius: 6px;
    padding: 6px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    border: 2px solid var(--border);
  }
  .svg-card-2d .cap {
    font-size: 0.7rem;
    font-weight: 700;
    color: #334155;
    margin-bottom: 2px;
  }
  .svg-card-2d svg {
    max-width: 100%;
    height: auto;
    display: block;
  }

  .hits-section-title {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.88rem;
    font-weight: 700;
    color: var(--text);
    flex-wrap: wrap;
    gap: 6px;
  }
  .hits-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(225px, 1fr));
    gap: 11px;
  }
  .hit-card {
    background: var(--panel);
    border: 2px solid var(--border);
    border-radius: 8px;
    padding: 9px;
    cursor: pointer;
    transition: transform 0.1s, border-color 0.12s;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .hit-card:hover {
    border-color: var(--accent);
    transform: translateY(-1px);
  }
  .hit-card.selected {
    border-color: var(--accent-2);
    box-shadow: 0 0 0 2px rgba(249, 115, 22, 0.35);
  }
  .hit-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .rank-tag {
    background: var(--accent-2);
    color: #fff;
    font-weight: 700;
    font-size: 0.73rem;
    padding: 2px 7px;
    border-radius: 4px;
  }
  .cat-id {
    font-weight: 700;
    font-size: 0.82rem;
    color: var(--accent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .hit-svg-wrap {
    background: #ffffff;
    border-radius: 5px;
    padding: 4px;
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 155px;
  }
  .hit-svg-wrap svg {
    max-width: 100%;
    height: auto;
  }
  .score-bars {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px;
    text-align: center;
  }
  .s-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 3px 4px;
  }
  .s-box .lbl {
    font-size: 0.65rem;
    color: var(--muted);
    display: block;
  }
  .s-box .val {
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text);
  }
  .s-box.combo .val { color: var(--good); }
  .s-box.shape .val { color: var(--accent); }
  .s-box.color .val { color: #f472b6; }
  .hit-props {
    font-size: 0.7rem;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }

  /* Right Panel: Interactive Resizable 3Dmol.js Alignment Viewer */
  .right-panel {
    width: var(--right-width);
    min-width: 320px;
    max-width: 85vw;
    flex-shrink: 0;
    background: var(--panel);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .right-panel.maximized {
    position: fixed;
    top: 54px;
    right: 0;
    bottom: 0;
    left: 0;
    width: 100vw !important;
    max-width: 100vw !important;
    z-index: 100;
  }
  .viewer-header {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex-shrink: 0;
  }
  .viewer-header-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .viewer-header h3 {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text);
  }
  .resize-hint {
    font-size: 0.71rem;
    color: var(--accent);
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 2px 7px;
    border-radius: 4px;
    white-space: nowrap;
  }
  .legend-row {
    display: flex;
    gap: 14px;
    font-size: 0.76rem;
    align-items: center;
    flex-wrap: wrap;
  }
  .dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 5px;
  }
  .dot-query { background: #22d3ee; }
  .dot-hit { background: #f97316; }
  .viewer-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 2px;
  }
  .btn {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 4px 9px;
    border-radius: 5px;
    font-size: 0.74rem;
    cursor: pointer;
    font-weight: 600;
  }
  .btn:hover { border-color: var(--accent); }
  .btn.active {
    background: #0284c7;
    border-color: var(--accent);
  }
  .viewer-body {
    flex: 1;
    min-height: 280px;
    position: relative;
    background: #090d16;
    overflow: hidden;
  }
  #mol3d-container {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
  }
  .hit-detail-footer {
    padding: 10px 12px;
    border-top: 1px solid var(--border);
    font-size: 0.76rem;
    background: var(--bg);
    display: flex;
    flex-direction: column;
    gap: 5px;
    flex-shrink: 0;
  }
  .hit-detail-footer .row {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px;
  }
</style>
</head>
<body>

<header>
  <div class="title-block">
    <h1>ROSHAMBO3 3D Shape &amp; Color Virtual Screening Explorer</h1>
    <p>211 Fragment-to-Lead Queries Screened Against Enamine Hit Locator Library (460,144 Compounds · 4,601,440 GPU Conformers)</p>
  </div>
  <div class="stats-pills" id="header-stats"></div>
</header>

<div class="workspace" id="workspace">
  <!-- Left Sidebar: Queries -->
  <div class="sidebar" id="left-pane">
    <div class="sidebar-controls">
      <input type="text" id="search-input" placeholder="Search Query ID, PDB (e.g. 8HVA), Enamine ID, SMILES...">
      <div class="filter-row">
        <select id="year-filter">
          <option value="ALL">All Years</option>
        </select>
        <select id="sort-select">
          <option value="top1_desc">Sort: Best T_combo ↓</option>
          <option value="shape_desc">Sort: Best T_shape ↓</option>
          <option value="color_desc">Sort: Best T_color ↓</option>
          <option value="idx_asc">Sort: Table Order ↑</option>
        </select>
      </div>
    </div>
    <div class="query-list" id="query-list"></div>
  </div>

  <!-- Left Splitter -->
  <div class="splitter" id="splitter-left" title="Drag to resize query list"></div>

  <!-- Center Panel: 2D RDKit Kekulé Structures -->
  <div class="center-panel" id="center-pane">
    <div class="query-header-card" id="query-header"></div>
    <div class="hits-section-title">
      <span id="hits-title">Top 10 Most Similar Enamine Hit Locator Compounds (ROSHAMBO3 Combo Mode)</span>
      <span style="font-size:0.75rem;color:var(--muted);">Click any hit card to inspect its 3D pose alignment →</span>
    </div>
    <div class="hits-grid" id="hits-grid"></div>
  </div>

  <!-- Right Splitter (Resizes 3D Pane) -->
  <div class="splitter" id="splitter-right" title="Drag left/right to resize 3D viewer pane"></div>

  <!-- Right Panel: 3Dmol.js Aligned Pose Overlay -->
  <div class="right-panel" id="right-pane">
    <div class="viewer-header">
      <div class="viewer-header-top">
        <h3 id="viewer-title">3D ROSHAMBO3 Aligned Pose Overlay</h3>
        <span class="resize-hint">↔ Drag splitter to resize</span>
      </div>
      <div class="legend-row">
        <span><i class="dot dot-query"></i><strong>Lead Query</strong> (Cyan Sticks)</span>
        <span><i class="dot dot-hit"></i><strong>Enamine Hit</strong> (Orange Sticks)</span>
      </div>
      <div class="viewer-toolbar">
        <button class="btn active" id="btn-both" onclick="setVisMode('both')">Overlay Both</button>
        <button class="btn" id="btn-query" onclick="setVisMode('query')">Lead Only</button>
        <button class="btn" id="btn-hit" onclick="setVisMode('hit')">Hit Only</button>
        <button class="btn" id="btn-surf" onclick="toggleSurface()">Shape Surface</button>
        <button class="btn" id="btn-spin" onclick="toggleSpin()">Spin</button>
        <button class="btn" onclick="fitFullLigand()">Fit Full Ligand</button>
        <button class="btn" id="btn-max" onclick="toggleMaximize3D()">⛶ Expand 3D</button>
      </div>
    </div>
    <div class="viewer-body" id="viewer-body">
      <div id="mol3d-container"></div>
    </div>
    <div class="hit-detail-footer" id="hit-detail-footer"></div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

let filteredQueries = [...DATA.queries];
let currentQuery = DATA.queries[0];
let currentHitIdx = 0;
let viewer3d = null;
let visMode = 'both';
let showSurface = false;
let isSpinning = false;
let isMaximized3D = false;

function init() {
  // Populate stats pills
  const statsEl = document.getElementById('header-stats');
  statsEl.innerHTML = `
    <div class="pill">Queries: <strong>${DATA.n_queries}</strong> (${DATA.n_unique_lead_smiles} unique leads)</div>
    <div class="pill">Corpus: <strong>${DATA.corpus_molecules.toLocaleString()}</strong> mols / <strong>${DATA.corpus_conformers.toLocaleString()}</strong> confs</div>
    <div class="pill">Mean Top-1 T<sub>combo</sub>: <strong>${DATA.mean_top1_combo.toFixed(3)}</strong> (Max: <strong>${DATA.max_top1_combo.toFixed(3)}</strong>)</div>
    <div class="pill">Backend: <strong>${DATA.backend.toUpperCase()}</strong> (${DATA.screen_time_s}s)</div>
  `;

  // Populate years
  const years = [...new Set(DATA.queries.map(q => q.year))].sort((a, b) => b - a);
  const yearSel = document.getElementById('year-filter');
  years.forEach(y => {
    const opt = document.createElement('option');
    opt.value = String(y);
    opt.textContent = `Year: ${y}`;
    yearSel.appendChild(opt);
  });

  document.getElementById('search-input').addEventListener('input', applyFilters);
  document.getElementById('year-filter').addEventListener('change', applyFilters);
  document.getElementById('sort-select').addEventListener('change', applyFilters);

  // Initialize 3Dmol viewer
  const container = document.getElementById('mol3d-container');
  viewer3d = $3Dmol.createViewer(container, {
    backgroundColor: '#090d16',
    antialias: true
  });

  setupSplitters();
  setupResizeObserver();
  applyFilters();
}

function fitFullLigand() {
  if (!viewer3d) return;
  viewer3d.resize();
  viewer3d.zoomTo();
  // Zoom out slightly (factor 0.82) so elongated/large ligands never clip at the edges of the 3D pane
  viewer3d.zoom(0.82);
  viewer3d.render();
}

function setupResizeObserver() {
  const viewerBody = document.getElementById('viewer-body');
  if (!window.ResizeObserver || !viewerBody) return;
  let rafId = null;
  const ro = new ResizeObserver(() => {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(() => {
      if (viewer3d) {
        viewer3d.resize();
        viewer3d.zoomTo();
        viewer3d.zoom(0.82);
        viewer3d.render();
      }
    });
  });
  ro.observe(viewerBody);
}

function setupSplitters() {
  const leftSplitter = document.getElementById('splitter-left');
  const rightSplitter = document.getElementById('splitter-right');
  let activeDrag = null;

  leftSplitter.addEventListener('mousedown', (e) => {
    e.preventDefault();
    activeDrag = 'left';
    leftSplitter.classList.add('dragging');
    document.body.classList.add('resizing');
  });

  rightSplitter.addEventListener('mousedown', (e) => {
    e.preventDefault();
    activeDrag = 'right';
    rightSplitter.classList.add('dragging');
    document.body.classList.add('resizing');
  });

  window.addEventListener('mousemove', (e) => {
    if (!activeDrag) return;
    if (activeDrag === 'left') {
      const newLeft = Math.min(520, Math.max(220, e.clientX));
      document.documentElement.style.setProperty('--left-width', `${newLeft}px`);
    } else if (activeDrag === 'right') {
      const newRight = Math.min(window.innerWidth * 0.78, Math.max(320, window.innerWidth - e.clientX));
      document.documentElement.style.setProperty('--right-width', `${newRight}px`);
    }
  });

  window.addEventListener('mouseup', () => {
    if (!activeDrag) return;
    activeDrag = null;
    leftSplitter.classList.remove('dragging');
    rightSplitter.classList.remove('dragging');
    document.body.classList.remove('resizing');
    fitFullLigand();
  });
}

function toggleMaximize3D() {
  const rightPane = document.getElementById('right-pane');
  const btn = document.getElementById('btn-max');
  isMaximized3D = !isMaximized3D;
  rightPane.classList.toggle('maximized', isMaximized3D);
  btn.classList.toggle('active', isMaximized3D);
  btn.textContent = isMaximized3D ? '✕ Exit Full 3D' : '⛶ Expand 3D';
  setTimeout(fitFullLigand, 30);
}

function applyFilters() {
  const qStr = document.getElementById('search-input').value.trim().toLowerCase();
  const yearVal = document.getElementById('year-filter').value;
  const sortVal = document.getElementById('sort-select').value;

  filteredQueries = DATA.queries.filter(q => {
    if (yearVal !== 'ALL' && String(q.year) !== yearVal) return false;
    if (!qStr) return true;
    if (q.query_id.toLowerCase().includes(qStr)) return true;
    if (q.lead_pdb && q.lead_pdb.toLowerCase().includes(qStr)) return true;
    if (q.frag_pdb && q.frag_pdb.toLowerCase().includes(qStr)) return true;
    if (q.lead_smiles.toLowerCase().includes(qStr)) return true;
    if (q.hits.some(h => h.catalog_id.toLowerCase().includes(qStr) || h.smiles.toLowerCase().includes(qStr))) return true;
    return false;
  });

  if (sortVal === 'top1_desc') {
    filteredQueries.sort((a, b) => b.top1_combo - a.top1_combo);
  } else if (sortVal === 'shape_desc') {
    filteredQueries.sort((a, b) => b.top1_shape - a.top1_shape);
  } else if (sortVal === 'color_desc') {
    filteredQueries.sort((a, b) => b.top1_color - a.top1_color);
  } else {
    filteredQueries.sort((a, b) => a.query_index - b.query_index);
  }

  renderQueryList();
  if (filteredQueries.length > 0) {
    if (!filteredQueries.includes(currentQuery)) {
      selectQuery(filteredQueries[0].query_index, 0);
    } else {
      selectQuery(currentQuery.query_index, currentHitIdx);
    }
  }
}

function renderQueryList() {
  const listEl = document.getElementById('query-list');
  listEl.innerHTML = '';
  filteredQueries.forEach(q => {
    const div = document.createElement('div');
    div.className = 'query-item' + (currentQuery && currentQuery.query_index === q.query_index ? ' active' : '');
    const pdbInfo = q.lead_pdb && q.lead_pdb !== 'NA' ? `Lead PDB: ${q.lead_pdb}` : (q.frag_pdb && q.frag_pdb !== 'NA' ? `Frag PDB: ${q.frag_pdb}` : 'No PDB');
    div.innerHTML = `
      <div class="q-main">
        <div class="q-title">${q.query_id}</div>
        <div class="q-sub">${q.year} #${q.table_entry} · ${pdbInfo} · Top: ${q.top1_id}</div>
      </div>
      <div class="q-score-badge">${q.top1_combo.toFixed(3)}</div>
    `;
    div.onclick = () => selectQuery(q.query_index, 0);
    listEl.appendChild(div);
  });
}

function selectQuery(queryIndex, hitIdx = 0) {
  currentQuery = DATA.queries.find(q => q.query_index === queryIndex) || DATA.queries[0];
  currentHitIdx = hitIdx;
  renderQueryList();
  renderQueryHeader();
  renderHitsGrid();
  render3DAlignment();
}

function renderQueryHeader() {
  const q = currentQuery;
  const el = document.getElementById('query-header');
  const leadPdbHtml = (q.lead_pdb && q.lead_pdb !== 'NA' && q.lead_pdb !== 'NS')
    ? `<a href="https://www.rcsb.org/structure/${q.lead_pdb.split(',')[0].trim()}" target="_blank">${q.lead_pdb}</a>`
    : 'N/A';
  const fragPdbHtml = (q.frag_pdb && q.frag_pdb !== 'NA')
    ? `<a href="https://www.rcsb.org/structure/${q.frag_pdb.split(',')[0].trim()}" target="_blank">${q.frag_pdb}</a>`
    : 'N/A';

  el.innerHTML = `
    <div class="qh-info">
      <h2>${q.query_id} (Year ${q.year}, Table Entry #${q.table_entry})</h2>
      <div class="qh-meta">
        <span>Lead PDB: ${leadPdbHtml}</span>
        <span>Frag PDB: ${fragPdbHtml}</span>
        <span>HAC: <strong>${q.props.hac}</strong></span>
        <span>MW: <strong>${q.props.mw}</strong></span>
        <span>cLogP: <strong>${q.props.clogp}</strong></span>
        <span>TPSA: <strong>${q.props.tpsa} Å²</strong></span>
        <span>RotB: <strong>${q.props.rotb}</strong></span>
      </div>
      <div style="font-size:0.72rem;color:var(--muted);">Protonated Lead SMILES (pH 7.0, MolSanitizer):</div>
      <div class="smiles-box">${q.protonated_lead_smiles}</div>
      <div style="font-size:0.72rem;color:var(--muted);margin-top:5px;">Original Fragment SMILES:</div>
      <div class="smiles-box">${q.frag_smiles}</div>
    </div>
    <div class="svg-card-2d">
      <div class="cap">Starting Fragment (2D Kekulé)</div>
      ${q.frag_svg}
    </div>
    <div class="svg-card-2d" style="border-color:var(--accent);">
      <div class="cap">Lead Query Molecule (2D Kekulé)</div>
      ${q.lead_svg}
    </div>
  `;
}

function renderHitsGrid() {
  const q = currentQuery;
  const gridEl = document.getElementById('hits-grid');
  gridEl.innerHTML = '';

  q.hits.forEach((h, idx) => {
    const card = document.createElement('div');
    card.className = 'hit-card' + (idx === currentHitIdx ? ' selected' : '');
    card.innerHTML = `
      <div class="hit-card-top">
        <span class="rank-tag">Rank #${h.rank}</span>
        <span class="cat-id">${h.catalog_id}</span>
      </div>
      <div class="hit-svg-wrap">${h.svg}</div>
      <div class="score-bars">
        <div class="s-box combo"><span class="lbl">T_combo</span><span class="val">${h.t_combo.toFixed(3)}</span></div>
        <div class="s-box shape"><span class="lbl">T_shape</span><span class="val">${h.t_shape.toFixed(3)}</span></div>
        <div class="s-box color"><span class="lbl">T_color</span><span class="val">${h.t_color.toFixed(3)}</span></div>
      </div>
      <div class="hit-props">
        <span>MW: ${h.mw}</span>
        <span>cLogP: ${h.clogp}</span>
        <span>HAC: ${h.hac}</span>
        <span>Conf #${h.conf_idx}</span>
      </div>
    `;
    card.onclick = () => {
      currentHitIdx = idx;
      renderHitsGrid();
      render3DAlignment();
    };
    gridEl.appendChild(card);
  });
}

function render3DAlignment() {
  if (!viewer3d || !currentQuery) return;
  const q = currentQuery;
  const h = q.hits[currentHitIdx];
  if (!h) return;

  document.getElementById('viewer-title').textContent =
    `3D Pose Overlay: ${q.query_id} vs. ${h.catalog_id} (Rank #${h.rank}, T_combo = ${h.t_combo.toFixed(3)})`;

  viewer3d.removeAllModels();
  viewer3d.removeAllSurfaces();

  if (visMode === 'both' || visMode === 'query') {
    const mQuery = viewer3d.addModel(q.lead_sdf, 'sdf');
    viewer3d.setStyle({model: mQuery}, {
      stick: {radius: 0.22, colorscheme: 'cyanCarbon'}
    });
    if (showSurface) {
      viewer3d.addSurface($3Dmol.SurfaceType.VDW, {
        opacity: 0.28,
        color: '#22d3ee'
      }, {model: mQuery});
    }
  }

  if (visMode === 'both' || visMode === 'hit') {
    const mHit = viewer3d.addModel(h.sdf, 'sdf');
    viewer3d.setStyle({model: mHit}, {
      stick: {radius: 0.18, colorscheme: 'orangeCarbon'}
    });
    if (showSurface && visMode === 'hit') {
      viewer3d.addSurface($3Dmol.SurfaceType.VDW, {
        opacity: 0.35,
        color: '#f97316'
      }, {model: mHit});
    }
  }

  fitFullLigand();

  const footer = document.getElementById('hit-detail-footer');
  footer.innerHTML = `
    <div class="row">
      <span><strong>Selected Hit:</strong> ${h.catalog_id} (Conformer #${h.conf_idx})</span>
      <span><strong>T<sub>combo</sub>:</strong> ${h.t_combo.toFixed(4)} | <strong>T<sub>shape</sub>:</strong> ${h.t_shape.toFixed(4)} | <strong>T<sub>color</sub>:</strong> ${h.t_color.toFixed(4)}</span>
    </div>
    <div class="smiles-box" style="margin-top:2px;">${h.smiles}</div>
  `;
}

function setVisMode(mode) {
  visMode = mode;
  document.getElementById('btn-both').classList.toggle('active', mode === 'both');
  document.getElementById('btn-query').classList.toggle('active', mode === 'query');
  document.getElementById('btn-hit').classList.toggle('active', mode === 'hit');
  render3DAlignment();
}

function toggleSurface() {
  showSurface = !showSurface;
  document.getElementById('btn-surf').classList.toggle('active', showSurface);
  render3DAlignment();
}

function toggleSpin() {
  isSpinning = !isSpinning;
  document.getElementById('btn-spin').classList.toggle('active', isSpinning);
  if (viewer3d) viewer3d.spin(isSpinning ? 'y' : false);
}

window.addEventListener('DOMContentLoaded', init);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Build interactive HTML visualizer for ROSHAMBO3 lead hits.")
    parser.add_argument("--json", type=Path, default=Path("lead_roshambo3_results.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with open(args.json, "r", encoding="utf-8") as f:
        payload_text = f.read()

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote interactive HTML visualizer to {args.out} ({args.out.stat().st_size / (1024*1024):.2f} MB).")


if __name__ == "__main__":
    main()
