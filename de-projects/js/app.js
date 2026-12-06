/**
 * Enterprise Data Engineering Production Projects Hub - UI Application Controller
 */

(function () {
  'use strict';

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  const AppState = {
    currentSlug: 'fintech-cdc-streaming',
    currentModuleId: 'overview',
    selectedFlowId: 'normal',
    animationPlaying: true,
    selectedNodeId: null,
    selectedConsoleStepIndex: 0,
    selectedFileByModule: {
      dockerSandbox: 0,
      terraformIaC: 0,
      codebase: 0,
      testingSuite: 0
    },
    qaCategoryFilter: 'ALL',
    theme: 'dark'
  };

  const App = {
    init() {
      this.cacheDOM();
      this.loadTheme();
      this.resolveInitialRoute();
      this.bindGlobalEvents();
      this.renderAll();
    },

    cacheDOM() {
      this.dom = {
        selectorBar: document.getElementById('project-selector-bar'),
        moduleNavList: document.getElementById('module-nav-list'),
        stackChips: document.getElementById('sidebar-stack-chips'),
        heroBanner: document.getElementById('project-hero-banner'),
        contentArea: document.getElementById('module-content-area'),
        searchModal: document.getElementById('search-modal'),
        searchInput: document.getElementById('search-modal-input'),
        searchResults: document.getElementById('search-results-list'),
        btnSearchOpen: document.getElementById('btn-search-modal'),
        btnSearchClose: document.getElementById('btn-close-search'),
        btnTheme: document.getElementById('btn-toggle-theme'),
        btnPrint: document.getElementById('btn-print-project'),
        btnExportMd: document.getElementById('btn-export-markdown'),
        toast: document.getElementById('app-toast')
      };
    },

    loadTheme() {
      try {
        const saved = localStorage.getItem('de_projects_theme');
        if (saved === 'light' || saved === 'dark') {
          AppState.theme = saved;
        }
      } catch (e) {}
      document.documentElement.setAttribute('data-theme', AppState.theme);
    },

    toggleTheme() {
      AppState.theme = AppState.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', AppState.theme);
      try { localStorage.setItem('de_projects_theme', AppState.theme); } catch (e) {}
    },

    resolveInitialRoute() {
      const reg = window.DE_PROJECTS_REGISTRY;
      if (!reg) return;

      if (window.INITIAL_PROJECT_SLUG && reg.getProject(window.INITIAL_PROJECT_SLUG)) {
        AppState.currentSlug = window.INITIAL_PROJECT_SLUG;
      }
      this.parseHash();
    },

    parseHash() {
      const reg = window.DE_PROJECTS_REGISTRY;
      if (!reg) return;
      const hash = window.location.hash || '';
      const projMatch = hash.match(/#project\/([a-z0-9-]+)/i);
      if (projMatch && reg.getProject(projMatch[1])) {
        if (AppState.currentSlug !== projMatch[1]) {
          AppState.currentSlug = projMatch[1];
          this.resetPerProjectState();
        }
      }
      const modMatch = hash.match(/\/module\/([a-zA-Z0-9_]+)/);
      if (modMatch) {
        const validMod = reg.getModuleDefinitions().find(m => m.id === modMatch[1]);
        if (validMod) AppState.currentModuleId = validMod.id;
      }
    },

    resetPerProjectState() {
      const proj = this.getActiveProject();
      AppState.selectedConsoleStepIndex = 0;
      AppState.qaCategoryFilter = 'ALL';
      AppState.selectedFileByModule = { dockerSandbox: 0, terraformIaC: 0, codebase: 0, testingSuite: 0 };
      if (proj && proj.architecture) {
        AppState.selectedFlowId = proj.architecture.flows[0].id;
        AppState.selectedNodeId = proj.architecture.nodes[0].id;
      }
    },

    getActiveProject() {
      return window.DE_PROJECTS_REGISTRY.getProject(AppState.currentSlug);
    },

    navigateTo(slug, moduleId, subTarget) {
      const reg = window.DE_PROJECTS_REGISTRY;
      if (!reg.getProject(slug)) return;
      if (AppState.currentSlug !== slug) {
        AppState.currentSlug = slug;
        this.resetPerProjectState();
      }
      if (moduleId) {
        AppState.currentModuleId = moduleId;
      }
      if (subTarget) {
        if (subTarget.startsWith('step-')) {
          const stepIdx = parseInt(subTarget.replace('step-', ''), 10) - 1;
          if (!isNaN(stepIdx)) AppState.selectedConsoleStepIndex = stepIdx;
        } else if (moduleId === 'codebase') {
          const proj = this.getActiveProject();
          const fIdx = proj.codebase.files.findIndex(f => f.path === subTarget);
          if (fIdx >= 0) AppState.selectedFileByModule.codebase = fIdx;
        }
      }
      window.location.hash = `#project/${AppState.currentSlug}/module/${AppState.currentModuleId}`;
      this.renderAll();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    },

    showToast(msg) {
      if (!this.dom.toast) return;
      this.dom.toast.textContent = msg;
      this.dom.toast.classList.add('show');
      clearTimeout(this._toastTimer);
      this._toastTimer = setTimeout(() => {
        this.dom.toast.classList.remove('show');
      }, 2400);
    },

    copyText(text, label) {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(() => this.showToast(`Copied ${label || 'to clipboard'}!`));
      } else {
        const ta = document.createElement('textarea');
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
        this.showToast(`Copied ${label || 'to clipboard'}!`);
      }
    },

    downloadTextFile(filename, content) {
      const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      this.showToast(`Downloaded ${filename}`);
    },

    exportProjectMarkdown() {
      const p = this.getActiveProject();
      if (!p) return;
      const lines = [];
      lines.push(`# ${p.title}`);
      lines.push(`**Domain:** ${p.domain} | **Target Level:** ${p.difficulty}`);
      lines.push(`**Stack:** ${p.stack.join(' • ')}`);
      lines.push(`\n## 1. Executive Overview & Plain-English Analogy`);
      lines.push(`### Business Problem\n${p.overview.businessProblem}`);
      lines.push(`### Intuitive Analogy\n${p.overview.plainEnglishAnalogy}`);
      lines.push(`\n### Life of a Single Record Journey`);
      p.overview.recordJourney.forEach(r => {
        lines.push(`- **${r.stage} (${r.component})**: ${r.plainEnglish}\n  \`${r.payloadSnapshot}\``);
      });
      lines.push(`\n## 2. Project-Specific AWS Console Walkthrough`);
      p.consoleSteps.forEach(s => {
        lines.push(`### Step ${s.stepNumber}: ${s.service} — ${s.stepTitle}`);
        lines.push(`*Console Path:* \`${s.consolePath}\``);
        s.fields.forEach(f => {
          lines.push(`- **${f.label}** = \`${f.recommendedValue}\``);
          lines.push(`  - *Why ONLY this option:* ${f.whyOnlyThisOption}`);
          lines.push(`  - *What breaks if alternative selected:* ${f.alternativePitfall}`);
        });
      });
      lines.push(`\n## 3. Production Codebase & Sandbox Scripts`);
      const allFiles = [
        ...(p.dockerSandbox.files || []),
        ...(p.terraformIaC.files || []),
        ...(p.codebase.files || []),
        ...(p.testingSuite.files || [])
      ];
      allFiles.forEach(f => {
        lines.push(`\n### File: \`${f.path}\`\n*Purpose:* ${f.purpose}\n\`\`\`${f.language}\n${f.content}\n\`\`\``);
      });
      lines.push(`\n## 4. Interview Defense Q&As`);
      lines.push(`**2-Minute Pitch:** ${p.interviewPlaybook.elevatorPitch}\n`);
      p.interviewPlaybook.deepDiveQAs.forEach((qa, idx) => {
        lines.push(`**Q${idx + 1} (${qa.category}):** ${qa.question}\n> ${qa.answer}\n`);
      });

      this.downloadTextFile(`${p.slug}_complete_documentation.md`, lines.join('\n'));
    },

    bindGlobalEvents() {
      window.addEventListener('hashchange', () => {
        this.parseHash();
        this.renderAll();
      });

      if (this.dom.btnTheme) {
        this.dom.btnTheme.addEventListener('click', () => this.toggleTheme());
      }
      if (this.dom.btnPrint) {
        this.dom.btnPrint.addEventListener('click', () => window.print());
      }
      if (this.dom.btnExportMd) {
        this.dom.btnExportMd.addEventListener('click', () => this.exportProjectMarkdown());
      }

      // Search Modal
      const openSearch = () => {
        this.dom.searchModal.classList.add('open');
        setTimeout(() => this.dom.searchInput.focus(), 50);
      };
      const closeSearch = () => {
        this.dom.searchModal.classList.remove('open');
      };

      if (this.dom.btnSearchOpen) this.dom.btnSearchOpen.addEventListener('click', openSearch);
      if (this.dom.btnSearchClose) this.dom.btnSearchClose.addEventListener('click', closeSearch);
      if (this.dom.searchModal) {
        this.dom.searchModal.addEventListener('click', (e) => {
          if (e.target === this.dom.searchModal) closeSearch();
        });
      }

      document.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
          e.preventDefault();
          openSearch();
        } else if (e.key === 'Escape') {
          closeSearch();
        }
      });

      if (this.dom.searchInput) {
        this.dom.searchInput.addEventListener('input', (e) => {
          this.renderSearchResults(e.target.value);
        });
      }
    },

    renderSearchResults(query) {
      const results = window.DE_PROJECTS_REGISTRY.searchAll(query);
      if (!query.trim()) {
        this.dom.searchResults.innerHTML = `<div style="padding:1.25rem; text-align:center; color:var(--text-muted); font-size:0.86rem;">Type keywords across all 4 projects, Terraform, SQL, PySpark, AWS Console steps, or Interview Q&As...</div>`;
        return;
      }
      if (results.length === 0) {
        this.dom.searchResults.innerHTML = `<div style="padding:1.25rem; text-align:center; color:var(--text-muted); font-size:0.86rem;">No matching configurations or code found for "<strong>${escapeHtml(query)}</strong>".</div>`;
        return;
      }

      this.dom.searchResults.innerHTML = results.map((r, i) => `
        <button class="search-result-item" data-idx="${i}">
          <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:var(--accent-cyan); font-weight:700; margin-bottom:2px;">
            <span>${escapeHtml(r.projectTitle)} &rsaquo; ${escapeHtml(r.moduleTitle)}</span>
          </div>
          <div style="font-weight:700; font-size:0.9rem; color:var(--text-primary);">${escapeHtml(r.matchTitle)}</div>
          <div style="font-size:0.78rem; color:var(--text-muted); margin-top:2px;">${escapeHtml(r.snippet)}</div>
        </button>
      `).join('');

      this.dom.searchResults.querySelectorAll('.search-result-item').forEach(btn => {
        btn.addEventListener('click', () => {
          const item = results[parseInt(btn.getAttribute('data-idx'), 10)];
          this.dom.searchModal.classList.remove('open');
          this.navigateTo(item.projectSlug, item.moduleId, item.subTarget);
        });
      });
    },

    renderAll() {
      const proj = this.getActiveProject();
      if (!proj) return;
      document.title = `${proj.shortTitle} — Enterprise DE Production Projects`;

      if (!AppState.selectedNodeId && proj.architecture && proj.architecture.nodes.length > 0) {
        AppState.selectedNodeId = proj.architecture.nodes[0].id;
      }
      if (!AppState.selectedFlowId && proj.architecture && proj.architecture.flows.length > 0) {
        AppState.selectedFlowId = proj.architecture.flows[0].id;
      }

      this.renderProjectSelector();
      this.renderSidebar();
      this.renderHero(proj);
      this.renderActiveModule(proj);
    },

    renderProjectSelector() {
      const allProjects = window.DE_PROJECTS_REGISTRY.getAllProjects();
      const pillsHtml = allProjects.map(p => {
        const isActive = p.slug === AppState.currentSlug ? 'active' : '';
        return `
          <a href="#project/${p.slug}/module/overview" class="proj-pill ${isActive}" data-slug="${p.slug}">
            <span class="proj-num-tag">P${p.number}</span>
            <span>${escapeHtml(p.shortTitle.replace(/^P\d+:\s*/, ''))}</span>
          </a>
        `;
      }).join('');
      this.dom.selectorBar.innerHTML = `<span class="project-selector-label">Dedicated Project Pages:</span>` + pillsHtml;

      this.dom.selectorBar.querySelectorAll('.proj-pill').forEach(pill => {
        pill.addEventListener('click', (e) => {
          e.preventDefault();
          this.navigateTo(pill.getAttribute('data-slug'), 'overview');
        });
      });
    },

    renderSidebar() {
      const mods = window.DE_PROJECTS_REGISTRY.getModuleDefinitions();
      const proj = this.getActiveProject();

      this.dom.moduleNavList.innerHTML = mods.map(m => {
        const isActive = m.id === AppState.currentModuleId ? 'active' : '';
        return `
          <li>
            <button class="module-nav-btn ${isActive}" data-mod="${m.id}">
              <span class="mod-num">${m.num}</span>
              <span>${m.icon} ${escapeHtml(m.shortTitle)}</span>
            </button>
          </li>
        `;
      }).join('');

      this.dom.moduleNavList.querySelectorAll('.module-nav-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          this.navigateTo(AppState.currentSlug, btn.getAttribute('data-mod'));
        });
      });

      this.dom.stackChips.innerHTML = (proj.stack || []).map(s => `<span class="stack-chip">${escapeHtml(s)}</span>`).join('');
    },

    renderHero(proj) {
      const kpisHtml = (proj.kpis || []).map(k => `
        <div class="kpi-card">
          <div class="kpi-label">${escapeHtml(k.label)}</div>
          <div class="kpi-value">${escapeHtml(k.value)}</div>
          <div class="kpi-note">${escapeHtml(k.note)}</div>
        </div>
      `).join('');

      this.dom.heroBanner.innerHTML = `
        <div class="project-badges-row">
          <span class="badge badge-prod">Production Case Study #${proj.number}</span>
          <span class="badge badge-domain">${escapeHtml(proj.domain)}</span>
          <span class="badge badge-level">${escapeHtml(proj.difficulty)}</span>
        </div>
        <h1>${escapeHtml(proj.title)}</h1>
        <p class="project-subtitle">${escapeHtml(proj.subtitle)}</p>
        <div class="kpi-grid">${kpisHtml}</div>
      `;
    },

    renderActiveModule(proj) {
      const modId = AppState.currentModuleId;
      const modDef = window.DE_PROJECTS_REGISTRY.getModuleDefinitions().find(m => m.id === modId);
      const headerHtml = `
        <div class="module-header">
          <h2><span>${modDef.icon}</span> <span>Module ${modDef.num}: ${escapeHtml(modDef.title)}</span></h2>
          <div style="display:flex; gap:8px;">
            ${modDef.num > 1 ? `<button class="btn" id="btn-prev-mod">&larr; Prev Module</button>` : ''}
            ${modDef.num < 8 ? `<button class="btn btn-primary" id="btn-next-mod">Next Module &rarr;</button>` : ''}
          </div>
        </div>
      `;

      let bodyHtml = '';
      if (modId === 'overview') bodyHtml = this.buildOverviewHtml(proj);
      else if (modId === 'architecture') bodyHtml = this.buildArchitectureHtml(proj);
      else if (modId === 'consoleSteps') bodyHtml = this.buildConsoleStepsHtml(proj);
      else if (['dockerSandbox', 'terraformIaC', 'codebase', 'testingSuite'].includes(modId)) {
        bodyHtml = this.buildFileModuleHtml(proj, modId);
      } else if (modId === 'interviewPlaybook') {
        bodyHtml = this.buildInterviewHtml(proj);
      }

      this.dom.contentArea.innerHTML = headerHtml + bodyHtml;
      this.bindModuleInteractions(proj, modId, modDef);
    },

    buildOverviewHtml(proj) {
      const ov = proj.overview;
      const decisionsRows = (ov.architectureDecisionsSummary || []).map(d => `
        <tr>
          <td style="font-weight:700; color:var(--accent-emerald);">${escapeHtml(d.choice)}</td>
          <td style="color:var(--text-muted);">${escapeHtml(d.insteadOf)}</td>
          <td>${escapeHtml(d.reason)}</td>
        </tr>
      `).join('');

      const costRows = (ov.monthlyCostBreakdown || []).map(c => `
        <tr>
          <td style="font-weight:700;">${escapeHtml(c.service)}</td>
          <td><code>${escapeHtml(c.spec)}</code></td>
          <td style="font-weight:800; color:var(--accent-cyan);">${escapeHtml(c.monthlyCost)}</td>
          <td>${escapeHtml(c.optimizationNote)}</td>
        </tr>
      `).join('');

      const journeyHtml = (ov.recordJourney || []).map(r => `
        <div class="journey-step">
          <div class="journey-header">
            <span class="journey-stage">${escapeHtml(r.stage)}</span>
            <span class="journey-comp">${escapeHtml(r.component)}</span>
          </div>
          <p style="font-size:0.9rem; color:var(--text-secondary);">${escapeHtml(r.plainEnglish)}</p>
          <div class="payload-snippet">${escapeHtml(r.payloadSnapshot)}</div>
        </div>
      `).join('');

      return `
        <div class="card-box">
          <h3>🎯 The Real-World Business Problem & Why Batch Fails</h3>
          <p style="font-size:0.93rem; color:var(--text-secondary);">${escapeHtml(ov.businessProblem)}</p>
          <div class="analogy-box">
            <div style="font-size:0.76rem; font-weight:800; text-transform:uppercase; color:var(--accent-cyan); margin-bottom:4px;">💡 Plain-English Mental Model (Explain to Anyone in 30 Seconds)</div>
            <p style="font-size:0.92rem;">${escapeHtml(ov.plainEnglishAnalogy)}</p>
          </div>
        </div>

        <div class="card-box">
          <h3>⚖️ Key Architectural Decisions (Choice vs Alternative)</h3>
          <div style="overflow-x:auto;">
            <table class="data-table">
              <thead><tr><th>Production Choice</th><th>Rejected Alternative</th><th>Architectural Justification</th></tr></thead>
              <tbody>${decisionsRows}</tbody>
            </table>
          </div>
        </div>

        <div class="card-box">
          <h3>🔎 Step-by-Step "Life of a Single Record" Walkthrough</h3>
          <p style="font-size:0.86rem; color:var(--text-muted); margin-bottom:1rem;">Follow one exact data record chronologically from initial capture all the way to the analytics query layer:</p>
          <div class="journey-timeline">${journeyHtml}</div>
        </div>

        <div class="card-box">
          <h3>💰 Production Cloud Cost Breakdown & FinOps Controls</h3>
          <div style="overflow-x:auto;">
            <table class="data-table">
              <thead><tr><th>AWS Service</th><th>Sizing / Spec</th><th>Est. Monthly Cost</th><th>Production Cost Optimization Applied</th></tr></thead>
              <tbody>${costRows}</tbody>
            </table>
          </div>
        </div>
      `;
    },

    buildArchitectureHtml(proj) {
      const arch = proj.architecture;
      const activeFlow = arch.flows.find(f => f.id === AppState.selectedFlowId) || arch.flows[0];
      const selectedNode = arch.nodes.find(n => n.id === AppState.selectedNodeId) || arch.nodes[0];

      const flowTabs = arch.flows.map(f => {
        const isAct = f.id === activeFlow.id ? 'active' : '';
        return `<button class="flow-tab-btn ${isAct}" data-flow="${f.id}">${escapeHtml(f.name)}</button>`;
      }).join('');

      // SVG Geometry Calculation
      let maxX = 0; let maxY = 0;
      arch.nodes.forEach(n => { maxX = Math.max(maxX, n.x + n.w + 40); maxY = Math.max(maxY, n.y + n.h + 50); });
      const viewBoxW = Math.max(1150, maxX);
      const viewBoxH = Math.max(360, maxY);

      const nodeMap = {};
      arch.nodes.forEach(n => { nodeMap[n.id] = n; });

      const edgesSvg = arch.edges.map((e, idx) => {
        const nFrom = nodeMap[e.from];
        const nTo = nodeMap[e.to];
        if (!nFrom || !nTo) return '';
        const x1 = nFrom.x + nFrom.w;
        const y1 = nFrom.y + nFrom.h / 2;
        const x2 = nTo.x;
        const y2 = nTo.y + nTo.h / 2;
        const dx = Math.abs(x2 - x1);
        const cx1 = x1 + Math.max(40, dx * 0.45);
        const cx2 = x2 - Math.max(40, dx * 0.45);

        // If edge points back/down tightly
        const pathD = (x2 >= x1)
          ? `M ${x1} ${y1} C ${cx1} ${y1}, ${cx2} ${y2}, ${x2} ${y2}`
          : `M ${nFrom.x + nFrom.w / 2} ${nFrom.y + nFrom.h} Q ${(nFrom.x + nTo.x)/2} ${Math.max(nFrom.y, nTo.y) + 115}, ${nTo.x + nTo.w / 2} ${nTo.y + nTo.h}`;

        const isActive = activeFlow.activeEdges.includes(e.id);
        const strokeColor = isActive ? activeFlow.color : '#334155';
        const strokeWidth = isActive ? '3' : '1.5';
        const animClass = (isActive && AppState.animationPlaying) ? 'edge-path-active' : '';
        const midX = (x1 + x2) / 2;
        const midY = (y1 + y2) / 2 - 8;

        const packetSvg = (isActive && AppState.animationPlaying) ? `
          <circle r="5" fill="${activeFlow.color}" filter="url(#glow)">
            <animateMotion dur="${1.4 + (idx % 3) * 0.25}s" repeatCount="indefinite" path="${pathD}" />
          </circle>
        ` : '';

        return `
          <g>
            <path d="${pathD}" fill="none" stroke="${strokeColor}" stroke-width="${strokeWidth}" class="${animClass}" opacity="${isActive ? 1 : 0.4}" marker-end="url(#arrow-${isActive ? 'active' : 'muted'})" />
            <rect x="${midX - 38}" y="${midY - 10}" width="76" height="16" rx="4" fill="#090d16" opacity="0.88" />
            <text x="${midX}" y="${midY + 1}" text-anchor="middle" fill="${isActive ? '#f8fafc' : '#64748b'}" font-size="10" font-family="sans-serif" font-weight="700">${escapeHtml(e.label)}</text>
            ${packetSvg}
          </g>
        `;
      }).join('');

      const nodesSvg = arch.nodes.map(n => {
        const isSel = n.id === selectedNode.id ? 'selected' : '';
        return `
          <g class="arch-node-group ${isSel}" data-node="${n.id}" transform="translate(${n.x}, ${n.y})">
            <rect class="arch-node-rect" width="${n.w}" height="${n.h}" rx="8" fill="#151e30" stroke="${n.id === selectedNode.id ? '#38bdf8' : '#334155'}" stroke-width="2" />
            <rect width="${n.w}" height="18" rx="8" fill="#1e293b" />
            <text x="${n.w / 2}" y="13" text-anchor="middle" fill="#38bdf8" font-size="9.5" font-weight="800" font-family="sans-serif">${escapeHtml(n.layer.toUpperCase())}</text>
            <text x="${n.w / 2}" y="42" text-anchor="middle" fill="#f8fafc" font-size="12.5" font-weight="800" font-family="sans-serif">${escapeHtml(n.label)}</text>
            <text x="${n.w / 2}" y="59" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-family="monospace">${escapeHtml(n.sublabel)}</text>
          </g>
        `;
      }).join('');

      return `
        <div class="card-box">
          <div class="flow-controls">
            <div class="flow-btn-group">${flowTabs}</div>
            <button id="btn-toggle-anim" class="btn">${AppState.animationPlaying ? '⏸️ Pause Data Flow' : '▶️ Animate Data Flow'}</button>
          </div>
          <div class="flow-desc-banner" style="border-left:4px solid ${activeFlow.color};">
            <strong style="color:${activeFlow.color};">${escapeHtml(activeFlow.badge)}:</strong> ${escapeHtml(activeFlow.description)}
          </div>
          <div class="svg-canvas-wrap">
            <svg viewBox="0 0 ${viewBoxW} ${viewBoxH}" xmlns="http://www.w3.org/2000/svg">
              <defs>
                <filter id="glow"><feGaussianBlur stdDeviation="2.5" result="coloredBlur"/><feMerge><feMergeNode in="coloredBlur"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
                <marker id="arrow-active" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="${activeFlow.color}" />
                </marker>
                <marker id="arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155" />
                </marker>
              </defs>
              ${edgesSvg}
              ${nodesSvg}
            </svg>
          </div>

          <div class="node-inspector-panel">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
              <span style="font-size:1.05rem; font-weight:800; color:var(--text-primary);">🔎 Node Inspector: ${escapeHtml(selectedNode.label)} (${escapeHtml(selectedNode.sublabel)})</span>
              <span class="badge badge-domain">${escapeHtml(selectedNode.layer)}</span>
            </div>
            <p style="font-size:0.88rem; color:var(--text-secondary); margin-bottom:8px;"><strong>Architectural Role:</strong> ${escapeHtml(selectedNode.role)}</p>
            <div class="rationale-grid">
              <div class="callout-why">
                <div class="callout-why-title">Production Configuration Applied</div>
                <code>${escapeHtml(selectedNode.configSummary)}</code>
              </div>
              <div class="callout-pitfall">
                <div class="callout-pitfall-title">Critical Failure Mode Avoided</div>
                <span>${escapeHtml(selectedNode.failureMode)}</span>
              </div>
            </div>
          </div>
        </div>
      `;
    },

    buildConsoleStepsHtml(proj) {
      const steps = proj.consoleSteps || [];
      const activeIdx = Math.min(AppState.selectedConsoleStepIndex, steps.length - 1);
      const step = steps[activeIdx];

      const pillsHtml = steps.map((s, idx) => `
        <button class="console-step-pill ${idx === activeIdx ? 'active' : ''}" data-step-idx="${idx}">
          Step ${s.stepNumber}: ${escapeHtml(s.service)}
        </button>
      `).join('');

      const fieldsHtml = (step.fields || []).map(f => `
        <div class="console-field-item">
          <div class="field-label-row">
            <span class="field-label-name">${escapeHtml(f.label)}</span>
            <span class="field-value-pill">Select: ${escapeHtml(f.recommendedValue)}</span>
          </div>
          <div class="rationale-grid">
            <div class="callout-why">
              <div class="callout-why-title">✓ Why ONLY This Option For This Project</div>
              <div>${escapeHtml(f.whyOnlyThisOption)}</div>
            </div>
            <div class="callout-pitfall">
              <div class="callout-pitfall-title">⚠ What Breaks If You Pick The Alternative</div>
              <div>${escapeHtml(f.alternativePitfall)}</div>
            </div>
          </div>
        </div>
      `).join('');

      return `
        <div class="console-step-pills">${pillsHtml}</div>
        <div class="console-screen-card">
          <div class="console-chrome-bar">
            <div>
              <div style="font-size:0.75rem; color:#ff9900; font-weight:800; text-transform:uppercase;">${escapeHtml(step.service)} — Step ${step.stepNumber} of ${steps.length}</div>
              <div style="font-size:1.05rem; font-weight:700;">${escapeHtml(step.stepTitle)}</div>
            </div>
            <div class="console-path-crumb">${escapeHtml(step.consolePath)}</div>
          </div>
          <div class="console-body">
            <div style="margin-bottom:1rem; padding-bottom:0.5rem; border-bottom:1px solid var(--border-subtle); font-weight:700; color:var(--text-muted); font-size:0.84rem;">
              Console Screen: ${escapeHtml(step.screenHeader)}
            </div>
            ${fieldsHtml}
          </div>
        </div>
      `;
    },

    buildFileModuleHtml(proj, modId) {
      const modObj = proj[modId];
      const files = modObj.files || [];
      const activeIdx = Math.min(AppState.selectedFileByModule[modId] || 0, files.length - 1);
      const activeFile = files[activeIdx];

      let terminalHtml = '';
      if (modId === 'dockerSandbox' && modObj.terminalCommands) {
        const lines = modObj.terminalCommands.map(cmd => `<div class="terminal-line">$ ${escapeHtml(cmd)}</div>`).join('');
        terminalHtml = `
          <div class="card-box">
            <h3>🖥️ Quickstart Local Sandbox Setup</h3>
            <p style="font-size:0.88rem; color:var(--text-secondary); margin-bottom:0.75rem;">${escapeHtml(modObj.setupSummary)}</p>
            <div class="terminal-commands-box">${lines}</div>
          </div>
        `;
      } else {
        terminalHtml = `
          <div class="card-box" style="margin-bottom:1rem; padding:0.9rem 1.15rem;">
            <p style="font-size:0.9rem; color:var(--text-secondary);">${escapeHtml(modObj.summary)}</p>
          </div>
        `;
      }

      const fileListHtml = files.map((f, idx) => `
        <button class="ide-file-btn ${idx === activeIdx ? 'active' : ''}" data-file-idx="${idx}">
          <span>📄</span> <span>${escapeHtml(f.path)}</span>
        </button>
      `).join('');

      return `
        ${terminalHtml}
        <div class="ide-container">
          <aside class="ide-sidebar">
            <div class="ide-sidebar-hdr">Repository Files (${files.length})</div>
            ${fileListHtml}
          </aside>
          <div class="ide-main">
            <div class="ide-topbar">
              <span class="ide-filename">${escapeHtml(activeFile.path)} <span style="color:#64748b; font-weight:400;">(${escapeHtml(activeFile.language)})</span></span>
              <div style="display:flex; gap:6px;">
                <button id="btn-copy-code" class="btn" style="padding:3px 10px; font-size:0.75rem;">📋 Copy Code</button>
                <button id="btn-dl-code" class="btn" style="padding:3px 10px; font-size:0.75rem;">⬇️ Download File</button>
              </div>
            </div>
            <div class="ide-purpose"><strong>File Purpose:</strong> ${escapeHtml(activeFile.purpose)}</div>
            <pre class="ide-code-scroll"><code>${escapeHtml(activeFile.content)}</code></pre>
          </div>
        </div>
      `;
    },

    buildInterviewHtml(proj) {
      const pb = proj.interviewPlaybook;
      const qas = pb.deepDiveQAs || [];
      const cats = ['ALL', ...Array.from(new Set(qas.map(q => q.category)))];

      const catPills = cats.map(c => `
        <button class="console-step-pill ${AppState.qaCategoryFilter === c ? 'active' : ''}" data-qa-cat="${escapeHtml(c)}">
          ${escapeHtml(c)}
        </button>
      `).join('');

      const filteredQAs = AppState.qaCategoryFilter === 'ALL'
        ? qas
        : qas.filter(q => q.category === AppState.qaCategoryFilter);

      const qaCardsHtml = filteredQAs.map((q, idx) => `
        <div class="qa-card">
          <div class="qa-cat">${escapeHtml(q.category)} &bull; Question #${idx + 1}</div>
          <div class="qa-question">${escapeHtml(q.question)}</div>
          <div class="qa-answer">${escapeHtml(q.answer)}</div>
        </div>
      `).join('');

      const bulletsHtml = (pb.resumeBullets || []).map(b => `
        <li style="margin-bottom:8px; font-size:0.88rem;">${escapeHtml(b)}</li>
      `).join('');

      return `
        <div class="pitch-card">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
            <strong style="color:var(--accent-orange-bright); font-size:0.85rem; text-transform:uppercase;">🎙️ 2-Minute Senior/Staff Interview Elevator Pitch</strong>
            <button id="btn-copy-pitch" class="btn" style="padding:3px 9px; font-size:0.74rem;">📋 Copy Pitch</button>
          </div>
          <p style="font-size:0.93rem;">${escapeHtml(pb.elevatorPitch)}</p>
        </div>

        <div class="card-box">
          <h3>📄 Google XYZ Resume Bullets (High-Impact Quantitative Metrics)</h3>
          <ul style="padding-left:1.3rem; color:var(--text-secondary);">${bulletsHtml}</ul>
        </div>

        <div style="margin-bottom:0.85rem;">
          <div style="font-size:0.78rem; font-weight:800; text-transform:uppercase; color:var(--text-muted); margin-bottom:6px;">Filter Deep-Dive Questions by Topic:</div>
          <div class="console-step-pills">${catPills}</div>
        </div>

        ${qaCardsHtml}
      `;
    },

    bindModuleInteractions(proj, modId, modDef) {
      const reg = window.DE_PROJECTS_REGISTRY;
      const mods = reg.getModuleDefinitions();
      const prevBtn = document.getElementById('btn-prev-mod');
      const nextBtn = document.getElementById('btn-next-mod');
      if (prevBtn) prevBtn.addEventListener('click', () => this.navigateTo(proj.slug, mods[modDef.num - 2].id));
      if (nextBtn) nextBtn.addEventListener('click', () => this.navigateTo(proj.slug, mods[modDef.num].id));

      if (modId === 'architecture') {
        this.dom.contentArea.querySelectorAll('.flow-tab-btn').forEach(btn => {
          btn.addEventListener('click', () => {
            AppState.selectedFlowId = btn.getAttribute('data-flow');
            this.renderActiveModule(proj);
          });
        });
        const animBtn = document.getElementById('btn-toggle-anim');
        if (animBtn) {
          animBtn.addEventListener('click', () => {
            AppState.animationPlaying = !AppState.animationPlaying;
            this.renderActiveModule(proj);
          });
        }
        this.dom.contentArea.querySelectorAll('.arch-node-group').forEach(g => {
          g.addEventListener('click', () => {
            AppState.selectedNodeId = g.getAttribute('data-node');
            this.renderActiveModule(proj);
          });
        });
      } else if (modId === 'consoleSteps') {
        this.dom.contentArea.querySelectorAll('.console-step-pill').forEach(btn => {
          btn.addEventListener('click', () => {
            AppState.selectedConsoleStepIndex = parseInt(btn.getAttribute('data-step-idx'), 10);
            this.renderActiveModule(proj);
          });
        });
      } else if (['dockerSandbox', 'terraformIaC', 'codebase', 'testingSuite'].includes(modId)) {
        this.dom.contentArea.querySelectorAll('.ide-file-btn').forEach(btn => {
          btn.addEventListener('click', () => {
            AppState.selectedFileByModule[modId] = parseInt(btn.getAttribute('data-file-idx'), 10);
            this.renderActiveModule(proj);
          });
        });
        const activeFile = (proj[modId].files || [])[AppState.selectedFileByModule[modId] || 0];
        const copyBtn = document.getElementById('btn-copy-code');
        const dlBtn = document.getElementById('btn-dl-code');
        if (copyBtn && activeFile) {
          copyBtn.addEventListener('click', () => this.copyText(activeFile.content, activeFile.path));
        }
        if (dlBtn && activeFile) {
          dlBtn.addEventListener('click', () => {
            const fname = activeFile.path.split('/').pop();
            this.downloadTextFile(fname, activeFile.content);
          });
        }
      } else if (modId === 'interviewPlaybook') {
        const pitchBtn = document.getElementById('btn-copy-pitch');
        if (pitchBtn) pitchBtn.addEventListener('click', () => this.copyText(proj.interviewPlaybook.elevatorPitch, 'Elevator Pitch'));
        this.dom.contentArea.querySelectorAll('[data-qa-cat]').forEach(btn => {
          btn.addEventListener('click', () => {
            AppState.qaCategoryFilter = btn.getAttribute('data-qa-cat');
            this.renderActiveModule(proj);
          });
        });
      }
    }
  };

  if (typeof window !== 'undefined') {
    window.DE_PROJECTS_APP = App;
    document.addEventListener('DOMContentLoaded', () => App.init());
  }
})();
