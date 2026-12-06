/**
 * Interactive Architecture Topology Map Component
 * Visual pipeline map connecting:
 * Ingestion -> Buffer -> Lake Storage -> Catalog & ETL -> Query -> Orchestration & Security
 */

(function () {
  'use strict';

  const TopologyMap = {
    activePhase: 'all',

    /**
     * Renders the interactive topology map into container.
     * @param {HTMLElement} container 
     * @param {Function} onServiceClick 
     * @param {string} currentActiveServiceId 
     */
    render(container, onServiceClick, currentActiveServiceId) {
      if (!container) return;

      const registry = window.AWS_DE_REGISTRY;
      if (!registry) return;

      const topoData = registry.getTopologyData();

      let html = `
        <div class="topology-header">
          <div class="topology-title-area">
            <h2>Modern AWS Data Platform Architecture Topology</h2>
            <p>End-to-end data flow connecting ingestion, lakehouse storage, cataloging, distributed processing, serving, and zero-trust security.</p>
          </div>
          <div class="topology-filter-tabs">
      `;

      topoData.phases.forEach(phase => {
        const isActive = phase.id === this.activePhase;
        html += `
          <button class="topology-tab-btn ${isActive ? 'active' : ''}" data-phase="${phase.id}">
            ${this.escapeHtml(phase.name)}
          </button>
        `;
      });

      html += `
          </div>
        </div>

        <div class="topology-canvas-wrap">
          <div class="topology-pipeline-flow">
      `;

      // Render Stage Columns
      topoData.stages.forEach(stage => {
        const isDimmed = this.activePhase !== 'all' && this.activePhase !== stage.phase;
        html += `
          <div class="pipeline-stage-column" style="${isDimmed ? 'opacity: 0.25; filter: grayscale(80%);' : ''}">
            <div class="pipeline-stage-header">${this.escapeHtml(stage.name)}</div>
        `;

        stage.services.forEach(serviceId => {
          const meta = registry.metadata[serviceId];
          if (!meta) return;

          const isCurrent = serviceId === currentActiveServiceId;

          html += `
            <div class="topology-service-node ${isCurrent ? 'active-service' : ''}" data-service-id="${serviceId}">
              <div class="node-title-row">
                <span class="service-icon-box" style="width: 18px; height: 18px;">★</span>
                <span>${this.escapeHtml(meta.title)}</span>
              </div>
              <div class="node-desc-row">${this.escapeHtml(meta.summary)}</div>
              <div class="node-flow-tag">${this.escapeHtml(meta.categoryName)}</div>
            </div>
          `;
        });

        html += '</div>';
      });

      html += `
          </div>

          <!-- Foundational Security & Orchestration Layer -->
          <div class="topology-security-layer" style="${this.activePhase !== 'all' && this.activePhase !== 'security' ? 'opacity: 0.3;' : ''}">
            <div class="topology-security-title">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>
              <span>Foundational Security, Governance, Private Networking & DAG Orchestration</span>
            </div>
            <div class="topology-security-grid">
      `;

      topoData.foundationalSecurity.forEach(item => {
        const isCurrent = item.id === currentActiveServiceId;
        html += `
          <div class="topology-service-node ${isCurrent ? 'active-service' : ''}" data-service-id="${item.id}">
            <div class="node-title-row">
              <span class="service-icon-box" style="width: 18px; height: 18px;">🔒</span>
              <span>${this.escapeHtml(item.name)}</span>
            </div>
            <div class="node-desc-row">${this.escapeHtml(item.role)}</div>
          </div>
        `;
      });

      html += `
            </div>
          </div>
        </div>
      `;

      container.innerHTML = html;

      // Filter tab clicks
      container.querySelectorAll('.topology-tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          this.activePhase = btn.getAttribute('data-phase');
          this.render(container, onServiceClick, currentActiveServiceId);
        });
      });

      // Service node click to navigate
      container.querySelectorAll('.topology-service-node').forEach(node => {
        node.addEventListener('click', () => {
          const sid = node.getAttribute('data-service-id');
          if (onServiceClick) {
            onServiceClick(sid);
          }
        });
      });
    },

    escapeHtml(str) {
      if (!str) return '';
      return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
    }
  };

  // Expose
  window.AWS_DE_COMPONENTS = window.AWS_DE_COMPONENTS || {};
  window.AWS_DE_COMPONENTS.topologyMap = TopologyMap;
  window.renderTopologyMap = TopologyMap.render.bind(TopologyMap);
})();
