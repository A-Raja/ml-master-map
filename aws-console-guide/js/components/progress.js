/**
 * Step Progression Timeline Component
 * Renders numbered interactive steps, completed checks, active state indicator, and jump-to-step.
 */

(function () {
  'use strict';

  const CHECK_ICON = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`;

  const ProgressBar = {
    /**
     * Renders step timeline bar.
     * @param {HTMLElement} container 
     * @param {Array<Object>} steps 
     * @param {number} activeIndex Zero-based step index
     * @param {Function} onStepClick Callback when a step node is clicked (receives 0-based index)
     * @param {Set|Array} completedSteps Set or Array of completed 0-based indices
     */
    render(container, steps, activeIndex = 0, onStepClick, completedSteps = new Set()) {
      if (!container) return;

      if (!Array.isArray(steps) || steps.length === 0) {
        container.innerHTML = '';
        return;
      }

      let html = `
        <div class="progression-container">
          <div class="progression-track" role="list">
      `;

      steps.forEach((step, idx) => {
        const isActive = idx === activeIndex;
        const isCompleted = completedSteps && (completedSteps.has ? completedSteps.has(idx) : completedSteps.includes(idx));
        const stepNum = step.stepNumber || idx + 1;
        const stepTitle = step.stepTitle || `Step ${stepNum}`;

        let statusClass = '';
        if (isActive) {
          statusClass = 'active';
        } else if (isCompleted || idx < activeIndex) {
          statusClass = 'completed';
        }

        html += `
          <div class="progress-step-item ${statusClass}" data-step-index="${idx}" role="listitem" ${isActive ? 'aria-current="step"' : ''}>
            <div class="step-node-bubble">
              ${isCompleted || idx < activeIndex ? CHECK_ICON : stepNum}
            </div>
            <div class="step-label-group">
              <span class="step-number-sub">Step ${stepNum}</span>
              <span class="step-title-sub" title="${this.escapeHtml(stepTitle)}">${this.escapeHtml(stepTitle)}</span>
            </div>
          </div>
        `;
      });

      html += `
          </div>
        </div>
      `;

      container.innerHTML = html;

      // Click listener
      if (onStepClick) {
        container.querySelectorAll('.progress-step-item').forEach(item => {
          item.addEventListener('click', (e) => {
            const idx = parseInt(item.getAttribute('data-step-index'), 10);
            onStepClick(idx);
          });
        });
      }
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
  window.AWS_DE_COMPONENTS.progress = ProgressBar;
  window.renderProgressBar = ProgressBar.render.bind(ProgressBar);
})();
