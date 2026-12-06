/**
 * Console Simulator Component
 * Renders an authentic AWS Management Console configuration view:
 * Top bar, form sections, simulated AWS form controls, code payloads, and didactic rationale cards.
 */

(function () {
  'use strict';

  const COPY_ICON = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>`;
  const CHECK_ICON = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"></polyline></svg>`;
  const INFO_ICON = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>`;

  const ConsoleSimulator = {
    /**
     * Renders a complete console screen step.
     * @param {HTMLElement} container 
     * @param {Object} step 
     */
    render(container, step) {
      if (!container || !step) return;

      const screenHeader = step.screenHeader || step.stepTitle || "AWS Console Screen";
      const stepNum = step.stepNumber || 1;
      const stepTitle = step.stepTitle || "Configuration";

      let html = `
        <div class="console-simulator-card">
          <!-- Authentic AWS Console Top Bar Simulator -->
          <div class="simulator-topbar">
            <div class="simulator-topbar-left">
              <span class="console-mock-pill">AWS Console Simulator</span>
              <span><strong>Console Service View</strong></span>
            </div>
            <div class="simulator-topbar-right">
              <div class="mock-region-select">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="2" y1="12" x2="22" y2="12"></line><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"></path></svg>
                <span>us-east-1 (N. Virginia)</span>
              </div>
              <span>Account: <strong>1234-5678-9012</strong></span>
              <span>Role: <strong>DataEngineerAdmin</strong></span>
            </div>
          </div>

          <!-- Console Screen Header -->
          <div class="simulator-screen-header">
            <div class="simulator-path-tag">${this.escapeHtml(screenHeader)}</div>
            <h3 class="simulator-screen-title">Step ${stepNum}: ${this.escapeHtml(stepTitle)}</h3>
            ${step.stepDescription ? `<p class="simulator-screen-desc">${this.escapeHtml(step.stepDescription)}</p>` : ''}
          </div>
      `;

      // Contextual Info Alert Box if present
      if (step.infoAlert) {
        const alertType = step.infoAlert.type || 'info';
        html += `
          <div class="cloudscape-alert ${alertType}">
            <div class="cloudscape-alert-icon">${INFO_ICON}</div>
            <div class="cloudscape-alert-content">
              ${step.infoAlert.title ? `<h4>${this.escapeHtml(step.infoAlert.title)}</h4>` : ''}
              <div>${this.escapeHtml(step.infoAlert.content || step.infoAlert)}</div>
            </div>
          </div>
        `;
      }

      // Render Form Sections
      if (Array.isArray(step.sections) && step.sections.length > 0) {
        step.sections.forEach(section => {
          html += `
            <div class="simulator-section">
              <div class="section-header-wrap">
                <h4 class="section-title">${this.escapeHtml(section.sectionTitle || 'Settings')}</h4>
                ${section.description ? `<p class="section-description">${this.escapeHtml(section.description)}</p>` : ''}
              </div>
              <div class="field-cards-stack">
          `;

          if (Array.isArray(section.fields)) {
            section.fields.forEach(field => {
              html += this.renderFieldCardHtml(field);
            });
          }

          html += `
              </div>
            </div>
          `;
        });
      }

      html += '</div>';
      container.innerHTML = html;

      // Attach copy events for payload / code blocks and text inputs
      container.querySelectorAll('.copy-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
          e.preventDefault();
          const targetText = btn.getAttribute('data-copy-target');
          if (targetText && navigator.clipboard) {
            navigator.clipboard.writeText(targetText).then(() => {
              const origHtml = btn.innerHTML;
              btn.innerHTML = `${CHECK_ICON} Copied!`;
              btn.classList.add('copied');
              setTimeout(() => {
                btn.innerHTML = origHtml;
                btn.classList.remove('copied');
              }, 2000);
            }).catch(err => {
              console.warn("Clipboard copy failed:", err);
            });
          }
        });
      });
    },

    /**
     * Generates HTML for an individual Field Card.
     * @param {Object} field 
     * @returns {string}
     */
    renderFieldCardHtml(field) {
      if (!field) return '';

      const label = field.label || field.exactConsoleLabel || 'Configuration Option';
      const awsParam = field.awsParam || field.awsInternalParam || '';
      const fieldType = (field.type || field.fieldType || 'text').toLowerCase();
      const recommended = field.recommendedValue || '';
      const whyOption = field.whyOption || field.whyThisOption || '';
      const alternatives = field.alternatives || '';
      const costPerfImpact = field.costPerfImpact || '';
      const samplePayload = field.samplePayload || field.codeSnippet || null;

      let html = `
        <div class="field-card" id="field-${field.id || 'item'}">
          <div class="field-card-header">
            <div class="field-title-group">
              <span class="field-label">${this.escapeHtml(label)}</span>
              ${awsParam ? `<span class="field-param-code">${this.escapeHtml(awsParam)}</span>` : ''}
            </div>
            <span class="field-type-pill">${this.escapeHtml(fieldType)}</span>
          </div>
          <div class="field-card-body">
            <div class="simulated-control-wrapper">
              <div class="control-label-hint">
                <span>Recommended Value</span>
                <span class="de-recommended-badge">Production Standard</span>
              </div>
      `;

      // Control Mock based on Field Type
      if (fieldType === 'radio' && Array.isArray(field.options) && field.options.length > 0) {
        html += '<div class="mock-radio-group">';
        field.options.forEach(opt => {
          const isSelected = opt.recommended || opt.value === recommended || opt.label === recommended;
          html += `
            <div class="mock-radio-item ${isSelected ? 'selected' : ''}">
              <div class="mock-radio-circle"></div>
              <div class="mock-radio-text-wrap">
                <div class="mock-radio-label">
                  ${this.escapeHtml(opt.label || opt.value)}
                  ${isSelected ? `<span class="de-recommended-badge">Selected</span>` : ''}
                </div>
                ${opt.description ? `<div class="mock-radio-desc">${this.escapeHtml(opt.description)}</div>` : ''}
              </div>
            </div>
          `;
        });
        html += '</div>';
      } else if (fieldType === 'checkbox' || fieldType === 'toggle') {
        const isChecked = recommended === true || recommended === 'true' || recommended === 'Enabled' || String(recommended).toLowerCase().includes('enable');
        html += `
          <div class="mock-input-box">
            <span class="mock-input-text">${isChecked ? '☑ Enabled (Recommended for Production)' : '☐ Disabled'}</span>
            <button class="copy-btn" data-copy-target="${this.escapeHtml(recommended)}">${COPY_ICON} Copy</button>
          </div>
        `;
      } else if (fieldType === 'select') {
        html += `
          <div class="mock-input-box">
            <span class="mock-input-text">${this.escapeHtml(recommended)}</span>
            <span style="font-size: 11px; color: var(--text-muted);">&blacktriangledown;</span>
          </div>
        `;
      } else {
        // Standard text / number / dropdown value display
        html += `
          <div class="mock-input-box">
            <span class="mock-input-text">${this.escapeHtml(recommended)}</span>
            <button class="copy-btn" data-copy-target="${this.escapeHtml(recommended)}">${COPY_ICON} Copy</button>
          </div>
        `;
      }

      html += '</div>'; // End simulated control wrapper

      // Code / JSON Sample Payload Block if provided
      if (samplePayload) {
        const payloadText = typeof samplePayload === 'object' ? JSON.stringify(samplePayload, null, 2) : String(samplePayload);
        html += `
          <div class="code-payload-container">
            <div class="code-payload-header">
              <span>Configuration Payload / Policy JSON</span>
              <button class="copy-btn" data-copy-target="${this.escapeHtml(payloadText)}">${COPY_ICON} Copy Code</button>
            </div>
            <pre class="code-pre"><code>${this.escapeHtml(payloadText)}</code></pre>
          </div>
        `;
      }

      // Didactic Rationale Callout Card
      if (window.AWS_DE_COMPONENTS && window.AWS_DE_COMPONENTS.rationaleCard) {
        html += window.AWS_DE_COMPONENTS.rationaleCard.render(whyOption, alternatives, costPerfImpact);
      }

      html += `
          </div>
        </div>
      `;

      return html;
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
  window.AWS_DE_COMPONENTS.consoleSimulator = ConsoleSimulator;
  window.renderConsoleScreen = ConsoleSimulator.render.bind(ConsoleSimulator);
  window.renderFieldCard = ConsoleSimulator.renderFieldCardHtml.bind(ConsoleSimulator);
})();
