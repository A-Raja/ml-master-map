/**
 * Rationale Card Component
 * Renders the prominent "Why this option?" callout (DE architectural benefits, performance, cost)
 * and "Alternative Choices & Pitfalls" comparison for every configuration field.
 */

(function () {
  'use strict';

  const CHECK_ICON = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`;
  const ALERT_ICON = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>`;

  const RationaleCard = {
    /**
     * Generates HTML for the Didactic Callout block (Why + Alternatives).
     * @param {string} whyText 
     * @param {string|Array<Object>} alternatives 
     * @param {string} costPerfImpact 
     * @returns {string} HTML string
     */
    render(whyText, alternatives, costPerfImpact) {
      if (!whyText && !alternatives && !costPerfImpact) return '';

      let html = '<div class="didactic-rationale-wrapper">';

      // "Why this option?" callout
      if (whyText) {
        html += `
          <div class="didactic-rationale-box">
            <div class="didactic-header">
              ${CHECK_ICON}
              <span>Why this option? (Data Engineering Rationale)</span>
            </div>
            <div class="didactic-text">${this.formatText(whyText)}</div>
            ${costPerfImpact ? `
              <div style="margin-top: 6px; font-size: 11px; font-weight: 600; color: var(--aws-blue);">
                ⚡ Cost & Performance Impact: <span style="font-weight: 400; color: var(--text-primary);">${this.escapeHtml(costPerfImpact)}</span>
              </div>
            ` : ''}
          </div>
        `;
      }

      // "Alternative Choices & Pitfalls" callout
      if (alternatives) {
        html += `
          <div class="alternatives-box">
            <div class="alternatives-header">
              ${ALERT_ICON}
              <span>Alternative Choices & Potential Pitfalls</span>
            </div>
        `;

        if (Array.isArray(alternatives)) {
          html += '<ul class="alternatives-list">';
          alternatives.forEach(alt => {
            const choice = alt.choice || 'Alternative';
            const consequence = alt.consequence || alt.description || '';
            const verdict = alt.verdict ? ` <strong style="color: var(--aws-error);">[${this.escapeHtml(alt.verdict)}]</strong>` : '';

            html += `
              <li>
                <strong>${this.escapeHtml(choice)}:</strong> ${this.formatText(consequence)}${verdict}
              </li>
            `;
          });
          html += '</ul>';
        } else if (typeof alternatives === 'string') {
          html += `<div class="didactic-text">${this.formatText(alternatives)}</div>`;
        }

        html += '</div>';
      }

      html += '</div>';
      return html;
    },

    formatText(text) {
      if (!text) return '';
      const sanitized = this.escapeHtml(text);
      // Support basic bolding and line breaks on sanitized text
      return sanitized
        .replace(/\n\n/g, '<br><br>')
        .replace(/\n/g, '<br>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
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
  window.AWS_DE_COMPONENTS.rationaleCard = RationaleCard;
  window.renderRationaleCallout = RationaleCard.render.bind(RationaleCard);
})();
