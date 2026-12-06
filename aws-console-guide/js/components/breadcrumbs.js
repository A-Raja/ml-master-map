/**
 * Breadcrumbs Component
 * Generates dynamic breadcrumb trail reflecting AWS Console hierarchy:
 * AWS Console > Category > Service > Step
 */

(function () {
  'use strict';

  const Breadcrumbs = {
    /**
     * Renders breadcrumbs into container.
     * @param {HTMLElement} container 
     * @param {Array<string|Object>} crumbs 
     * @param {Function} onCrumbClick 
     */
    render(container, crumbs, onCrumbClick) {
      if (!container) return;

      if (!Array.isArray(crumbs) || crumbs.length === 0) {
        container.innerHTML = '';
        return;
      }

      let html = '<nav class="breadcrumbs-container" aria-label="Breadcrumb">';
      crumbs.forEach((crumb, idx) => {
        if (!crumb || (typeof crumb !== 'object' && typeof crumb !== 'string')) return;
        const isLast = idx === crumbs.length - 1;
        const label = typeof crumb === 'string' ? crumb : (crumb.label || '');
        const href = typeof crumb === 'object' && crumb.href ? crumb.href : '#';

        html += `
          <div class="breadcrumb-item ${isLast ? 'current' : ''}">
            ${isLast 
              ? `<span aria-current="page">${this.escapeHtml(label)}</span>` 
              : `<a href="${this.escapeHtml(href)}" data-crumb-index="${idx}">${this.escapeHtml(label)}</a>`
            }
          </div>
        `;

        if (!isLast) {
          html += `<span class="breadcrumb-separator" aria-hidden="true">&gt;</span>`;
        }
      });
      html += '</nav>';

      container.innerHTML = html;

      // Event delegation
      if (onCrumbClick) {
        container.querySelectorAll('a[data-crumb-index]').forEach(link => {
          link.addEventListener('click', (e) => {
            const idx = parseInt(link.getAttribute('data-crumb-index'), 10);
            onCrumbClick(crumbs[idx], idx, e);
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
  window.AWS_DE_COMPONENTS.breadcrumbs = Breadcrumbs;
  window.renderBreadcrumbs = Breadcrumbs.render.bind(Breadcrumbs);
})();
