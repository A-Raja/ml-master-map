/**
 * Navigation Component (Sidebar)
 * Renders categorized AWS services, active states, step badges, and collapsible categories.
 */

(function () {
  'use strict';

  // SVG Icons for Services and Categories
  const ICONS = {
    chevronDown: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"></polyline></svg>`,
    database: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><ellipse cx="12" cy="5" rx="9" ry="3"></ellipse><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path></svg>`,
    layers: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>`,
    search: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>`,
    activity: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>`,
    shield: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>`,
    box: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path></svg>`,
    check: `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"></polyline></svg>`
  };

  const Navigation = {
    collapsedCategories: new Set(),

    /**
     * Renders the sidebar navigation tree.
     * @param {HTMLElement} container 
     * @param {string} currentServiceId 
     * @param {Function} onSelect 
     * @param {Set|Array} completedServices 
     */
    render(container, currentServiceId, onSelect, completedServices = new Set()) {
      if (!container) return;

      const registry = window.AWS_DE_REGISTRY;
      if (!registry) return;

      const categories = registry.getCategories();
      let html = '<div class="sidebar-nav">';

      categories.forEach(cat => {
        const isCollapsed = this.collapsedCategories.has(cat.id);
        const catIcon = ICONS[cat.icon] || ICONS.box;

        html += `
          <div class="category-group ${isCollapsed ? 'collapsed' : ''}" data-cat-id="${cat.id}">
            <div class="category-header" data-action="toggle-category" data-cat-id="${cat.id}">
              <div class="category-header-title">
                ${catIcon}
                <span>${this.escapeHtml(cat.name)}</span>
              </div>
              <span class="category-chevron">${ICONS.chevronDown}</span>
            </div>
            <ul class="category-service-list">
        `;

        cat.services.forEach(serviceId => {
          const meta = registry.metadata[serviceId];
          if (!meta) return;

          const isActive = serviceId === currentServiceId;
          const isDone = completedServices && (completedServices.has ? completedServices.has(serviceId) : completedServices.includes(serviceId));

          html += `
            <li class="service-nav-item ${isActive ? 'active' : ''} ${isDone ? 'completed' : ''}" data-service-id="${this.escapeHtml(serviceId)}">
              <a class="service-nav-link" href="#service/${this.escapeHtml(serviceId)}/step/1" data-action="select-service" data-service-id="${this.escapeHtml(serviceId)}">
                <div class="service-nav-left">
                  <div class="service-icon-box">
                    ${isDone ? ICONS.check : ICONS.box}
                  </div>
                  <span class="service-title-text" title="${this.escapeHtml(meta.fullTitle || meta.title)}">${this.escapeHtml(meta.title)}</span>
                </div>
                <span class="service-step-pill">${meta.stepCount} Steps</span>
              </a>
            </li>
          `;
        });

        html += `
            </ul>
          </div>
        `;
      });

      html += '</div>';
      container.innerHTML = html;

      // Attach event listeners
      container.querySelectorAll('[data-action="toggle-category"]').forEach(header => {
        header.addEventListener('click', (e) => {
          e.preventDefault();
          const catId = header.getAttribute('data-cat-id');
          if (this.collapsedCategories.has(catId)) {
            this.collapsedCategories.delete(catId);
          } else {
            this.collapsedCategories.add(catId);
          }
          this.render(container, currentServiceId, onSelect, completedServices);
        });
      });

      container.querySelectorAll('[data-action="select-service"]').forEach(link => {
        link.addEventListener('click', (e) => {
          const sid = link.getAttribute('data-service-id');
          if (onSelect) {
            onSelect(sid, 1);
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
  window.AWS_DE_COMPONENTS.navigation = Navigation;
  window.renderNavigation = Navigation.render.bind(Navigation);
})();
