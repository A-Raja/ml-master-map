/**
 * Main Application Orchestrator & State Controller
 * Manages hash routing, active service, step progression, theme persistence, and modal lifecycles.
 */

(function () {
  'use strict';

  // Application State Store
  const State = {
    currentServiceId: 's3',
    currentStepIndex: 0,
    theme: 'light',
    topologyVisible: false,
    completedServices: new Set(),
    completedStepsByService: {},

    loadPersisted() {
      try {
        const savedTheme = localStorage.getItem('aws_de_theme');
        if (savedTheme === 'dark' || savedTheme === 'light') {
          this.theme = savedTheme;
        } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
          this.theme = 'dark';
        }

        const savedCompleted = localStorage.getItem('aws_de_completed_services');
        if (savedCompleted) {
          const arr = JSON.parse(savedCompleted);
          if (Array.isArray(arr)) {
            this.completedServices = new Set(arr);
          }
        }
      } catch (e) {
        console.warn("Storage access failed:", e);
      }
    },

    saveTheme() {
      try {
        localStorage.setItem('aws_de_theme', this.theme);
      } catch (e) {}
    },

    saveCompleted() {
      try {
        localStorage.setItem('aws_de_completed_services', JSON.stringify(Array.from(this.completedServices)));
      } catch (e) {}
    }
  };

  const App = {
    state: State,

    init() {
      // 1. Cache DOM Elements
      this.elements = {
        app: document.getElementById('app'),
        sidebar: document.getElementById('app-sidebar'),
        sidebarNav: document.getElementById('sidebar-nav-container'),
        breadcrumbsContainer: document.getElementById('breadcrumbs-container'),
        serviceBanner: document.getElementById('service-header-banner'),
        progressionContainer: document.getElementById('progression-container'),
        consoleSimulatorContainer: document.getElementById('console-simulator-container'),
        topologyContainer: document.getElementById('topology-container'),
        actionFooter: document.getElementById('action-footer'),
        prevStepBtn: document.getElementById('btn-prev-step'),
        nextStepBtn: document.getElementById('btn-next-step'),
        btnToggleTopology: document.getElementById('btn-toggle-topology'),
        btnHeaderTopology: document.getElementById('header-btn-topology'),
        themeToggleBtn: document.getElementById('theme-toggle-btn'),
        searchTriggerBtn: document.getElementById('header-search-trigger'),
        exportBtn: document.getElementById('btn-export-blueprint'),
        printBtn: document.getElementById('btn-print-guide'),
        mobileMenuBtn: document.getElementById('mobile-menu-btn'),
        toast: document.getElementById('app-toast')
      };

      // 2. Load persisted state and apply theme
      this.state.loadPersisted();
      this.applyTheme(this.state.theme);

      // 3. Initialize Search Modal
      if (window.AWS_DE_COMPONENTS && window.AWS_DE_COMPONENTS.searchModal) {
        window.AWS_DE_COMPONENTS.searchModal.init(document.body, (serviceId, stepNum, fieldId) => {
          this.navigateToService(serviceId, stepNum - 1);
          if (fieldId) {
            setTimeout(() => {
              const el = document.getElementById(`field-${fieldId}`);
              if (el) {
                el.scrollIntoView({ behavior: 'smooth', block: 'center' });
                el.style.borderColor = 'var(--aws-orange)';
                setTimeout(() => { el.style.borderColor = ''; }, 2500);
              }
            }, 300);
          }
        });
      }

      // 4. Setup Global Event Listeners
      this.bindEvents();

      // 5. Handle Initial Route
      this.handleHashChange();

      // 6. Listen for dynamic service registrations
      window.addEventListener('aws_de_service_registered', (e) => {
        if (e.detail && e.detail.serviceId === this.state.currentServiceId) {
          this.renderCurrentView();
        } else {
          this.renderSidebar();
        }
      });
    },

    bindEvents() {
      // Hash routing
      window.addEventListener('hashchange', () => this.handleHashChange());

      // Theme toggle
      if (this.elements.themeToggleBtn) {
        this.elements.themeToggleBtn.addEventListener('click', () => {
          this.toggleTheme();
        });
      }

      // Search button
      if (this.elements.searchTriggerBtn) {
        this.elements.searchTriggerBtn.addEventListener('click', () => {
          if (window.AWS_DE_COMPONENTS && window.AWS_DE_COMPONENTS.searchModal) {
            window.AWS_DE_COMPONENTS.searchModal.open();
          }
        });
      }

      // Topology toggle buttons
      const toggleTopology = () => {
        this.state.topologyVisible = !this.state.topologyVisible;
        if (this.state.topologyVisible) {
          window.location.hash = '#topology';
        } else {
          window.location.hash = `#service/${this.state.currentServiceId}/step/${this.state.currentStepIndex + 1}`;
        }
      };

      if (this.elements.btnHeaderTopology) {
        this.elements.btnHeaderTopology.addEventListener('click', toggleTopology);
      }
      if (this.elements.btnToggleTopology) {
        this.elements.btnToggleTopology.addEventListener('click', toggleTopology);
      }

      // Navigation Step Buttons
      if (this.elements.prevStepBtn) {
        this.elements.prevStepBtn.addEventListener('click', () => {
          this.navigateStep(-1);
        });
      }
      if (this.elements.nextStepBtn) {
        this.elements.nextStepBtn.addEventListener('click', () => {
          this.navigateStep(1);
        });
      }

      // Mobile Menu
      if (this.elements.mobileMenuBtn && this.elements.sidebar) {
        this.elements.mobileMenuBtn.addEventListener('click', () => {
          this.elements.sidebar.classList.toggle('open');
        });
      }

      // Export Blueprint JSON
      if (this.elements.exportBtn) {
        this.elements.exportBtn.addEventListener('click', () => {
          this.exportBlueprintJson();
        });
      }

      // Print Guide
      if (this.elements.printBtn) {
        this.elements.printBtn.addEventListener('click', () => {
          window.print();
        });
      }
    },

    handleHashChange() {
      const hash = window.location.hash || '';

      if (hash === '#topology') {
        this.state.topologyVisible = true;
        this.renderTopologyView();
        return;
      }

      // Format: #service/<serviceId>/step/<stepNumber>
      const match = hash.match(/^#service\/([a-zA-Z0-9_-]+)(?:\/step\/(-?\d+))?/);
      if (match) {
        const serviceId = match[1];
        const rawStep = match[2] ? parseInt(match[2], 10) : 1;
        const stepNum = Number.isFinite(rawStep) ? rawStep : 1;
        
        if (window.AWS_DE_REGISTRY && window.AWS_DE_REGISTRY.hasService(serviceId)) {
          const serviceData = window.AWS_DE_REGISTRY.getService(serviceId) || {};
          const maxSteps = (serviceData.steps && serviceData.steps.length) || 1;
          this.state.currentServiceId = serviceId;
          this.state.currentStepIndex = Math.min(maxSteps - 1, Math.max(0, stepNum - 1));
          this.state.topologyVisible = false;
          this.renderCurrentView();
          return;
        }
      }

      // Default fallback for invalid service, unrecognized route, or empty hash
      const defaultServiceId = (window.AWS_DE_REGISTRY && window.AWS_DE_REGISTRY.hasService('s3'))
        ? 's3'
        : (this.state.currentServiceId || 's3');
      this.state.currentServiceId = defaultServiceId;
      this.state.currentStepIndex = 0;
      this.state.topologyVisible = false;
      this.renderCurrentView();

      const defaultHash = `#service/${defaultServiceId}/step/1`;
      if (window.location.hash !== defaultHash) {
        window.location.hash = defaultHash;
      }
    },

    navigateToService(serviceId, stepIndex = 0) {
      this.state.currentServiceId = serviceId;
      this.state.currentStepIndex = stepIndex;
      this.state.topologyVisible = false;
      window.location.hash = `#service/${serviceId}/step/${stepIndex + 1}`;
      
      // Close mobile sidebar if open
      if (this.elements.sidebar) {
        this.elements.sidebar.classList.remove('open');
      }
    },

    navigateStep(delta) {
      const service = window.AWS_DE_REGISTRY.getService(this.state.currentServiceId);
      if (!service || !Array.isArray(service.steps)) return;

      const totalSteps = service.steps.length;
      const nextIndex = this.state.currentStepIndex + delta;

      if (nextIndex >= 0 && nextIndex < totalSteps) {
        this.state.currentStepIndex = nextIndex;
        window.location.hash = `#service/${this.state.currentServiceId}/step/${nextIndex + 1}`;
      } else if (nextIndex >= totalSteps) {
        // Mark service as completed
        this.state.completedServices.add(this.state.currentServiceId);
        this.state.saveCompleted();
        this.showToast(`Walkthrough for ${service.title} completed! Marked in sidebar.`);
        this.renderSidebar();
      }
    },

    renderCurrentView() {
      const registry = window.AWS_DE_REGISTRY;
      if (!registry) return;

      const service = registry.getService(this.state.currentServiceId);
      if (!service) return;

      const steps = service.steps || [];
      const currentStep = steps[this.state.currentStepIndex] || steps[0] || {};
      const stepNum = this.state.currentStepIndex + 1;
      const totalSteps = steps.length;

      // Update Topology containers
      if (this.elements.topologyContainer) {
        this.elements.topologyContainer.classList.remove('visible');
      }
      if (this.elements.consoleSimulatorContainer) {
        this.elements.consoleSimulatorContainer.style.display = 'block';
      }
      if (this.elements.btnHeaderTopology) {
        this.elements.btnHeaderTopology.classList.remove('active');
      }

      // 1. Render Sidebar
      this.renderSidebar();

      // 2. Render Breadcrumbs
      if (this.elements.breadcrumbsContainer && window.AWS_DE_COMPONENTS.breadcrumbs) {
        const crumbs = [
          { label: "AWS Management Console", href: `#service/${this.state.currentServiceId}/step/1` },
          { label: service.category || "Data Engineering", href: `#service/${this.state.currentServiceId}/step/1` },
          { label: service.title, href: `#service/${this.state.currentServiceId}/step/1` },
          { label: `Step ${stepNum}: ${currentStep.stepTitle || 'Configuration'}`, href: '#' }
        ];
        window.AWS_DE_COMPONENTS.breadcrumbs.render(this.elements.breadcrumbsContainer, crumbs);
      }

      // 3. Render Service Header Banner
      if (this.elements.serviceBanner) {
        this.elements.serviceBanner.innerHTML = `
          <div class="service-banner-main">
            <div class="service-banner-meta">
              <span class="category-tag">${this.escapeHtml(service.category || 'Data Engineering')}</span>
              <span class="aws-badge-prod">Production Guideline</span>
            </div>
            <h1 class="service-title-display">${this.escapeHtml(service.fullTitle || service.title)}</h1>
            <p class="service-summary-display">${this.escapeHtml(service.summary || '')}</p>
          </div>
          <div class="service-banner-actions">
            <button id="btn-banner-topology" class="btn btn-secondary">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect><rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect></svg>
              <span>View In Architecture Map</span>
            </button>
          </div>
        `;

        const bannerTopoBtn = this.elements.serviceBanner.querySelector('#btn-banner-topology');
        if (bannerTopoBtn) {
          bannerTopoBtn.addEventListener('click', () => {
            window.location.hash = '#topology';
          });
        }
      }

      // 4. Render Step Progression Bar
      if (this.elements.progressionContainer && window.AWS_DE_COMPONENTS.progress) {
        window.AWS_DE_COMPONENTS.progress.render(
          this.elements.progressionContainer,
          steps,
          this.state.currentStepIndex,
          (clickedIndex) => {
            this.state.currentStepIndex = clickedIndex;
            window.location.hash = `#service/${this.state.currentServiceId}/step/${clickedIndex + 1}`;
          }
        );
      }

      // 5. Render Console Simulator
      if (this.elements.consoleSimulatorContainer && window.AWS_DE_COMPONENTS.consoleSimulator) {
        window.AWS_DE_COMPONENTS.consoleSimulator.render(this.elements.consoleSimulatorContainer, currentStep);
      }

      // 6. Update Action Footer Buttons
      if (this.elements.prevStepBtn) {
        this.elements.prevStepBtn.disabled = this.state.currentStepIndex === 0;
      }
      if (this.elements.nextStepBtn) {
        if (this.state.currentStepIndex === totalSteps - 1) {
          this.elements.nextStepBtn.innerHTML = `Complete Walkthrough &check;`;
        } else {
          const nextStepTitle = steps[stepNum] ? steps[stepNum].stepTitle : 'Next';
          this.elements.nextStepBtn.innerHTML = `Next: Step ${stepNum + 1} &rarr;`;
        }
      }

      // Scroll to top of content smoothly
      if (typeof window.scrollTo === 'function') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
    },

    renderSidebar() {
      if (!this.elements.sidebarNav || !window.AWS_DE_COMPONENTS.navigation) return;

      window.AWS_DE_COMPONENTS.navigation.render(
        this.elements.sidebarNav,
        this.state.currentServiceId,
        (selectedServiceId) => {
          this.navigateToService(selectedServiceId, 0);
        },
        this.state.completedServices
      );
    },

    renderTopologyView() {
      if (this.elements.topologyContainer && window.AWS_DE_COMPONENTS.topologyMap) {
        this.elements.topologyContainer.classList.add('visible');
        if (this.elements.consoleSimulatorContainer) {
          this.elements.consoleSimulatorContainer.style.display = 'none';
        }
        if (this.elements.btnHeaderTopology) {
          this.elements.btnHeaderTopology.classList.add('active');
        }

        window.AWS_DE_COMPONENTS.topologyMap.render(
          this.elements.topologyContainer,
          (clickedServiceId) => {
            this.navigateToService(clickedServiceId, 0);
          },
          this.state.currentServiceId
        );
      }

      // Update Breadcrumbs
      if (this.elements.breadcrumbsContainer && window.AWS_DE_COMPONENTS.breadcrumbs) {
        const crumbs = [
          { label: "AWS Management Console", href: `#service/${this.state.currentServiceId}/step/1` },
          { label: "Architecture Topology Map", href: "#topology" }
        ];
        window.AWS_DE_COMPONENTS.breadcrumbs.render(this.elements.breadcrumbsContainer, crumbs);
      }

      if (typeof window.scrollTo === 'function') {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
    },

    toggleTheme() {
      this.state.theme = this.state.theme === 'light' ? 'dark' : 'light';
      this.applyTheme(this.state.theme);
      this.state.saveTheme();
    },

    applyTheme(theme) {
      document.documentElement.setAttribute('data-theme', theme);
      if (this.elements && this.elements.themeToggleBtn) {
        this.elements.themeToggleBtn.innerHTML = theme === 'dark' 
          ? `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"></circle><line x1="12" y1="1" x2="12" y2="3"></line><line x1="12" y1="21" x2="12" y2="23"></line><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line><line x1="1" y1="12" x2="3" y2="12"></line><line x1="21" y1="12" x2="23" y2="12"></line><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line></svg>`
          : `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>`;
      }
    },

    exportBlueprintJson() {
      if (!window.AWS_DE_REGISTRY) return;

      const fullBlueprint = {
        title: "AWS Enterprise Data Engineering Platform Architecture",
        generatedAt: new Date().toISOString(),
        guideline: "AWS Well-Architected Analytics Lens",
        services: {}
      };

      const allMeta = window.AWS_DE_REGISTRY.getAllServices();
      allMeta.forEach(m => {
        fullBlueprint.services[m.id] = window.AWS_DE_REGISTRY.getService(m.id);
      });

      const blob = new Blob([JSON.stringify(fullBlueprint, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `aws-data-engineering-blueprint-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);

      this.showToast("Exported complete AWS Data Engineering Blueprint JSON!");
    },

    showToast(message) {
      if (!this.elements.toast) return;
      this.elements.toast.textContent = message;
      this.elements.toast.classList.add('show');
      setTimeout(() => {
        this.elements.toast.classList.remove('show');
      }, 3500);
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
  window.AWS_DE_APP = App;

  // Auto-init on DOMContentLoaded
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => App.init());
  } else {
    App.init();
  }
})();
