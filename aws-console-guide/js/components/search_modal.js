/**
 * Search Modal Component
 * Global instant search modal across all 15 AWS DE services, steps, field labels,
 * recommended values, and "Why this option?" rationales with keyword highlighting.
 */

(function () {
  'use strict';

  const SEARCH_ICON = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>`;
  const CLOSE_ICON = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>`;

  const SearchModal = {
    isOpen: false,
    selectedIndex: 0,
    currentResults: [],
    onSelectCallback: null,

    /**
     * Initializes the modal DOM and keyboard shortcuts.
     * @param {HTMLElement} mountPoint 
     * @param {Function} onSelect 
     */
    init(mountPoint, onSelect) {
      this.onSelectCallback = onSelect;

      let modalEl = document.getElementById('search-modal-backdrop');
      if (!modalEl) {
        modalEl = document.createElement('div');
        modalEl.id = 'search-modal-backdrop';
        modalEl.className = 'modal-backdrop';

        const card = document.createElement('div');
        card.className = 'search-modal-card';
        card.setAttribute('role', 'dialog');
        card.setAttribute('aria-modal', 'true');
        card.setAttribute('aria-label', 'Search AWS DE Console Guide');

        const header = document.createElement('div');
        header.className = 'search-input-header';

        const iconSpan = document.createElement('span');
        iconSpan.innerHTML = SEARCH_ICON;

        const input = document.createElement('input');
        input.type = 'text';
        input.id = 'global-search-input';
        input.className = 'search-input-box';
        input.placeholder = "Search services, fields, 'Why this option?' rationales, KMS, S3, Glue...";
        input.setAttribute('autocomplete', 'off');

        const closeBtn = document.createElement('button');
        closeBtn.id = 'search-modal-close';
        closeBtn.className = 'search-close-btn';
        closeBtn.setAttribute('aria-label', 'Close search');
        closeBtn.innerHTML = CLOSE_ICON;

        header.appendChild(iconSpan);
        header.appendChild(input);
        header.appendChild(closeBtn);

        const resultsList = document.createElement('div');
        resultsList.id = 'search-results-container';
        resultsList.className = 'search-results-list';
        resultsList.innerHTML = '<div class="search-empty-state">Type a keyword to search across all data engineering services and architectural rationales...</div>';

        const footer = document.createElement('div');
        footer.className = 'search-footer-hints';
        footer.innerHTML = '<span>Navigate with <kbd>↑</kbd> <kbd>↓</kbd></span><span>Select with <kbd>Enter</kbd></span><span>Close with <kbd>Esc</kbd></span>';

        card.appendChild(header);
        card.appendChild(resultsList);
        card.appendChild(footer);
        modalEl.appendChild(card);

        (mountPoint || document.body).appendChild(modalEl);
      }

      this.modalEl = modalEl;
      this.inputEl = (modalEl.querySelector && modalEl.querySelector('#global-search-input')) || document.getElementById('global-search-input');
      this.resultsContainer = (modalEl.querySelector && modalEl.querySelector('#search-results-container')) || document.getElementById('search-results-container');
      this.closeBtn = (modalEl.querySelector && modalEl.querySelector('#search-modal-close')) || document.getElementById('search-modal-close');

      // Bind events
      this.bindEvents();
    },

    bindEvents() {
      // Input typing with debounce
      let debounceTimer = null;
      if (this.inputEl && this.inputEl.addEventListener) {
        this.inputEl.addEventListener('input', () => {
          clearTimeout(debounceTimer);
          debounceTimer = setTimeout(() => {
            this.executeSearch(this.inputEl.value);
          }, 120);
        });
      }

      // Close button
      if (this.closeBtn && this.closeBtn.addEventListener) {
        this.closeBtn.addEventListener('click', () => this.close());
      }

      // Click outside
      if (this.modalEl && this.modalEl.addEventListener) {
        this.modalEl.addEventListener('click', (e) => {
          if (e.target === this.modalEl) {
            this.close();
          }
        });
      }

      // Keyboard navigation
      document.addEventListener('keydown', (e) => {
        // Open on Ctrl+K or Cmd+K or / (when not in an input)
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
          e.preventDefault();
          this.open();
          return;
        }

        if (e.key === '/' && !['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName)) {
          e.preventDefault();
          this.open();
          return;
        }

        if (!this.isOpen) return;

        if (e.key === 'Escape') {
          e.preventDefault();
          this.close();
        } else if (e.key === 'ArrowDown') {
          e.preventDefault();
          this.moveSelection(1);
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          this.moveSelection(-1);
        } else if (e.key === 'Enter') {
          e.preventDefault();
          this.confirmSelection();
        }
      });
    },

    open(initialQuery = '') {
      this.isOpen = true;
      this.modalEl.classList.add('open');
      this.inputEl.value = initialQuery;
      this.inputEl.focus();
      this.executeSearch(initialQuery);
    },

    close() {
      this.isOpen = false;
      this.modalEl.classList.remove('open');
      this.inputEl.blur();
    },

    executeSearch(query) {
      if (!window.AWS_DE_REGISTRY) return;

      const results = window.AWS_DE_REGISTRY.searchServices(query);
      this.currentResults = results;
      this.selectedIndex = 0;
      this.renderResults(results, query);
    },

    renderResults(results, query) {
      if (!query || query.trim() === '') {
        this.resultsContainer.innerHTML = '<div class="search-empty-state">Type a keyword to search across all data engineering services and architectural rationales...</div>';
        return;
      }

      if (!results || results.length === 0) {
        this.resultsContainer.innerHTML = `<div class="search-empty-state">No matching results found for "<strong>${this.escapeHtml(query)}</strong>". Try searching for "S3", "KMS", "Parquet", "Backoff", or "Glue".</div>`;
        return;
      }

      let html = '';
      results.slice(0, 30).forEach((item, idx) => {
        const isSelected = idx === this.selectedIndex;
        const highlightedTitle = this.highlightMatches(item.title, query);
        const highlightedSnippet = this.highlightMatches(item.snippet, query);

        html += `
          <div class="search-result-item ${isSelected ? 'highlighted' : ''}" data-result-index="${idx}">
            <div class="result-item-title">
              <span>${highlightedTitle}</span>
              <span class="result-category-badge">${this.escapeHtml(item.matchField || item.category)}</span>
            </div>
            <div class="result-item-snippet">${highlightedSnippet}</div>
          </div>
        `;
      });

      this.resultsContainer.innerHTML = html;

      // Click on result item
      this.resultsContainer.querySelectorAll('.search-result-item').forEach(el => {
        el.addEventListener('click', () => {
          const idx = parseInt(el.getAttribute('data-result-index'), 10);
          this.selectItem(idx);
        });
      });
    },

    moveSelection(delta) {
      if (this.currentResults.length === 0) return;
      this.selectedIndex = (this.selectedIndex + delta + this.currentResults.length) % this.currentResults.length;
      
      const items = this.resultsContainer.querySelectorAll('.search-result-item');
      items.forEach((item, idx) => {
        if (idx === this.selectedIndex) {
          item.classList.add('highlighted');
          item.scrollIntoView({ block: 'nearest' });
        } else {
          item.classList.remove('highlighted');
        }
      });
    },

    confirmSelection() {
      if (this.currentResults.length > 0 && this.currentResults[this.selectedIndex]) {
        this.selectItem(this.selectedIndex);
      }
    },

    selectItem(idx) {
      const item = this.currentResults[idx];
      if (!item) return;

      this.close();

      if (this.onSelectCallback) {
        this.onSelectCallback(item.serviceId, item.stepNumber || 1, item.fieldId);
      } else {
        window.location.hash = `#service/${item.serviceId}/step/${item.stepNumber || 1}`;
      }
    },

    highlightMatches(text, query) {
      if (!text) return '';
      if (!query || !query.trim()) return this.escapeHtml(text);

      const escapedQuery = query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const regex = new RegExp(`(${escapedQuery})`, 'gi');
      
      const parts = String(text).split(regex);
      return parts.map(part => {
        if (part.toLowerCase() === query.toLowerCase()) {
          return `<span class="search-highlight">${this.escapeHtml(part)}</span>`;
        }
        return this.escapeHtml(part);
      }).join('');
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
  window.AWS_DE_COMPONENTS.searchModal = SearchModal;
  window.renderSearchModal = SearchModal.renderResults.bind(SearchModal);
})();
