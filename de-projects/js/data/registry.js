/**
 * Enterprise Data Engineering Production Projects Registry
 * Central store for the 4 end-to-end production Data Engineering projects.
 */

(function () {
  'use strict';

  const PROJECT_ORDER = [
    'fintech-cdc-streaming',
    'medallion-lakehouse-dbt',
    'clickstream-100k-scale',
    'self-healing-data-quality'
  ];

  const MODULE_DEFINITIONS = [
    { id: 'overview', num: 1, title: 'Executive Overview & Plain-English Walkthrough', shortTitle: 'Overview & Data Story', icon: '📖' },
    { id: 'architecture', num: 2, title: 'Interactive Architecture & Animated Data Flow', shortTitle: 'Architecture & Flows', icon: '⚡' },
    { id: 'consoleSteps', num: 3, title: 'Project-Specific AWS Console Walkthrough', shortTitle: 'AWS Console Clicks', icon: '☁️' },
    { id: 'dockerSandbox', num: 4, title: 'Local Docker Compose Sandbox & Generator', shortTitle: 'Docker Sandbox', icon: '🐳' },
    { id: 'terraformIaC', num: 5, title: 'Production IaC (Terraform & CloudFormation)', shortTitle: 'Terraform & CFN IaC', icon: '🏗️' },
    { id: 'codebase', num: 6, title: 'Complete Production Codebase Explorer', shortTitle: 'Production Codebase', icon: '💻' },
    { id: 'testingSuite', num: 7, title: 'Automated Testing & Data Quality Suite', shortTitle: 'Tests & Data Quality', icon: '🧪' },
    { id: 'interviewPlaybook', num: 8, title: 'Senior/Staff Interview Defense Playbook', shortTitle: 'Interview Defense', icon: '🎯' }
  ];

  const projects = {};

  const Registry = {
    PROJECT_ORDER,
    MODULE_DEFINITIONS,

    registerProject(projectObj) {
      if (!projectObj || !projectObj.slug) {
        throw new Error('Cannot register project without a valid slug.');
      }
      projects[projectObj.slug] = projectObj;
      if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
        try {
          window.dispatchEvent(new CustomEvent('de_project_registered', { detail: { slug: projectObj.slug } }));
        } catch (e) {}
      }
    },

    getProject(slug) {
      return projects[slug] || null;
    },

    getAllProjects() {
      const ordered = [];
      for (const slug of PROJECT_ORDER) {
        if (projects[slug]) ordered.push(projects[slug]);
      }
      for (const key of Object.keys(projects)) {
        if (!PROJECT_ORDER.includes(key)) ordered.push(projects[key]);
      }
      return ordered;
    },

    getModuleDefinitions() {
      return MODULE_DEFINITIONS;
    },

    searchAll(query) {
      if (!query || typeof query !== 'string') return [];
      const q = query.trim().toLowerCase();
      if (!q) return [];

      const results = [];
      for (const proj of this.getAllProjects()) {
        // Search Overview
        if (proj.overview) {
          const ovText = [
            proj.title,
            proj.subtitle,
            proj.domain,
            proj.overview.businessProblem,
            proj.overview.plainEnglishAnalogy,
            (proj.overview.recordJourney || []).map(r => `${r.stage} ${r.plainEnglish} ${r.payloadSnapshot}`).join(' ')
          ].join(' ').toLowerCase();
          if (ovText.includes(q)) {
            results.push({
              projectSlug: proj.slug,
              projectTitle: proj.shortTitle || proj.title,
              moduleId: 'overview',
              moduleTitle: 'Executive Overview & Record Journey',
              matchTitle: `${proj.shortTitle}: Business Problem & Record Journey`,
              snippet: proj.overview.businessProblem.slice(0, 140) + '...'
            });
          }
        }

        // Search Architecture Flows
        if (proj.architecture && Array.isArray(proj.architecture.nodes)) {
          for (const node of proj.architecture.nodes) {
            const nodeText = `${node.label} ${node.sublabel} ${node.role} ${node.configSummary}`.toLowerCase();
            if (nodeText.includes(q)) {
              results.push({
                projectSlug: proj.slug,
                projectTitle: proj.shortTitle || proj.title,
                moduleId: 'architecture',
                moduleTitle: 'Architecture & Flows',
                matchTitle: `Node: ${node.label} (${node.sublabel})`,
                snippet: node.role
              });
            }
          }
        }

        // Search AWS Console Steps & Fields
        if (Array.isArray(proj.consoleSteps)) {
          for (const step of proj.consoleSteps) {
            for (const field of step.fields || []) {
              const fText = `${step.service} ${step.stepTitle} ${field.label} ${field.recommendedValue} ${field.whyOnlyThisOption} ${field.alternativePitfall}`.toLowerCase();
              if (fText.includes(q)) {
                results.push({
                  projectSlug: proj.slug,
                  projectTitle: proj.shortTitle || proj.title,
                  moduleId: 'consoleSteps',
                  subTarget: `step-${step.stepNumber}`,
                  moduleTitle: `AWS Console Step ${step.stepNumber}: ${step.service}`,
                  matchTitle: `${field.label} = ${field.recommendedValue}`,
                  snippet: field.whyOnlyThisOption.slice(0, 140) + '...'
                });
              }
            }
          }
        }

        // Search Docker & Terraform files
        if (proj.dockerSandbox && Array.isArray(proj.dockerSandbox.files)) {
          for (const f of proj.dockerSandbox.files) {
            if (`${f.path} ${f.purpose} ${f.content}`.toLowerCase().includes(q)) {
              results.push({
                projectSlug: proj.slug,
                projectTitle: proj.shortTitle || proj.title,
                moduleId: 'dockerSandbox',
                moduleTitle: 'Local Docker Sandbox',
                matchTitle: f.path,
                snippet: f.purpose
              });
            }
          }
        }
        if (proj.terraformIaC && Array.isArray(proj.terraformIaC.files)) {
          for (const f of proj.terraformIaC.files) {
            if (`${f.path} ${f.purpose} ${f.content}`.toLowerCase().includes(q)) {
              results.push({
                projectSlug: proj.slug,
                projectTitle: proj.shortTitle || proj.title,
                moduleId: 'terraformIaC',
                moduleTitle: 'Terraform & CFN IaC',
                matchTitle: f.path,
                snippet: f.purpose
              });
            }
          }
        }

        // Search Codebase files
        if (proj.codebase && Array.isArray(proj.codebase.files)) {
          for (const f of proj.codebase.files) {
            if (`${f.path} ${f.language} ${f.purpose} ${f.content}`.toLowerCase().includes(q)) {
              results.push({
                projectSlug: proj.slug,
                projectTitle: proj.shortTitle || proj.title,
                moduleId: 'codebase',
                subTarget: f.path,
                moduleTitle: 'Production Codebase',
                matchTitle: f.path,
                snippet: f.purpose
              });
            }
          }
        }

        // Search Testing Suite
        if (proj.testingSuite && Array.isArray(proj.testingSuite.files)) {
          for (const f of proj.testingSuite.files) {
            if (`${f.path} ${f.purpose} ${f.content}`.toLowerCase().includes(q)) {
              results.push({
                projectSlug: proj.slug,
                projectTitle: proj.shortTitle || proj.title,
                moduleId: 'testingSuite',
                moduleTitle: 'Tests & Data Quality',
                matchTitle: f.path,
                snippet: f.purpose
              });
            }
          }
        }

        // Search Interview Playbook
        if (proj.interviewPlaybook && Array.isArray(proj.interviewPlaybook.deepDiveQAs)) {
          for (let i = 0; i < proj.interviewPlaybook.deepDiveQAs.length; i++) {
            const qa = proj.interviewPlaybook.deepDiveQAs[i];
            if (`${qa.question} ${qa.answer} ${qa.category}`.toLowerCase().includes(q)) {
              results.push({
                projectSlug: proj.slug,
                projectTitle: proj.shortTitle || proj.title,
                moduleId: 'interviewPlaybook',
                subTarget: `qa-${i}`,
                moduleTitle: 'Interview Defense Playbook',
                matchTitle: qa.question,
                snippet: qa.answer.slice(0, 140) + '...'
              });
            }
          }
        }
      }
      return results.slice(0, 40);
    }
  };

  if (typeof window !== 'undefined') {
    window.DE_PROJECTS_REGISTRY = Registry;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = Registry;
  }
})();
