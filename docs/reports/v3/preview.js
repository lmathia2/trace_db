// a small stand-in for the host page, for looking at the report before it is published
const DATA = /*DATA*/null, drawings = {};
const dash = { colors: ['light-dark(#257de0,#338ced)', 'light-dark(#f47230,#e76624)', 'light-dark(#00b894,#00a888)'], data: id => ({ status: id in DATA ? 'ok' : 'missing', data: DATA[id] }), draw: (n, fn) => { drawings[n] = fn; } };
const tokens = { 'color-fg': '#191919,#efefef', 'color-bg': '#fff,#191919', 'color-panel': '#f6f6f6,#262626', 'cds-text-secondary': '#5f5f5f,#a6a6a6', 'color-border-line': '#dedede,#3a3a3a', 'cds-chart-muted': '#c4c4c4,#5c5c5c', 'cds-chart-grid': '#dedede,#3a3a3a', 'cds-chart-reference': '#191919,#efefef', 'cds-surface-popover': '#fff,#262626', 'cds-border': '#dedede,#3a3a3a' };
for (const n in tokens) document.documentElement.style.setProperty('--' + n, `light-dark(${tokens[n]})`);
document.documentElement.style.cssText += ';color-scheme:' + (location.hash === '#dark' ? 'dark' : 'light') + ';background:var(--color-bg);--font-anthropic-serif:Charter,Georgia,serif;--font-anthropic-sans:"Helvetica Neue",Arial,sans-serif';
const run = () => document.querySelectorAll('[data-draw]').forEach(el => { if (!drawings[el.dataset.draw]) throw Error('no drawing ' + el.dataset.draw); drawings[el.dataset.draw](el); });
