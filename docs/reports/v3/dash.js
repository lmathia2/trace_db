// draws what the data decides; the words are in index.html
document.querySelectorAll('.ppr').forEach(a => ['plain', 'indexed', 'lance'].forEach((n, i) => a.style.setProperty('--' + n, dash.colors[i])));
const rows = id => { const r = dash.data(id); return r.status === 'ok' && Array.isArray(r.data) && r.data.length ? r.data : null; };
const C = n => `var(--${n})`;
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const t = (x, y, s, a = 'start', c = '') => `<text x="${x}" y="${y}" text-anchor="${a}" class="${c}">${esc(s)}</text>`;
const r = (x, y, w, h, f, tip) => `<rect x="${x}" y="${y}" width="${Math.max(1, w)}" height="${h}" rx="2" style="fill:${C(f)}" data-t="${esc(tip)}"/>`;
const l = (x1, y1, x2, y2, c) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${c}"/>`;
const f = x => x < .1 ? x.toFixed(3) : x < 1 ? x.toFixed(2) : x < 100 ? x.toFixed(1) : x.toFixed(0);
const k = x => x >= 1e6 ? x / 1e6 + 'M' : x >= 1e3 ? x / 1e3 + 'k' : x;
const max = a => Math.max(...a);

dash.draw('num', el => {
  const d = rows(el.dataset.source), v = d && d[+el.dataset.row][el.dataset.field];
  el.textContent = v == null ? '—' : v;
});

dash.draw('rows', tb => {
  const d = rows(tb.dataset.source) || [];
  tb.replaceChildren(...d.map(x => {
    const tr = document.createElement('tr'), y = x.layout;
    if (y.row) tr.className = y.row;
    for (let i = 1; `c${i}` in x; i++) {
      const td = document.createElement('td');
      if (y.left.includes(i - 1)) td.className = 'l';
      if (y.span > 1) td.colSpan = y.span;
      td.textContent = x[`c${i}`];
      tr.append(td);
    }
    return tr;
  }));
});

// each figure gets its rows and the width, and returns its height and its marks; every text in it is escaped
const F = {
  f1a(d, w) {
    const x0 = 118, u = w - x0 - 42, p = v => v < .001 ? '<0.1%' : (100 * v).toFixed(1) + '%';
    return [d.length * 34, d.map((g, i) => { const y = i * 34;
      return t(0, y + 18, g.name) + r(x0, y + 4, g.runs * u, 10, 'grey', g.name + ': ' + p(g.runs) + ' of runs') + r(x0, y + 16, g.bytes * u, 10, 'plain', g.name + ': ' + p(g.bytes) + ' of bytes') + t(x0 + Math.max(g.runs, g.bytes) * u + 6, y + 20, p(g.bytes), 'start', 'm'); }).join('')];
  },
  f1b(d, w) {
    const h = 250, a = 500, b = 1.2e6, X = v => 34 + (w - 44) * Math.log(v / a) / Math.log(b / a), Y = q => h - 34 - q * (h - 60);
    let o = '';
    for (const q of [0, .5, 1]) o += l(34, Y(q), w - 10, Y(q), 'ax') + t(28, Y(q) + 4, q * 100 + '%', 'end', 'm');
    for (const v of [1e3, 1e4, 1e5, 1e6]) o += t(X(v), h - 14, k(v), 'middle', 'm');
    for (const v of [32e3, 128e3]) o += l(X(v), 16, X(v), Y(0), 'lim') + t(X(v), 11, k(v), 'middle', 'm');
    for (const [n, c, m] of [['logged', 'grey', 'every call in full'], ['stored', 'plain', 'each message once']])
      o += `<polyline fill="none" style="stroke:${C(c)}" stroke-width="2.5" points="${d.map(x => X(+x[n]) + ',' + Y(+x.share)).join(' ')}"/>` + d.map(x => `<circle cx="${X(+x[n])}" cy="${Y(+x.share)}" r="7" fill="transparent" data-t="${m}: ${Math.round(x.share * 100)}% of runs have at most ${(+x[n]).toLocaleString('en')} tokens"/>`).join('');
    return [h, o];
  },
  f2(d, w) {
    const x0 = 104, u = (w - x0 - 92) / max(d.map(x => x.input || 0));
    return [d.length * 21, d.map((x, i) => { const y = i * 21, call = x.kind === 'model call'; let b = t(0, y + 14, x.step + ' ' + (call ? 'model call' : 'tool call'));
      if (!call) return b + r(x0, y + 3, x.output * u, 14, 'indexed', x.output + ' tokens returned') + t(x0 + x.output * u + 8, y + 14, x.output, 'start', 'm');
      const old = x.repeated || 0, nw = x.input - old;
      return b + (old ? r(x0, y + 3, old * u, 14, 'grey', old + ' tokens sent before') : '') + (nw ? r(x0 + old * u + (old ? 2 : 0), y + 3, nw * u, 14, 'plain', nw + ' new tokens') : '') + t(x0 + x.input * u + 8, y + 14, x.failed ? x.input + ', failed' : x.input.toLocaleString('en'), 'start', 'm'); }).join('')];
  },
  f4(d, w) {
    const N = {plain: 'Plain Parquet', indexed: 'Indexed Parquet', lance: 'LanceDB'}, K = {all: ['grey', 'whole store'], text: ['plain', 'text'], index: ['indexed', 'text index'], rest: ['lance', 'steps, runs and other indexes']};
    const sum = e => d.filter(x => x.system === e).reduce((a, x) => a + x.bytes, 0), x0 = 118, u = (w - x0 - 62) / max(Object.keys(N).map(sum));
    return [132, Object.keys(N).map((e, i) => { const y = i * 44 + 6; let x = x0, o = t(0, y + 20, N[e]);
      for (const p in K) for (const {bytes: v} of d.filter(q => q.system === e && q.part === p)) { const z = Math.round(v / 1e9);
        o += r(x, y, v * u - 2, 30, K[p][0], K[p][1] + ': ' + z + ' GB');
        if (p !== 'all' && v * u > 34) o += `<text x="${x + v * u / 2}" y="${y + 20}" text-anchor="middle" style="fill:#111">${z}</text>`;
        x += v * u; }
      return o + t(x + 6, y + 20, Math.round(sum(e) / 1e9) + ' GB'); }).join('')];
  },
  f5(d, w) {
    const x0 = w < 500 ? 132 : 190, X = v => x0 + (w - x0 - 16) * Math.log(v / .005) / Math.log(300 / .005), H = d.length * 38;
    let o = '';
    for (const v of [.01, .1, 1, 10, 100]) o += l(X(v), 0, X(v), H, 'ax') + t(X(v), H + 18, v + ' s', 'middle', 'm');
    o += l(X(5), 0, X(5), H, 'lim');
    d.forEach((c, i) => { const y = i * 38; o += t(0, y + 23, c.name);
      [['plain', 'plain Parquet'], ['indexed', 'indexed Parquet'], ['lance', 'LanceDB']].forEach(([e, n], j) => {
        const m = +c[e + '_median'], z = +c[e + '_slowest'], v = y + 10 + j * 9, tip = `${c.name}, ${n}: median ${f(m)} s, slowest ${f(z)} s, ${c[e + '_over_5s']} of ${c.n} over 5 s`;
        o += `<g data-t="${esc(tip)}"><line x1="${X(m)}" y1="${v}" x2="${X(z)}" y2="${v}" style="stroke:${C(e)}" stroke-width="2.5"/><circle cx="${X(m)}" cy="${v}" r="4" style="fill:${C(e)}"/></g>`; }); });
    return [H + 24, o];
  },
  f6(d, w) {
    const K = [['copy', 'indexed', 'indexed, full local copy'], ['index', 'plain', 'indexed, texts on S3'], ['direct', 'grey', 'indexed, all on S3'], ['lance', 'lance', 'LanceDB, all on S3']];
    const nar = w < 560, x0 = nar ? 0 : 200, u = (w - x0 - 60) / max(d.flatMap(q => K.map(a => q[a[0]]))), S = nar ? 90 : 74;
    return [d.length * S, d.map((q, i) => { const y = i * S, y1 = y + (nar ? 20 : 4);
      return t(0, y + (nar ? 13 : 33), q.name.length > 30 ? q.name.slice(0, 28) + '…' : q.name) + K.map(([a, c, n], j) => r(x0, y1 + j * 15, q[a] * u, 12, c, q.name + ', ' + n + ': ' + f(q[a]) + ' s') + t(x0 + q[a] * u + 6, y1 + j * 15 + 11, f(q[a]), 'start', 'm')).join(''); }).join('')];
  },
};

for (const id in F) dash.draw(id, el => {
  const d = rows(el.dataset.source);
  if (!d) { el.textContent = dash.data(el.dataset.source).status === 'error' ? 'The data of this figure could not be loaded.' : '—'; return; }
  const w = Math.max(280, el.clientWidth), [h, marks] = F[id](d, w);
  el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" height="${h}">${marks}</svg><div class="tip" hidden></div>`;
  const tip = el.lastChild;
  el.onpointerleave = () => { tip.hidden = true; };
  el.onpointermove = e => {
    const g = e.target.closest('[data-t]');
    tip.hidden = !g;
    if (!g) return;
    tip.textContent = g.dataset.t;
    const b = el.getBoundingClientRect();
    tip.style.left = Math.max(0, Math.min(e.clientX - b.left + 12, b.width - tip.offsetWidth)) + 'px';
    tip.style.top = e.clientY - b.top + 14 + 'px';
  };
});
