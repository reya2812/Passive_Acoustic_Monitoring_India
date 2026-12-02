// Lists visible elements that overlap the face-cam zone, over the whole timeline.
// usage: node scan.mjs [step=0.5] [x0=1408] [y0=764]
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import os from 'node:os';
const here = path.dirname(fileURLToPath(import.meta.url));
const [stepS = '0.5', x0 = '1408', y0 = '764'] = process.argv.slice(2);
const page = pathToFileURL(path.join(here, '..', 'PAM_India_Animated_Video.html')).href + '?render';
const chrome = path.join(os.homedir(), 'Library/Caches/ms-playwright/chromium-1223/chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing');
const port = 9334;
const ch = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, '--window-size=1920,1080', '--hide-scrollbars',
  '--force-device-scale-factor=1', '--allow-file-access-from-files', `--user-data-dir=${path.join(os.tmpdir(), 'pam-scan-profile')}`, 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let list;
for (let i = 0; i < 100; i++) { try { list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (list.length) break; } catch { } await sleep(200); }
const ws = new WebSocket(list.find(t => t.type === 'page').webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evalJS = async expr => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (r.result?.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails)); return r.result?.result?.value; };
await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: page });
for (let i = 0; i < 300; i++) { if (await evalJS('!!window.__ready')) break; await sleep(100); }
await evalJS('window.__ready.then(()=>1)'); await sleep(1500);
await evalJS(`window.__probe = (X0, Y0) => {
  const st = document.getElementById('stage'), sr = st.getBoundingClientRect(), out = [];
  const vis = e => { let o = 1; for (let n = e; n && n !== st; n = n.parentElement) { const cs = getComputedStyle(n); if (cs.visibility === 'hidden' || cs.display === 'none') return 0; o *= +cs.opacity; } return o; };
  for (const e of st.querySelectorAll('*')) {
    if (e.classList.contains('blob') || e.closest('.blob') || e.closest('.katex-mathml')) continue;
    const leaf = !e.children.length || [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim()) || ['path','rect','circle','line','polyline','img','text'].includes(e.tagName);
    const cs = getComputedStyle(e);
    const boxy = cs.backgroundColor !== 'rgba(0, 0, 0, 0)' || cs.borderTopWidth !== '0px' || cs.backgroundImage !== 'none';
    if (!leaf && !boxy) continue;
    if (e.tagName === 'svg' || e.tagName === 'g') continue;
    let r = e.getBoundingClientRect(); if (r.width < 1 && r.height < 1) continue;
    if (!boxy && !['path','rect','circle','line','polyline','img'].includes(e.tagName) && e.namespaceURI !== 'http://www.w3.org/2000/svg') {
      const rg = document.createRange(); rg.selectNodeContents(e); const rs = [...rg.getClientRects()].filter(q => q.width > 0);
      if (!rs.length) continue;
      r = { left: Math.min(...rs.map(q => q.left)), top: Math.min(...rs.map(q => q.top)), right: Math.max(...rs.map(q => q.right)), bottom: Math.max(...rs.map(q => q.bottom)) }; r.width = r.right - r.left; r.height = r.bottom - r.top;
    }
    const x1 = r.right - sr.left, y1 = r.bottom - sr.top, xa = r.left - sr.left, ya = r.top - sr.top;
    if (x1 <= X0 || y1 <= Y0 || xa >= 1920 || ya >= 1080) continue;
    if (vis(e) < 0.05) continue;
    let a = e, path = []; while (a && a !== st && path.length < 3) { path.unshift(a.id ? '#' + a.id : a.tagName.toLowerCase() + (a.getAttribute('class') ? '.' + a.getAttribute('class').split(' ')[0] : '')); if (a.id) break; a = a.parentElement; }
    const scene = e.closest('section')?.id || 'chrome';
    out.push(scene + ' ' + path.join('>') + ' "' + (e.textContent || '').trim().slice(0, 30) + '" [' + Math.round(xa) + ',' + Math.round(ya) + ' ' + Math.round(r.width) + 'x' + Math.round(r.height) + ']');
  }
  return out;
}`);
const dur = await evalJS('window.__dur'), step = +stepS, seen = new Map();
for (let t = 0; t <= dur; t += step) {
  await evalJS(`__seek(${t})`);
  for (const s of await evalJS(`__probe(${x0},${y0})`)) { const k = s.replace(/ \[.*\]$/, ''); if (!seen.has(k)) seen.set(k, { first: t, last: t, ex: s }); else seen.get(k).last = t; }
}
for (const [k, v] of seen) console.log(`${v.first.toFixed(1)}-${v.last.toFixed(1)}  ${v.ex}`);
ws.close(); ch.kill();
