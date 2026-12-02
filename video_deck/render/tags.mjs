// Renders the speaker name tags (one transparent PNG per recording, in the deck's Geist font)
// into render/tags/. compose.swift lays them over the bottom-left of the face-cam box.
// usage: node tags.mjs
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const NAMES = ['Vir Dang', 'Rohan Goyal', 'Reya Saigal', 'Aditya Arora', 'Vedant Kapoor'];   // DL1..DL5
const PAD = 8;   // transparent margin around each tag, room for its shadow (compose.swift uses the same value)

const here = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.join(here, 'tags'); fs.mkdirSync(outDir, { recursive: true });
const chrome = path.join(os.homedir(), 'Library/Caches/ms-playwright/chromium-1223/chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing');
const port = 9334;
const ch = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, '--window-size=800,600', '--hide-scrollbars',
  '--force-device-scale-factor=1', `--user-data-dir=${path.join(os.tmpdir(), 'pam-tags-profile')}`, 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let list;
for (let i = 0; i < 100; i++) { try { list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (list.length) break; } catch { } await sleep(200); }
const ws = new WebSocket(list.find(t => t.type === 'page').webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evalJS = async expr => (await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;

const html = `<!doctype html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@500;600&display=block" rel="stylesheet">
<style>
html,body{margin:0;background:transparent}
.w{display:inline-block;padding:${PAD}px;margin:0 0 6px 0}
.t{display:inline-flex;align-items:center;gap:9px;padding:6px 13px 7px 11px;border-radius:8px;
  background:rgba(251,251,250,.93);border:1px solid rgba(0,0,0,.06);box-shadow:0 1px 4px rgba(17,17,17,.10);
  font:500 17px/1.2 'Geist','Helvetica Neue',sans-serif;color:#2F3437;letter-spacing:.005em;white-space:nowrap}
.d{width:7px;height:7px;border-radius:50%;background:#346538}
</style></head><body>
${NAMES.map(n => `<div><div class="w"><div class="t"><span class="d"></span>${n}</div></div></div>`).join('')}
</body></html>`;
await send('Page.enable');
await send('Emulation.setDefaultBackgroundColorOverride', { color: { r: 0, g: 0, b: 0, a: 0 } });
await send('Page.navigate', { url: 'data:text/html;base64,' + Buffer.from(html).toString('base64') });
for (let i = 0; i < 100; i++) { if (await evalJS('document.readyState === "complete" && document.fonts.status === "loaded"')) break; await sleep(100); }
await evalJS('document.fonts.ready.then(() => 1)');
console.log('font:', await evalJS(`document.fonts.check("500 17px Geist") ? "Geist loaded" : "Geist MISSING"`));
const rects = await evalJS(`[...document.querySelectorAll('.w')].map(e => { const r = e.getBoundingClientRect(); return [r.x, r.y, r.width, r.height]; })`);
for (const [i, [x, y, w, h]] of rects.entries()) {
  const shot = await send('Page.captureScreenshot', { format: 'png', clip: { x, y, width: Math.ceil(w), height: Math.ceil(h), scale: 1 } });
  const f = path.join(outDir, `tag${i + 1}.png`);
  fs.writeFileSync(f, Buffer.from(shot.result.data, 'base64'));
  console.log(f, Math.ceil(w), 'x', Math.ceil(h), NAMES[i]);
}
ws.close(); ch.kill();
