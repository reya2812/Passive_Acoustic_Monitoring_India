// Renders PAM_India_Animated_Video.html frame by frame in headless Chromium (CDP).
// With COMPOSE=1 the frames go to ./compose, which adds the five recordings (clips.json) in the face-cam corner;
// otherwise to ./encode (picture only). Usually run through build.sh.
// usage: node render.mjs [out.mp4] [fps=30] [startSec=0] [endSec=dur] [audio.m4a]
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import path from 'node:path';
import os from 'node:os';

const here = path.dirname(fileURLToPath(import.meta.url));
const [out = path.join(here, '..', 'PAM_India_Animated_Video.mp4'), fpsS = '30', a = '0', b, audio] = process.argv.slice(2);
const fps = +fpsS;
const page = pathToFileURL(path.join(here, '..', 'PAM_India_Animated_Video.html')).href + '?render';
const chrome = path.join(os.homedir(), 'Library/Caches/ms-playwright/chromium-1223/chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing');
const port = 9333;
const ch = spawn(chrome, ['--headless=new', `--remote-debugging-port=${port}`, '--window-size=1920,1080', '--hide-scrollbars',
  '--force-device-scale-factor=1', '--allow-file-access-from-files', `--user-data-dir=${path.join(os.tmpdir(), 'pam-render-profile')}`, 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let list;
for (let i = 0; i < 100; i++) { try { list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (list.length) break; } catch { } await sleep(200); }
const target = list.find(t => t.type === 'page');
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evalJS = async expr => { const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (r.result?.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails)); return r.result?.result?.value; };

await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: page });
for (let i = 0; i < 300; i++) { if (await evalJS('!!window.__ready')) break; await sleep(100); }
await evalJS('window.__ready.then(()=>1)');
await sleep(1500); // let web fonts and KaTeX settle
const dur = await evalJS('window.__dur');
const t0 = +a, t1 = b ? +b : dur;
const n = Math.round((t1 - t0) * fps);
// COMPOSE=1: put the speaker recordings (clips.json) in the face-cam box and use their audio
const enc = process.env.COMPOSE
  ? spawn(path.join(here, 'compose'), [out, String(fps), String(t0), path.join(here, 'clips.json')], { stdio: ['pipe', 'inherit', 'inherit'] })
  : spawn(path.join(here, 'encode'), audio ? [out, String(fps), audio] : [out, String(fps)], { stdio: ['pipe', 'inherit', 'inherit'] });
const started = Date.now();
for (let f = 0; f < n; f++) {
  await evalJS(`__seek(${(t0 + f / fps).toFixed(4)})`);
  const shot = await send('Page.captureScreenshot', { format: 'jpeg', quality: 92, optimizeForSpeed: true });
  const buf = Buffer.from(shot.result.data, 'base64');
  const hdr = Buffer.alloc(4); hdr.writeUInt32BE(buf.length);
  if (!enc.stdin.write(Buffer.concat([hdr, buf]))) await new Promise(r => enc.stdin.once('drain', r));
  if (f % 150 === 0) { const s = (Date.now() - started) / 1000; process.stderr.write(`frame ${f}/${n}  ${s.toFixed(0)}s elapsed, ~${(s / (f + 1) * (n - f - 1) / 60).toFixed(1)} min left\n`); }
}
enc.stdin.end();
await new Promise(r => enc.on('close', r));
ws.close(); ch.kill();
console.log(`wrote ${out} (${n} frames, ${((Date.now() - started) / 60000).toFixed(1)} min)`);
