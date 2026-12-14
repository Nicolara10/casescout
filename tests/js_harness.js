// Test harness (run by tests/test_frontend_behavior.py): loads web/static/app.js against a tiny
// stub DOM, drives the form with canned fetch responses, and prints what the page built as JSON.
//
//   node js_harness.js <app.js> <config.json>
//   config: {"situation": "...", "responses": [{"ok": true, "status": 200, "body": <json>}, ...]}
//
// The stub records every HTML-string sink write and every setAttribute call so the test can assert
// there were none; the real browser would parse those, this stub only counts them.
"use strict";
const fs = require("fs");

const source = fs.readFileSync(process.argv[2], "utf8");
const config = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));

const sinks = [];
const created = [];

class Node_ {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attrs = {};
    this.listeners = {};
    this._text = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.className = "";
    this.title = "";
    this.target = "";
    this.rel = "";
    this._href = undefined;
  }
  set innerHTML(v) { sinks.push("innerHTML"); }
  set outerHTML(v) { sinks.push("outerHTML"); }
  insertAdjacentHTML() { sinks.push("insertAdjacentHTML"); }
  setAttribute(k, v) { sinks.push("setAttribute:" + k); this.attrs[k] = v; }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) {
    if (c.isFragment) { this.children.push(...c.children); } else { this.children.push(c); }
    return c;
  }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); }
  addEventListener(name, fn) { this.listeners[name] = fn; }
  set href(v) { this._href = String(v); }
  get href() { return this._href; }
  walk(fn) { fn(this); this.children.forEach((c) => c.walk(fn)); }
}

const ids = {};
const doc = {
  createElement(tag) { const n = new Node_(tag); created.push(n); return n; },
  createDocumentFragment() { const n = new Node_("#fragment"); n.isFragment = true; return n; },
  getElementById(id) { return ids[id] || (ids[id] = new Node_(id)); },
};

let call = 0;
const fetched = [];
const sandbox = {
  document: doc,
  AbortController,
  URL,
  console,
  setTimeout: () => 0,
  clearTimeout: () => {},
  fetch: async (url, options) => {
    fetched.push({ url, method: options.method, body: options.body });
    const r = config.responses[Math.min(call++, config.responses.length - 1)];
    const text = typeof r.body === "string" ? r.body : JSON.stringify(r.body);
    return { ok: r.ok, status: r.status, text: async () => text };
  },
};
sandbox.window = sandbox;
// The real page ships the submit button disabled (so a native submit cannot fire without the
// script); the stub starts enabled, so a test can ask for the shipped state.
if (config.initialSubmitDisabled) doc.getElementById("submit").disabled = true;
new Function(...Object.keys(sandbox), source)(...Object.values(sandbox));

const afterLoad = { buttonDisabled: doc.getElementById("submit").disabled };

function snapshot() {
  const results = doc.getElementById("results");
  const anchors = [];
  const h3 = [];
  const marked = []; // every node that carries a class, with its own text and tooltip
  const h2 = [];
  results.walk((n) => {
    if (n.tag === "a") anchors.push({ href: n.href, rel: n.rel, target: n.target, cls: n.className, text: n.textContent });
    if (n.tag === "h3") h3.push(n.textContent);
    if (n.tag === "h2") h2.push(n.textContent);
    if (n.className) marked.push({ tag: n.tag, cls: n.className, text: n.textContent, title: n.title });
  });
  return {
    anchors,
    h3,
    h2,
    marked,
    resultsChildren: results.children.length,
    resultsText: results.textContent,
    resultsHidden: results.hidden,
    statusText: doc.getElementById("status").textContent,
    statusHidden: doc.getElementById("status").hidden,
    buttonDisabled: doc.getElementById("submit").disabled,
  };
}

(async () => {
  doc.getElementById("situation").value = config.situation || "a situation";
  doc.getElementById("side").value = config.side || "";
  doc.getElementById("forum").value = config.forum || "";
  const submit = doc.getElementById("research-form").listeners.submit;
  const states = [];
  for (let i = 0; i < config.responses.length; i++) {
    const pending = doc.getElementById("submit");
    submit({ preventDefault() {} });
    const inFlight = snapshot();
    for (let spin = 0; spin < 500 && pending.disabled; spin++) {
      await new Promise((r) => setImmediate(r));
    }
    states.push({ inFlight, done: snapshot() });
  }
  const tags = {};
  created.forEach((n) => { tags[n.tag] = (tags[n.tag] || 0) + 1; });
  console.log(JSON.stringify({ states, fetched, sinks, tags, afterLoad }));
})();
