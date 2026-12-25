import Alpine from "alpinejs";
import dayjs from "dayjs";
import { EventSourceParserStream } from "eventsource-parser/stream";

/* ---------- 请求与登录态 ---------- */
const SESSION_KEY = "chatgpt2api_session";
const THEME_KEY = "chatgpt2api_theme";
const THEME_MODES = ["system", "light", "dark"];
const THEME_OPTIONS = [
  { value: "system", label: "跟随系统", icon: "monitor" },
  { value: "light", label: "浅色", icon: "sun" },
  { value: "dark", label: "深色", icon: "moon" },
];
const colorSchemeQuery = matchMedia("(prefers-color-scheme: dark)");
const clone = (v) => JSON.parse(JSON.stringify(v));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clampPage = (p, size, total) => Math.min(Math.max(1, p), Math.max(1, Math.ceil(total / Math.max(1, size))));
const slicePage = (list, p, size) => { const sp = clampPage(p, size, list.length); return list.slice((sp - 1) * size, sp * size); };

function readThemeMode() {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    return THEME_MODES.includes(stored) ? stored : "system";
  } catch {
    return "system";
  }
}

function applyTheme(mode) {
  const resolved = mode === "system" ? (colorSchemeQuery.matches ? "dark" : "light") : mode;
  const root = document.documentElement;
  root.dataset.theme = resolved;
  root.dataset.themeMode = mode;
  root.style.colorScheme = resolved;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", getComputedStyle(root).getPropertyValue("--color-surface").trim());
  return resolved;
}

const session = {
  get() { try { return JSON.parse(localStorage.getItem(SESSION_KEY)); } catch { return null; } },
  set: (v) => localStorage.setItem(SESSION_KEY, JSON.stringify(v)),
  clear: () => localStorage.removeItem(SESSION_KEY),
};

const errorText = (v) => typeof v === "string" ? v : v && typeof v === "object" ? (typeof v.message === "string" ? v.message : errorText(v.error)) : "";

async function send(path, { method = "GET", body, headers = {}, key = session.get()?.key, signal } = {}) {
  const json = body !== undefined && !(body instanceof FormData);
  const res = await fetch(path, {
    method, signal,
    headers: { ...(key ? { Authorization: `Bearer ${key}` } : {}), ...(json ? { "Content-Type": "application/json" } : {}), ...headers },
    body: json ? JSON.stringify(body) : body,
  });
  if (res.status === 401 && path !== "/auth/login") {
    session.clear();
    location.replace("/login");
    return new Promise(() => {});
  }
  if (!res.ok) {
    const p = await res.json().catch(() => ({}));
    const error = new Error(errorText(p.detail) || errorText(p.error) || p.message || `请求失败（${res.status}）`);
    error.status = res.status;
    error.detail = p.detail;
    throw error;
  }
  return res;
}

async function api(path, options) { return (await send(path, options)).json(); }
api.blob = async (path, options) => (await send(path, options)).blob();
api.stream = async (path, body, onEvent) => {
  const res = await send(path, { method: "POST", body });
  const reader = res.body.pipeThrough(new TextDecoderStream()).pipeThrough(new EventSourceParserStream()).getReader();
  while (true) {
    const { done, value } = await reader.read();
    if (done || value.data === "[DONE]") return;
    const ev = JSON.parse(value.data);
    if (ev.error) throw new Error(errorText(ev.error));
    onEvent(ev);
  }
};

/* ---------- 格式化与文件工具 ---------- */
const fmtTime = (v) => v ? dayjs(v).format("YYYY-MM-DD HH:mm:ss") : "—";
const fmtShort = (v) => v ? dayjs(v).format("MM-DD HH:mm") : "—";
const nfInt = new Intl.NumberFormat("zh-CN");
const nfDec = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });
const fmtNumber = (v) => nfInt.format(v ?? 0);
function fmtBytes(b) {
  const n = Math.max(0, Number(b) || 0);
  const i = n === 0 ? 0 : Math.min(Math.floor(Math.log(n) / Math.log(1024)), 4);
  return `${nfDec.format(n / 1024 ** i)} ${["B", "KB", "MB", "GB", "TB"][i]}`;
}
const fmtDuration = (ms) => typeof ms !== "number" ? "—" : ms < 1000 ? `${ms} ms` : ms < 60000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.floor(ms / 60000)}m ${Math.floor(ms % 60000 / 1000)}s`;

const readDataUrl = (file) => new Promise((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve(r.result);
  r.onerror = () => reject(r.error);
  r.readAsDataURL(file);
});
const isUploadUrl = (url) => typeof url === "string" && url.startsWith("/api/uploads/");
async function uploadImage(file) {
  const form = new FormData();
  form.append("file", file, file.name || "image.png");
  return api("/api/uploads", { method: "POST", body: form });
}
async function urlToFile(url, name) {
  const blob = isUploadUrl(url) ? await api.blob(url) : await (await fetch(url)).blob();
  return new File([blob], name, { type: blob.type });
}
function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
function uid() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  const b = new Uint8Array(16);
  if (globalThis.crypto?.getRandomValues) crypto.getRandomValues(b);
  else for (let i = 0; i < 16; i++) b[i] = Math.floor(Math.random() * 256);
  b[6] = (b[6] & 0x0f) | 0x40;
  b[8] = (b[8] & 0x3f) | 0x80;
  const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
  return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
}
async function writeClipboard(text) {
  if (navigator.clipboard?.writeText) {
    try { await navigator.clipboard.writeText(text); return; } catch {}
  }
  const el = Object.assign(document.createElement("textarea"), { value: text });
  el.setAttribute("readonly", "");
  Object.assign(el.style, { position: "fixed", opacity: "0" });
  const host = document.activeElement?.closest("dialog[open]") || document.querySelector("dialog[open]") || document.body;
  host.append(el);
  el.select();
  const ok = document.execCommand("copy");
  el.remove();
  if (!ok) throw new Error("当前浏览器不支持复制，请手动选择文本复制");
}

function toast(text, type = "error", icon = "") {
  const store = Alpine.store("toast");
  const item = { id: uid(), text, type, icon };
  store.items.push(item);
  setTimeout(() => { const idx = store.items.indexOf(item); if (idx >= 0) store.items.splice(idx, 1); }, type === "error" ? 6000 : 4000);
}
const confirmDialog = ({ title, text = "", ok = "确认", danger = true }) => new Promise((resolve) => Object.assign(Alpine.store("confirm"), { open: true, title, text, ok, danger, resolve }));
function lightbox(images, index) {
  const store = Alpine.store("lightbox");
  clearTimeout(store._copyTimer);
  Object.assign(store, { images, index, zoom: false, copied: false, open: true });
}
async function copyText(text, el) {
  await writeClipboard(text);
  el.animate([{ background: "var(--color-success-soft)" }, { background: "transparent" }], { duration: 800 });
}

let mdReady, mdPromise;
function renderMarkdown([marked, purify], text) {
  const html = purify.sanitize(marked.parse(String(text ?? ""), { breaks: true }));
  return html.replace(/<a href="(https?:\/\/)/g, '<a target="_blank" rel="noreferrer" href="$1');
}
function markdown(text) {
  if (mdReady) return renderMarkdown(mdReady, text);
  mdPromise ??= Promise.all([import("marked"), import("dompurify")]).then(([{ marked }, { default: purify }]) => (mdReady = [marked, purify]));
  return mdPromise.then((libs) => renderMarkdown(libs, text));
}

/* ---------- Web Components ---------- */
customElements.define("ui-icon", class extends HTMLElement {
  static observedAttributes = ["name"];
  attributeChangedCallback() { this.innerHTML = `<svg aria-hidden="true"><use href="#${this.getAttribute("name")}"></use></svg>`; }
});

function anchor(btn, panel, h, { align = "left", minWidth = true } = {}) {
  const r = btn.getBoundingClientRect();
  const panelHeight = panel.offsetHeight ? Math.min(h, panel.offsetHeight) : h;
  const spaceBelow = innerHeight - r.bottom - 8;
  const spaceAbove = r.top - 8;
  const above = spaceBelow < panelHeight && spaceAbove > spaceBelow;
  const buttonWidth = Math.min(r.width, Math.max(0, innerWidth - 16));
  const width = minWidth ? Math.max(panel.offsetWidth, buttonWidth) : panel.offsetWidth;
  const rawLeft = align === "right" ? r.right - width : r.left;
  Object.assign(panel.style, {
    minWidth: minWidth ? `${buttonWidth}px` : "",
    left: `${Math.max(8, Math.min(rawLeft, innerWidth - width - 8))}px`,
    top: above ? "auto" : `${Math.max(8, r.bottom + 4)}px`,
    bottom: above ? `${Math.max(8, innerHeight - r.top + 4)}px` : "auto",
  });
}

/* ---------- Popover 兼容层（Safari < 17 降级） ---------- */
const supportsPopover = typeof HTMLElement.prototype.showPopover === "function";
const popoverMeta = new WeakMap();
const openPopovers = [];

function isPopoverOpen(el) {
  if (!el) return false;
  return supportsPopover ? el.matches(":popover-open") : el.hasAttribute("data-popover-open");
}

function getPopoverType(el) {
  const attr = el?.getAttribute("popover");
  if (attr === null || attr === undefined) return null;
  return attr.toLowerCase() === "manual" ? "manual" : "auto";
}

function dispatchPopoverEvent(el, type, oldState, newState) {
  const event = new Event(type, { cancelable: type === "beforetoggle" });
  event.oldState = oldState;
  event.newState = newState;
  return el.dispatchEvent(event);
}

function hideFallbackPopover(el) {
  if (!el || !el.hasAttribute("data-popover-open")) return false;
  dispatchPopoverEvent(el, "beforetoggle", "open", "closed");
  el.removeAttribute("data-popover-open");
  const idx = openPopovers.indexOf(el);
  if (idx !== -1) openPopovers.splice(idx, 1);
  const meta = popoverMeta.get(el);
  if (meta?.hostDialog && meta.onDialogClose) {
    meta.hostDialog.removeEventListener("close", meta.onDialogClose);
    meta.hostDialog = null;
    meta.onDialogClose = null;
  }
  if (meta?.homeParent) {
    const parent = meta.homeParent;
    const ref = meta.homeNextSibling;
    meta.homeParent = null;
    meta.homeNextSibling = null;
    if (el.parentNode !== parent) {
      if (parent.isConnected || meta.owner === parent) parent.insertBefore(el, ref?.parentNode === parent ? ref : null);
      else el.remove();
    }
  }
  dispatchPopoverEvent(el, "toggle", "open", "closed");
  return false;
}

function showFallbackPopover(el) {
  if (!el) return false;
  if (el.hasAttribute("data-popover-open")) return true;
  if (getPopoverType(el) === "auto") {
    for (const other of [...openPopovers]) {
      if (other !== el && getPopoverType(other) === "auto" && !other.contains(el)) hideFallbackPopover(other);
    }
  }
  if (!dispatchPopoverEvent(el, "beforetoggle", "closed", "open")) return false;
  let meta = popoverMeta.get(el);
  if (!meta) { meta = {}; popoverMeta.set(el, meta); }
  const trigger = meta.trigger;
  const hostDialog = trigger?.closest("dialog[open]") || el.closest("dialog[open]") || null;
  const targetHost = hostDialog || document.body;
  if (el.parentNode !== targetHost) {
    if (!meta.homeParent) {
      meta.homeParent = meta.owner || el.parentNode;
      meta.homeNextSibling = el.nextSibling;
    }
    targetHost.appendChild(el);
  }
  if (hostDialog) {
    if (meta.hostDialog && meta.onDialogClose) meta.hostDialog.removeEventListener("close", meta.onDialogClose);
    meta.hostDialog = hostDialog;
    meta.onDialogClose = () => hideFallbackPopover(el);
    hostDialog.addEventListener("close", meta.onDialogClose);
  }
  el.setAttribute("data-popover-open", "");
  if (!openPopovers.includes(el)) openPopovers.push(el);
  dispatchPopoverEvent(el, "toggle", "closed", "open");
  return true;
}

function toggleFallbackPopover(el, force) {
  const open = isPopoverOpen(el);
  if (force === undefined) return open ? hideFallbackPopover(el) : showFallbackPopover(el);
  if (force) return open ? true : showFallbackPopover(el);
  return open ? hideFallbackPopover(el) : false;
}

function bindPopover(panel, trigger, owner, anchorHeight = 320, anchorOptions = null) {
  panel.setAttribute("popover", "auto");
  if (!supportsPopover) popoverMeta.set(panel, { trigger, owner, anchorHeight, anchorOptions });
}

function updatePopoverTrigger(panel, trigger) {
  if (supportsPopover || !panel) return;
  const meta = popoverMeta.get(panel);
  if (meta) meta.trigger = trigger;
}

function cleanupPopover(panel) {
  if (supportsPopover || !panel) return;
  hideFallbackPopover(panel);
  const meta = popoverMeta.get(panel);
  if (meta?.owner && panel.parentNode !== meta.owner) meta.owner.appendChild(panel);
  else if (!meta?.owner && panel.parentNode) panel.remove();
}

if (!supportsPopover) {
  document.documentElement.classList.add("no-popover");
  Object.defineProperties(HTMLElement.prototype, {
    showPopover: { configurable: true, writable: true, value() { showFallbackPopover(this); } },
    hidePopover: { configurable: true, writable: true, value() { hideFallbackPopover(this); } },
    togglePopover: { configurable: true, writable: true, value(force) { return toggleFallbackPopover(this, force); } },
  });

  const handleOutsideInteraction = (event) => {
    if (!openPopovers.length) return;
    const path = typeof event.composedPath === "function" ? event.composedPath() : [];
    for (const panel of [...openPopovers]) {
      if (getPopoverType(panel) !== "auto") continue;
      const meta = popoverMeta.get(panel);
      const inPanel = path.includes(panel) || (event.target instanceof Node && panel.contains(event.target));
      const inTrigger = meta?.trigger && (path.includes(meta.trigger) || (event.target instanceof Node && meta.trigger.contains(event.target)));
      if (!inPanel && !inTrigger) hideFallbackPopover(panel);
    }
  };
  document.addEventListener("pointerdown", handleOutsideInteraction, true);
  document.addEventListener("click", handleOutsideInteraction, true);

  let recentEscapeDialog = null;
  let recentEscapeTimer = 0;
  window.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !openPopovers.length) return;
    for (let i = openPopovers.length - 1; i >= 0; i--) {
      const panel = openPopovers[i];
      if (getPopoverType(panel) !== "auto") continue;
      const meta = popoverMeta.get(panel);
      const dialog = meta?.hostDialog || panel.closest("dialog[open]");
      event.preventDefault();
      event.stopPropagation();
      if (dialog) {
        recentEscapeDialog = dialog;
        clearTimeout(recentEscapeTimer);
        recentEscapeTimer = setTimeout(() => { recentEscapeDialog = null; }, 0);
      }
      hideFallbackPopover(panel);
      if (meta?.trigger?.isConnected) meta.trigger.focus({ preventScroll: true });
      return;
    }
  }, true);

  document.addEventListener("cancel", (event) => {
    if (recentEscapeDialog && event.target === recentEscapeDialog) {
      event.preventDefault();
      recentEscapeDialog = null;
    }
  }, true);

  const repositionOrClosePopovers = (event) => {
    if (!openPopovers.length) return;
    const scrollTarget = event?.type === "scroll" ? event.target : null;
    for (const panel of [...openPopovers]) {
      if (scrollTarget && (scrollTarget === panel || (scrollTarget instanceof Node && panel.contains(scrollTarget)))) continue;
      const meta = popoverMeta.get(panel);
      const trigger = meta?.trigger;
      if (!trigger || !trigger.isConnected) { hideFallbackPopover(panel); continue; }
      const rect = trigger.getBoundingClientRect();
      const box = trigger.closest(".modal-box") || trigger.closest(".table-wrap");
      const boxRect = box ? box.getBoundingClientRect() : null;
      const bounds = {
        top: Math.max(0, boxRect ? boxRect.top : 0),
        bottom: Math.min(innerHeight, boxRect ? boxRect.bottom : innerHeight),
        left: Math.max(0, boxRect ? boxRect.left : 0),
        right: Math.min(innerWidth, boxRect ? boxRect.right : innerWidth),
      };
      const visible = (rect.width > 0 || rect.height > 0) && rect.bottom > bounds.top && rect.top < bounds.bottom && rect.right > bounds.left && rect.left < bounds.right;
      if (!visible) hideFallbackPopover(panel);
      else anchor(trigger, panel, meta?.anchorHeight || 320, meta?.anchorOptions || undefined);
    }
  };
  document.addEventListener("scroll", repositionOrClosePopovers, true);
  window.addEventListener("resize", repositionOrClosePopovers);
}

customElements.define("ui-model", class extends HTMLElement {
  static observedAttributes = ["name"];
  attributeChangedCallback() {
    const name = this.getAttribute("name");
    this.innerHTML = `<button type="button" class="model-chip" title="点击复制"><ui-icon name="openai" class="icon-sm"></ui-icon><span class="truncate"></span></button>`;
    this.querySelector("span").textContent = name;
    this.firstChild.onclick = () => writeClipboard(name).then(() => toast(`已复制 ${name}`, "success", "openai"), (e) => toast(e.message));
  }
});

customElements.define("ui-select", class extends HTMLElement {
  static observedAttributes = ["disabled", "placeholder"];
  #value = "";
  connectedCallback() {
    if (this.button) return;
    this.button = Object.assign(document.createElement("button"), { type: "button" });
    this.label = Object.assign(document.createElement("span"), { className: "truncate" });
    const chev = Object.assign(document.createElement("ui-icon"), { className: "icon-sm text-subtle" });
    chev.setAttribute("name", "chevron-down");
    this.button.append(this.label, chev);
    this.panel = Object.assign(document.createElement("div"), { className: "dropdown-popover" });
    bindPopover(this.panel, this.button, this, 320);
    this.append(this.button, this.panel);
    let wasOpenOnPointerDown = false;
    this.button.addEventListener("pointerdown", () => { wasOpenOnPointerDown = isPopoverOpen(this.panel); });
    this.button.addEventListener("click", () => {
      const skipReopen = wasOpenOnPointerDown;
      wasOpenOnPointerDown = false;
      if (skipReopen) { if (isPopoverOpen(this.panel)) this.panel.hidePopover(); return; }
      if (this.panel.togglePopover()) anchor(this.button, this.panel, 320);
    });
    new MutationObserver((recs) => recs.some((r) => {
      if (this.button.contains(r.target) || this.panel.contains(r.target)) return false;
      if (r.type === "childList" && [...r.addedNodes, ...r.removedNodes].every((node) => node === this.panel)) return false;
      return true;
    }) && this.render()).observe(this, { childList: true, subtree: true, characterData: true, attributeFilter: ["value", "title", "data-meta"] });
    this.render();
  }
  disconnectedCallback() { cleanupPopover(this.panel); }
  attributeChangedCallback() { if (this.button) this.render(); }
  get value() { return this.#value; }
  set value(v) { this.#value = v; if (this.button) this.render(); }
  get options() { return [...this.querySelectorAll(":scope > option")]; }
  icon(name = this.getAttribute("icon"), cls = "icon-sm") {
    const el = Object.assign(document.createElement("ui-icon"), { className: cls });
    el.setAttribute("name", name);
    return el;
  }
  render() {
    const multi = this.hasAttribute("multiple");
    const vals = Array.isArray(this.#value) ? this.#value : [];
    const sel = (o) => multi ? vals.includes(o.value) : o.value === String(this.#value);
    const cur = this.options.find(sel);
    const summary = multi ? this.options.filter(sel).map((o) => o.textContent).join(" · ") : cur ? cur.textContent : "";
    this.label.textContent = summary || this.getAttribute("placeholder") || "";
    this.button.title = summary || "";
    if (cur && this.hasAttribute("icon")) this.label.prepend(this.icon());
    this.label.classList.toggle("text-subtle", !cur);
    this.button.disabled = this.hasAttribute("disabled");
    this.panel.replaceChildren(...this.options.map((o) => {
      const it = Object.assign(document.createElement("button"), { type: "button", className: "dropdown-option" });
      if (o.title) it.title = o.title;
      if (this.hasAttribute("icon")) it.append(this.icon());
      if (multi) it.append(this.icon("check", "icon-sm dropdown-check"));
      it.append(Object.assign(document.createElement("span"), { className: "dropdown-option-label", textContent: o.textContent }));
      if (o.dataset.meta) it.append(Object.assign(document.createElement("span"), { className: "dropdown-option-meta", textContent: o.dataset.meta }));
      it.setAttribute("aria-selected", sel(o));
      it.addEventListener("click", () => {
        if (multi) {
          const next = vals.includes(o.value) ? vals.filter((v) => v !== o.value) : this.options.map((x) => x.value).filter((v) => v === o.value || vals.includes(v));
          if (!next.length) return;
          this.#value = next;
        } else {
          this.#value = o.value;
          this.panel.hidePopover();
        }
        this.render();
        this.dispatchEvent(new CustomEvent("input", { detail: this.#value, bubbles: true }));
        this.dispatchEvent(new CustomEvent("change", { detail: this.#value, bubbles: true }));
      });
      return it;
    }));
  }
});

customElements.define("ui-pager", class extends HTMLElement {
  static observedAttributes = ["page", "size", "total", "sizes"];
  #queued = false;
  attributeChangedCallback() {
    if (this.#queued) return;
    this.#queued = true;
    queueMicrotask(() => { this.#queued = false; if (this.isConnected) this.render(); });
  }
  render() {
    const size = Math.max(1, Number(this.getAttribute("size")) || 10);
    const total = Math.max(0, Number(this.getAttribute("total")) || 0);
    const pages = Math.max(1, Math.ceil(total / size));
    const page = clampPage(Number(this.getAttribute("page")) || 1, size, total);
    const sizes = (this.getAttribute("sizes") || "10,20,50,100").split(",");
    this.innerHTML = `<span>共 ${fmtNumber(total)} 条</span>
      <button type="button" class="btn btn-ghost btn-xs btn-square" data-page="${page - 1}" ${page <= 1 ? "disabled" : ""} aria-label="上一页"><ui-icon name="chevron-left" class="icon-sm"></ui-icon></button>
      <span class="num">${page} / ${pages}</span>
      <button type="button" class="btn btn-ghost btn-xs btn-square" data-page="${page + 1}" ${page >= pages ? "disabled" : ""} aria-label="下一页"><ui-icon name="chevron-right" class="icon-sm"></ui-icon></button>
      <ui-select variant="ghost">${sizes.map((s) => `<option value="${s}">${s} 条/页</option>`).join("")}</ui-select>`;
    const sel = this.querySelector("ui-select");
    sel.value = String(size);
    sel.addEventListener("change", (e) => { e.stopPropagation(); this.emit(1, Number(e.detail)); });
    this.querySelectorAll("[data-page]").forEach((b) => b.addEventListener("click", () => this.emit(Number(b.dataset.page), size)));
  }
  emit(page, size) { this.dispatchEvent(new CustomEvent("change", { detail: { page, size } })); }
});

customElements.define("ui-date", class extends HTMLElement {
  #value = "";
  connectedCallback() {
    if (this.button) return;
    this.range = this.getAttribute("mode") === "range";
    this.button = Object.assign(document.createElement("button"), { type: "button" });
    this.panel = Object.assign(document.createElement("div"), { className: "dropdown-popover date-panel" });
    bindPopover(this.panel, this.button, this, 320);
    this.append(this.button, this.panel);
    this.button.addEventListener("click", (e) => e.target.closest("[data-clear]") ? this.pick(this.range ? [] : "") : this.panel.togglePopover() && anchor(this.button, this.panel, 320));
    this.panel.addEventListener("beforetoggle", (e) => {
      if (e.newState !== "open") return;
      const first = [this.#value].flat()[0];
      this.month = (first ? dayjs(first) : dayjs()).startOf("month");
      this.start = "";
      this.renderPanel();
    });
    this.panel.addEventListener("click", (e) => {
      const step = e.target.closest("[data-step]"), day = e.target.closest("[data-day]")?.dataset.day;
      if (step) { this.month = this.month.add(Number(step.dataset.step), "month"); this.renderPanel(); }
      else if (day && this.range && !this.start) { this.start = this.hover = day; this.renderPanel(); }
      else if (day) this.pick(this.range ? [this.start, day].sort() : day);
    });
    this.panel.addEventListener("mouseover", (e) => {
      const day = e.target.closest("[data-day]")?.dataset.day;
      if (this.start && day && day !== this.hover) { this.hover = day; this.renderPanel(); }
    });
    this.render();
  }
  disconnectedCallback() { cleanupPopover(this.panel); }
  get value() { return this.#value; }
  set value(v) { this.#value = v; if (this.button) this.render(); }
  pick(v) {
    this.#value = v;
    this.render();
    this.panel.hidePopover();
    this.dispatchEvent(new CustomEvent("input", { detail: v, bubbles: true }));
    this.dispatchEvent(new CustomEvent("change", { detail: v, bubbles: true }));
  }
  render() {
    const text = [this.#value].flat().filter(Boolean).join(" 至 ");
    this.button.innerHTML = `<ui-icon name="calendar-days" class="icon-sm text-subtle"></ui-icon><span class="grow truncate${text ? "" : " text-subtle"}">${text || this.getAttribute("placeholder")}</span>${text ? `<span class="date-clear" data-clear role="button" aria-label="清除日期"><ui-icon name="x" class="icon-sm"></ui-icon></span>` : ""}`;
  }
  renderPanel() {
    const picked = [this.#value].flat().filter(Boolean);
    const [from, to] = this.start ? [this.start, this.hover].sort() : [picked[0], picked.at(-1)];
    const today = dayjs().format("YYYY-MM-DD"), begin = this.month.subtract((this.month.day() + 6) % 7, "day");
    const days = Array.from({ length: 42 }, (_, i) => begin.add(i, "day")).map((d) => {
      const k = d.format("YYYY-MM-DD");
      const cls = [d.month() !== this.month.month() && "outside", k === today && "today", from && k >= from && k <= to && "in-range", (k === from || k === to) && "edge"].filter(Boolean).join(" ");
      return `<button type="button" class="date-day ${cls}" data-day="${k}">${d.date()}</button>`;
    }).join("");
    this.panel.innerHTML = `<div class="date-head"><button type="button" class="btn btn-ghost btn-xs btn-square" data-step="-1" aria-label="上个月"><ui-icon name="chevron-left" class="icon-sm"></ui-icon></button><span class="num">${this.month.format("YYYY 年 M 月")}</span><button type="button" class="btn btn-ghost btn-xs btn-square" data-step="1" aria-label="下个月"><ui-icon name="chevron-right" class="icon-sm"></ui-icon></button></div><div class="date-grid">${["一", "二", "三", "四", "五", "六", "日"].map((n) => `<span class="date-week">${n}</span>`).join("")}${days}</div>`;
  }
});

Alpine.directive("modal", (el, { expression }, { evaluateLater, effect }) => {
  const read = evaluateLater(expression);
  effect(() => read((open) => open ? (!el.open && el.showModal()) : (el.open && el.close())));
});

/* ---------- 页面：login & overview ---------- */
Alpine.data("login", () => ({
  key: "", visible: false, loading: false, error: "",
  async submit() {
    this.loading = true;
    try {
      const data = await api("/auth/login", { method: "POST", body: {}, key: this.key });
      session.set({ key: this.key, role: data.role, name: data.name });
      this.$go("/");
    } catch (e) { this.error = e.message; } finally { this.loading = false; }
  },
}));

let chartLib;
Alpine.data("overview", () => {
  let chart, gone = false;
  const timers = {}, seq = { calls: 0, system: 0 };
  return {
    period: "24h", calls: null, system: null, callsError: "", systemError: "", loading: false, modelPage: 1, modelSize: 8,
    init() {
      this.poll("calls", 30000);
      this.poll("system", 5000);
      this.$watch("$store.theme.resolved", () => chart && this.calls && this.drawChart());
      this.$watch("period", () => { chart?.destroy(); chart = undefined; this.calls = null; this.modelPage = 1; this.load("calls"); });
    },
    destroy() { gone = true; Object.values(timers).forEach(clearTimeout); chart?.destroy(); chart = undefined; },
    poll(kind, ms) {
      const tick = async () => {
        if (!document.hidden) await this.load(kind);
        if (!gone) timers[kind] = setTimeout(tick, ms);
      };
      tick();
    },
    async load(kind) {
      const id = ++seq[kind];
      try {
        const res = await api(kind === "calls" ? `/api/overview/calls?period=${this.period}` : "/api/overview/system");
        if (gone || id !== seq[kind]) return;
        this[kind] = res;
        this[`${kind}Error`] = "";
        if (kind === "calls") this.drawChart();
      } catch (e) { if (!gone && id === seq[kind]) this[`${kind}Error`] = e.message; }
    },
    async refresh() { this.loading = true; await Promise.all([this.load("calls"), this.load("system")]); this.loading = false; },
    rate: (v) => v == null ? "—" : `${v.toFixed(1)}%`,
    get metrics() {
      const { summary: s } = this.calls;
      return [
        { label: "调用量", icon: "activity", value: fmtNumber(s.total), meta: `成功 ${fmtNumber(s.success)} · 失败 ${fmtNumber(s.failed)}` },
        { label: "成功率", icon: "circle-check", value: this.rate(s.success_rate), meta: `已完成 ${fmtNumber(s.success + s.failed)}` },
        { label: "进行中", icon: "loader-circle", value: fmtNumber(s.running), meta: "尚未完成的调用" },
        { label: "平均耗时", icon: "clock-3", value: s.average_duration_ms == null ? "—" : `${(s.average_duration_ms / 1000).toFixed(1)} s`, meta: "已完成调用" },
      ];
    },
    get pagedModels() { return slicePage(this.calls.models, this.modelPage, this.modelSize); },
    get resources() {
      const { memory: m, disk: d } = this.system ?? {};
      return [
        { label: "本进程内存", icon: "memory-stick", tip: m ? `本服务进程占用内存占系统总内存的比例；系统可用 ${fmtBytes(m.available)}` : "本服务进程占用内存占系统总内存的比例", percent: m?.process_percent, meta: m ? `${fmtBytes(m.process)} · 系统整体 ${m.percent.toFixed(1)}%（${fmtBytes(m.used)} / ${fmtBytes(m.total)}）` : "—" },
        { label: "磁盘", icon: "hard-drive", tip: d ? `运行目录所在磁盘：${d.path}` : "运行目录所在磁盘", percent: d?.percent, meta: d ? `${fmtBytes(d.used)} / ${fmtBytes(d.total)} · 剩余 ${fmtBytes(d.free)}` : "—" },
      ];
    },
    async drawChart() {
      chartLib ??= import("chart.js/auto");
      const { default: Chart } = await chartLib;
      await this.$nextTick();
      if (gone || !this.calls || !this.$refs.trend) return;
      const st = getComputedStyle(document.documentElement), tok = (n) => st.getPropertyValue(n).trim();
      const muted = tok("--color-text-muted"), grid = tok("--chart-grid");
      const labels = this.calls.trend.map((it) => dayjs(it.time).format(this.period === "24h" ? "HH:mm" : "MM-DD HH:mm"));
      const datasets = [["success", "成功", "--chart-1"], ["failed", "失败", "--chart-2"], ["running", "进行中", "--chart-3"]].map(([k, label, c]) => ({
        label, data: this.calls.trend.map((it) => it[k]), backgroundColor: tok(c), borderRadius: 4, maxBarThickness: 20, stack: "calls",
      }));
      Chart.defaults.color = muted;
      if (chart) {
        Object.assign(chart.data, { labels, datasets });
        chart.options.plugins.legend.labels.color = chart.options.scales.x.ticks.color = chart.options.scales.y.ticks.color = muted;
        chart.options.scales.y.grid.color = grid;
        chart.update("none");
        return;
      }
      Chart.defaults.font.family = tok("--font-sans");
      Chart.defaults.font.size = 12;
      chart = new Chart(this.$refs.trend, {
        type: "bar", data: { labels, datasets },
        options: {
          maintainAspectRatio: false, animation: false, interaction: { mode: "index", intersect: false },
          plugins: { legend: { position: "bottom", labels: { color: muted, boxWidth: 8, boxHeight: 8, usePointStyle: true, pointStyle: "rectRounded" } } },
          scales: {
            x: { stacked: true, grid: { display: false }, border: { display: false }, ticks: { color: muted, maxTicksLimit: 8, maxRotation: 0 } },
            y: { stacked: true, beginAtZero: true, border: { display: false }, grid: { color: grid }, ticks: { color: muted, precision: 0 } },
          },
        },
      });
    },
  };
});

/* ---------- 页面：chat ---------- */
const progressLabels = { getting_account: "确认可用账号", uploading: "上传图片", bootstrapping: "预热首页", getting_token: "获取凭证", preparing_conversation: "准备会话", starting_generation: "启动生成", generating: "生成中", receiving_image: "接收图片" };
const ratios = [["1:1", 1024, 1024], ["2:3", 1024, 1536], ["3:2", 1536, 1024], ["3:4", 1024, 1365], ["4:3", 1365, 1024], ["9:16", 1088, 1920], ["16:9", 1920, 1088], ["auto", 1024, 1024]];
const maxImageCount = 50, countPresets = [1, 2, 4, 8];
const clampCount = (v) => Math.min(maxImageCount, Math.max(1, Math.trunc(Number(v)) || 1));
const running = (p) => p.status === "queued" || p.status === "running";
const imagePart = (t, index, total, ratio) => ({ type: "image_task", task_id: String(t.id), index, total, ratio, status: t.status, progress: t.progress, elapsed_seconds: t.elapsed_seconds, duration_ms: t.duration_ms, url: t.results[0]?.url, size: t.results[0]?.size || 0, error: t.error });
const userContent = (text, imgs) => imgs.length ? [...(text ? [{ type: "text", text }] : []), ...imgs.map((i) => ({ type: "image_url", image_url: { url: i.url } }))] : text;
const sizeOf = (s) => s.ratio === "auto" ? "auto" : ratios.find(([v]) => v === s.ratio).slice(1, 3).join("x");
const creationModes = [
  { value: "chat", label: "聊天", icon: "message-circle", types: ["chat"] },
  { value: "image", label: "生图", icon: "image", types: ["image"] },
  { value: "voice", label: "语音", icon: "audio-lines", types: ["speech", "transcription"] },
];
const recordIcons = { chat: "message-circle", image: "image", speech: "audio-lines", transcription: "mic" };

Alpine.data("chat", () => {
  const retrying = new Set();
  const pendingPreviews = new Map();
  let followed, recorder, selectionSeq = 0, reuseSeq = 0, pendingOps = 0;
  return {
    modes: creationModes, recordIcons, ratios, maxImageCount, countPresets, progressLabels,
    efforts: [["", "默认思考"], ["low", "低思考"], ["medium", "中思考"], ["high", "高思考"], ["xhigh", "超高思考"]],
    voices: [["juniper", "Juniper · 开朗轻快"], ["maple", "Maple · 欢快直率"], ["cove", "Cove · 沉稳直接"], ["breeze", "Breeze · 生动真诚"], ["orbit", "Spruce · 平静笃定"], ["glimmer", "Sol · 机敏松弛"], ["ember", "Ember · 自信乐观"], ["fathom", "Arbor · 随和百搭"], ["vale", "Vale · 明亮好奇"]],
    formats: [["mp3", "MP3"], ["opus", "Opus"], ["aac", "AAC"], ["flac", "FLAC"], ["wav", "WAV"]],
    mode: "chat", type: "chat", list: [], loaded: {}, activeId: null, models: ["auto"], model: "auto", imageModels: [],
    effort: "", webSearch: false, voice: "cove", format: "mp3", audio: null, recording: false, quota: null,
    dynamicScheduling: false, todayImages: null, dailyLimit: 0,
    settings: { ratio: "1:1", count: 1 }, input: "", images: [], uploading: 0, reusing: false,
    previews: {}, previewErrors: {}, missingImages: {}, loading: false, busyMap: {}, error: "", sideOpen: false, gone: false, polling: new Set(),

    init() {
      api("/v1/models").then((r) => {
        this.models = [...new Set(["auto", ...r.data.filter((m) => m.type !== "image").map((m) => m.id)])];
        this.imageModels = r.data.filter((m) => m.type === "image").map((m) => m.id);
      }).catch((e) => (this.error = e.message));
      api("/api/conversations").then((r) => (this.list = r)).catch((e) => (this.error = e.message));
      this.loadQuota();
    },
    destroy() {
      this.gone = true;
      recorder?.stream.getTracks().forEach((t) => t.stop());
      Object.values(this.previews).forEach((url) => URL.revokeObjectURL(url));
    },
    get quotaLabel() {
      if (!this.dynamicScheduling) return this.quota == null ? "剩余 —" : `剩余 ${fmtNumber(this.quota)}`;
      if (this.todayImages === null) return "今日生图 —";
      if (this.dailyLimit > 0 && this.quota !== null) return `今日 ${fmtNumber(this.todayImages)} · 剩 ${fmtNumber(this.quota)}`;
      return `今日生图 ${fmtNumber(this.todayImages)}`;
    },
    async loadQuota() {
      if (session.get()?.role !== "admin") return;
      try {
        const s = await api("/api/accounts/summary");
        this.dynamicScheduling = s.scheduling_mode === "dynamic";
        this.quota = s.quota;
        this.todayImages = s.today_images ?? 0;
        this.dailyLimit = s.daily_limit ?? 0;
      } catch (e) { toast(e.message); }
    },
    get active() { return this.loaded[this.activeId]; },
    get messages() { return this.active ? this.active.messages : []; },
    beginOp() { pendingOps++; this.loading = true; },
    endOp() { pendingOps = Math.max(0, pendingOps - 1); this.loading = pendingOps > 0; },
    markBusy(id, delta) {
      if (id == null) return;
      const next = (this.busyMap[id] || 0) + delta;
      if (next > 0) this.busyMap = { ...this.busyMap, [id]: next };
      else { const { [id]: _, ...rest } = this.busyMap; this.busyMap = rest; }
    },
    isBusy(id) { return id != null && (Boolean(this.busyMap[id]) || this.polling.has(id)); },
    get hasBusy() { return this.loading || Object.keys(this.busyMap).length > 0 || this.polling.size > 0; },
    get waiting() {
      const busy = this.activeId != null ? this.isBusy(this.activeId) : this.loading;
      return busy && this.messages.at(-1)?.role === "user";
    },
    get canSend() {
      if (this.loading || this.uploading > 0 || this.reusing) return false;
      return this.mode === "chat" ? Boolean(this.input || this.images.length) : this.type === "transcription" ? Boolean(this.audio) : Boolean(this.input);
    },
    get placeholder() { return { chat: this.webSearch ? "搜索网络并提问" : "输入问题", image: this.images.length ? "描述如何修改参考图" : "描述想要生成的画面", speech: "输入要合成的文本" }[this.type]; },
    get settingsLabel() { return `${this.settings.ratio} · ${this.settings.count} 张`; },
    setMode(m) {
      if (m !== "image") { reuseSeq++; this.reusing = false; }
      this.mode = m;
      this.setType(creationModes.find((x) => x.value === m).types[0]);
    },
    setType(t) { this.type = t; this.model = t === "image" ? this.imageModels[0] || "gpt-image-2.6" : "auto"; this.webSearch = false; this.error = ""; if (this.mode === "voice") this.images = []; },
    async select(id) {
      const seq = ++selectionSeq;
      try {
        const conversation = await api(`/api/conversations/${id}`);
        if (this.gone || seq !== selectionSeq || !this.list.some((x) => x.id === id)) return;
        this.loaded[id] = conversation;
        this.activeId = id;
        this.error = "";
        this.sideOpen = false;
        this.poll(id);
      } catch (e) { if (seq === selectionSeq) this.error = e.message; }
    },
    newRecord() { selectionSeq++; this.activeId = null; this.error = ""; this.sideOpen = false; },
    async remove(item) {
      if (this.isBusy(item.id)) { toast("该记录正在生成中，请稍后再删除", "warning"); return; }
      if (!await confirmDialog({ title: "删除记录", text: `确定删除「${item.title}」吗？`, ok: "删除" })) return;
      if (this.isBusy(item.id)) { toast("该记录正在生成中，请稍后再删除", "warning"); return; }
      try {
        await api(`/api/conversations/${item.id}`, { method: "DELETE" });
        this.list = this.list.filter((x) => x.id !== item.id);
        delete this.loaded[item.id];
        if (this.activeId === item.id) { selectionSeq++; this.activeId = null; }
      } catch (e) { toast(e.message); }
    },
    async clearAll() {
      if (this.hasBusy) { toast("当前有正在进行的生成任务，请等待完成后再清空", "warning"); return; }
      if (!await confirmDialog({ title: "清空记录", text: "删除全部创作记录，此操作无法撤销。", ok: "全部删除" })) return;
      if (this.hasBusy) return;
      try {
        await api("/api/conversations", { method: "DELETE" });
        selectionSeq++;
        this.list = [];
        this.loaded = {};
        this.activeId = null;
        this.sideOpen = false;
      } catch (e) { toast(e.message); }
    },
    async save(id, changes) {
      if (!this.loaded[id]) return;
      Object.assign(this.loaded[id], changes);
      await api(`/api/conversations/${id}`, { method: "PATCH", body: changes });
    },
    async begin(type, model, title, content, extra) {
      const turn = [{ role: "user", content }];
      if (this.active) {
        const id = this.activeId;
        const messages = [...this.active.messages, ...turn];
        await this.save(id, { messages });
        return { id, messages, turn };
      }
      const seq = ++selectionSeq;
      const c = await api("/api/conversations", { method: "POST", body: { title: title.slice(0, 30), type, model, messages: turn, extra } });
      this.loaded[c.id] = c;
      this.list.unshift({ id: c.id, title: c.title, type });
      if (seq === selectionSeq) this.activeId = c.id;
      return { id: c.id, messages: turn, turn };
    },
    rememberPreview(url, blob) {
      if (this.gone) return "";
      if (!isUploadUrl(url)) return url;
      if (this.previews[url]) return this.previews[url];
      const objectUrl = URL.createObjectURL(blob);
      this.previews[url] = objectUrl;
      delete this.missingImages[url];
      delete this.previewErrors[url];
      return objectUrl;
    },
    loadPreview(url) {
      if (!isUploadUrl(url)) return Promise.resolve(url);
      if (this.previews[url]) return Promise.resolve(this.previews[url]);
      if (this.missingImages[url]) return Promise.resolve("");
      if (pendingPreviews.has(url)) return pendingPreviews.get(url);
      const task = api.blob(url)
        .then((blob) => this.gone ? "" : this.rememberPreview(url, blob))
        .catch((error) => {
          if (!this.gone && !this.previews[url]) {
            if (error.status === 404 || error.status === 410) {
              this.missingImages[url] = true;
              delete this.previewErrors[url];
            } else {
              this.previewErrors[url] = error.message;
            }
          }
          return this.previews[url] || "";
        })
        .finally(() => pendingPreviews.delete(url));
      pendingPreviews.set(url, task);
      return task;
    },
    imageSrc(url) {
      if (!url || this.previewErrors[url]) return "";
      if (!isUploadUrl(url)) return url;
      if (this.previews[url]) return this.previews[url];
      if (!this.missingImages[url]) this.loadPreview(url);
      return "";
    },
    imageMissing(url) { return Boolean(url && this.missingImages[url]); },
    previewFailed(url) {
      if (!url || this.missingImages[url] || this.previewErrors[url]) return;
      this.previewErrors[url] = "图片预览加载失败";
      if (this.previews[url]) { URL.revokeObjectURL(this.previews[url]); delete this.previews[url]; }
    },
    async normalizeReference(url, name) {
      const filename = name || "image.png";
      if (!url) throw new Error("参考图地址为空");
      if (url.startsWith("data:")) {
        const file = await urlToFile(url, filename);
        const uploaded = await uploadImage(file);
        this.rememberPreview(uploaded.url, file);
        return { id: uid(), name: filename, url: uploaded.url };
      }
      if (isUploadUrl(url)) {
        const preview = await this.loadPreview(url);
        if (!preview) throw new Error(this.previewErrors[url] || "参考图已过期或不存在");
        return { id: uid(), name: filename, url };
      }
      return { id: uid(), name: filename, url };
    },
    async addImages(files) {
      const picked = [...files];
      if (!picked.length) return;
      const seq = reuseSeq;
      this.error = "";
      this.uploading++;
      try {
        const imgs = await Promise.all(picked.map(async (f) => {
          const filename = f.name || "image.png";
          if (!f.type.startsWith("image/")) throw new Error(`${filename} 不是图片文件`);
          if (f.size > 10 * 1024 * 1024) throw new Error(`${filename} 超过 10MB`);
          const uploaded = await uploadImage(f);
          this.rememberPreview(uploaded.url, f);
          return { id: uid(), name: filename, url: uploaded.url };
        }));
        if (seq === reuseSeq && !this.gone) this.images.push(...imgs);
      } catch (e) { if (seq === reuseSeq && !this.gone) this.error = e.message; }
      finally { this.uploading--; }
    },
    paste(e) { if (this.mode !== "voice" && e.clipboardData.files.length) { e.preventDefault(); this.addImages(e.clipboardData.files); } },
    send() {
      if (!this.canSend) return;
      return this.mode === "image" ? this.runImageTurn(this.input, this.model, this.settings, this.images) : this.type === "speech" ? this.sendSpeech() : this.type === "transcription" ? this.sendTranscription() : this.sendChat();
    },
    async sendChat() {
      const extra = { web_search: this.webSearch, reasoning_effort: this.effort };
      const body = { model: this.model, stream: true, ...(this.effort && { reasoning: { effort: this.effort } }), ...(this.webSearch && { tools: [{ type: "web_search" }] }) };
      let busyId = this.active ? this.activeId : null;
      this.beginOp(); this.markBusy(busyId, 1); this.error = "";
      let id, base, turn, out = "";
      try {
        ({ id, messages: base, turn } = await this.begin("chat", this.model, this.input || "图片提问", userContent(this.input, this.images), extra));
        if (busyId == null) { busyId = id; this.markBusy(busyId, 1); }
        this.input = ""; this.images = [];
        await api.stream("/v1/responses", { ...body, input: turn }, (ev) => {
          if (ev.type === "response.output_text.delta") { out += ev.delta; if (this.loaded[id]) this.loaded[id].messages = [...base, { role: "assistant", content: out }]; }
        });
        await this.save(id, { messages: [...base, { role: "assistant", content: out }] });
      } catch (e) { this.error = e.message; if (id && !out) await this.save(id, { messages: [...base, { role: "assistant", content: e.message }] }).catch(() => {}); }
      finally { this.markBusy(busyId, -1); this.endOp(); }
    },
    async sendSpeech() {
      const { input, voice, format } = this;
      let busyId = this.active ? this.activeId : null;
      this.beginOp(); this.markBusy(busyId, 1); this.error = "";
      let id, base;
      try {
        ({ id, messages: base } = await this.begin("speech", voice, input, input, { voice, format }));
        if (busyId == null) { busyId = id; this.markBusy(busyId, 1); }
        this.input = "";
        const blob = await api.blob("/v1/audio/speech", { method: "POST", body: { input, voice, response_format: format } });
        await this.save(id, { messages: [...base, { role: "assistant", content: [{ type: "audio", url: await readDataUrl(blob), format }] }] });
      } catch (e) { this.error = e.message; if (id) await this.save(id, { messages: [...base, { role: "assistant", content: `合成失败：${e.message}` }] }).catch(() => {}); }
      finally { this.markBusy(busyId, -1); this.endOp(); }
    },
    async sendTranscription() {
      const f = this.audio, form = new FormData();
      form.append("file", f); form.append("model", "gpt-transcribe");
      let busyId = this.active ? this.activeId : null;
      this.beginOp(); this.markBusy(busyId, 1); this.error = "";
      let id, base;
      try {
        ({ id, messages: base } = await this.begin("transcription", "gpt-transcribe", f.name, [{ type: "audio_file", name: f.name, size: f.size }], {}));
        if (busyId == null) { busyId = id; this.markBusy(busyId, 1); }
        this.audio = null;
        const { text } = await api("/v1/audio/transcriptions", { method: "POST", body: form });
        await this.save(id, { messages: [...base, { role: "assistant", content: text }] });
      } catch (e) { this.error = e.message; if (id) await this.save(id, { messages: [...base, { role: "assistant", content: `转写失败：${e.message}` }] }).catch(() => {}); }
      finally { this.markBusy(busyId, -1); this.endOp(); }
    },
    pickAudio(e) { this.audio = e.target.files[0]; this.error = ""; e.target.value = ""; },
    async startRecording() {
      this.error = "";
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true }), chunks = [];
        recorder = new MediaRecorder(stream);
        recorder.ondataavailable = (e) => chunks.push(e.data);
        recorder.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          const blob = new Blob(chunks, { type: recorder.mimeType });
          this.audio = new File([blob], `录音-${dayjs().format("MMDD-HHmmss")}.webm`, { type: blob.type });
          this.recording = false;
        };
        recorder.start(); this.recording = true;
      } catch (e) { this.error = e.message; }
    },
    stopRecording() { recorder?.stop(); },
    async submitImage(prompt, model, settings, refs, historyId, turnId) {
      if (!refs.length) return api("/api/tasks/image-generation", { method: "POST", body: { prompt, history_id: historyId, turn_id: turnId, model, size: sizeOf(settings), n: 1 } });
      return api("/api/tasks/image-edit", {
        method: "POST",
        body: {
          prompt,
          ...(historyId && { history_id: historyId }),
          ...(turnId && { turn_id: turnId }),
          model,
          size: sizeOf(settings),
          n: 1,
          images: refs.map((i) => ({ url: i.url, filename: i.name })),
        },
      });
    },
    async runImageTurn(prompt, model, settings, refs) {
      const norm = { ...settings, count: clampCount(settings.count) };
      const turn = { prompt, model, settings: norm, references: refs.map(({ id, name, url }) => ({ id, name, url })) };
      const extra = { image_settings: turn.settings };
      let busyId = this.active ? this.activeId : null;
      this.beginOp(); this.markBusy(busyId, 1); this.error = "";
      let id, base, parts = [];
      const assistant = (content) => ({ role: "assistant", content, image_turn: turn });
      try {
        ({ id, messages: base } = await this.begin("image", model, prompt, userContent(prompt, refs), extra));
        if (busyId == null) { busyId = id; this.markBusy(busyId, 1); }
        this.input = ""; this.images = [];
        const first = await this.submitImage(prompt, model, norm, refs);
        const historyId = first.history_id || first.id, turnId = first.turn_id || first.id;
        const rest = await Promise.allSettled(Array.from({ length: norm.count - 1 }, () => this.submitImage(prompt, model, norm, refs, historyId, turnId)));
        parts = [imagePart(first, 1, norm.count, norm.ratio), ...rest.map((r, i) => {
          if (r.status === "fulfilled") return imagePart(r.value, i + 2, norm.count, norm.ratio);
          return { type: "image_task", task_id: uid(), index: i + 2, total: norm.count, ratio: norm.ratio, status: "error", error: r.reason.message, submission: { history_id: historyId, turn_id: turnId } };
        })];
        const ids = parts.filter((p) => !p.submission).map((p) => p.task_id);
        await this.save(id, { messages: [...base, assistant(parts)], extra: { ...extra, image_task_ids: ids } });
        await this.poll(id);
      } catch (e) {
        this.error = e.message;
        if (id) await this.save(id, { messages: [...base, assistant(parts.length ? parts.map((p) => running(p) ? { ...p, status: "error", error: e.message } : p) : `生成失败：${e.message}`)] }).catch(() => {});
      } finally { this.markBusy(busyId, -1); this.endOp(); }
    },
    async poll(id) {
      if (this.polling.has(id)) return;
      this.polling.add(id);
      this.markBusy(id, 1);
      try {
        while (!this.gone) {
          const current = this.loaded[id];
          if (!current) break;
          const ids = current.messages.flatMap((m) => this.parts(m, "image_task")).filter(running).map((p) => p.task_id);
          if (!ids.length) break;
          await sleep(2000);
          if (this.gone || !this.loaded[id]) break;
          const { items, missing_ids = [] } = await api(`/api/tasks?ids=${ids}`);
          const found = new Map(items.map((t) => [String(t.id), t]));
          for (const missing of missing_ids) found.set(String(missing), { id: missing, status: "error", error: "任务已过期或不存在", results: [] });
          const latest = this.loaded[id];
          if (this.gone || !latest) break;
          const messages = latest.messages.map((m) => this.parts(m, "image_task").some((p) => found.has(p.task_id)) ? { ...m, content: m.content.map((p) => found.has(p.task_id) ? imagePart(found.get(p.task_id), p.index, p.total, p.ratio) : p) } : m);
          await this.save(id, { messages });
        }
        if (!this.gone) this.loadQuota();
      } catch (e) { if (!this.gone) this.error = e.message; }
      finally { this.polling.delete(id); this.markBusy(id, -1); }
    },
    async retryTask(msgIdx, failed, turn) {
      const id = this.activeId;
      if (id == null || !this.loaded[id] || retrying.has(failed.task_id)) return;
      retrying.add(failed.task_id);
      this.beginOp(); this.markBusy(id, 1); this.error = "";
      const replace = (tid, p) => {
        const record = this.loaded[id];
        if (!record) return Promise.resolve();
        return this.save(id, { messages: record.messages.map((m, i) => i === msgIdx ? { ...m, content: m.content.map((x) => x.task_id === tid ? p : x) } : m) });
      };
      try {
        const prev = failed.submission || (await api(`/api/tasks?ids=${failed.task_id}`)).items[0];
        const refs = turn.references || [];
        let part = imagePart(await this.submitImage(turn.prompt, turn.model, turn.settings, refs, prev?.history_id || prev?.id, prev?.turn_id || prev?.id), failed.index, failed.total, failed.ratio);
        await replace(failed.task_id, part);
        while (!this.gone && running(part) && this.loaded[id]) {
          await sleep(2000);
          if (this.gone || !this.loaded[id]) break;
          const item = (await api(`/api/tasks?ids=${part.task_id}`)).items[0];
          if (!item) { await replace(part.task_id, { ...part, status: "error", error: "任务已过期或不存在" }); break; }
          const next = imagePart(item, failed.index, failed.total, failed.ratio);
          await replace(part.task_id, next);
          part = next;
        }
        if (!this.gone) this.loadQuota();
      } catch (e) { if (!this.gone) this.error = e.message; }
      finally { retrying.delete(failed.task_id); this.markBusy(id, -1); this.endOp(); }
    },
    async reuseTurn(turn) {
      const seq = ++reuseSeq;
      this.error = "";
      this.setMode("image");
      this.input = turn.prompt;
      this.model = turn.model;
      this.settings = { ...turn.settings, count: clampCount(turn.settings.count) };
      const refs = turn.references || [];
      this.images = [];
      this.reusing = refs.length > 0;
      if (!this.reusing) return;
      try {
        const results = await Promise.allSettled(refs.map((r) => this.normalizeReference(r.url, r.name)));
        if (this.gone || seq !== reuseSeq) return;
        const imgs = results.filter((x) => x.status === "fulfilled").map((x) => x.value);
        this.images = [...imgs, ...this.images];
        const failed = results.filter((x) => x.status === "rejected");
        if (failed.length) this.error = `${failed.length} 张参考图加载失败，${failed[0].reason.message}`;
      } finally { if (seq === reuseSeq) this.reusing = false; }
    },
    async addToEdit(url, name, turn) {
      this.error = "";
      if (this.mode === "voice" || turn) this.setMode("image");
      if (turn) { this.model = turn.model; this.settings = { ...turn.settings, count: clampCount(turn.settings.count) }; }
      const seq = reuseSeq;
      this.uploading++;
      try {
        const image = await this.normalizeReference(url, name);
        if (seq === reuseSeq && !this.gone) this.images.push(image);
      } catch (e) { if (seq === reuseSeq && !this.gone) this.error = e.message; }
      finally { this.uploading--; }
    },
    openMessageImages(message, imageIndex) {
      const ps = this.parts(message, "image_url");
      const target = ps[imageIndex]?.image_url?.url;
      const items = ps
        .map((x) => x.image_url?.url)
        .filter((url) => url && !this.imageMissing(url))
        .map((url) => ({ url, src: this.imageSrc(url) }))
        .filter((x) => x.src);
      if (!items.length) return;
      const targetIndex = Math.max(0, items.findIndex((x) => x.url === target));
      lightbox(items.map(({ src }) => ({ src })), targetIndex);
    },
    setCount(c) { this.settings.count = clampCount(c); },
    inputCount(e) {
      const raw = e.target.value.trim();
      if (!raw) return;
      const n = Math.trunc(Number(raw));
      if (!Number.isFinite(n)) return;
      if (n > maxImageCount) { this.settings.count = maxImageCount; e.target.value = String(maxImageCount); }
      else if (n >= 1) this.settings.count = n;
    },
    commitCount(e) { const n = clampCount(e.target.value); this.settings.count = n; e.target.value = String(n); },
    setRatio(r) { this.settings.ratio = r; },
    text: (m) => typeof m.content === "string" ? m.content : m.content.filter((p) => p.type === "text").map((p) => p.text).join(""),
    parts: (m, t) => Array.isArray(m.content) ? m.content.filter((p) => p.type === t) : [],
    openImage(m, p) { const done = this.parts(m, "image_task").filter((x) => x.url); const prompt = m.image_turn?.prompt || ""; lightbox(done.map((x) => ({ src: x.url, prompt })), done.indexOf(p)); },
    turnMeta: (t) => `${t.model} · ${t.settings.ratio} · ${t.settings.count} 张`,
    taskMeta: (p) => p.status === "success" ? `${(p.duration_ms / 1000).toFixed(1)}s` : p.status === "running" ? `${p.elapsed_seconds.toFixed(1)}s` : p.status === "error" ? "生成失败" : "等待中",
    lightbox,
    follow(el) {
      const changed = this.activeId !== followed;
      followed = this.activeId;
      if (this.messages.length && (changed || el.scrollHeight - el.scrollTop - el.clientHeight < 120)) this.$nextTick(() => (el.scrollTop = el.scrollHeight));
    },
  };
});

/* ---------- 页面：accounts ---------- */
const SOURCES = {
  cpa: { key: "pools", path: "/api/cpa/pools", body: "names" },
  sub2api: { key: "servers", path: "/api/sub2api/servers", body: "account_ids" },
};
const JOB_STATUS = { pending: ["排队中", "badge-info"], running: ["导入中", "badge-info"], completed: ["已完成", "badge-success"], failed: ["失败", "badge-error"] };
const IMPORT_OPTIONS = [
  { method: "oauth", icon: "log-in", title: "登录已有账号", text: "在浏览器登录 ChatGPT 账号，导入后自动续期" },
  { method: "token", icon: "key-round", title: "Access Token", text: "粘贴或从 TXT 文件读取，每行一个" },
  { method: "session", icon: "file-json", title: "Session JSON", text: "从 chatgpt.com 复制完整的登录信息" },
  { method: "codex", icon: "file-json", title: "Codex 认证 JSON", text: "导入后标记为 Codex 账号" },
  { method: "files", icon: "files", title: "账号 JSON 文件", text: "支持单个账号、账号数组和 CPA 文件，可多选" },
  { method: "cpa", icon: "cloud", title: "从 CPA 导入", text: "从已连接的 CPA 服务选择账号" },
  { method: "sub2api", icon: "server-cog", title: "从 Sub2API 导入", text: "从已连接的 Sub2API 服务选择账号" },
];
const accountOf = (r) => r && (r.access_token || r.accessToken) ? { ...r, access_token: r.access_token || r.accessToken, accessToken: undefined } : null;

Alpine.data("accounts", () => {
  const timers = {};
  const isAccountNotFoundError = (error) => error?.status === 404 || /账号不存在/.test(error?.message || "");
  let gone = false, accSeq = 0, lastLoadedAt = 0, lastAutoRefreshAt = 0;
  let onVisibilityChange = null, onWindowFocus = null;
  let actionMenuEl = null, actionMenuTrigger = null, onActionMenuViewportChange = null;
  let skipActionMenuToggleKey = "", skipActionMenuToggleAt = 0;
  return {
    tab: "accounts",
    statuses: { 正常: "badge-success", 限流: "badge-warning", 生图冷却: "badge-warning", 上传冷却: "badge-warning", 达日上限: "badge-warning", 异常: "badge-error", 禁用: "badge-neutral" },
    schedulingMode: "static",
    get dynamic() { return this.schedulingMode === "dynamic"; },
    get filterStatuses() { return this.dynamic ? Object.keys(this.statuses) : ["正常", "限流", "异常", "禁用"]; },
    get editStatuses() { return this.dynamic ? ["正常", "异常", "禁用"] : this.filterStatuses; },
    jobStatus: JOB_STATUS, importOptions: IMPORT_OPTIONS,
    summary: null, items: [], types: [], total: 0, page: 1, size: 10, query: "", type: "", status: "", loading: true, selected: [], busy: "",
    models: { open: false, loading: false, items: [] }, detail: null, detailTab: "info",
    actionMenuKey: "", actionMenuFallback: null, rowActionBusy: {}, memoryStates: {},
    batch: { open: false, action: "", title: "", running: false, total: 0, done: 0, succeeded: 0, failed: 0, rows: [] },
    edit: { open: false, account: null, original: null, status: "", quota: 0, proxy: "", saving: false, testing: false },
    imp: { open: false, method: "menu", tokens: "", session: "", codex: "", email: "", oauth: null, callback: "", starting: false, submitting: false },
    pools: null, servers: null, syncing: "",
    sourceForm: { open: false, kind: "cpa", id: "", name: "", base_url: "", secret: "", auth: "password", email: "", password: "", api_key: "", group_id: "", show: false, groups: null, loadingGroups: false, saving: false },
    browser: { open: false, kind: "cpa", source: null, rows: [], total: 0, selected: [], query: "", page: 1, size: 50, starting: false },

    init() {
      this.loadAccounts();
      this.$watch("tab", (t) => { this.closeActionMenu(); t === "accounts" ? this.loadAccounts() : this.loadSources(t); });
      ["query", "type", "status"].forEach((k) => this.$watch(k, () => { this.closeActionMenu(); this.page = 1; this.loadAccounts(); }));
      onVisibilityChange = () => { if (!document.hidden) this.triggerForegroundRefresh("visibility"); };
      onWindowFocus = () => { this.triggerForegroundRefresh("focus"); };
      onActionMenuViewportChange = (event) => {
        if (!actionMenuEl || !isPopoverOpen(actionMenuEl)) return;
        const scrollTarget = event?.type === "scroll" ? event.target : null;
        if (scrollTarget && (scrollTarget === actionMenuEl || (scrollTarget instanceof Node && actionMenuEl.contains(scrollTarget)))) return;
        if (!actionMenuTrigger || !actionMenuTrigger.isConnected) { this.closeActionMenu(); return; }
        const rect = actionMenuTrigger.getBoundingClientRect();
        const clip = actionMenuTrigger.closest(".table-wrap") || actionMenuTrigger.closest(".main");
        const clipRect = clip ? clip.getBoundingClientRect() : null;
        const visible = (rect.width > 0 || rect.height > 0)
          && rect.bottom > Math.max(0, clipRect ? clipRect.top : 0)
          && rect.top < Math.min(innerHeight, clipRect ? clipRect.bottom : innerHeight)
          && rect.right > Math.max(0, clipRect ? clipRect.left : 0)
          && rect.left < Math.min(innerWidth, clipRect ? clipRect.right : innerWidth);
        if (!visible) this.closeActionMenu();
        else this.positionActionMenu();
      };
      document.addEventListener("visibilitychange", onVisibilityChange);
      window.addEventListener("focus", onWindowFocus);
      document.addEventListener("scroll", onActionMenuViewportChange, true);
      window.addEventListener("resize", onActionMenuViewportChange);
    },
    destroy() {
      gone = true;
      this.closeActionMenu();
      Object.values(timers).forEach(clearTimeout);
      if (onVisibilityChange) { document.removeEventListener("visibilitychange", onVisibilityChange); onVisibilityChange = null; }
      if (onWindowFocus) { window.removeEventListener("focus", onWindowFocus); onWindowFocus = null; }
      if (onActionMenuViewportChange) {
        document.removeEventListener("scroll", onActionMenuViewportChange, true);
        window.removeEventListener("resize", onActionMenuViewportChange);
        onActionMenuViewportChange = null;
      }
      actionMenuEl = null;
    },
    canAutoRefresh() {
      return !gone && !document.hidden && this.tab === "accounts" && !this.loading && !this.busy && !this.hasRowActionBusy
        && !this.actionMenuKey && !this.batch.running && !this.edit.open && !this.edit.saving && !this.imp.open && !this.imp.submitting
        && !this.sourceForm.open && !this.browser.open && !Alpine.store("confirm").open;
    },
    triggerForegroundRefresh(source) {
      if (!this.canAutoRefresh()) return;
      const now = Date.now();
      if (source === "focus") { if (now - lastAutoRefreshAt < 2000 || now - lastLoadedAt < 2000) return; }
      else if (now - lastAutoRefreshAt < 500) return;
      lastAutoRefreshAt = now;
      this.loadAccounts({ silent: true, keepSelection: true });
    },
    sameAccount(a, b) {
      if (!a || !b) return false;
      if (a.access_token && b.access_token && a.access_token === b.access_token) return true;
      return Boolean(a.email && b.email && a.email === b.email);
    },
    findAccount(items, target) { return Array.isArray(items) && target ? items.find((x) => this.sameAccount(x, target)) || null : null; },
    closeModalsForAccount(account) {
      if (!account) return;
      if (this.actionMenuAccount && this.sameAccount(this.actionMenuAccount, account)) this.closeActionMenu();
      if (this.detail && this.sameAccount(this.detail, account)) this.detail = null;
      if (this.edit.open && this.edit.account && this.sameAccount(this.edit.account, account)) { this.edit.open = false; this.edit.account = null; }
    },

    async loadAccounts({ silent = false, keepSelection = false } = {}) {
      const id = ++accSeq;
      if (!silent) this.loading = true;
      const params = new URLSearchParams({ page: this.page, page_size: this.size, query: this.query, type: this.type, status: this.status });
      try {
        let [summary, data] = await Promise.all([api("/api/accounts/summary"), api(`/api/accounts?${params}`)]);
        if (gone || id !== accSeq) return;
        if (data.total === 0 && this.page > 1) this.page = 1;
        else if (this.page > 1 && data.items.length === 0 && data.total > 0) {
          this.page = clampPage(this.page, this.size, data.total);
          const fallbackParams = new URLSearchParams({ page: this.page, page_size: this.size, query: this.query, type: this.type, status: this.status });
          data = await api(`/api/accounts?${fallbackParams}`);
          if (gone || id !== accSeq) return;
        }
        let nextSelected = [];
        if (keepSelection && this.selected.length) {
          const prevByToken = new Map(this.items.map((x) => [x.access_token, x]));
          const currentTokens = new Set(data.items.map((x) => x.access_token));
          const currentByEmail = new Map(data.items.filter((x) => x.email).map((x) => [x.email, x]));
          for (const token of this.selected) {
            if (currentTokens.has(token)) { if (!nextSelected.includes(token)) nextSelected.push(token); }
            else {
              const rotated = prevByToken.get(token)?.email ? currentByEmail.get(prevByToken.get(token).email) : null;
              if (rotated && !nextSelected.includes(rotated.access_token)) nextSelected.push(rotated.access_token);
            }
          }
        }
        this.schedulingMode = data.scheduling_mode ?? summary.scheduling_mode ?? "static";
        if (this.status && !this.filterStatuses.includes(this.status)) { this.status = ""; return; }
        Object.assign(this, { summary, items: data.items, types: data.types, total: data.total, selected: nextSelected });
        lastLoadedAt = Date.now();
        for (const row of this.batch.rows) { const m = this.findAccount(data.items, row.account); if (m) row.account = m; }
        const openTargets = [];
        if (this.detail) openTargets.push({ kind: "detail", account: this.detail });
        if (this.edit.open && this.edit.account) openTargets.push({ kind: "edit", account: this.edit.account });
        const missingTargets = [];
        for (const t of openTargets) {
          const m = this.findAccount(data.items, t.account);
          if (m) { if (t.kind === "detail") this.detail = m; else if (this.edit.open) this.edit.account = m; }
          else missingTargets.push(t);
        }
        if (missingTargets.length) {
          const noFilter = !this.query && !this.type && !this.status;
          if (summary.total === 0 || (noFilter && data.items.length >= data.total)) {
            missingTargets.forEach((t) => this.closeModalsForAccount(t.account));
          } else {
            const verified = new Map();
            for (const t of missingTargets) {
              const email = t.account?.email;
              if (!email) continue;
              if (!verified.has(email)) {
                try {
                  const lookup = await api(`/api/accounts?${new URLSearchParams({ page: 1, page_size: 20, query: email, type: "", status: "" })}`);
                  if (gone || id !== accSeq) return;
                  verified.set(email, lookup);
                } catch { verified.set(email, null); }
              }
              const lookup = verified.get(email);
              if (!lookup) continue;
              const m = this.findAccount(lookup.items, t.account);
              if (m) {
                if (t.kind === "detail" && this.detail && this.sameAccount(this.detail, t.account)) this.detail = m;
                else if (t.kind === "edit" && this.edit.open && this.edit.account && this.sameAccount(this.edit.account, t.account)) this.edit.account = m;
              } else if (lookup.total <= lookup.items.length) this.closeModalsForAccount(t.account);
            }
          }
        }
      } catch (e) { if (!gone && id === accSeq && !silent) toast(e.message); }
      finally { if (!gone && id === accSeq) this.loading = false; }
    },
    get metrics() {
      const { total, active, limited, abnormal, disabled, quota, inflight, today_images = 0, daily_limit = 0 } = this.summary;
      return [
        { label: "账号总数", icon: "users-round", value: total, meta: `禁用 ${disabled}` },
        { label: this.dynamic ? "可用账号" : "正常账号", icon: "circle-check", value: active, meta: `${this.dynamic ? "冷却/受限" : "限流"} ${limited} · 异常 ${abnormal}` },
        this.dynamic
          ? { label: "今日生图", icon: "coins", value: today_images, meta: daily_limit > 0 ? `单号软上限 ${daily_limit} 张/日` : "不限张数 · 动态冷却" }
          : { label: "剩余额度", icon: "coins", value: quota, meta: "正常账号合计" },
        { label: "进行中", icon: "activity", value: inflight, meta: "正在生成的图片" },
      ];
    },
    get detailInfoRows() {
      const d = this.detail;
      if (!d) return [];
      const st = d.effective_status || d.status;
      const mem = this.memoryState(d);
      return [
        { label: "用户 ID", copy: d.user_id, text: "—" },
        { label: "账号 ID", copy: d.account_id, text: "—" },
        { label: "类型", badges: [{ text: d.type, cls: "badge-info" }] },
        { label: "线路", badges: [...(d.is_codex ? [{ text: "Codex" }] : []), { text: "Web" }] },
        { label: "状态", badges: [{ text: st, cls: this.statuses[st] || "badge-neutral" }], action: "clearCooldown" },
        { label: "记忆状态", badges: [{ text: this.memoryBadgeText(d), cls: this.memoryBadgeClass(d) }], meta: mem?.checkedAt ? `更新于 ${fmtTime(mem.checkedAt)}` : "" },
        { label: "账号代理", text: d.proxy || "使用全局代理" },
        ...(this.dynamic
          ? [{ label: "今日生图", text: this.dailyText(d), cls: "num" }]
          : [
              { label: "额度", text: `剩余 ${fmtNumber(Math.max(0, d.remaining))} / 总计 ${fmtNumber(Math.max(0, d.quota))}`, cls: "num" },
              { label: "恢复时间", text: fmtTime(d.reset_after), cls: "num" },
            ]),
        { label: "调用", text: `成功 ${d.success} · 失败 ${d.fail} · 进行中 ${d.image_inflight}`, cls: "num" },
        ...(this.dynamic ? [
          { label: "生图冷却截止", text: d.image_cooldown_until ? `${fmtTime(d.image_cooldown_until)} (${this.resetText(d.image_cooldown_until)})` : "—", cls: "num" },
          { label: "上传冷却截止", text: d.upload_cooldown_until ? `${fmtTime(d.upload_cooldown_until)} (${this.resetText(d.upload_cooldown_until)})` : "—", cls: "num" },
          { label: "冷却原因", text: d.cooldown_reason || "—" },
        ] : []),
        { label: "最后使用", text: fmtTime(d.last_used_at), cls: "num" },
        { label: "最后刷新", text: fmtTime(d.last_refresh_at), cls: "num" },
        { label: "创建时间", text: fmtTime(d.created_at), cls: "num" },
        { label: "最后错误", text: d.last_error || "—", cls: d.last_error ? "text-danger" : "" },
      ];
    },
    get abnormal() { return this.items.filter((x) => x.status === "异常"); },
    get allSelected() { return this.items.length > 0 && this.selected.length === this.items.length; },
    resetText(v) {
      if (!v) return "—";
      const s = dayjs(v).diff(dayjs(), "second");
      return s <= 0 ? "已恢复" : `${Math.floor(s / 3600)}h:${String(Math.floor(s % 3600 / 60)).padStart(2, "0")}m`;
    },
    mask: (v) => !v ? "—" : v.length <= 42 ? `${v.slice(0, 6)}…${v.slice(-4)}` : `${v.slice(0, 28)}…${v.slice(-14)}`,

    async remove(tokens, title) {
      const targetTokens = [...tokens];
      if (!targetTokens.length) return;
      if (!await confirmDialog({ title, text: "删除后无法恢复。", ok: "删除" })) return;
      const targetAccounts = targetTokens.map((token) => this.items.find((x) => x.access_token === token) || { access_token: token });
      this.busy = "delete";
      try {
        await api("/api/accounts", { method: "DELETE", body: { tokens: targetTokens } });
        targetAccounts.forEach((a) => this.closeModalsForAccount(a));
      } catch (e) { toast(e.message); }
      finally { try { await this.loadAccounts({ silent: true }); } finally { this.busy = ""; } }
    },
    async queryAll() {
      this.busy = "quota";
      try {
        const d = await api("/api/accounts/quota", { method: "POST" });
        if (d.errors?.length) toast(`${d.queried} 个账号已更新，${d.errors.length} 个失败：${d.errors[0].error}`);
        else toast(d.queried ? `已刷新全部 ${d.queried} 个账号` : "没有可刷新的账号", d.queried ? "success" : "info");
      } catch (e) { toast(e.message); }
      finally { try { await this.loadAccounts({ silent: true }); } finally { this.busy = ""; } }
    },
    hasCooldown(account) { return this.dynamic && Boolean(account && (account.image_cooldown_until || account.upload_cooldown_until)); },
    dailyText(account) {
      if (!account) return "—";
      const used = Math.max(0, account.daily_image_count || 0);
      return account.daily_image_limit > 0 ? `${used} / ${account.daily_image_limit}` : `${used} 张`;
    },
    cooldownText(account) {
      if (!account) return "";
      const parts = [];
      if (account.image_cooldown_until) parts.push(`生图 ${this.resetText(account.image_cooldown_until)}`);
      if (account.upload_cooldown_until) parts.push(`上传 ${this.resetText(account.upload_cooldown_until)}`);
      return parts.join(" · ");
    },
    cooldownTip(account) {
      if (!account) return "";
      const lines = [];
      if (account.image_cooldown_until) lines.push(`生图冷却至 ${fmtTime(account.image_cooldown_until)}`);
      if (account.upload_cooldown_until) lines.push(`上传冷却至 ${fmtTime(account.upload_cooldown_until)}`);
      if (account.cooldown_reason) lines.push(account.cooldown_reason);
      return lines.join("；");
    },
    async clearCooldown(account) {
      if (!this.hasCooldown(account)) return;
      this.busy = account.access_token;
      try {
        const data = await api("/api/accounts/cooldown/clear", { method: "POST", body: { access_token: account.access_token } });
        this.syncAccountItem(account.access_token, data.item);
        toast("已解除该账号冷却", "info");
      } catch (e) {
        if (isAccountNotFoundError(e)) this.closeModalsForAccount(account);
        toast(e.message);
      } finally { try { await this.loadAccounts({ silent: true, keepSelection: true }); } finally { this.busy = ""; } }
    },
    async refreshQuota(acc) {
      if (!acc) return;
      this.busy = acc.access_token;
      try {
        const data = await api("/api/accounts/quota/refresh", { method: "POST", body: { access_token: acc.access_token } });
        const item = data.item || acc;
        this.syncAccountItem(acc.access_token, data.item);
        const status = item.effective_status || item.status || "";
        const summary = [status, item.type].filter(Boolean).join(" · ");
        const text = this.dynamic ? "已刷新状态与套餐" : `剩余额度 ${fmtNumber(Math.max(0, item.remaining))}`;
        toast([text, summary].filter(Boolean).join(" · "), "success");
      } catch (e) {
        if (isAccountNotFoundError(e)) this.closeModalsForAccount(acc);
        toast(e.message);
      } finally { try { await this.loadAccounts({ silent: true, keepSelection: true }); } finally { this.busy = ""; } }
    },
    accountKey(account) { return account?.email || account?.access_token || ""; },
    get actionMenuAccount() { return this.actionMenuKey ? (this.items.find((x) => this.accountKey(x) === this.actionMenuKey) || this.actionMenuFallback) : null; },
    get hasRowActionBusy() { return Object.keys(this.rowActionBusy).length > 0; },
    isActionMenuOpen(account) { const key = this.accountKey(account); return Boolean(key && this.actionMenuKey === key); },
    isRowActionBusy(account) { const key = this.accountKey(account); return Boolean(key && this.rowActionBusy[key]); },
    rowActionBusyText(account) {
      return { "memory-query": "正在查询记忆…", "memory-on": "正在开启记忆…", "memory-off": "正在关闭记忆…", "clear-conversations": "正在清空聊天记录…" }[this.rowActionBusy[this.accountKey(account)]] || "正在执行…";
    },
    setRowActionBusy(key, action) { if (key) this.rowActionBusy = { ...this.rowActionBusy, [key]: action }; },
    clearRowActionBusy(key) {
      if (!key || !this.rowActionBusy[key]) return;
      const next = { ...this.rowActionBusy };
      delete next[key];
      this.rowActionBusy = next;
    },
    registerActionMenu(el) {
      if (!el || actionMenuEl === el) return;
      actionMenuEl = el;
      bindPopover(el, null, null, 220, { align: "right", minWidth: false });
      el.addEventListener("toggle", (event) => {
        if (event.newState === "closed" && !isPopoverOpen(el)) { this.actionMenuKey = ""; this.actionMenuFallback = null; actionMenuTrigger = null; }
      });
    },
    positionActionMenu() { if (actionMenuEl && actionMenuTrigger && isPopoverOpen(actionMenuEl)) anchor(actionMenuTrigger, actionMenuEl, 220, { align: "right", minWidth: false }); },
    closeActionMenu() {
      if (actionMenuEl && isPopoverOpen(actionMenuEl)) { try { actionMenuEl.hidePopover(); } catch {} }
      this.actionMenuKey = ""; this.actionMenuFallback = null; actionMenuTrigger = null;
    },
    prepareActionMenuToggle(account) {
      const key = this.accountKey(account);
      if (key && this.isActionMenuOpen(account)) { skipActionMenuToggleKey = key; skipActionMenuToggleAt = Date.now(); }
      else { skipActionMenuToggleKey = ""; skipActionMenuToggleAt = 0; }
    },
    toggleActionMenu(account, trigger) {
      const key = this.accountKey(account);
      if (!key || !actionMenuEl || !trigger) return;
      if (skipActionMenuToggleKey === key && Date.now() - skipActionMenuToggleAt < 500) {
        skipActionMenuToggleKey = ""; skipActionMenuToggleAt = 0; this.closeActionMenu(); return;
      }
      skipActionMenuToggleKey = ""; skipActionMenuToggleAt = 0;
      if (this.isActionMenuOpen(account) && isPopoverOpen(actionMenuEl)) { this.closeActionMenu(); return; }
      this.actionMenuKey = key;
      this.actionMenuFallback = account;
      actionMenuTrigger = trigger;
      updatePopoverTrigger(actionMenuEl, trigger);
      if (!isPopoverOpen(actionMenuEl)) actionMenuEl.showPopover();
      this.positionActionMenu();
      this.$nextTick(() => this.positionActionMenu());
    },
    async runRowAction(action) {
      const account = this.actionMenuAccount;
      this.closeActionMenu();
      if (!account) return;
      if (action === "memory-query") return this.queryAccountMemory(account);
      if (action === "memory-on") return this.toggleAccountMemory(account, true);
      if (action === "memory-off") return this.toggleAccountMemory(account, false);
      if (action === "clear-conversations") return this.clearAccountConversations(account);
    },
    memoryState(account) { return this.memoryStates[this.accountKey(account)] || null; },
    setMemoryState(account, data) {
      const key = this.accountKey(account);
      if (!key || typeof data?.memory_enabled !== "boolean") return;
      this.memoryStates[key] = { enabled: data.memory_enabled, optedOut: data.memory_opted_out ?? null, checkedAt: new Date().toISOString() };
    },
    memoryBadgeText(account) {
      const state = this.memoryState(account);
      return !state || state.enabled == null ? "未查询" : state.enabled ? "已开启" : "已关闭";
    },
    memoryBadgeClass(account) {
      const state = this.memoryState(account);
      return state?.enabled ? "badge-success" : "badge-neutral";
    },
    syncAccountItem(oldToken, nextItem) {
      if (!nextItem) return;
      const idx = this.items.findIndex((x) => x.access_token === oldToken || (nextItem.email && x.email === nextItem.email));
      if (idx >= 0) this.items.splice(idx, 1, nextItem);
      if (this.detail && (this.detail.access_token === oldToken || (nextItem.email && this.detail.email === nextItem.email))) this.detail = nextItem;
      if (this.edit.open && this.edit.account && (this.edit.account.access_token === oldToken || (nextItem.email && this.edit.account.email === nextItem.email))) this.edit.account = nextItem;
      if (oldToken && nextItem.access_token && oldToken !== nextItem.access_token) {
        this.selected = this.selected.map((t) => t === oldToken ? nextItem.access_token : t);
      }
    },
    async queryAccountMemory(account) {
      if (!account || this.isRowActionBusy(account)) return;
      const busyKey = this.accountKey(account);
      this.setRowActionBusy(busyKey, "memory-query");
      try {
        const data = await api("/api/accounts/memory/query", { method: "POST", body: { access_token: account.access_token } });
        this.syncAccountItem(account.access_token, data.item);
        this.setMemoryState(data.item || account, data);
        toast(data.memory_enabled ? "记忆状态：已开启" : "记忆状态：已关闭", "info");
      } catch (e) {
        if (isAccountNotFoundError(e)) this.closeModalsForAccount(account);
        toast(e.message);
      } finally { try { await this.loadAccounts({ silent: true, keepSelection: true }); } finally { this.clearRowActionBusy(busyKey); } }
    },
    async toggleAccountMemory(account, enabled) {
      if (!account || this.isRowActionBusy(account)) return;
      const busyKey = this.accountKey(account);
      this.setRowActionBusy(busyKey, enabled ? "memory-on" : "memory-off");
      try {
        const data = await api("/api/accounts/memory/update", { method: "POST", body: { access_token: account.access_token, enabled } });
        this.syncAccountItem(account.access_token, data.item);
        this.setMemoryState(data.item || account, data);
        toast(data.memory_enabled ? "已开启该账号的记忆功能" : "已关闭该账号的记忆功能", "success");
      } catch (e) {
        if (isAccountNotFoundError(e)) this.closeModalsForAccount(account);
        else this.setMemoryState(account, e.detail);
        toast(e.message);
      } finally { try { await this.loadAccounts({ silent: true, keepSelection: true }); } finally { this.clearRowActionBusy(busyKey); } }
    },
    async clearAccountConversations(account) {
      if (!account || this.isRowActionBusy(account)) return;
      if (!await confirmDialog({ title: "清空聊天记录", text: `将清空「${account.email || "当前账号"}」在官网的全部历史聊天记录，清空后无法恢复。`, ok: "确认清空" })) return;
      const busyKey = this.accountKey(account);
      this.setRowActionBusy(busyKey, "clear-conversations");
      try {
        const data = await api("/api/accounts/conversations/clear", { method: "POST", body: { access_token: account.access_token } });
        this.syncAccountItem(account.access_token, data.item);
        toast("已清空该账号的全部聊天记录", "success");
      } catch (e) {
        if (isAccountNotFoundError(e)) this.closeModalsForAccount(account);
        toast(e.message);
      } finally { try { await this.loadAccounts({ silent: true, keepSelection: true }); } finally { this.clearRowActionBusy(busyKey); } }
    },
    get batchProgress() { return this.batch.total ? Math.round(this.batch.done / this.batch.total * 100) : 0; },
    get batchStatusText() { return this.batch.running ? "执行中" : !this.batch.failed ? "已完成" : this.batch.succeeded ? "部分失败" : "全部失败"; },
    get batchStatusClass() { return this.batch.running ? "badge-info" : !this.batch.failed ? "badge-success" : this.batch.succeeded ? "badge-warning" : "badge-error"; },
    get batchProgressClass() { return !this.batch.failed ? "progress-neutral" : this.batch.succeeded ? "progress-warning" : "progress-error"; },
    batchRowStatusText: (s) => ({ pending: "等待中", running: "处理中", success: "成功", error: "失败" }[s] || "等待中"),
    batchRowBadgeClass: (s) => ({ pending: "badge-neutral", running: "badge-info", success: "badge-success", error: "badge-error" }[s] || "badge-neutral"),
    selectedAccounts() {
      const byToken = new Map(this.items.map((x) => [x.access_token, x]));
      return this.selected.map((token) => byToken.get(token) || { access_token: token, email: "" });
    },
    async runBatchMemory(enabled) {
      const accounts = this.selectedAccounts();
      if (accounts.length) await this.executeBatchRows(enabled ? "memory_on" : "memory_off", enabled ? "批量开启记忆" : "批量关闭记忆", accounts);
    },
    async runBatchClearConversations(accounts = this.selectedAccounts(), retry = false) {
      if (!accounts.length || this.batch.running) return;
      if (!await confirmDialog({ title: "批量清空聊天记录", text: `将清空${retry ? "上次失败的" : "所选"} ${accounts.length} 个账号在官网的全部聊天记录，包括新产生的记录。清空后无法恢复。`, ok: "确认清空" })) return;
      await this.executeBatchRows("clear_conversations", "批量清空聊天记录", accounts);
    },
    async retryBatchFailed() {
      if (this.batch.running) return;
      const failed = this.batch.rows.filter((r) => r.status === "error").map((r) => r.account);
      if (!failed.length) return;
      if (this.batch.action === "clear_conversations") return this.runBatchClearConversations(failed, true);
      await this.executeBatchRows(this.batch.action, this.batch.title, failed);
    },
    async executeBatchRows(action, title, accounts) {
      const rows = accounts.map((account, i) => ({ key: `${this.accountKey(account)}-${i}`, account, label: account.email || `账号 ${i + 1}`, status: "pending", message: "" }));
      this.batch = { open: true, action, title, running: true, total: rows.length, done: 0, succeeded: 0, failed: 0, rows };
      let cursor = 0;
      const worker = async () => {
        while (cursor < rows.length) {
          const row = this.batch.rows[cursor++];
          const account = row.account;
          row.status = "running"; row.message = "";
          try {
            if (action === "memory_on" || action === "memory_off") {
              const data = await api("/api/accounts/memory/update", { method: "POST", body: { access_token: account.access_token, enabled: action === "memory_on" } });
              const nextAcc = data.item || account;
              row.account = nextAcc;
              this.syncAccountItem(account.access_token, data.item);
              this.setMemoryState(nextAcc, data);
              row.message = data.memory_enabled ? "记忆已开启" : "记忆已关闭";
            } else {
              const data = await api("/api/accounts/conversations/clear", { method: "POST", body: { access_token: account.access_token } });
              row.account = data.item || account;
              this.syncAccountItem(account.access_token, data.item);
              row.message = "聊天记录已清空";
            }
            row.status = "success"; this.batch.succeeded++;
          } catch (e) {
            row.status = "error"; row.message = e.message || "执行失败";
            if (action === "memory_on" || action === "memory_off") this.setMemoryState(account, e.detail);
            this.batch.failed++;
            if (isAccountNotFoundError(e)) this.closeModalsForAccount(account);
          } finally { this.batch.done++; }
        }
      };
      await Promise.all(Array.from({ length: Math.min(3, rows.length) }, () => worker()));
      this.batch.running = false;
      await this.loadAccounts({ silent: true, keepSelection: true });
    },
    async loadModels(refresh) {
      this.models.open = true; this.models.loading = true;
      try { this.models.items = (await api(`/v1/models${refresh ? "?refresh=true" : ""}`)).data; }
      catch (e) { toast(e.message); } finally { this.models.loading = false; }
    },
    openEdit(account) {
      const editableStatus = this.editStatuses.includes(account.status) ? account.status : "正常";
      const original = { status: editableStatus, proxy: account.proxy, quota: account.quota };
      this.edit = { open: true, account, original, ...original, saving: false, testing: false };
    },
    get editChanges() {
      const { original, status, proxy, quota } = this.edit;
      if (!original) return {};
      const changes = {};
      if (status !== original.status) changes.status = status;
      if (proxy !== original.proxy) changes.proxy = proxy;
      if (!this.dynamic && quota !== original.quota) changes.quota = quota;
      return changes;
    },
    async testProxy() {
      this.edit.testing = true;
      try {
        const { result: r } = await api("/api/proxy/test", { method: "POST", body: { url: this.edit.proxy } });
        r.ok ? toast(`代理可用，耗时 ${r.latency_ms} ms，状态码 ${r.status}`, "info") : toast(`代理不可用：${r.error}`);
      } catch (e) { toast(e.message); } finally { this.edit.testing = false; }
    },
    async saveEdit() {
      const target = this.edit.account, changes = this.editChanges;
      if (!target || this.edit.saving || !Object.keys(changes).length) return;
      if ("quota" in changes && (!Number.isSafeInteger(changes.quota) || changes.quota < 0)) return toast("额度须为非负整数");
      this.edit.saving = true;
      try {
        const data = await api("/api/accounts/update", { method: "POST", body: { access_token: target.access_token, ...changes } });
        this.syncAccountItem(target.access_token, data.item);
        this.edit.open = false;
      } catch (e) {
        if (isAccountNotFoundError(e)) this.closeModalsForAccount(target);
        toast(e.message);
      } finally { try { await this.loadAccounts({ silent: true, keepSelection: true }); } finally { this.edit.saving = false; } }
    },

    get importTitle() { return { menu: "导入账号", oauth: "登录已有账号", token: "导入 Access Token", session: "导入 Session JSON", codex: "导入 Codex 认证 JSON", files: "导入账号 JSON 文件" }[this.imp.method]; },
    get tokenList() { return this.imp.tokens.split(/\r?\n/).map((s) => s.trim()).filter(Boolean); },
    openImport() { this.imp = { open: true, method: "menu", tokens: "", session: "", codex: "", email: "", oauth: null, callback: "", starting: false, submitting: false }; },
    gotoSource(t) { this.imp.open = false; this.tab = t; },
    async submitImport(path, body) {
      this.imp.submitting = true;
      try {
        const d = await api(path, { method: "POST", body });
        this.imp.open = false;
        toast(`新增 ${d.added} 个，跳过 ${d.skipped} 个${d.errors.length ? `，失败 ${d.errors.length} 个：${d.errors[0].error}` : ""}`, d.errors.length ? "error" : "info");
      } catch (e) { toast(e.message); }
      finally { try { await this.loadAccounts({ silent: true }); } finally { this.imp.submitting = false; } }
    },
    importTyped() {
      try {
        const { method, session: sj, codex } = this.imp;
        if (method === "token") return this.submitImport("/api/accounts", this.tokenList.map((access_token) => ({ access_token })));
        if (method === "session") return this.submitImport("/api/accounts", [{ access_token: JSON.parse(sj).accessToken }]);
        if (method === "codex") return this.submitImport("/api/accounts", [accountOf(JSON.parse(codex))]);
        return this.submitImport("/api/accounts/oauth/finish", { session_id: this.imp.oauth.session_id, callback: this.imp.callback });
      } catch (e) { toast(`内容格式不正确：${e.message}`); }
    },
    async readTxt(e) {
      const f = e.target.files[0]; e.target.value = "";
      if (f) this.imp.tokens = [...this.tokenList, ...(await f.text()).split(/\r?\n/).filter(Boolean)].join("\n");
    },
    async readJsonFiles(e) {
      const files = [...e.target.files]; e.target.value = "";
      try {
        const res = await Promise.all(files.map(async (f) => {
          const v = JSON.parse(await f.text());
          const list = Array.isArray(v) ? v : accountOf(v) ? [v] : v?.accounts ?? v?.items ?? [];
          return list.map(accountOf).filter(Boolean);
        }));
        const accounts = res.flat(), failed = res.filter((l) => !l.length).length;
        if (!accounts.length) return toast("所选文件中没有可导入的账号");
        if (await confirmDialog({ title: "确认导入", text: `识别到 ${accounts.length} 个账号${failed ? `，${failed} 个文件未识别` : ""}。`, ok: "导入", danger: false })) await this.submitImport("/api/accounts", accounts);
      } catch (err) { toast(`读取文件失败：${err.message}`); }
    },
    async startOAuth() {
      this.imp.starting = true;
      try {
        this.imp.oauth = await api("/api/accounts/oauth/start", { method: "POST", body: { email_hint: this.imp.email } });
        this.imp.callback = "";
        open(this.imp.oauth.authorize_url, "_blank", "noopener,noreferrer");
      } catch (e) { toast(e.message); } finally { this.imp.starting = false; }
    },

    get sources() { return this[SOURCES[this.tab]?.key]; },
    async loadSources(t) {
      const { key, path } = SOURCES[t];
      const hadRunning = Array.isArray(this[key]) && this[key].some((x) => ["pending", "running"].includes(x.import_job?.status));
      try {
        const res = (await api(path))[key];
        if (gone) return;
        this[key] = res;
        const stillRunning = res.some((x) => ["pending", "running"].includes(x.import_job?.status));
        this.watchJobs(t);
        if (hadRunning && !stillRunning && this.tab === "accounts") await this.loadAccounts({ silent: true, keepSelection: true });
      } catch (e) { if (!gone && this.tab === t) toast(e.message); }
    },
    watchJobs(t) {
      clearTimeout(timers[t]);
      if (!gone && Array.isArray(this[SOURCES[t].key]) && this[SOURCES[t].key].some((x) => ["pending", "running"].includes(x.import_job?.status))) timers[t] = setTimeout(() => this.loadSources(t), 1500);
    },
    progress: (j) => j.total ? Math.round(j.completed / j.total * 100) : 0,
    openSourceForm(it) {
      this.sourceForm = { open: true, kind: this.tab, id: it?.id ?? "", name: it?.name ?? "", base_url: it?.base_url ?? "", secret: "", auth: it?.has_api_key ? "api_key" : "password", email: it?.email ?? "", password: "", api_key: "", group_id: it?.group_id ?? "", show: false, groups: null, loadingGroups: false, saving: false };
    },
    get sourceFormValid() {
      const f = this.sourceForm;
      if (f.saving || !f.base_url) return false;
      if (f.kind === "cpa") return Boolean(f.id || f.secret);
      return f.auth === "password" ? Boolean(f.email && (f.id || f.password)) : Boolean(f.id || f.api_key);
    },
    async saveSource() {
      const f = this.sourceForm, pw = f.auth === "password";
      f.saving = true;
      try {
        if (f.kind === "cpa") {
          const body = { name: f.name, base_url: f.base_url, ...(f.secret && { secret_key: f.secret }) };
          this.pools = (await api(f.id ? `/api/cpa/pools/${f.id}` : "/api/cpa/pools", { method: "POST", body })).pools;
        } else {
          const body = f.id
            ? { name: f.name, base_url: f.base_url, group_id: f.group_id, ...(pw ? { email: f.email, api_key: "", ...(f.password && { password: f.password }) } : { email: "", password: "", ...(f.api_key && { api_key: f.api_key }) }) }
            : { name: f.name, base_url: f.base_url, group_id: f.group_id, email: pw ? f.email : "", password: pw ? f.password : "", api_key: pw ? "" : f.api_key };
          this.servers = (await api(f.id ? `/api/sub2api/servers/${f.id}` : "/api/sub2api/servers", { method: "POST", body })).servers;
        }
        f.open = false;
      } catch (e) { toast(e.message); } finally { f.saving = false; }
    },
    async loadGroups() {
      const f = this.sourceForm;
      f.loadingGroups = true;
      try {
        const { groups } = await api(`/api/sub2api/servers/${f.id}/groups`);
        if (!groups.length) toast("对方服务没有配置分组", "info");
        f.groups = groups.length ? groups : null;
      } catch (e) { toast(e.message); } finally { f.loadingGroups = false; }
    },
    groupLabel: (g) => `${g.name || `分组 ${g.id}`}${g.platform ? `（${g.platform}）` : ""}${g.account_count ? ` · ${g.active_account_count}/${g.account_count}` : ""}`,
    async removeSource(it) {
      if (!await confirmDialog({ title: "删除连接", text: `删除「${it.name || it.base_url}」后，已导入的账号不受影响。`, ok: "删除" })) return;
      const { key, path } = SOURCES[this.tab];
      try { this[key] = (await api(`${path}/${it.id}`, { method: "DELETE" }))[key]; } catch (e) { toast(e.message); }
    },
    async browse(it) {
      this.syncing = it.id;
      try {
        this.browser = { open: false, kind: this.tab, source: it, rows: [], total: 0, selected: [], query: "", page: 1, size: 50, starting: false };
        if (this.tab === "cpa") this.browser.rows = (await api(`/api/cpa/pools/${it.id}/files`)).files.map((f) => ({ key: f.name, title: f.email || f.name, meta: f.name }));
        else await this.loadBrowser();
        this.browser.open = true;
      } catch (e) { toast(e.message); } finally { this.syncing = ""; }
    },
    async loadBrowser() {
      const { source, page, size, query } = this.browser;
      const { accounts, total } = await api(`/api/sub2api/servers/${source.id}/accounts?page=${page}&size=${size}&search=${encodeURIComponent(query)}`);
      Object.assign(this.browser, { total, rows: accounts.map((a) => ({ key: String(a.id), title: a.email || a.name || a.id, meta: `ID ${a.id}${a.expires_at ? ` · ${dayjs(a.expires_at).format("YYYY-MM-DD HH:mm")} 过期` : ""}`, plan: a.plan_type, status: a.status })) });
    },
    async reloadBrowser() { if (this.browser.kind !== "cpa") try { await this.loadBrowser(); } catch (e) { toast(e.message); } },
    get browserTotal() { return this.browser.kind === "cpa" ? this.browserRows.length : this.browser.total; },
    get browserRows() {
      if (this.browser.kind !== "cpa") return this.browser.rows;
      const q = this.browser.query.toLowerCase();
      return this.browser.rows.filter((r) => `${r.title} ${r.meta} ${r.plan ?? ""}`.toLowerCase().includes(q));
    },
    get browserPage() { return this.browser.kind === "cpa" ? slicePage(this.browserRows, this.browser.page, this.browser.size) : this.browser.rows; },
    get browserAll() { return this.browserPage.length > 0 && this.browserPage.every((r) => this.browser.selected.includes(r.key)); },
    toggleBrowserAll() {
      const keys = this.browserPage.map((r) => r.key);
      this.browser.selected = this.browserAll ? this.browser.selected.filter((k) => !keys.includes(k)) : [...new Set([...this.browser.selected, ...keys])];
    },
    async startSourceImport(all) {
      const { kind, source, selected, query } = this.browser, { key, path, body } = SOURCES[kind];
      this.browser.starting = true;
      try {
        const { import_job } = await api(`${path}/${source.id}/import`, { method: "POST", body: all ? { all: true, search: query } : { [body]: selected } });
        this[key] = this[key].map((x) => x.id === source.id ? { ...x, import_job } : x);
        this.browser.open = false;
        this.watchJobs(kind);
      } catch (e) { toast(e.message); } finally { this.browser.starting = false; }
    },
  };
});

/* ---------- 页面：keys & gallery ---------- */
const DEFAULT_KEY_PLANS = ["free", "plus", "team", "pro", "self_serve_business_prolite"];
const PLAN_LABELS = { free: "Free", plus: "Plus", team: "Team", pro: "Pro", go: "Go", edu: "Edu", enterprise: "Enterprise", self_serve_business_prolite: "Business Pro Lite" };
function formatPlanLabel(value) {
  const key = String(value ?? "").trim().toLowerCase();
  if (!key) return "—";
  if (Object.hasOwn(PLAN_LABELS, key)) return PLAN_LABELS[key];
  return key.split(/[_-]+/).filter(Boolean).map((p) => p.charAt(0).toUpperCase() + p.slice(1)).join(" ");
}
function formatPlanMeta(value) {
  const key = String(value ?? "").trim().toLowerCase();
  return key.includes("_") || key.includes("-") ? key : "";
}
function uniquePlans(list) {
  const result = [], seen = new Set();
  for (const raw of list) {
    const v = String(raw ?? "").trim().toLowerCase();
    if (!v || seen.has(v)) continue;
    seen.add(v);
    result.push(v);
  }
  return result;
}

Alpine.data("keys", () => ({
  items: [], plans: [...DEFAULT_KEY_PLANS], loading: true, query: "", page: 1, size: 20,
  form: { open: false, id: "", name: "", key: "", plan: ["free"], route: ["web"], error: "", saving: false },
  init() { this.load(); },
  applyResponse(data) {
    this.items = Array.isArray(data?.items) ? data.items : [];
    if (Array.isArray(data?.plans) && data.plans.length) this.plans = uniquePlans([...DEFAULT_KEY_PLANS, ...data.plans]);
  },
  async load() {
    try { this.applyResponse(await api("/api/auth/users")); } catch (e) { toast(e.message); } finally { this.loading = false; }
  },
  get planOptions() { return uniquePlans([...DEFAULT_KEY_PLANS, ...(this.plans ?? []), ...(Array.isArray(this.form.plan) ? this.form.plan : [])]); },
  planLabel: (v) => formatPlanLabel(v),
  planMeta: (v) => formatPlanMeta(v),
  get filtered() { return this.items.filter((x) => x.name.includes(this.query) || x.key.includes(this.query)); },
  get safePage() { return clampPage(this.page, this.size, this.filtered.length); },
  get paged() { return slicePage(this.filtered, this.page, this.size); },
  openForm(it) {
    const plan = Array.isArray(it?.plan) && it.plan.length ? [...it.plan] : ["free"];
    const route = Array.isArray(it?.route) && it.route.length ? [...it.route] : ["web"];
    this.form = { open: true, id: it?.id ?? "", name: it?.name ?? "", key: it?.key ?? "", plan, route, error: "", saving: false };
  },
  async save() {
    this.form.saving = true;
    try {
      const { id, name, key, plan, route } = this.form;
      this.applyResponse(await api(id ? `/api/auth/users/${id}` : "/api/auth/users", { method: "POST", body: { name, key, plan, route } }));
      this.form.open = false;
    } catch (e) { this.form.error = e.message; } finally { this.form.saving = false; }
  },
  async toggle(it, enabled) {
    try { this.applyResponse(await api(`/api/auth/users/${it.id}`, { method: "POST", body: { enabled } })); }
    catch (e) { toast(e.message); await this.load(); }
  },
  async remove(it) {
    if (!await confirmDialog({ title: "删除密钥", text: `删除「${it.name || it.key}」后，使用它的调用会立即失效。`, ok: "删除" })) return;
    try { this.applyResponse(await api(`/api/auth/users/${it.id}`, { method: "DELETE" })); } catch (e) { toast(e.message); }
  },
}));

Alpine.data("gallery", () => ({
  items: [], storage: null, loading: true, busy: null, query: "", range: [], view: "table", page: 1, size: 20, selected: [],
  byDate: { open: false, date: "" }, cleanup: { open: false, target: 500 }, loadId: 0, loadedFilterKey: null,
  init() { this.load(); },
  get filters() { const [start_date, end_date] = this.range; return { query: this.query.trim(), start_date, end_date }; },
  get filtered() { return Boolean(this.query.trim() || this.range.length); },
  get safePage() { return clampPage(this.page, this.size, this.items.length); },
  get paged() { return slicePage(this.items, this.page, this.size); },
  get pageSelected() { return this.paged.length > 0 && this.paged.every((x) => this.selected.includes(x.rel)); },
  get allSelected() { return this.items.length > 0 && this.items.every((x) => this.selected.includes(x.rel)); },
  imageMeta(item) { return [fmtBytes(item.size), item.width && item.height ? `${item.width} × ${item.height}` : ""].filter(Boolean).join(" · "); },
  get filterKey() { return new URLSearchParams(Object.entries(this.filters).filter(([, v]) => v)).toString(); },
  get canDeleteResults() { return !this.busy && !this.loading && this.items.length > 0 && this.loadedFilterKey === this.filterKey; },
  get storageMetrics() {
    const s = this.storage;
    if (!s) return [];
    return [
      { label: "磁盘总量", icon: "hard-drive", value: fmtBytes(s.disk_total_mb * 1048576), meta: `已用 ${fmtBytes(s.disk_used_mb * 1048576)}` },
      { label: "剩余空间", icon: "gauge", value: fmtBytes(s.disk_free_mb * 1048576), tone: s.disk_free_mb < 200 ? "text-danger" : s.disk_free_mb < 500 ? "text-warning" : "", meta: s.disk_total_mb > 0 ? `${(s.disk_free_mb / s.disk_total_mb * 100).toFixed(1)}% 可用` : "—" },
      { label: "图片数量", icon: "images", value: fmtNumber(s.image_count) },
      { label: "图片占用", icon: "layers", value: fmtBytes(s.image_size_bytes) },
    ];
  },
  async load(resetPage = false) {
    const id = ++this.loadId, key = this.filterKey;
    this.loading = true; this.loadedFilterKey = null;
    try {
      const [list, storage] = await Promise.all([api(`/api/images?${key}`), api("/api/images/storage")]);
      if (id !== this.loadId) return;
      this.items = list.items;
      this.storage = storage;
      this.selected = this.selected.filter((r) => list.items.some((x) => x.rel === r));
      this.page = resetPage ? 1 : clampPage(this.page, this.size, list.items.length);
      this.loadedFilterKey = key;
    } catch (e) { if (id === this.loadId) toast(e.message); }
    finally { if (id === this.loadId) this.loading = false; }
  },
  async run(name, fn) { this.busy = name; try { await fn(); } catch (e) { toast(e.message); } finally { this.busy = null; } },
  toggle(rels, on) { this.selected = on ? [...new Set([...this.selected, ...rels])] : this.selected.filter((r) => !rels.includes(r)); },
  preview(it) { lightbox(this.items.map((r) => ({ src: r.url, meta: this.imageMeta(r), prompt: r.prompt || "" })), this.items.indexOf(it)); },
  download(it) { this.run(`download:${it.rel}`, async () => saveBlob(await api.blob(`/api/images/download/${it.rel}`), it.name)); },
  downloadSelected() {
    const paths = [...this.selected];
    if (!paths.length) return;
    this.run("download", async () => saveBlob(await api.blob("/api/images/download", { method: "POST", body: { paths } }), "images.zip"));
  },
  async remove(body, title, text) {
    if (!this.canDeleteResults || !body.paths?.length) return;
    const id = this.loadId, payload = { paths: [...body.paths] };
    if (!await confirmDialog({ title, text, ok: "删除" })) return;
    if (!this.canDeleteResults || id !== this.loadId) return;
    await this.run("delete", async () => { await api("/api/images/delete", { method: "POST", body: payload }); await this.load(); });
  },
  removeByDate() { return this.run("delete", async () => { await api("/api/images/delete", { method: "POST", body: { end_date: this.byDate.date, all_matching: true } }); this.byDate.open = false; await this.load(); }); },
  compress() { this.run("compress", async () => { const r = await api("/api/images/storage/compress", { method: "POST" }); toast(`已压缩 ${r.compressed} 张图片，节省 ${fmtBytes(r.saved_bytes)}`, "info"); await this.load(); }); },
  cleanupSpace() { return this.run("cleanup", async () => { const r = await api(`/api/images/storage/cleanup-to-target?target_free_mb=${this.cleanup.target}&dry_run=false`, { method: "POST" }); this.cleanup.open = false; toast(`已删除 ${r.removed} 张图片，释放 ${r.freed_mb} MB`, "info"); await this.load(); }); },
}));

/* ---------- 页面：logs ---------- */
const LOG_STATUS = {
  running: { label: "调用中", title: "调用中", icon: "loader-circle", tone: "text-info", badge: "badge-info", bar: "progress-info" },
  success: { label: "完成", title: "调用完成", icon: "circle-check", tone: "text-success", badge: "badge-success", bar: "progress-success" },
  failed: { label: "失败", title: "调用失败", icon: "circle-x", tone: "text-danger", badge: "badge-error", bar: "progress-error" },
};
const LOG_FIELDS = { duration_ms: "耗时（毫秒）", ended_at: "结束时间", endpoint: "调用地址", key_id: "令牌 ID", key_name: "令牌名称", model: "模型", request_text: "请求内容", role: "角色", stage: "当前阶段", started_at: "开始时间", status: "状态", updated_at: "更新时间" };

Alpine.data("logs", () => {
  let timer, ticker, reqId = 0, synced = new Map();
  return {
    items: [], total: 0, page: 1, size: 20, range: [], statusOptions: Object.entries(LOG_STATUS), statusFilter: "", selected: [],
    loading: true, error: "", auto: true, interval: "5", detail: null, detailTab: "overview", refreshedAt: "",
    now: performance.now(), serverOffset: 0, errorPopover: { open: false, text: "", style: "" },
    label: (k) => LOG_FIELDS[k] ?? k, status: (l) => LOG_STATUS[l.detail.status] ?? LOG_STATUS.running, urls: (l) => l.detail.urls ?? [],
    thumb: (u) => u.replace("/images/", "/image-thumbnails/"),
    errorTip(l) {
      if (l.detail.status !== "failed") return "";
      let m = errorText(l.detail.error);
      if (!m) for (let evs = l.detail.events ?? [], i = evs.length - 1; i >= 0 && !m; i--) m = errorText(evs[i]?.detail?.error);
      m ||= l.detail.stage || "";
      return m.length > 400 ? `${m.slice(0, 400)}…` : m;
    },
    showErrorTip(l, el) {
      const text = this.errorTip(l);
      if (!text) return;
      const r = el.getBoundingClientRect();
      this.errorPopover = { open: true, text, style: `left:${r.left}px;top:${r.bottom + 8}px;visibility:hidden` };
      this.$nextTick(() => {
        const p = this.$refs.errorTip;
        if (!p || !this.errorPopover.open) return;
        const left = Math.max(8, Math.min(r.left, innerWidth - p.offsetWidth - 8));
        const top = r.top >= p.offsetHeight + 16 ? r.top - p.offsetHeight - 8 : Math.min(r.bottom + 8, innerHeight - p.offsetHeight - 8);
        this.errorPopover.style = `left:${left}px;top:${Math.max(8, top)}px`;
      });
    },
    hideErrorTip() { this.errorPopover.open = false; },
    duration(l) {
      if (l.detail.status !== "running") return l.detail.duration_ms;
      if (typeof l.elapsed_ms === "number") return Math.round(l.elapsed_ms + (synced.has(l.id) ? Math.max(0, this.now - synced.get(l.id)) : 0));
      const s = dayjs(l.time).valueOf();
      return Number.isFinite(s) ? Math.max(0, Date.now() + this.serverOffset - s) : l.detail.duration_ms ?? 0;
    },
    init() {
      this.load(); this.schedule();
      ticker = setInterval(() => { if (!document.hidden && (this.items.some((l) => l.detail.status === "running") || this.detail?.detail.status === "running")) this.now = performance.now(); }, 1000);
      this.$watch("auto", () => this.schedule());
      this.$watch("interval", () => this.schedule());
      this.$watch("statusFilter", () => this.go(1, this.size));
    },
    destroy() { clearInterval(timer); clearInterval(ticker); },
    schedule() { clearInterval(timer); if (this.auto) timer = setInterval(() => document.hidden || this.load(), this.interval * 1000); },
    async load() {
      const id = ++reqId, [start_date, end_date] = this.range;
      try {
        const d = await api(`/api/logs?${new URLSearchParams(Object.entries({ start_date, end_date, status: this.statusFilter, page: this.page, page_size: this.size }).filter(([, v]) => v))}`);
        if (id !== reqId) return;
        if (d.total > 0 && !d.items.length && this.page > 1) { this.page = clampPage(this.page, this.size, d.total); return this.load(); }
        const at = performance.now();
        if (d.server_time) this.serverOffset = dayjs(d.server_time).valueOf() - Date.now();
        const next = new Map();
        if (this.detail && synced.has(this.detail.id)) next.set(this.detail.id, synced.get(this.detail.id));
        for (const l of d.items) next.set(l.id, at);
        synced = next;
        Object.assign(this, { now: at, items: d.items, total: d.total, error: "", refreshedAt: dayjs().format("HH:mm:ss") });
        if (this.detail) this.detail = d.items.find((l) => l.id === this.detail.id) ?? this.detail;
      } catch (e) { if (id === reqId) this.error = e.message; }
      finally { if (id === reqId) this.loading = false; }
    },
    go(page, size) { Object.assign(this, { page, size, selected: [] }); this.load(); },
    get pageSelected() { return this.items.length > 0 && this.items.every((l) => this.selected.includes(l.id)); },
    async remove(ids) {
      if (!await confirmDialog({ title: ids.length > 1 ? "删除所选日志" : "删除日志", text: `删除 ${ids.length} 条日志后无法恢复。`, ok: "删除" })) return;
      try { await api("/api/logs/delete", { method: "POST", body: { ids } }); this.selected = this.selected.filter((x) => !ids.includes(x)); if (ids.includes(this.detail?.id)) this.detail = null; await this.load(); }
      catch (e) { toast(e.message); }
    },
    preview(l, i) { lightbox(this.urls(l).map((src) => ({ src })), i); },
    get scalars() {
      return Object.entries(this.detail.detail).filter(([k, v]) => !["urls", "events"].includes(k) && typeof v !== "object").map(([k, v]) => [k, ["started_at", "updated_at", "ended_at"].includes(k) ? fmtTime(v) : v]);
    },
    get json() { return JSON.stringify(this.detail.detail, null, 2); },
    format: (v) => typeof v === "object" ? JSON.stringify(v) : String(v),
  };
});

/* ---------- 页面：settings ---------- */
const SETTING_TABS = [
  { key: "global", label: "全局设置", fields: ["image_model_name", "default_upstream_model_name", "default_thinking_effort", "image_codex_model", "image_codex_image_model", "global_system_prompt"] },
  { key: "account", label: "账号维护", fields: ["refresh_account_interval_minute", "auto_remove_invalid_accounts"] },
  { key: "image", label: "图片生成", fields: ["base_url", "image_retention_days", "image_poll_timeout_secs", "image_account_concurrency", "image_account_retries", "image_scheduling_mode", "image_account_daily_limit", "remove_conversation_after_result", "sensitive_words_enabled", "sensitive_word_match_mode", "sensitive_words"] },
  { key: "review", label: "AI 审核", fields: ["ai_review"] },
  { key: "telegram", label: "Telegram 推送", fields: ["telegram"] },
  { key: "storage", label: "图片存储", fields: ["image_storage", "image_cleanup_webdav"] },
  { key: "proxy", label: "网络代理", fields: ["proxy"] },
  { key: "clearance", label: "FlareSolverr", fields: ["proxy_runtime"] },
];

function normalizeSettingsConfig(raw) {
  const n = clone(raw ?? {});
  n.base_url ??= "";
  n.proxy ??= "";
  n.global_system_prompt ??= "";
  n.default_upstream_model_name ??= "auto";
  n.default_thinking_effort ??= "auto";
  n.image_scheduling_mode = n.image_scheduling_mode === "dynamic" ? "dynamic" : "static";
  n.image_account_daily_limit ??= 0;
  n.image_cleanup_webdav = Boolean(n.image_cleanup_webdav);
  n.sensitive_words = Array.isArray(n.sensitive_words) ? n.sensitive_words : [];
  n.sensitive_words_enabled = Boolean(n.sensitive_words_enabled);
  n.sensitive_word_match_mode = n.sensitive_word_match_mode === "exact" ? "exact" : "fuzzy";
  n.telegram = { chat_id: n.telegram?.chat_id ?? "", has_bot_token: Boolean(n.telegram?.has_bot_token), bot_token: "", clear_bot_token: false };
  n.ai_review = { enabled: Boolean(n.ai_review?.enabled), base_url: n.ai_review?.base_url ?? "", has_api_key: Boolean(n.ai_review?.has_api_key), api_key: "", clear_api_key: false, model: n.ai_review?.model ?? "", prompt: n.ai_review?.prompt ?? "", scope: n.ai_review?.scope === "all" ? "all" : "image", review_images: Boolean(n.ai_review?.review_images), fail_open: n.ai_review?.fail_open !== false };
  const mode = n.image_storage?.mode || "local";
  n.image_storage = { mode, enabled: mode !== "local", webdav_url: n.image_storage?.webdav_url ?? "", webdav_username: n.image_storage?.webdav_username ?? "", has_webdav_password: Boolean(n.image_storage?.has_webdav_password), webdav_password: "", clear_webdav_password: false, webdav_root_path: n.image_storage?.webdav_root_path ?? "", public_base_url: n.image_storage?.public_base_url ?? "" };
  const cl = n.proxy_runtime?.clearance ?? {};
  n.proxy_runtime = {
    enabled: Boolean(n.proxy_runtime?.enabled), egress_mode: n.proxy_runtime?.egress_mode || "direct", proxy_url: n.proxy_runtime?.proxy_url ?? "", resource_proxy_url: n.proxy_runtime?.resource_proxy_url ?? "",
    clearance: { mode: cl.mode || "none", flaresolverr_url: cl.flaresolverr_url ?? "", timeout_sec: Number(cl.timeout_sec) || 60, refresh_interval: Number(cl.refresh_interval) || 1500, user_agent: cl.user_agent ?? "", has_cf_cookies: Boolean(cl.has_cf_cookies), has_cf_clearance: Boolean(cl.has_cf_clearance), cf_cookies: "", cf_clearance: "", clear_cf_cookies: false, clear_cf_clearance: false },
  };
  return n;
}

function parseSensitiveWords(text) {
  const seen = new Set(), out = [];
  for (const line of String(text ?? "").split(/\r?\n/)) {
    const w = line.trim(), k = w.toLowerCase();
    if (w && !seen.has(k)) { seen.add(k); out.push(w); }
  }
  return out;
}

const ON_OFF = [[true, "开启"], [false, "关闭"]];
const toInt = (v, fb = 0) => { const n = Number(v); return Number.isFinite(n) ? Math.trunc(n) : fb; };

Alpine.data("settings", () => ({
  tabs: SETTING_TABS, tab: "global", config: null, saved: null, sensitiveWordsText: "", busy: null,
  targetUrl: "https://chatgpt.com", reviewTestPrompt: "画一只在阳光下打盹的橘猫", results: {},
  init() { this.load(); },
  async load() {
    try {
      this.config = normalizeSettingsConfig((await api("/api/settings")).config);
      this.saved = clone(this.config);
      this.sensitiveWordsText = this.config.sensitive_words.join("\n");
      this.results = {};
    } catch (e) { toast(e.message); }
  },
  async run(name, fn) { this.busy = name; try { await fn(); } catch (e) { toast(e.message); } finally { this.busy = null; } },
  isDirty(t) { return Boolean(this.config && this.saved && SETTING_TABS.find((x) => x.key === t).fields.some((k) => JSON.stringify(this.config[k]) !== JSON.stringify(this.saved[k]))); },
  get dirty() { return SETTING_TABS.some((x) => this.isDirty(x.key)); },
  undo() { this.config = clone(this.saved); this.sensitiveWordsText = this.config.sensitive_words.join("\n"); this.results = {}; },
  async save(onlyTab) {
    const tabs = onlyTab ? SETTING_TABS.filter((x) => x.key === onlyTab && this.isDirty(x.key)) : SETTING_TABS.filter((x) => this.isDirty(x.key));
    const fields = tabs.flatMap((x) => x.fields);
    if (!fields.length) return;
    if (fields.includes("image_account_daily_limit")) {
      const validDailyLimit = Number.isInteger(this.config.image_account_daily_limit) && this.config.image_account_daily_limit >= 0;
      if (this.config.image_scheduling_mode === "dynamic") {
        if (!validDailyLimit) throw new Error("单账号每日生图软上限应为非负整数");
      } else if (!validDailyLimit) {
        this.config.image_account_daily_limit = this.saved?.image_account_daily_limit ?? 0;
      }
    }
    const norm = normalizeSettingsConfig((await api("/api/settings", { method: "POST", body: Object.fromEntries(fields.map((k) => [k, this.config[k]])) })).config);
    fields.forEach((k) => { this.config[k] = norm[k]; this.saved[k] = clone(norm[k]); });
    if (fields.includes("sensitive_words")) this.sensitiveWordsText = this.config.sensitive_words.join("\n");
  },
  get rows() {
    const c = this.config;
    if (!c) return [];
    const ar = c.ai_review, tg = c.telegram, st = c.image_storage, pr = c.proxy_runtime, cl = pr.clearance;
    const exact = c.sensitive_word_match_mode === "exact";
    const map = {
      global: [
        { id: "img_m", kind: "input", mono: true, label: "生图模型名称", desc: "对外提供的生图模型名称，留空使用 gpt-image-2.6。", placeholder: "gpt-image-2.6", get: () => c.image_model_name, set: (v) => (c.image_model_name = v) },
        { id: "up_m", kind: "input", mono: true, label: "默认上游模型", desc: "网页对话、网页生图和语音请求上游时使用的模型，auto 由上游自动选择。", placeholder: "auto", get: () => c.default_upstream_model_name, set: (v) => (c.default_upstream_model_name = v) },
        { id: "eff", kind: "segment", label: "默认思考强度", desc: "模型名未指定思考强度时使用的级别。", options: [["auto", "自动"], ["standard", "标准"], ["extended", "扩展"], ["max", "最大"]], get: () => c.default_thinking_effort, set: (v) => (c.default_thinking_effort = v) },
        { id: "cx_m", kind: "input", mono: true, label: "Codex 生图模型", desc: "Codex 线路生成图片时调用的模型。", placeholder: "gpt-6-luna", get: () => c.image_codex_model, set: (v) => (c.image_codex_model = v) },
        { id: "cx_im", kind: "input", mono: true, label: "Codex 画图模型", desc: "Codex 线路实际生成图片的画图工具所用模型。", placeholder: "gpt-image-2.6", get: () => c.image_codex_image_model, set: (v) => (c.image_codex_image_model = v) },
        { id: "sys", kind: "textarea", block: true, rows: 8, label: "全局附加指令", desc: "每次请求都会作为系统指令附加在对话最前面。", placeholder: "输入统一约束或角色设定", get: () => c.global_system_prompt, set: (v) => (c.global_system_prompt = v) },
      ],
      account: [
        { id: "ref_m", kind: "number", unit: "分钟", label: "账号刷新间隔", desc: "自动刷新账号额度与状态的频率。", get: () => c.refresh_account_interval_minute, set: (v) => (c.refresh_account_interval_minute = toInt(v)) },
        { id: "rm_inv", kind: "segment", label: "自动移除异常账号", desc: "账号失效或无法使用时从号池中移除。", options: ON_OFF, get: () => c.auto_remove_invalid_accounts, set: (v) => (c.auto_remove_invalid_accounts = v) },
      ],
      image: [
        { id: "base", kind: "input", label: "图片访问地址", desc: "生成图片结果链接使用的地址前缀。", placeholder: "https://example.com", get: () => c.base_url, set: (v) => (c.base_url = v) },
        { id: "sched", kind: "segment", label: "账号调度", desc: c.image_scheduling_mode === "dynamic" ? "上传与生图分别冷却。保存后，历史限流账号将逐个恢复试用。" : "按账号剩余额度分配，额度用完后暂停分配。", options: [["static", "静态额度"], ["dynamic", "动态冷却"]], get: () => c.image_scheduling_mode, set: (v) => { c.image_scheduling_mode = v; if (v !== "dynamic" && (!Number.isInteger(c.image_account_daily_limit) || c.image_account_daily_limit < 0)) c.image_account_daily_limit = this.saved?.image_account_daily_limit ?? 0; } },
        ...(c.image_scheduling_mode === "dynamic" ? [{ id: "dlim", kind: "number", unit: "张", min: 0, step: 1, label: "单账号每日生图软上限", desc: "按北京时间自然日统计成功生成的图片，0 表示不限制。", get: () => c.image_account_daily_limit, set: (v) => (c.image_account_daily_limit = v === "" ? "" : Number(v)) }] : []),
        { id: "ret", kind: "number", unit: "天", label: "图片保留时间", desc: "超过该天数后清理本机图片和上传的参考图。WebDAV 清理需单独开启。", get: () => c.image_retention_days, set: (v) => (c.image_retention_days = toInt(v)) },
        { id: "poll", kind: "number", unit: "秒", label: "图片轮询超时", desc: "等待单次图片生成结果的最长时间。", get: () => c.image_poll_timeout_secs, set: (v) => (c.image_poll_timeout_secs = toInt(v)) },
        { id: "conc", kind: "number", unit: "个", label: "单账号图片并发", desc: "同一账号同时进行的图片任务数量上限。", get: () => c.image_account_concurrency, set: (v) => (c.image_account_concurrency = toInt(v)) },
        { id: "retry", kind: "number", unit: "次", label: "失败换号重试", desc: "生图失败（内容违规除外）时更换账号重试的次数，0 为不重试。", get: () => c.image_account_retries, set: (v) => (c.image_account_retries = toInt(v)) },
        { id: "rm_conv", kind: "segment", label: "任务结束后移除本地对话", desc: "图片任务完成、失败或超时后，隐藏对应的对话记录。", options: ON_OFF, get: () => c.remove_conversation_after_result, set: (v) => (c.remove_conversation_after_result = v) },
        { id: "sw_en", kind: "segment", label: "启用敏感词拦截", desc: "开启后生图提示词命中敏感词列表时直接返回备用图片。", options: ON_OFF, get: () => c.sensitive_words_enabled, set: (v) => (c.sensitive_words_enabled = v) },
        { id: "sw_mode", kind: "segment", label: "敏感词匹配方式", desc: exact ? "完整匹配：提示词去除首尾空白后与词条完全一致（不区分大小写）时命中。" : "模糊匹配：提示词包含任意词条（不区分大小写）时命中。", options: [["fuzzy", "模糊匹配"], ["exact", "完整匹配"]], disabled: !c.sensitive_words_enabled, get: () => c.sensitive_word_match_mode, set: (v) => (c.sensitive_word_match_mode = v) },
        { id: "sw_list", kind: "textarea", block: true, mono: true, rows: 5, label: "敏感词列表", desc: exact ? "一行一个词条，提示词与任意词条完整匹配时直接返回备用图片。" : "一行一个关键词，提示词包含任意词条时直接返回备用图片。", placeholder: exact ? "一行一个词条，完整匹配时返回备用图片" : "一行一个关键词，模糊匹配时返回备用图片", disabled: !c.sensitive_words_enabled, get: () => this.sensitiveWordsText, set: (v) => { this.sensitiveWordsText = v; c.sensitive_words = parseSensitiveWords(v); } },
      ],
      review: [
        { id: "rv_en", kind: "segment", label: "启用 AI 审核", desc: "开启后在请求进入上游账号前先调用审核模型，审核不通过将直接拒绝，减少违规内容触发风控或封号的风险。", options: ON_OFF, get: () => ar.enabled, set: (v) => (ar.enabled = v) },
        { id: "rv_sc", kind: "segment", label: "审核范围", desc: "选择仅审核生图请求，或同时审核文本对话请求。", options: [["image", "仅生图"], ["all", "全部请求"]], get: () => ar.scope, set: (v) => (ar.scope = v) },
        { id: "rv_im", kind: "segment", label: "审核参考图片", desc: "开启后图生图或带图请求会附带图片一并送审，需使用支持视觉理解的审核模型。", options: ON_OFF, get: () => ar.review_images, set: (v) => (ar.review_images = v) },
        { id: "rv_fo", kind: "segment", label: "异常策略", desc: "审核服务异常、超时或返回结果不明确时的处理方式。", options: [[true, "异常放行"], [false, "严格拦截"]], get: () => ar.fail_open, set: (v) => (ar.fail_open = v) },
        { id: "rv_url", kind: "input", mono: true, label: "Base URL", desc: "兼容 OpenAI Chat Completions 协议的接口地址。", placeholder: "https://api.openai.com", get: () => ar.base_url, set: (v) => { ar.base_url = v; this.results.review = null; } },
        { id: "rv_key", kind: "input", mono: true, secret: true, label: "API Key", desc: ar.clear_api_key ? "保存后将清除已存 API Key。" : ar.has_api_key ? "已配置 API Key，留空保存不会清除；保存后不再显示原值。" : "调用审核模型使用的密钥。", placeholder: "sk-...", canClear: ar.has_api_key && !ar.clear_api_key && !ar.api_key, clear: () => (ar.clear_api_key = true), get: () => ar.api_key, set: (v) => { ar.api_key = v; if (v) ar.clear_api_key = false; this.results.review = null; } },
        { id: "rv_mod", kind: "input", mono: true, label: "Model", desc: "用于执行内容安全判定的模型名称。", placeholder: "gpt-4o-mini", get: () => ar.model, set: (v) => { ar.model = v; this.results.review = null; } },
        { id: "rv_pr", kind: "textarea", block: true, rows: 6, label: "审核提示词", desc: "留空时使用默认审核提示词，要求模型仅输出 ALLOW 或 REJECT。", placeholder: "判断用户请求是否允许。只回答 ALLOW 或 REJECT。", get: () => ar.prompt, set: (v) => { ar.prompt = v; this.results.review = null; } },
        { id: "rv_test", kind: "test", res: "review", busyKey: "test-review", label: "测试审核", desc: "先保存当前设置，再使用测试提示词验证审核模型连通性与判定结果。", placeholder: "画一只在阳光下打盹的橘猫", btnDisabled: !ar.base_url || !ar.model || (!ar.api_key && (!ar.has_api_key || ar.clear_api_key)), get: () => this.reviewTestPrompt, set: (v) => (this.reviewTestPrompt = v), action: () => this.testAIReview() },
      ],
      telegram: [
        { id: "tg_tok", kind: "input", mono: true, secret: true, label: "Bot Token", desc: tg.clear_bot_token ? "保存后将清除已存 Bot Token。" : tg.has_bot_token ? "已配置 Bot Token，留空保存不会清除；保存后不再显示原值。" : "填写后图片生成完成时自动异步推送到 Telegram。", placeholder: "123456:ABC-DEF...", canClear: tg.has_bot_token && !tg.clear_bot_token && !tg.bot_token, clear: () => (tg.clear_bot_token = true), get: () => tg.bot_token, set: (v) => { tg.bot_token = v; if (v) tg.clear_bot_token = false; } },
        { id: "tg_cid", kind: "input", mono: true, label: "Chat ID", desc: "接收图片的会话或频道 ID；留空时自动从最近发送给 Bot 的消息中解析。", placeholder: "-1001234567890", get: () => tg.chat_id, set: (v) => (tg.chat_id = v) },
      ],
      storage: [
        { id: "st_mode", kind: "segment", label: "保存位置", desc: "生成的图片保存在本机、WebDAV 或同时保存。", options: [["local", "仅本机"], ["webdav", "仅 WebDAV"], ["both", "本机和 WebDAV"]], get: () => st.mode, set: (v) => { st.mode = v; st.enabled = v !== "local"; if (v === "local") c.image_cleanup_webdav = false; } },
        { id: "st_clean", kind: "segment", label: "清理过期 WebDAV 图片", desc: "按图片保留时间删除远端图片，包括已过期的历史图片。删除后无法恢复。", options: ON_OFF, optionDisabled: (v) => Boolean(v && st.mode === "local"), get: () => c.image_cleanup_webdav, set: (v) => (c.image_cleanup_webdav = v) },
        { id: "st_url", kind: "input", label: "WebDAV 地址", desc: "WebDAV 服务的访问地址。", placeholder: "https://example.com/dav", disabled: st.mode === "local", get: () => st.webdav_url, set: (v) => (st.webdav_url = v) },
        { id: "st_usr", kind: "input", label: "用户名", desc: "登录 WebDAV 使用的用户名。", disabled: st.mode === "local", get: () => st.webdav_username, set: (v) => (st.webdav_username = v) },
        { id: "st_pwd", kind: "input", secret: true, label: "密码", desc: st.clear_webdav_password ? "保存后将清除已存密码。" : st.has_webdav_password ? "已保存过密码，留空保存不会清除。" : "登录 WebDAV 使用的密码。", disabled: st.mode === "local", canClear: st.mode !== "local" && st.has_webdav_password && !st.clear_webdav_password && !st.webdav_password, clear: () => (st.clear_webdav_password = true), get: () => st.webdav_password, set: (v) => { st.webdav_password = v; if (v) st.clear_webdav_password = false; } },
        { id: "st_root", kind: "input", label: "远端目录", desc: "图片在 WebDAV 中的保存目录。", placeholder: "chatgpt2api/images", disabled: st.mode === "local", get: () => st.webdav_root_path, set: (v) => (st.webdav_root_path = v) },
        { id: "st_pub", kind: "input", label: "公开访问前缀", desc: "图片对外展示使用的地址前缀；不填写时通过本服务的 /images/ 地址访问。", placeholder: "https://cdn.example.com/images", disabled: st.mode === "local", get: () => st.public_base_url, set: (v) => (st.public_base_url = v) },
        { id: "st_act", kind: "test", res: "storage", label: "连接与同步", desc: "先保存当前设置，再测试连接或把本机已有图片补传到 WebDAV。", disabled: st.mode === "local", buttons: [{ busyKey: "test-storage", icon: "cloud", label: "测试连接", action: () => this.testStorage() }, { busyKey: "sync", icon: "refresh-cw", label: "全量同步", action: () => this.syncStorage() }] },
      ],
      proxy: [
        { id: "px_url", kind: "test", res: "proxy", busyKey: "test-proxy", label: "全局代理", desc: "未单独配置代理的账号统一使用该代理，支持 HTTP、HTTPS、SOCKS5。", placeholder: "http://127.0.0.1:7890", btnDisabled: !c.proxy, get: () => c.proxy, set: (v) => { c.proxy = v; this.results.proxy = null; }, action: () => this.testProxy() },
      ],
      clearance: [
        { id: "cl_en", kind: "segment", label: "启用清障", desc: "请求被 Cloudflare 拦截时获取通行凭证后重试。", options: ON_OFF, get: () => pr.enabled, set: (v) => (pr.enabled = v) },
        { id: "cl_eg", kind: "segment", label: "出站方式", desc: "使用 WARP 部署时选择单代理 / WARP。", options: [["direct", "直连"], ["single_proxy", "单代理 / WARP"]], disabled: !pr.enabled, get: () => pr.egress_mode, set: (v) => (pr.egress_mode = v) },
        { id: "cl_px", kind: "test", res: "runtime", busyKey: "test-runtime", label: "清障代理地址", desc: "支持 http、https、socks5；带认证可写成 协议://账号:密码@主机:端口。", placeholder: "http://privoxy:8118", disabled: !pr.enabled || pr.egress_mode !== "single_proxy", btnDisabled: !pr.enabled, get: () => pr.proxy_url, set: (v) => (pr.proxy_url = v), action: () => this.testRuntimeProxy() },
        { id: "cl_rpx", kind: "input", label: "资源代理地址", desc: "下载图片等资源时使用的代理；不填写时使用清障代理。", disabled: !pr.enabled || pr.egress_mode !== "single_proxy", get: () => pr.resource_proxy_url, set: (v) => (pr.resource_proxy_url = v) },
        { id: "cl_md", kind: "segment", label: "凭证获取方式", desc: "手动填写 Cookie，或通过 FlareSolverr 自动获取。", options: [["none", "不启用"], ["manual", "手动 Cookie"], ["flaresolverr", "FlareSolverr"]], disabled: !pr.enabled, get: () => cl.mode, set: (v) => (cl.mode = v) },
        { id: "cl_fs", kind: "input", label: "FlareSolverr 地址", desc: "容器部署时通常为 http://flaresolverr:8191。", placeholder: "http://flaresolverr:8191", disabled: !pr.enabled || cl.mode !== "flaresolverr", get: () => cl.flaresolverr_url, set: (v) => (cl.flaresolverr_url = v) },
        { id: "cl_to", kind: "number", unit: "秒", label: "获取超时", desc: "单次获取通行凭证允许等待的最长时间。", disabled: !pr.enabled || cl.mode === "none", get: () => cl.timeout_sec, set: (v) => (cl.timeout_sec = toInt(v, 60)) },
        { id: "cl_ri", kind: "number", unit: "秒", label: "刷新间隔", desc: "通行凭证自动重新获取的间隔。", disabled: !pr.enabled || cl.mode === "none", get: () => cl.refresh_interval, set: (v) => (cl.refresh_interval = toInt(v, 1500)) },
        { id: "cl_ua", kind: "input", block: true, mono: true, label: "User-Agent", desc: "获取与使用通行凭证时携带的浏览器标识。", disabled: !pr.enabled || cl.mode === "none", get: () => cl.user_agent, set: (v) => (cl.user_agent = v) },
        { id: "cl_ck", kind: "textarea", block: true, mono: true, rows: 3, label: "手动 Cookie", desc: cl.has_cf_cookies || cl.has_cf_clearance ? "已保存过 Cookie，留空保存不会清除；保存后不再显示原值。" : "保存后不再显示原值。", placeholder: "foo=bar; cf_clearance=...", disabled: !pr.enabled || cl.mode !== "manual", get: () => cl.cf_cookies, set: (v) => (cl.cf_cookies = v) },
        { id: "cl_cf", kind: "input", mono: true, label: "单独 cf_clearance", desc: "只填写 cf_clearance 的值。", disabled: !pr.enabled || cl.mode !== "manual", get: () => cl.cf_clearance, set: (v) => (cl.cf_clearance = v) },
        { id: "cl_test", kind: "test", res: "clearance", busyKey: "test-clearance", label: "测试获取凭证", desc: "先保存当前设置，再对目标地址获取一次通行凭证。", disabled: !pr.enabled || cl.mode === "none", btnDisabled: !pr.enabled || cl.mode === "none", get: () => this.targetUrl, set: (v) => (this.targetUrl = v), action: () => this.testClearance() },
      ],
    };
    return map[this.tab] ?? [];
  },
  testProxy() {
    this.run("test-proxy", async () => {
      const { result: r } = await api("/api/proxy/test", { method: "POST", body: { url: this.config.proxy } });
      this.results.proxy = { ok: r.ok, text: r.ok ? `连接正常：HTTP ${r.status}，${r.latency_ms} ms` : `连接失败：${r.error}` };
    });
  },
  testStorage() {
    this.run("test-storage", async () => {
      await this.save("storage");
      const { result: r } = await api("/api/image-storage/test", { method: "POST", body: {} });
      this.results.storage = { ok: r.ok, text: r.ok ? `连接可用：HTTP ${r.status}` : `连接失败：${r.error ?? `HTTP ${r.status}`}` };
    });
  },
  syncStorage() {
    this.run("sync", async () => {
      await this.save("storage");
      const { result: r } = await api("/api/image-storage/sync", { method: "POST", body: {} });
      this.results.storage = { ok: !r.failed, text: `同步完成：上传 ${r.uploaded}，跳过 ${r.skipped}，失败 ${r.failed}` };
    });
  },
  testRuntimeProxy() {
    this.run("test-runtime", async () => {
      await this.save("clearance");
      const { result: r } = await api("/api/proxy/test", { method: "POST", body: { url: "" } });
      this.results.runtime = { ok: r.ok, text: r.ok ? `代理可用：HTTP ${r.status}，${r.latency_ms} ms，来源 ${r.proxy_source}` : `代理不可用：${r.error}（${r.latency_ms} ms）` };
    });
  },
  testClearance() {
    this.run("test-clearance", async () => {
      await this.save("clearance");
      try {
        const { result: r } = await api("/api/proxy/clearance/test", { method: "POST", body: { target_url: this.targetUrl } });
        this.results.clearance = { ok: r.ok, text: r.ok ? `获取成功：${r.cookie_count ?? 0} 个 Cookie${r.expires_at ? `，有效至 ${fmtTime(r.expires_at)}` : ""}` : `获取失败：${r.error ?? "未知原因"}` };
      } catch (e) { this.results.clearance = { ok: false, text: `获取失败：${e.message}` }; }
    });
  },
  testAIReview() {
    this.run("test-review", async () => {
      await this.save("review");
      const { result: r } = await api("/api/ai-review/test", { method: "POST", body: { prompt: this.reviewTestPrompt } });
      const d = r.decision === "allow" ? "ALLOW（放行）" : r.decision === "reject" ? "REJECT（拒绝）" : r.raw || "未知";
      this.results.review = { ok: r.ok, text: r.ok ? `测试通过：判定 ${d}，${r.latency_ms} ms` : `测试失败：${r.error}${r.raw ? `（返回：${r.raw}）` : ""}（${r.latency_ms} ms）` };
    });
  },
}));

/* ---------- 页面：docs ---------- */
const docs = [
  { title: "模型列表", method: "GET", path: "/v1/models", input: [["Authorization", "header", "Bearer <auth-key>。"]], output: [["data", "array", "模型列表，包含 id、object、created、owned_by，生图模型额外带 type 为 image。"]], example: (b, k) => `curl ${b}/v1/models \\\n  -H "Authorization: Bearer ${k}"` },
  { title: "聊天补全", method: "POST", path: "/v1/chat/completions", input: [["model", "string", "模型名，例如 gpt-6-mini；图片生成请使用 /v1/images/generations 或 /v1/images/edits。"], ["messages", "array", "OpenAI 兼容消息数组。"], ["stream", "boolean", "可选，是否流式返回。"]], output: [["id", "string", "响应 ID。"], ["choices", "array", "OpenAI 兼容 choices。"], ["usage", "object", "可选，token 使用信息。"]], example: (b, k) => `curl ${b}/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${k}" \\\n  -d '{"model":"gpt-6-mini","messages":[{"role":"user","content":"你好"}]}'` },
  { title: "Responses", method: "POST", path: "/v1/responses", input: [["model", "string", "模型名。"], ["input", "string | array | object", "用户输入，图片生成会从中解析提示词。"], ["tools", "array", "可选，支持 web_search 联网搜索与 image_generation 图片生成。"], ["stream", "boolean", "可选，是否流式返回。"]], output: [["id", "string", "响应 ID。"], ["output", "array", "Responses 兼容输出。"], ["status", "string", "响应状态。"]], example: (b, k) => `curl ${b}/v1/responses \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${k}" \\\n  -d '{"model":"gpt-6-mini","input":"搜索 ChatGPT 最新动态","tools":[{"type":"web_search"}]}'` },
  { title: "图片生成", method: "POST", path: "/v1/images/generations", input: [["prompt", "string", "图片生成提示词。"], ["model", "string", "可选，默认为生图模型。"], ["n", "number", "可选，生成数量，当前限制 1-4。"], ["size", "string", "可选，图片尺寸。"], ["quality", "string", "可选，默认 auto。"], ["response_format", "string", "可选，默认 b64_json。"]], output: [["data", "array", "图片结果列表。"], ["data[].b64_json", "string", "base64 图片内容。"], ["data[].url", "string", "部分配置下返回图片 URL。"]], example: (b, k) => `curl ${b}/v1/images/generations \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${k}" \\\n  -d '{"model":"gpt-image-2.6","prompt":"一张极简产品海报","n":1}'` },
  { title: "图片编辑", method: "POST", path: "/v1/images/edits", input: [["image", "file | file[] | URL", "参考图，支持 multipart 上传，也支持 JSON 图片链接。"], ["prompt", "string", "编辑提示词。"], ["model", "string", "可选，默认为生图模型。"], ["n", "number", "可选，生成数量，当前限制 1-4。"], ["size", "string", "可选，图片尺寸。"], ["quality", "string", "可选，默认 auto。"]], output: [["data", "array", "编辑后的图片结果列表。"], ["data[].b64_json", "string", "base64 图片内容。"], ["data[].url", "string", "部分配置下返回图片 URL。"]], example: (b, k) => `curl ${b}/v1/images/edits \\\n  -H "Authorization: Bearer ${k}" \\\n  -F "model=gpt-image-2.6" \\\n  -F "prompt=改成赛博朋克夜景" \\\n  -F "image=@./input.png"` },
  { title: "语音合成", method: "POST", path: "/v1/audio/speech", input: [["input", "string", "要合成的文本，必填。"], ["voice", "string", "可选，官网音色 juniper/maple/cove/breeze/orbit/glimmer/ember/fathom/vale，也兼容 alloy/ash/coral 等 OpenAI 音色名。"], ["response_format", "string", "可选，音频格式，默认 mp3。"], ["model", "string", "可选，仅回显用途。"]], output: [["binary", "audio", "音频二进制内容，Content-Type 形如 audio/mpeg。"], ["error", "object", "失败时返回 { detail: { error } }。"]], example: (b, k) => `curl ${b}/v1/audio/speech \\\n  -H "Authorization: Bearer ${k}" \\\n  -H "Content-Type: application/json" \\\n  -d '{"model":"gpt-tts","input":"你好，这是一段语音合成的测试。","voice":"alloy"}' \\\n  --output speech.mp3` },
  { title: "语音转写", method: "POST", path: "/v1/audio/transcriptions", input: [["file", "file", "音频文件，必填，multipart 上传。"], ["response_format", "string", "可选，传 text 时返回纯文本。"], ["model", "string", "可选，仅回显用途。"]], output: [["text", "string", "转写出的文本内容。"]], example: (b, k) => `curl ${b}/v1/audio/transcriptions \\\n  -H "Authorization: Bearer ${k}" \\\n  -F "file=@speech.mp3" \\\n  -F "model=gpt-transcribe"` },
  { title: "任务状态查询", method: "GET", path: "/api/tasks?type={type}&ids={taskId1,taskId2}", input: [["type", "string", "可选，逗号分隔任务类型：image_generation、image_edit。"], ["ids", "string", "可选，逗号分隔数据库任务 ID；不传则返回当前用户任务。"]], output: [["items", "array", "任务列表，每个任务的 results 是关系化产物列表。"], ["missing_ids", "string[]", "查询指定 ids 时，返回未找到的任务 ID。"], ["items[].results[].url", "string", "图片或文件下载地址。"]], example: (b, k) => `curl "${b}/api/tasks?type=image_generation&ids=<task_id>" \\\n  -H "Authorization: Bearer ${k}"` },
];

Alpine.data("docs", () => ({
  docs, base: location.origin, key: session.get()?.key ?? "", models: [],
  guides: [["overview", "接入说明"], ["authentication", "身份认证"], ["models", "可用模型"]], active: "overview",
  init() { api("/v1/models").then((r) => (this.models = r.data.map((m) => m.id))).catch((e) => toast(e.message)); },
  jump(id) { this.active = id; document.getElementById(id)?.scrollIntoView({ behavior: "smooth" }); },
}));

/* ---------- 路由与全局状态 ---------- */
const ADMIN = "admin";
const routes = {
  "/login": { page: "login", bare: true }, "/overview": { page: "overview", role: ADMIN }, "/chat": { page: "chat" },
  "/accounts": { page: "accounts", role: ADMIN }, "/keys": { page: "keys", role: ADMIN }, "/gallery": { page: "gallery", role: ADMIN },
  "/logs": { page: "logs", role: ADMIN }, "/settings": { page: "settings", role: ADMIN }, "/docs": { page: "docs", role: ADMIN },
};
const adminNav = [
  { group: "创作" }, { path: "/chat", label: "创作台", icon: "message-circle" },
  { group: "管理" }, { path: "/overview", label: "概览", icon: "layout-dashboard" }, { path: "/accounts", label: "号池", icon: "users-round" },
  { path: "/keys", label: "密钥", icon: "key-round" }, { path: "/gallery", label: "图库", icon: "images" }, { path: "/logs", label: "日志", icon: "scroll-text" }, { path: "/settings", label: "设置", icon: "settings-2" },
  { group: "文档" }, { path: "/docs", label: "API", icon: "book-open" },
];
const homeOf = (role) => role === ADMIN ? "/overview" : "/chat";

function parseChangelog(content) {
  return content.split(/^## /m).slice(1).map((block) => {
    const [title, ...lines] = block.split("\n"), [version, date = ""] = title.split(" - ");
    const items = lines.flatMap((l) => { const m = l.match(/^\+ \[(.+?)\] (.+)$/); return m ? [{ type: m[1], content: m[2] }] : []; });
    return { version, date, items };
  }).filter((r) => r.items.length);
}

Alpine.store("app", {
  session: session.get(), path: "", bare: true, navOpen: false,
  version: "", latest: "", releases: [], releasesOpen: false, checking: false,
  get admin() { return this.session?.role === ADMIN; },
  get nav() { return !this.bare && this.admin; },
  get navItems() { return adminNav; },
  get hasUpdate() {
    const [l, c] = [this.latest, this.version].map((v) => v.split(".").map(Number));
    const i = l.findIndex((v, idx) => v !== c[idx]);
    return Boolean(this.latest) && i >= 0 && l[i] > c[i];
  },
  async openReleases() {
    this.releasesOpen = true; this.checking = true;
    try {
      const base = "https://raw.githubusercontent.com/basketikun/chatgpt2api/main";
      const [ver, log] = await Promise.all([fetch(`${base}/VERSION`).then((r) => r.text()), fetch(`${base}/CHANGELOG.md`).then((r) => r.text())]);
      this.latest = ver.split("\n")[0];
      this.releases = parseChangelog(log);
    } catch (e) { toast(e.message); } finally { this.checking = false; }
  },
  logout() { session.clear(); this.session = null; navigate("/login"); },
});

const initialThemeMode = readThemeMode();
Alpine.store("theme", {
  mode: initialThemeMode,
  resolved: applyTheme(initialThemeMode),
  options: THEME_OPTIONS,
  set(mode) {
    if (!THEME_MODES.includes(mode)) return;
    this.mode = mode;
    try { localStorage.setItem(THEME_KEY, mode); } catch {}
    this.resolved = applyTheme(mode);
  },
  sync() { this.resolved = applyTheme(this.mode); },
});

colorSchemeQuery.addEventListener("change", () => {
  const store = Alpine.store("theme");
  if (store.mode === "system") store.sync();
});

addEventListener("storage", (event) => {
  if (event.key !== THEME_KEY) return;
  const store = Alpine.store("theme");
  store.mode = readThemeMode();
  store.sync();
});

Alpine.store("toast", { items: [] });
Alpine.store("confirm", { open: false, title: "", text: "", ok: "", danger: true, resolve: null, done(r) { this.open = false; this.resolve?.(r); } });
Alpine.store("lightbox", {
  open: false, images: [], index: 0, zoom: false, copied: false, _copyTimer: 0,
  get current() { return this.images[this.index] || null; },
  step(delta) {
    const next = this.index + delta;
    if (next < 0 || next >= this.images.length) return;
    this.index = next; this.zoom = false; this.copied = false;
    clearTimeout(this._copyTimer);
  },
  close() {
    this.open = false; this.zoom = false; this.copied = false;
    clearTimeout(this._copyTimer);
  },
  async copyPrompt() {
    const prompt = this.current?.prompt;
    if (!prompt) return;
    try {
      await writeClipboard(prompt);
      this.copied = true;
      clearTimeout(this._copyTimer);
      this._copyTimer = setTimeout(() => { this.copied = false; }, 1500);
    } catch (e) { toast(e.message); }
  },
});

Alpine.magic("time", () => fmtTime);
Alpine.magic("short", () => fmtShort);
Alpine.magic("num", () => fmtNumber);
Alpine.magic("bytes", () => fmtBytes);
Alpine.magic("duration", () => fmtDuration);
Alpine.magic("md", () => markdown);
Alpine.magic("copy", (el) => (t) => copyText(t, el));
Alpine.magic("go", () => navigate);

function navigate(target, replace = false) {
  const app = Alpine.store("app");
  app.releasesOpen = false;
  app.navOpen = false;
  Alpine.store("lightbox").close();
  const cfm = Alpine.store("confirm");
  if (cfm.open) cfm.done(false);
  app.session = session.get();
  let path = target;
  const route = routes[path];
  if (!app.session) path = "/login";
  else if (!route || path === "/login" || (route.role && route.role !== app.session.role)) path = homeOf(app.session.role);
  history[replace || path !== target ? "replaceState" : "pushState"](null, "", path);
  app.path = path;
  const { page, bare = false } = routes[path];
  app.bare = bare;
  const view = document.getElementById("view");
  view.innerHTML = document.getElementById(`page-${page}`).innerHTML;
  view.scrollTop = 0;
}

document.addEventListener("click", (e) => {
  const a = e.target.closest("a[href^='/']");
  if (!a || a.target || a.hasAttribute("download") || e.metaKey || e.ctrlKey) return;
  e.preventDefault();
  navigate(a.getAttribute("href"));
});
addEventListener("popstate", () => location.pathname !== Alpine.store("app").path && navigate(location.pathname, true));

window.Alpine = Alpine;
Alpine.start();
fetch("/version").then((r) => r.json()).then((d) => (Alpine.store("app").version = d.version)).catch(() => {});
navigate(location.pathname, true);
