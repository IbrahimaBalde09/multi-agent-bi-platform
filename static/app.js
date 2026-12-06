// Atelier BI — amélioration progressive du tableau de bord.
// Sans JavaScript, chaque formulaire fonctionne par POST classique. Ce module
// intercepte SQL, questions et pipeline pour les exécuter via l'API JSON et
// le flux SSE, sans recharger la page.

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const csrf = $('meta[name="csrf-token"]')?.content ?? "";
const nf = new Intl.NumberFormat("fr-FR");

const escapeHtml = (value) =>
  String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const alertHtml = (title, message, kind = "danger") =>
  `<div class="alert alert-${kind}" role="alert"><strong>${escapeHtml(title)}</strong><span>${escapeHtml(message)}</span></div>`;

const formatMs = (ms) =>
  ms == null ? "" : ms >= 1000 ? `${(ms / 1000).toFixed(1).replace(".", ",")}\u202fs` : `${Math.round(ms)}\u202fms`;

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
    body: JSON.stringify(body ?? {}),
  });
  let data = {};
  try { data = await response.json(); } catch { /* réponse vide */ }
  if (!response.ok) throw new Error(data.error || `Erreur ${response.status}`);
  return data;
}

/* ------------------------------------------------------------- thème */
const Theme = {
  init() {
    const stored = localStorage.getItem("theme");
    const prefersDark = matchMedia("(prefers-color-scheme: dark)").matches;
    this.apply(stored || (prefersDark ? "dark" : "light"));
    $("[data-theme-toggle]")?.addEventListener("click", () => this.toggle());
  },
  apply(theme) {
    document.documentElement.dataset.theme = theme;
    document.dispatchEvent(new CustomEvent("themechange"));
  },
  toggle() {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem("theme", next);
    this.apply(next);
  },
};

/* ------------------------------------------------------------ toasts */
const Toasts = {
  root: null,
  init() {
    this.root = $("[data-toasts]");
    $$(".toast", this.root).forEach((el) => this.dismissLater(el));
  },
  show(message, kind = "success") {
    const el = document.createElement("div");
    el.className = `toast toast-${kind}`;
    el.textContent = message;
    this.root.append(el);
    this.dismissLater(el);
  },
  dismissLater(el, delay = 6000) {
    setTimeout(() => {
      el.classList.add("is-leaving");
      setTimeout(() => el.remove(), 350);
    }, delay);
  },
};

/* --------------------------------------------- formulaires classiques */
function initForms() {
  document.addEventListener("submit", (event) => {
    const form = event.target;
    if (form.dataset.confirm && !confirm(form.dataset.confirm)) {
      event.preventDefault();
      return;
    }
    if (event.defaultPrevented) return;
    const button = event.submitter || $("button", form);
    if (button && form.method.toLowerCase() === "post" && !(form.getAttribute("action") ?? "").includes("/download/")) {
      setBusy(button, true);
    }
  });
  // Le téléchargement PDF ne recharge pas la page : on libère le bouton.
  $$('form[action*="/download/"] button').forEach((button) =>
    button.closest("form").addEventListener("submit", () => {
      setBusy(button, true);
      setTimeout(() => setBusy(button, false), 4000);
    }),
  );
}

function setBusy(button, busy) {
  if (!button) return;
  if (busy) {
    button.dataset.idleHtml ??= button.innerHTML;
    if (button.dataset.busyLabel) button.textContent = button.dataset.busyLabel;
    button.classList.add("is-busy");
    button.disabled = true;
  } else {
    if (button.dataset.idleHtml) button.innerHTML = button.dataset.idleHtml;
    button.classList.remove("is-busy");
    button.disabled = false;
  }
}

/* ------------------------------------------------------- navigation */
function initNavigation() {
  const rail = $("#rail");
  $("[data-rail-toggle]")?.addEventListener("click", () => rail.classList.toggle("is-open"));
  $$(".rail-links a").forEach((a) => a.addEventListener("click", () => rail.classList.remove("is-open")));

  const links = new Map($$(".rail-links a").map((a) => [a.hash.slice(1), a]));
  const observer = new IntersectionObserver(
    (entries) => {
      if (window.scrollY <= 40) return; // en haut de page : géré par atTop()
      entries.filter((e) => e.isIntersecting).forEach((entry) => {
        links.forEach((a) => a.classList.remove("is-current"));
        links.get(entry.target.id)?.classList.add("is-current");
      });
    },
    { rootMargin: "-30% 0px -60% 0px" },
  );
  links.forEach((_, id) => { const el = document.getElementById(id); if (el) observer.observe(el); });
  const atTop = () => {
    if (window.scrollY > 40) return;
    links.forEach((a) => a.classList.remove("is-current"));
    links.values().next().value?.classList.add("is-current");
  };
  window.addEventListener("scroll", atTop, { passive: true });
  atTop();
}

/* --------------------------------------------------------- dropzone */
function initDropzone() {
  const zone = $("[data-dropzone]");
  if (!zone) return;
  const input = $("input[type=file]", zone);
  const label = $("[data-dropzone-label]", zone);
  const hint = $("[data-dropzone-hint]", zone);

  const describe = () => {
    const file = input.files?.[0];
    zone.classList.toggle("has-file", Boolean(file));
    if (!file) return;
    label.textContent = file.name;
    hint.textContent = `${(file.size / 1024 / 1024).toFixed(2).replace(".", ",")} Mo, prêt à importer`;
  };
  input.addEventListener("change", describe);
  ["dragenter", "dragover"].forEach((type) =>
    zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((type) =>
    zone.addEventListener(type, (e) => { e.preventDefault(); zone.classList.remove("is-over"); }));
  zone.addEventListener("drop", (e) => {
    if (!e.dataTransfer?.files?.length) return;
    input.files = e.dataTransfer.files;
    describe();
  });
}

/* --------------------------------------------- markdown minimal, sûr */
function renderMarkdown(source) {
  const inline = (text) =>
    escapeHtml(text)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[\s(])_([^_]+)_(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
      .replace(/(^|[\s(])\*([^*]+)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>");

  const html = [];
  let list = null;
  let paragraph = [];
  const flushParagraph = () => {
    if (paragraph.length) html.push(`<p>${inline(paragraph.join(" "))}</p>`);
    paragraph = [];
  };
  const closeList = () => { if (list) { html.push(`</${list}>`); list = null; } };

  for (const raw of source.replace(/\r/g, "").split("\n")) {
    const line = raw.trimEnd();
    let match;
    if (!line.trim()) { flushParagraph(); closeList(); continue; }
    if ((match = line.match(/^(#{1,3})\s+(.*)$/))) {
      flushParagraph(); closeList();
      const level = match[1].length;
      html.push(`<h${level}>${inline(match[2])}</h${level}>`);
    } else if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
      flushParagraph(); closeList(); html.push("<hr>");
    } else if ((match = line.match(/^\s*[-*•]\s+(.*)$/))) {
      flushParagraph();
      if (list !== "ul") { closeList(); html.push("<ul>"); list = "ul"; }
      html.push(`<li>${inline(match[1])}</li>`);
    } else if ((match = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushParagraph();
      if (list !== "ol") { closeList(); html.push("<ol>"); list = "ol"; }
      html.push(`<li>${inline(match[1])}</li>`);
    } else {
      closeList();
      paragraph.push(line.trim());
    }
  }
  flushParagraph(); closeList();
  return html.join("");
}

function hydrateMarkdown(root = document) {
  $$("[data-markdown]", root).forEach((el) => {
    if (el.classList.contains("is-rendered")) return;
    el.innerHTML = renderMarkdown(el.textContent);
    el.classList.add("is-rendered");
  });
}

/* ----------------------------------------------------- SQL et tables */
const SQL_KEYWORDS = new Set(
  "SELECT FROM WHERE GROUP BY ORDER LIMIT AS AND OR NOT IN IS NULL JOIN LEFT RIGHT INNER ON WITH HAVING DISTINCT COUNT SUM AVG MIN MAX ROUND CASE WHEN THEN ELSE END DESC ASC STRFTIME CAST LIKE BETWEEN UNION ALL OFFSET".split(" "),
);
const SQL_TOKEN = /('(?:[^']|'')*')|("(?:[^"]|"")*")|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_]+\b)/g;

// Tokenise avant d'échapper : les identifiants entre guillemets (ex. "date")
// ne sont jamais pris pour des mots-clés.
function highlightSQL(sql) {
  let html = "";
  let last = 0;
  for (const match of sql.matchAll(SQL_TOKEN)) {
    const [token, string, identifier, number, word] = match;
    html += escapeHtml(sql.slice(last, match.index));
    if (string) html += `<span class="str">${escapeHtml(string)}</span>`;
    else if (identifier) html += escapeHtml(identifier);
    else if (number) html += `<span class="num">${number}</span>`;
    else if (SQL_KEYWORDS.has(word.toUpperCase())) html += `<span class="kw">${word.toUpperCase()}</span>`;
    else html += escapeHtml(word);
    last = match.index + token.length;
  }
  return html + escapeHtml(sql.slice(last));
}

function hydrateSql(root = document) {
  $$("pre.sql:not([data-hydrated])", root).forEach((pre) => {
    pre.replaceWith(sqlBlock(pre.textContent));
  });
}

function sqlBlock(sql) {
  const pre = document.createElement("pre");
  pre.className = "sql";
  pre.dataset.hydrated = "true";
  pre.innerHTML = highlightSQL(sql);
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "copy-btn";
  copy.setAttribute("aria-label", "Copier la requête");
  copy.innerHTML = '<svg class="icon"><use href="#i-copy"/></svg>';
  copy.addEventListener("click", async () => {
    await navigator.clipboard?.writeText(sql);
    Toasts.show("Requête copiée.");
  });
  pre.append(copy);
  return pre;
}

function resultTable({ columns, rows, row_count, truncated }) {
  const wrap = document.createElement("div");
  if (!rows?.length) {
    wrap.innerHTML = '<p class="muted">Aucune ligne.</p>';
    return wrap;
  }
  const head = columns.map((c) => `<th scope="col">${escapeHtml(c)}</th>`).join("");
  const body = rows
    .map((row) => `<tr>${row.map((v) => `<td>${v === null ? '<span class="null">null</span>' : escapeHtml(typeof v === "number" ? nf.format(v) : v)}</td>`).join("")}</tr>`)
    .join("");
  wrap.innerHTML = `<div class="table-scroll"><table class="grid-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>
    <p class="table-foot">${nf.format(row_count)} ligne${row_count > 1 ? "s" : ""}${truncated ? ", résultat tronqué" : ""}</p>`;
  return wrap;
}

function initSql() {
  const panel = $("[data-sql]");
  if (!panel) return;
  const form = $("[data-sql-form]", panel);
  const textarea = $("textarea", form);
  const output = $("[data-sql-result]", panel);
  const button = $("button:not([type=button])", form);

  $$("[data-insert]", panel).forEach((chip) =>
    chip.addEventListener("click", () => {
      const text = chip.dataset.insert;
      const { selectionStart: s, selectionEnd: e, value } = textarea;
      textarea.value = value.slice(0, s) + text + value.slice(e);
      textarea.focus();
      textarea.selectionStart = textarea.selectionEnd = s + text.length;
    }));

  textarea.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); form.requestSubmit(); }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const query = textarea.value.trim();
    if (!query) return textarea.focus();
    setBusy(button, true);
    try {
      const data = await postJSON("/api/sql", { query });
      output.replaceChildren();
      const meta = document.createElement("div");
      meta.className = "sql-meta";
      meta.innerHTML = `<span>${nf.format(data.row_count)} ligne${data.row_count > 1 ? "s" : ""}</span><span>exécutée en ${formatMs(data.elapsed_ms)}</span>`;
      output.append(meta, resultTable(data));
    } catch (error) {
      output.innerHTML = alertHtml("Requête refusée", error.message);
    } finally {
      setBusy(button, false);
    }
  });
}

/* --------------------------------------------- questions en français */
function initAsk() {
  const panel = $("[data-ask]");
  if (!panel) return;
  const form = $("[data-ask-form]", panel);
  const textarea = $("textarea", form);
  const thread = $("[data-thread]", panel);
  const button = $("button", form);

  const append = (el) => { thread.append(el); thread.scrollTop = thread.scrollHeight; return el; };
  const bubble = (cls, text) => {
    const el = document.createElement("div");
    el.className = `msg ${cls}`;
    if (text) el.textContent = text;
    return el;
  };

  $$("[data-suggest]", panel).forEach((chip) =>
    chip.addEventListener("click", () => { textarea.value = chip.textContent.trim(); form.requestSubmit(); }));

  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const question = textarea.value.trim();
    if (!question) return textarea.focus();
    $("[data-thread-empty]", thread)?.remove();
    append(bubble("msg-user", question));
    const pending = append(bubble("msg-agent msg-pending", "Traduction en SQL et exécution"));
    textarea.value = "";
    setBusy(button, true);
    try {
      const data = await postJSON("/api/ask", { question });
      pending.className = "msg msg-agent";
      pending.replaceChildren();
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      meta.innerHTML = `<span>Modèle : ${formatMs(data.timings.llm_ms)}</span><span>SQL : ${formatMs(data.timings.sql_ms)}</span><span>Mémoire : ${data.history_size} échange${data.history_size > 1 ? "s" : ""}</span>`;
      pending.append(sqlBlock(data.sql), resultTable(data), meta);
    } catch (error) {
      pending.className = "msg msg-agent";
      pending.innerHTML = `<p class="msg-error"><strong>La question n'a pas abouti</strong>${escapeHtml(error.message)}</p>`;
      textarea.value = question;
    } finally {
      setBusy(button, false);
      thread.scrollTop = thread.scrollHeight;
    }
  });

  $("[data-ask-reset]", panel)?.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await postJSON("/api/ask/reset");
      thread.replaceChildren();
      Toasts.show("Mémoire de l'assistant effacée.");
    } catch (error) {
      Toasts.show(error.message, "danger");
    } finally {
      setBusy(event.submitter, false);
    }
  });
}

/* ------------------------------------------- pipeline en temps réel */
const AGENT_LABELS = {
  kpi_agent: "KPI", anomaly_agent: "Anomalies", forecast_agent: "Prévision",
  kpi_analyst_agent: "Analyste KPI", report_agent: "Rapport",
};

function initPipeline() {
  const section = $("[data-pipeline]");
  const form = $("[data-pipeline-form]", section ?? document);
  if (!section || !form || section.dataset.enabled !== "true") return;

  const svg = $("[data-schematic]", section);
  const log = $("[data-run-log]", section);
  const stats = $("[data-run-stats]", section);
  const output = $("[data-run-output]", section);
  const button = $("[data-pipeline-run]", form);
  let source = null;

  const node = (id) => $(`[data-agent="${id}"]`, svg);
  const incoming = (id) => $$(`[data-edge$="-${id}"]`, svg);
  const outgoing = (id) => $$(`[data-edge^="${id}-"]`, svg);

  function reset() {
    $$(".node", svg).forEach((n) => { n.classList.remove("is-running", "is-done", "is-warn"); $("[data-time]", n).textContent = ""; });
    $$(".wires path", svg).forEach((p) => p.classList.remove("is-live", "is-done"));
    svg.classList.remove("is-complete");
    log.replaceChildren();
    output.hidden = true;
  }

  let t0 = 0;
  let startupMs = null;
  let ticker = null;
  function write(kind, text) {
    const li = document.createElement("li");
    const seconds = ((performance.now() - t0) / 1000).toFixed(2).replace(".", ",");
    li.innerHTML = `<time>+${seconds}\u202fs</time><span class="ev-${kind}">${escapeHtml(text)}</span>`;
    log.append(li);
    log.scrollTop = log.scrollHeight;
  }

  function finish() {
    clearInterval(ticker);
    source?.close();
    source = null;
    setBusy(button, false);
    svg.classList.remove("is-running");
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (source) return;
    reset();
    setBusy(button, true);
    svg.classList.add("is-running");
    t0 = performance.now();
    stats.innerHTML = '<strong data-elapsed>0,0 s</strong><span>Démarrage du serveur MCP…</span>';
    ticker = setInterval(() => {
      const el = $("[data-elapsed]", stats);
      if (el) el.textContent = `${((performance.now() - t0) / 1000).toFixed(1).replace(".", ",")} s`;
    }, 100);

    source = new EventSource(section.dataset.streamUrl);

    source.addEventListener("session", (e) => {
      const data = JSON.parse(e.data);
      startupMs = data.startup_ms;
      write("done", `session MCP ouverte (${formatMs(data.startup_ms)})`);
      $("span", stats).textContent = "Agents en cours d'exécution";
      outgoing("start").forEach((p) => p.classList.add("is-done"));
    });

    source.addEventListener("start", (e) => {
      const { agent } = JSON.parse(e.data);
      node(agent)?.classList.add("is-running");
      incoming(agent).forEach((p) => { p.classList.remove("is-done"); p.classList.add("is-live"); });
      write("start", `${AGENT_LABELS[agent] ?? agent} démarre`);
    });

    source.addEventListener("done", (e) => {
      const { agent, duration_ms: ms, errors } = JSON.parse(e.data);
      const el = node(agent);
      if (el) {
        el.classList.remove("is-running");
        el.classList.add(errors?.length ? "is-warn" : "is-done");
        $("[data-time]", el).textContent = formatMs(ms);
      }
      incoming(agent).forEach((p) => { p.classList.remove("is-live"); p.classList.add("is-done"); });
      write(errors?.length ? "warn" : "done", `${AGENT_LABELS[agent] ?? agent} terminé en ${formatMs(ms)}`);
      errors?.forEach((message) => write("warn", message.replace(/^\[[^\]]+\]\s*/, "")));
    });

    source.addEventListener("complete", (e) => {
      const { total_ms, mcp_calls, result } = JSON.parse(e.data);
      outgoing("report_agent").forEach((p) => p.classList.add("is-done"));
      svg.classList.add("is-complete");
      const t = result.timings ?? {};
      const branches = ["kpi_agent", "anomaly_agent", "forecast_agent"].map((a) => t[a] ?? 0);
      const branchWork = branches.reduce((a, b) => a + b, 0);
      const branchWall = Math.max(...branches);
      const warnings = result.errors?.length ?? 0;
      stats.innerHTML = `<strong>${formatMs(total_ms)}</strong>
        <span>Session MCP ouverte en ${formatMs(startupMs)}, ${mcp_calls} appels</span>
        <span>Branches parallèles : ${formatMs(branchWork)} de travail en ${formatMs(branchWall)}</span>
        <span>${warnings ? `${warnings} avertissement${warnings > 1 ? "s" : ""}` : "Aucun avertissement"}</span>`;
      write("done", "rapport assemblé");
      const article = $("article", output);
      article.classList.remove("is-rendered");
      article.textContent = result.final_report ?? "";
      hydrateMarkdown(output);
      output.hidden = false;
      finish();
      Toasts.show(warnings ? "Pipeline terminé avec des avertissements." : "Pipeline terminé.", warnings ? "warning" : "success");
    });

    source.addEventListener("error", (e) => {
      // Événement « error » applicatif (avec données) ou coupure réseau.
      let message = "Connexion au flux interrompue.";
      if (e.data) { try { message = JSON.parse(e.data).message; } catch { /* brut */ } }
      write("warn", message);
      stats.innerHTML = `<strong>Échec</strong>${alertHtml("Le pipeline s'est interrompu", message)}`;
      $$(".node.is-running", svg).forEach((n) => { n.classList.remove("is-running"); n.classList.add("is-warn"); });
      finish();
    });
  });
}

/* ------------------------------------------------- agent autonome */
const CREW_LABELS = {
  planner: "Superviseur", analyste_kpi: "Analyste KPI", auditeur_qualite: "Auditeur qualité",
  previsionniste: "Prévisionniste", synthesizer: "Rédacteur", critic: "Critique",
};
const SPECIALIST_IDS = ["analyste_kpi", "auditeur_qualite", "previsionniste"];

function initAgent() {
  const panel = $("[data-autonomous]");
  if (!panel) return;
  const form = $("[data-agent-form]", panel);
  const textarea = $("textarea", form);
  const button = $("[data-agent-run]", form);
  const thread = $("[data-agent-thread]", panel);
  const crew = (id) => $(`[data-crew-member="${id}"]`, panel);
  let source = null;

  const setCrew = (id, state, note) => {
    const el = crew(id);
    if (!el) return;
    el.classList.remove("is-running", "is-done", "is-warn", "is-idle");
    if (state) el.classList.add(`is-${state}`);
    if (note != null) $("[data-crew-note]", el).textContent = note;
  };
  const resetCrew = () => $$("[data-crew-member]", panel).forEach((el) => {
    el.classList.remove("is-running", "is-done", "is-warn", "is-idle");
  });

  const scroll = () => { thread.scrollTop = thread.scrollHeight; };

  function answerCard(result, totals) {
    const card = document.createElement("div");
    card.className = "answer";
    const g = result.grounding ?? {};
    const suspicious = (g.ungrounded?.length ?? 0) + (g.misattributed?.length ?? 0);
    const badges = [
      suspicious ? `<span class="badge badge-warn">${suspicious} valeur(s) à vérifier</span>`
        : `<span class="badge badge-ok">Chiffres ancrés ${g.grounded ?? 0}/${g.checked ?? 0}</span>`,
      result.revisions ? `<span class="badge">${result.revisions} révision(s) après critique</span>` : "",
      totals ? `<span class="badge">${totals.tool_calls} appel(s) d'outils</span><span class="badge">${formatMs(totals.total_ms)}</span>` : "",
      `<span class="badge">Mémoire : ${result.turns ?? 1} tour(s)</span>`,
    ].join("");
    card.innerHTML = `<div class="badges">${badges}</div><article class="prose" data-markdown></article>`;
    $("article", card).textContent = result.final_answer ?? "";
    hydrateMarkdown(card);
    return card;
  }

  function userBubble(text) {
    const el = document.createElement("div");
    el.className = "msg msg-user";
    el.textContent = text;
    return el;
  }

  // Tours précédents (mémoire serveur).
  fetch("/api/agent/history").then((r) => r.json()).then(({ history }) => {
    if (!history?.length) return;
    $("[data-agent-empty]", thread)?.remove();
    history.forEach((turn) => {
      const wrap = document.createElement("div");
      wrap.className = "turn";
      wrap.append(userBubble(turn.goal), answerCard({ final_answer: turn.answer, grounding: {}, turns: history.length }));
      thread.append(wrap);
    });
    $$(".answer .badge-ok", thread).forEach((b) => b.remove());
    scroll();
  }).catch(() => { /* historique facultatif */ });

  $$("[data-agent-suggest]", panel).forEach((chip) =>
    chip.addEventListener("click", () => { textarea.value = chip.textContent.trim(); form.requestSubmit(); }));
  textarea.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });

  $("[data-agent-reset]", panel)?.addEventListener("click", async () => {
    try {
      await postJSON("/api/agent/reset");
      thread.replaceChildren();
      resetCrew();
      Toasts.show("Mémoire de l'agent effacée.");
    } catch (error) {
      Toasts.show(error.message, "danger");
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (source) return;
    const goal = textarea.value.trim();
    if (!goal) return textarea.focus();

    $("[data-agent-empty]", thread)?.remove();
    const turn = document.createElement("div");
    turn.className = "turn";
    const trace = document.createElement("ol");
    trace.className = "trace";
    trace.setAttribute("aria-label", "Trace de raisonnement");
    const pending = document.createElement("div");
    pending.className = "msg msg-agent msg-pending";
    pending.textContent = "Le superviseur prépare un plan";
    turn.append(userBubble(goal), trace, pending);
    thread.append(turn);
    scroll();

    resetCrew();
    setBusy(button, true);
    textarea.value = "";
    const t0 = performance.now();

    const log = (who, kind, html) => {
      const li = document.createElement("li");
      li.className = `k-${kind}`;
      const s = ((performance.now() - t0) / 1000).toFixed(1).replace(".", ",");
      li.innerHTML = `<time>+${s} s</time><span class="who">${escapeHtml(CREW_LABELS[who] ?? who ?? "")}</span><span class="what">${html}</span>`;
      trace.append(li);
      trace.scrollTop = trace.scrollHeight;
    };
    const finish = () => {
      source?.close();
      source = null;
      setBusy(button, false);
    };
    const fail = (message) => {
      pending.className = "msg msg-agent";
      pending.innerHTML = `<p class="msg-error"><strong>L'agent n'a pas abouti</strong>${escapeHtml(message)}</p>`;
      $$(".crew-member.is-running", panel).forEach((el) => setCrew(el.dataset.crewMember, "warn"));
      textarea.value = goal;
      finish();
    };

    let runId;
    try {
      ({ run_id: runId } = await postJSON("/api/agent/goal", { goal }));
    } catch (error) {
      return fail(error.message);
    }

    source = new EventSource(`/api/agent/stream?run=${encodeURIComponent(runId)}`);
    const on = (type, handler) => source.addEventListener(type, (e) => handler(JSON.parse(e.data)));

    on("session", (d) => {
      log("planner", "ok", `Session MCP ouverte en ${formatMs(d.startup_ms)} — ${d.tools.length} outils découverts : ${d.tools.map((t) => `<code>${escapeHtml(t)}</code>`).join(", ")}`);
      if (!d.llm) log("planner", "warn", "Modèle de langage indisponible : routage par mots-clés et outils par défaut.");
    });
    on("agent_start", (d) => {
      setCrew(d.agent, "running");
      if (d.agent === "synthesizer") pending.textContent = d.revision ? "Révision de la synthèse après critique" : "Rédaction de la synthèse";
      if (d.agent === "critic") pending.textContent = "Vérification de l'ancrage des chiffres";
    });
    on("plan", (d) => {
      setCrew("planner", "done", `${d.steps.length} agent(s) mobilisé(s)`);
      const chosen = new Set(d.steps.map((s) => s.agent));
      SPECIALIST_IDS.forEach((id) => { if (!chosen.has(id)) setCrew(id, "idle", "Non mobilisé"); });
      log("planner", "ok", `Plan : ${escapeHtml(d.rationale || "")}`);
      d.steps.forEach((s) => log(s.agent, "plan", `Mission : ${escapeHtml(s.task)}`));
      pending.textContent = "Les spécialistes travaillent";
    });
    on("thought", (d) => log(d.agent, "thought", escapeHtml(d.text)));
    on("tool_call", (d) => {
      const args = Object.keys(d.arguments || {}).length ? ` <code>${escapeHtml(JSON.stringify(d.arguments))}</code>` : "";
      log(d.agent, "tool", `→ <code>${escapeHtml(d.tool)}</code>${args}`);
    });
    on("tool_result", (d) => log(d.agent, d.ok ? "ok" : "warn", `← <code>${escapeHtml(d.tool)}</code> ${d.ok ? "OK" : "échec"} en ${formatMs(d.duration_ms)}`));
    on("self_check", (d) => log(d.agent, "check", `Auto-vérification : conclusion sans ${escapeHtml(d.tool || "l'outil requis")}, l'agent est relancé.`));
    on("enforced_tool", (d) => log(d.agent, "check", `Appel imposé : ${escapeHtml(d.tool)} (l'agent ne l'a pas fait lui-même).`));
    on("fallback", (d) => log(d.agent, "warn", `Mode dégradé : ${escapeHtml(d.reason)}`));
    on("agent_done", (d) => {
      setCrew(d.agent, d.used_llm ? "done" : "warn", `${d.steps} étape(s) · ${formatMs(d.duration_ms)}`);
      log(d.agent, "ok", `Terminé (${d.steps} étape(s)${d.used_llm ? "" : ", sans LLM"})`);
    });
    on("draft", () => setCrew("synthesizer", "done"));
    on("critique", (d) => {
      const g = d.grounding;
      log("critic", d.approved ? "ok" : "check",
        `${d.approved ? "Approuvé" : "Rejeté"} — chiffres ancrés ${g.grounded}/${g.checked}` +
        (d.issues.length ? ` : ${escapeHtml(d.issues.join(" ; "))}` : "") + (d.will_revise ? " → révision demandée" : ""));
      setCrew("critic", d.approved ? "done" : d.will_revise ? "running" : "warn");
    });
    on("complete", (d) => {
      pending.replaceWith(answerCard(d.result, d));
      log("critic", "ok", `Réponse publiée en ${formatMs(d.total_ms)}`);
      finish();
      scroll();
    });
    source.addEventListener("error", (e) => {
      let message = "Connexion au flux interrompue.";
      if (e.data) { try { message = JSON.parse(e.data).message; } catch { /* brut */ } }
      fail(message);
    });
  });
}

/* ----------------------------------------------------- graphiques */
function initCharts() {
  const dataEl = $("#chart-data");
  if (!dataEl || !window.Chart) return;
  const specs = JSON.parse(dataEl.textContent);
  const charts = [];

  const palette = () => {
    const css = getComputedStyle(document.documentElement);
    const v = (name) => css.getPropertyValue(name).trim();
    return { ink: v("--ink-2"), line: v("--line"), series: [v("--cobalt"), v("--teal"), v("--amber"), v("--red"), v("--ink-3"), v("--line-strong")] };
  };

  const build = () => {
    charts.splice(0).forEach((c) => c.destroy());
    const p = palette();
    Chart.defaults.color = p.ink;
    Chart.defaults.borderColor = p.line;
    Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    specs.forEach((spec, index) => {
      const canvas = $(`[data-chart-index="${index}"]`);
      if (!canvas) return;
      const round = spec.type === "doughnut" || spec.type === "pie";
      const horizontal = spec.id === "chart_category";
      const datasets = (spec.datasets ?? []).map((ds, i) => {
        const color = p.series[i % p.series.length];
        if (round) return { ...ds, backgroundColor: spec.labels.map((_, j) => p.series[j % p.series.length]), borderWidth: 0 };
        return {
          ...ds,
          backgroundColor: spec.type === "line" ? `${color}22` : color,
          borderColor: color, borderWidth: 2, borderRadius: spec.type === "bar" ? 4 : 0,
          tension: 0.15, fill: spec.type === "line", pointRadius: 0, pointHoverRadius: 4,
        };
      });
      charts.push(new Chart(canvas, {
        type: spec.type ?? "bar",
        data: { labels: spec.labels ?? [], datasets },
        options: {
          responsive: true, maintainAspectRatio: false,
          indexAxis: horizontal ? "y" : "x",
          interaction: { mode: "index", intersect: false },
          plugins: { legend: { display: round || datasets.length > 1, position: "right" } },
          scales: round ? {} : (() => {
            // Courbe : marge de 25 % pour ne pas transformer ±5 % en montagnes russes.
            const valueAxis = {
              grid: { color: p.line }, border: { display: false }, grace: spec.type === "line" ? "25%" : 0,
              ticks: { callback: (v) => nf.format(v) },
            };
            const labelAxis = { grid: { display: false }, ticks: { autoSkip: true, maxRotation: 0, font: { size: 11 } } };
            return horizontal ? { x: valueAxis, y: labelAxis } : { x: labelAxis, y: valueAxis };
          })(),
        },
      }));
    });
  };
  build();
  document.addEventListener("themechange", build);
}

/* --------------------------------------------- statut du modèle */
function initLlmStatus() {
  const badge = $("[data-llm-status]");
  if (!badge) return;
  const refresh = async () => {
    try {
      const { llm_status: status } = await (await fetch("/api/health")).json();
      badge.classList.toggle("is-up", status.ready);
      badge.classList.toggle("is-down", !status.ready);
      badge.title = status.detail;
      $$(".llm-note").forEach((note) => { note.hidden = status.ready; });
    } catch { /* hors ligne : on garde l'état affiché */ }
  };
  setInterval(refresh, 20000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
}

/* ------------------------------------------------- palette (Ctrl K) */
function initPalette() {
  const dialog = $("[data-palette]");
  const input = $("[data-palette-input]", dialog);
  const list = $("[data-palette-list]", dialog);

  const sections = $$(".rail-links a").map((a) => ({ label: a.textContent.trim(), hint: "Section", run: () => location.assign(a.hash) }));
  const actions = [
    { label: "Lancer les agents", hint: "Pipeline", run: () => $("[data-pipeline-form]")?.requestSubmit(), when: () => $("[data-pipeline-form]") },
    { label: "Écrire une requête SQL", hint: "Éditeur", run: () => { location.assign("#sql"); $("#sql_query")?.focus(); }, when: () => $("#sql_query") },
    { label: "Poser une question", hint: "Assistant", run: () => { location.assign("#ask"); $("#nl_question")?.focus(); }, when: () => $("#nl_question") },
    { label: "Changer de thème", hint: "Affichage", run: () => Theme.toggle() },
    { label: "Importer un fichier", hint: "Données", run: () => $("#dataset_file")?.click(), when: () => $("#dataset_file") },
  ].filter((a) => !a.when || a.when());
  const items = [...actions, ...sections];
  let filtered = items;
  let index = 0;

  const render = () => {
    list.innerHTML = filtered
      .map((item, i) => `<li role="option" aria-selected="${i === index}" data-index="${i}"><span>${escapeHtml(item.label)}</span><span>${item.hint}</span></li>`)
      .join("") || '<li aria-disabled="true"><span class="muted">Aucun résultat</span></li>';
  };
  const open = () => { input.value = ""; filtered = items; index = 0; render(); dialog.showModal(); input.focus(); };
  const choose = (i) => { const item = filtered[i]; dialog.close(); item?.run(); };

  $("[data-palette-open]")?.addEventListener("click", open);
  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); dialog.open ? dialog.close() : open(); }
  });
  input.addEventListener("input", () => {
    const q = input.value.toLowerCase().normalize("NFD").replace(/\p{Diacritic}/gu, "");
    filtered = items.filter((it) => it.label.toLowerCase().normalize("NFD").replace(/\p{Diacritic}/gu, "").includes(q));
    index = 0;
    render();
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); index = Math.min(index + 1, filtered.length - 1); render(); }
    if (e.key === "ArrowUp") { e.preventDefault(); index = Math.max(index - 1, 0); render(); }
    if (e.key === "Enter") { e.preventDefault(); choose(index); }
  });
  list.addEventListener("click", (e) => { const li = e.target.closest("[data-index]"); if (li) choose(Number(li.dataset.index)); });
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
}

/* ------------------------------------------------------------ onglets */
function initTabs() {
  $$("[data-tabs]").forEach((container) => {
    const own = (selector) => $$(selector, container).filter((el) => el.closest("[data-tabs]") === container);
    const tabs = own("[data-tab]");
    const panels = own("[data-tab-panel]");
    if (!tabs.length) return;
    const select = (key) => {
      tabs.forEach((tab) => tab.setAttribute("aria-selected", String(tab.dataset.tab === key)));
      panels.forEach((panel) => { panel.hidden = panel.dataset.tabPanel !== key; });
    };
    tabs.forEach((tab) => tab.addEventListener("click", () => select(tab.dataset.tab)));
    // Par défaut : la dernière version (après nettoyage), sinon le premier onglet.
    const preferred = tabs.find((t) => t.dataset.tab === "clean") ?? tabs[0];
    select(preferred.dataset.tab);
  });
}

/* ------------------------------------------------------------- boot */
document.documentElement.classList.add("js");
Theme.init();
document.addEventListener("DOMContentLoaded", () => {
  Toasts.init();
  initForms();
  initNavigation();
  initDropzone();
  initTabs();
  hydrateMarkdown();
  hydrateSql();
  initSql();
  initAsk();
  initPipeline();
  initAgent();
  initPalette();
  initLlmStatus();
  if (window.Chart) initCharts();
  else window.addEventListener("load", initCharts, { once: true });
});
