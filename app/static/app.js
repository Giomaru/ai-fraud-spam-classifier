// Interfaz web de Centinela: consume los endpoints /demo de la API.
const $ = (sel) => document.querySelector(sel);

const LABELS = {
  fraude: { name: "Fraude", text: "Este mensaje tiene señales claras de estafa. No respondas, no abras enlaces y no compartas datos." },
  spam: { name: "Spam", text: "Publicidad no solicitada. No parece peligrosa, pero tampoco la pediste." },
  legitimo: { name: "Legítimo", text: "No encontramos señales de fraude ni publicidad. Parece un mensaje normal." },
};
const ENGINES = { ml: "Modelo ML", llm: "Claude (LLM)", "ml-fallback": "ML · respaldo" };
const CIRC = 2 * Math.PI * 50;

const form = $("#form");
const textarea = $("#text");
const submit = $("#submit");

textarea.addEventListener("input", () => { $("#counter").textContent = `${textarea.value.length} / 2000`; });
textarea.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) form.requestSubmit(); });

$("#chips").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-text]");
  if (!btn) return;
  textarea.value = btn.dataset.text;
  textarea.dispatchEvent(new Event("input"));
  form.requestSubmit();
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = textarea.value.trim();
  if (!text) return textarea.focus();
  submit.disabled = true;
  submit.classList.add("loading");
  try {
    const res = await fetch("/demo/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error(`Error ${res.status}`);
    showResult(await res.json());
    refresh();
  } catch (err) {
    showError(err);
  } finally {
    submit.disabled = false;
    submit.classList.remove("loading");
  }
});

function showResult(r) {
  const card = $("#result");
  card.className = `card result is-${r.label}`;
  $("#empty").hidden = true;
  const verdict = $("#verdict");
  verdict.hidden = false;
  verdict.style.animation = "none"; void verdict.offsetWidth; verdict.style.animation = "";

  $("#v-label").textContent = LABELS[r.label].name;
  $("#v-text").textContent = LABELS[r.label].text;
  const pct = Math.round(r.confidence * 100);
  $("#v-conf").textContent = `${pct}%`;
  $("#gauge").setAttribute("aria-label", `Confianza ${pct}%`);
  const arc = $("#gauge-arc");
  arc.style.strokeDashoffset = CIRC;
  requestAnimationFrame(() => { arc.style.strokeDashoffset = CIRC * (1 - r.confidence); });
  $("#v-engine").textContent = ENGINES[r.engine] || r.engine;
  $("#v-latency").textContent = `${r.latency_ms} ms`;

  if (window.innerWidth < 900) card.scrollIntoView({ behavior: "smooth", block: "start" });

  const list = $("#v-reasons");
  list.replaceChildren();
  const reasons = r.reasons.length ? r.reasons : ["Sin señales de riesgo en el texto"];
  for (const reason of reasons) {
    const li = document.createElement("li");
    li.textContent = reason;
    if (!r.reasons.length) li.className = "none";
    list.append(li);
  }
}

function showError(err) {
  const card = $("#result");
  card.className = "card result";
  $("#verdict").hidden = true;
  const empty = $("#empty");
  empty.hidden = false;
  empty.querySelector("h2").textContent = "No se pudo analizar";
  empty.querySelector("p").textContent = `Inténtalo de nuevo en unos segundos. (${err.message})`;
}

async function refresh() {
  try {
    const [stats, history] = await Promise.all([
      fetch("/demo/stats").then((r) => r.json()),
      fetch("/demo/classifications?limit=6").then((r) => r.json()),
    ]);
    renderStats(stats);
    renderHistory(history);
  } catch { /* la demo sigue funcionando sin métricas */ }
}

function renderStats(s) {
  $("#kpi-total").textContent = s.total.toLocaleString("es-PE");
  $("#kpi-latency").textContent = `${s.avg_latency_ms} ms`;
  $("#donut-total").textContent = s.total;
  const get = (k) => s.by_label[k] || 0;
  for (const b of document.querySelectorAll("#legend b")) b.textContent = get(b.dataset.k);
  const donut = $("#donut");
  if (!s.total) return donut.classList.add("empty-donut");
  donut.classList.remove("empty-donut");
  donut.style.setProperty("--f", (get("fraude") / s.total) * 100);
  donut.style.setProperty("--s", (get("spam") / s.total) * 100);
}

function renderHistory(items) {
  const ul = $("#history");
  ul.replaceChildren();
  if (!items.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "Aún no hay mensajes analizados.";
    return ul.append(li);
  }
  for (const it of items) {
    const li = document.createElement("li");
    const pill = document.createElement("span");
    pill.className = `pill ${it.label}`;
    pill.textContent = LABELS[it.label].name;
    const msg = document.createElement("span");
    msg.className = "msg";
    msg.textContent = it.text;
    msg.title = it.text;
    const conf = document.createElement("span");
    conf.className = "conf";
    conf.textContent = `${Math.round(it.confidence * 100)}%`;
    li.append(pill, msg, conf);
    ul.append(li);
  }
}

fetch("/health").then((r) => r.json()).then((h) => {
  $("#kpi-engine").textContent = h.llm_enabled ? "ML + Claude" : "ML";
}).catch(() => {});
refresh();

// Enlaces compartibles: /?q=texto analiza el mensaje al abrir la página.
const shared = new URLSearchParams(location.search).get("q");
if (shared) {
  textarea.value = shared.slice(0, 2000);
  textarea.dispatchEvent(new Event("input"));
  form.requestSubmit();
}
