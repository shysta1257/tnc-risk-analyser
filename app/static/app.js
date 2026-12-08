const $ = (id) => document.getElementById(id);

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function highlight(text, flags) {
  // Wrap each flagged sentence (first occurrence) in a <mark> linked to its card.
  let html = escapeHtml(text);
  flags.forEach((f, i) => {
    const s = escapeHtml(f.sentence);
    const types = f.types.map((t) => t.type).join(", ");
    html = html.replace(s, `<mark data-i="${i}" title="${escapeHtml(types)}">${s}</mark>`);
  });
  return html;
}

function render(r) {
  $("result").hidden = false;
  $("score-num").textContent = r.risk_score;
  $("gauge").className = r.risk_level.toLowerCase();
  $("level").textContent = `${r.risk_level} risk`;
  $("summary").textContent = `${r.flags.length} of ${r.sentences} sentences flagged.`;
  $("types").innerHTML = r.types_found.map((t) => `<li>${escapeHtml(t)}</li>`).join("");

  $("flags").innerHTML = r.flags.length ? r.flags.map((f, i) => `
    <article id="flag-${i}">
      <blockquote>${escapeHtml(f.sentence)}</blockquote>
      ${f.types.map((t) => `
        <div class="type">
          <strong>${escapeHtml(t.type)}</strong> <span class="conf">${Math.round(t.confidence * 100)}% confident</span>
          <p>${escapeHtml(t.meaning)}</p>
          <p class="tip">Tip: ${escapeHtml(t.advice)}</p>
          ${t.key_words.length ? `<p class="words">Triggered by: ${t.key_words.map((w) => `<code>${escapeHtml(w)}</code>`).join(" ")}</p>` : ""}
        </div>`).join("")}
    </article>`).join("") : "<p>No risky clauses found.</p>";

  $("doc").innerHTML = highlight(r.text, r.flags);
  document.querySelectorAll("#doc mark").forEach((m) =>
    m.addEventListener("click", () => $(`flag-${m.dataset.i}`).scrollIntoView({ behavior: "smooth" })));
}

async function analyse() {
  const text = $("text").value.trim();
  if (!text) { $("status").textContent = "Paste or upload some text first."; return; }
  $("go").disabled = true;
  $("status").textContent = "Analysing...";
  try {
    const res = await fetch("/api/analyse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, explain: $("explain").checked }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    render(data);
    $("status").textContent = "";
    loadHistory();
  } catch (e) {
    $("status").textContent = e.message;
  } finally {
    $("go").disabled = false;
  }
}

async function loadHistory() {
  const items = await (await fetch("/api/history")).json();
  $("history").innerHTML = items.map((h) => `
    <li><button class="link" data-id="${h.id}">${escapeHtml(h.title)}</button>
      <span class="badge ${h.level.toLowerCase()}">${h.score}</span>
      <small>${h.created.replace("T", " ").slice(0, 16)}</small>
      <button class="del" data-del="${h.id}" title="Delete">×</button></li>`).join("") || "<li>No analyses yet.</li>";
}

$("history").addEventListener("click", async (e) => {
  const id = e.target.dataset.id, del = e.target.dataset.del;
  if (id) {
    const r = await (await fetch(`/api/history/${id}`)).json();
    $("text").value = r.text;
    render(r);
  } else if (del) {
    await fetch(`/api/history/${del}`, { method: "DELETE" });
    loadHistory();
  }
});

$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (f) $("text").value = await f.text();
});
$("go").addEventListener("click", analyse);
loadHistory();
