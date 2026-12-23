let csrf = "";
let latest = null;
const el = (id) => document.getElementById(id);
const message = (id, value) => { el(id).textContent = value; };
async function api(path, options = {}) {
  const response = await fetch(path, { credentials: "same-origin", ...options, headers: { ...(options.headers || {}), ...(options.method ? { "X-CSRF-Token": csrf } : {}) } });
  if (!response.ok) { let body = {}; try { body = await response.json(); } catch {} throw new Error(body.detail || `Request failed (${response.status})`); }
  return response.json();
}
async function refresh() {
  const state = await api("/app/state");
  el("files").replaceChildren();
  for (const file of state.files) {
    const row = document.createElement("li"); const name = document.createElement("span"); name.textContent = file.name;
    const remove = document.createElement("button"); remove.textContent = "Remove"; remove.addEventListener("click", async () => {
      if (!confirm(`Remove ${file.name}?`)) return;
      try { await watch((await api(`/app/documents/${encodeURIComponent(file.id)}`, { method: "DELETE" })).job_id); } catch (error) { message("job", error.message); }
    });
    const replace = document.createElement("button"); replace.textContent = "Replace"; replace.addEventListener("click", () => {
      const input = el("file"); input.click(); input.onchange = async () => {
        if (!input.files?.length) return;
        try { const data = new FormData(); data.append("file", input.files[0]); await watch((await api(`/app/documents/${encodeURIComponent(file.id)}`, { method: "PUT", body: data })).job_id); }
        catch (error) { message("job", error.message); } finally { input.onchange = null; input.value = ""; }
      };
    });
    row.append(name, replace, remove); el("files").append(row);
  }
  if (!state.files.length) message("search-status", "Add a document to begin.");
}
async function watch(jobId) {
  message("job", "Indexing. Searches still use the current library.");
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, 700));
    const job = await api(`/app/jobs/${encodeURIComponent(jobId)}`);
    if (job.status === "ready") { message("job", "Library ready."); await refresh(); latest = null; render(); el("detail-content").replaceChildren(); el("detail-empty").hidden = false; return; }
    if (job.status === "failed") { message("job", `${job.message} Try again.`); return; }
  }
}
el("upload").addEventListener("submit", async (event) => {
  event.preventDefault(); const input = el("file"); if (!input.files?.length) return;
  const data = new FormData(); data.append("file", input.files[0]);
  try { await watch((await api("/app/documents", { method: "POST", body: data })).job_id); }
  catch (error) { message("job", error.message); } finally { input.value = ""; }
});
function detail(row) {
  el("detail-empty").hidden = true; const target = el("detail-content"); target.replaceChildren();
  const title = document.createElement("h3"); title.textContent = row.display_name;
  const location = document.createElement("p"); location.textContent = `${row.location_kind === "page" ? "Page" : "Section"} ${row.location_number}`;
  const passage = document.createElement("blockquote"); passage.textContent = row.passage;
  const link = document.createElement("a"); link.textContent = "Open original document"; link.href = row.source_url + (row.location_kind === "page" ? `#page=${row.location_number}` : ""); link.target = "_blank"; link.rel = "noopener noreferrer";
  target.append(title, location, passage, link);
}
function render() {
  const target = el("results"); target.replaceChildren(); if (!latest) return;
  const groups = el("compare").checked ? [["Hybrid", latest.hybrid], ["BM25", latest.bm25]] : [["Results", latest.hybrid]];
  for (const [heading, rows] of groups) {
    const section = document.createElement("section"); const title = document.createElement("h3"); title.textContent = heading; section.append(title);
    for (const row of rows) {
      const button = document.createElement("button"); button.className = "result"; button.type = "button";
      const name = document.createElement("strong"); name.textContent = `${row.rank}. ${row.display_name}`;
      const passage = document.createElement("span"); passage.textContent = row.passage;
      button.append(name, passage); button.addEventListener("click", () => detail(row)); section.append(button);
    }
    target.append(section);
  }
}
el("compare").addEventListener("change", render);
el("search-form").addEventListener("submit", async (event) => {
  event.preventDefault(); message("search-status", "Searching…");
  try { latest = await api("/app/search", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: el("query").value }) });
    message("search-status", latest.hybrid.length ? `${latest.hybrid.length} documents found.` : "No matching passages. Try a different phrase."); render();
  } catch (error) { message("search-status", error.message); }
});
try { csrf = (await api("/app/session")).csrf_token; await refresh(); }
catch (error) { message("search-status", `${error.message}. Reload to try again.`); }
