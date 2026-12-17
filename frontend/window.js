// Clear Air Window: compare up to four grounds, show how fresh each reading is, and set up email alerts.
// API: POST /compare, POST /watches (see infra/functions). ?mock=window renders a built-in sample instead.
(function () {
  const root = document.querySelector("[data-window]");
  if (!root) return;
  const { category, esc, clock } = window.fmt;
  const $ = (sel) => root.querySelector(sel);

  const MAX = 4;
  // Preset grounds (approximate coordinates of the venue or area). "Use my location" fills a row from GPS.
  const PLACES = [
    ["Delhi", [["Siri Fort Sports Complex", 28.5506, 77.2155], ["Jawaharlal Nehru Stadium", 28.5828, 77.2344],
      ["Dwarka Sector 8 ground", 28.5710, 77.0719], ["Noida Stadium", 28.5794, 77.3366]]],
    ["Ranchi", [["BIT Mesra ground", 23.4123, 85.4399], ["JSCA Stadium", 23.3108, 85.2757], ["Morabadi Ground", 23.3926, 85.3274]]],
    ["Other cities", [["Patna, Moin-ul-Haq Stadium", 25.6140, 85.1536], ["Kolkata, Eden Gardens", 22.5646, 88.3433],
      ["Hyderabad, Uppal", 17.4065, 78.5505], ["Mumbai, Wankhede", 18.9389, 72.8258]]],
  ];
  const DEFAULTS = [["Siri Fort nets", "28.5506,77.2155"], ["Dwarka ground", "28.5710,77.0719"]];
  const VERDICT = { yes: "Good to play", limit: "Short, light session", no: "Move indoors" };
  const DATA = {
    station: ["Fresh station", "fresh"],
    station_weak: ["Old or distant station", "weak"],
    model: ["Model estimate", "model"],
  };

  // --- Ground rows ---------------------------------------------------------

  const norm = (v) => (v ? v.split(",").map(Number).join(",") : "");

  function placeOptions(selected) {
    selected = norm(selected);
    let html = `<option value="">Choose a ground</option>`;
    for (const [group, items] of PLACES) {
      html += `<optgroup label="${esc(group)}">` + items.map(([n, la, lo]) => {
        const v = `${la},${lo}`;
        return `<option value="${v}" ${v === selected ? "selected" : ""}>${esc(n)}</option>`;
      }).join("") + "</optgroup>";
    }
    if (selected && !PLACES.some(([, it]) => it.some(([, la, lo]) => `${la},${lo}` === selected))) {
      html += `<option value="${esc(selected)}" selected>My location (${esc(selected)})</option>`;
    }
    return html;
  }

  function addRow(name = "", value = "") {
    const list = $("[data-grounds]");
    if (list.children.length >= MAX) return;
    const i = list.children.length + 1;
    const li = document.createElement("li");
    li.className = "ground-row";
    li.innerHTML = `
      <label class="sr-only" for="g-name-${i}">Ground ${i} name</label>
      <input type="text" id="g-name-${i}" class="g-name" maxlength="40" placeholder="Ground ${i}" value="${esc(name)}">
      <label class="sr-only" for="g-place-${i}">Ground ${i} place</label>
      <select id="g-place-${i}" class="g-place">${placeOptions(value)}</select>
      <div class="ground-actions">
        <button type="button" class="link-btn" data-gps>Use my location</button>
        <button type="button" class="link-btn" data-remove aria-label="Remove ground ${i}">Remove</button>
      </div>`;
    list.appendChild(li);
    syncButtons();
  }

  function syncButtons() {
    const n = $("[data-grounds]").children.length;
    $("[data-add]").disabled = n >= MAX;
    root.querySelectorAll("[data-remove]").forEach((b) => { b.hidden = n <= 1; });
  }

  $("[data-grounds]").addEventListener("click", (e) => {
    const row = e.target.closest(".ground-row");
    if (!row) return;
    if (e.target.matches("[data-remove]")) {
      row.remove();
      syncButtons();
    } else if (e.target.matches("[data-gps]")) {
      if (!navigator.geolocation) return setMsg("Location isn't available here. Pick a ground from the list.");
      e.target.textContent = "Finding you…";
      navigator.geolocation.getCurrentPosition((pos) => {
        const v = `${pos.coords.latitude.toFixed(4)},${pos.coords.longitude.toFixed(4)}`;
        row.querySelector(".g-place").innerHTML = placeOptions(v);
        if (!row.querySelector(".g-name").value) row.querySelector(".g-name").value = "Here";
        e.target.textContent = "Use my location";
      }, () => {
        e.target.textContent = "Use my location";
        setMsg("Couldn't get your location. Pick a ground from the list.");
      }, { timeout: 15000, maximumAge: 300000 });
    }
  });
  $("[data-add]").addEventListener("click", () => addRow());

  function grounds() {
    return [...root.querySelectorAll(".ground-row")].map((row, i) => {
      const v = row.querySelector(".g-place").value;
      const sel = row.querySelector(".g-place").selectedOptions[0];
      const [lat, lon] = v.split(",").map(Number);
      const name = row.querySelector(".g-name").value.trim() || (v ? sel.textContent.replace(/^My location.*/, `Ground ${i + 1}`) : "");
      return v ? { name, lat, lon } : null;
    });
  }

  const profile = () => root.querySelector('input[name="w-profile"]:checked').value;

  function setMsg(text, kind = "error") {
    const el = $("[data-window-msg]");
    el.textContent = text || "";
    el.className = kind;
    el.hidden = !text;
  }

  // --- Compare -------------------------------------------------------------

  let last = null;  // {profile, grounds, result}

  root.querySelector("[data-window-form]").addEventListener("submit", async (e) => {
    e.preventDefault();
    setMsg("");
    const gs = grounds();
    if (gs.some((g) => !g)) return setMsg("Pick a place for every ground, or remove the empty row.");
    const names = gs.map((g) => g.name.toLowerCase());
    if (new Set(names).size !== names.length) return setMsg("Give each ground a different name.");
    const btn = e.submitter || $("[data-compare]");
    btn.setAttribute("aria-busy", "true");
    btn.disabled = true;
    $("[data-window-out]").innerHTML = `<div class="card skel" aria-hidden="true"><i class="s-line w50"></i><i class="s-line w70"></i><i class="s-line w30"></i></div>`;
    try {
      const p = profile();
      const result = await window.windowApi.compare(p, gs);
      last = { profile: p, grounds: gs, result };
      render(result);
    } catch (err) {
      $("[data-window-out]").innerHTML = "";
      setMsg(err instanceof TypeError ? "Network error. Check your connection and try again." : err.message);
    } finally {
      btn.removeAttribute("aria-busy");
      btn.disabled = false;
    }
  });

  function ageNote(g) {
    const s = g.station;
    if (!s || s.age_min == null) return "";
    if (s.age_min < 60) return `${s.age_min} min`;
    if (s.age_min < 2880) return `${Math.round(s.age_min / 60)} h`;
    return `${Math.round(s.age_min / 1440)} d`;
  }

  function row(g, i, best) {
    const d = g.decision || {};
    const win = d.best_window;
    const when = win ? `${clock(win.start)}–${clock(win.end)} ${d.for}` : `No clear slot ${d.for}`;
    const [label, cls] = DATA[g.data] || DATA.model;
    const cat = category(g.aqi);
    return `
      <li class="g-result ${g.name === best ? "is-best" : ""}">
        <div class="g-rank" aria-hidden="true">${i + 1}</div>
        <div class="g-main">
          <p class="g-title"><b>${esc(g.name)}</b>${g.name === best ? `<span class="tag-best">Best pick</span>` : ""}</p>
          <p class="g-call">${esc(VERDICT[d.outdoor] || d.outdoor)} · <span class="g-when">${esc(when)}</span></p>
          <p class="g-src"><span class="data-tag ${cls}">${label}${ageNote(g) ? ` · ${ageNote(g)}` : ""}</span> ${esc(g.source_line)}</p>
        </div>
        <div class="g-aqi">
          <span class="g-num">${esc(g.aqi)}</span>
          <span class="pill c-${cat.toLowerCase().replace(" ", "-")}">${esc(cat)}</span>
          <span class="g-range" title="How far the number could be off, given where it comes from">likely ${esc(g.aqi_low)}–${esc(g.aqi_high)}</span>
        </div>
      </li>`;
  }

  function render(r) {
    const v = r.verdict || {};
    const failed = (r.failed || []).map((f) => `<li>${esc(f.name)}: couldn't get data (${esc(f.error)})</li>`).join("");
    $("[data-window-out]").innerHTML = `
      <div class="card window-result" aria-live="polite">
        <p class="eyebrow">${v.kind === "clear" ? "Clear pick" : v.kind === "close" ? "Too close to call" : v.kind === "same_cell" ? "Can't tell apart" : "Result"}</p>
        <p class="window-verdict">${esc(v.text)}</p>
        <ol class="g-list">${(r.grounds || []).map((g, i) => row(g, i, v.best)).join("")}</ol>
        ${failed ? `<ul class="g-failed">${failed}</ul>` : ""}
        <p class="muted">Ranges come from where each number comes from: about ±15% for a fresh station within 25 km, ±30% for an old or distant one, ±35% for the CAMS model. CPCB-style AQI, not the official 24-hour index.</p>
      </div>`;
    $("[data-watch]").hidden = false;
  }

  // --- Watch ---------------------------------------------------------------

  root.querySelector("[data-watch-form]").addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = $("[data-watch-msg]");
    const email = $("#w-email").value.trim();
    if (!last) return;
    if (!/^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$/.test(email)) {
      out.textContent = "Enter a valid email.";
      out.className = "error";
      out.hidden = false;
      return;
    }
    const btn = e.submitter;
    if (btn) btn.disabled = true;
    try {
      const res = await window.windowApi.watch({
        name: $("#w-name").value.trim() || "My grounds", profile: last.profile, grounds: last.grounds, email,
      });
      try { localStorage.setItem("hb-watch", res.watch_id); } catch (_) {}
      out.textContent = `${res.message} You can stop alerts any time from the email's unsubscribe link.`;
      out.className = "ok";
    } catch (err) {
      out.textContent = err.message;
      out.className = "error";
    } finally {
      out.hidden = false;
      if (btn) btn.disabled = false;
    }
  });

  // --- Mock (offline demo) -------------------------------------------------

  const MOCK = {
    profile: "practice",
    verdict: { best: "Siri Fort nets", kind: "clear", text: "Siri Fort nets looks clearly better: clear-air window 3 PM–6 PM today (AQI 96 vs 212)." },
    grounds: [
      { name: "Siri Fort nets", aqi: 96, aqi_low: 82, aqi_high: 110, data: "station", source_line: "Station Sirifort, Delhi - DPCC, 0.6 km away, reported 25 min ago",
        station: { age_min: 25 }, decision: { for: "today", outdoor: "yes", best_window: { start: "2026-12-18T15:00:00+05:30", end: "2026-12-18T18:00:00+05:30" } } },
      { name: "Dwarka ground", aqi: 212, aqi_low: 148, aqi_high: 276, data: "station_weak", source_line: "Station Dwarka-Sector 8, Delhi - DPCC, 0.3 km away, reported 6 h ago",
        station: { age_min: 360 }, decision: { for: "today", outdoor: "no", best_window: null } },
    ],
    failed: [],
  };
  if (new URLSearchParams(location.search).get("mock") === "window") {
    last = { profile: "practice", grounds: [], result: MOCK };
    queueMicrotask(() => render(MOCK));
  }

  DEFAULTS.forEach(([n, v]) => addRow(n, v));
})();
