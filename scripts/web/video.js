/* The "Video" tab: upload a walkthrough, follow the progress, show the findings. Uses $, esc, clock, bar, COL, show from index.html */
(function () {
  $("#video").innerHTML = `<h2>1. Add a walkthrough video</h2>
    <div class="vdrop" id="vdrop" tabindex="0" role="button"><div id="vname"><b>Drop a video here</b> or click to choose</div>
      <div class="note">MP4 or MOV · up to 20 minutes · the video stays on this computer</div>
      <input id="vfile" type="file" accept="video/*,.mkv" hidden></div>
    <p class="note" style="margin-top:12px"><b>Filming tips:</b> walk slowly, stay 1 to 2 m from the wall, turn the lights on, and hold still for
      2 seconds on anything that looks damaged.</p>
    <div class="row" style="align-items:start">
      <div style="flex:1;min-width:260px"><label for="vrooms">Rooms (optional): start time, then the name, one per line</label>
        <textarea id="vrooms" placeholder="0:00 Living room&#10;1:20 Kitchen&#10;2:45 Bedroom 1"></textarea></div>
      <div><label for="vtitle">Report title (optional)</label><input id="vtitle" type="text" placeholder="e.g. Flat 302 walkthrough">
        <label for="vthr" style="margin-top:12px">Detection threshold: <b id="vthrv">0.70</b></label>
        <input id="vthr" type="range" min="0.5" max="0.95" step="0.05" value="0.7"></div>
    </div>
    <div class="row"><button class="btn" id="vgo" disabled>Check video</button><button class="btn ghost hidden" id="vstop">Stop</button></div>
    <div id="vprog" class="hidden" aria-live="polite"><div class="progress"><div></div></div><div class="note"></div></div>
    <p class="err hidden" id="verr"></p>`;

  const tabs = {photos: $("#tab-photos"), video: $("#tab-video")};
  for (const k in tabs) tabs[k].onclick = () => {
    for (const j in tabs) { tabs[j].setAttribute("aria-selected", j === k); $("#" + j).classList.toggle("hidden", j !== k); }
  };
  let file = null, job = null;
  const drop = $("#vdrop"), input = $("#vfile");
  const choose = f => { if (!f || job) return; file = f; $("#vname").innerHTML = `<b>${esc(f.name)}</b> · ${(f.size / 1e6).toFixed(0)} MB`; $("#vgo").disabled = false; fail(""); };
  const fail = m => { $("#verr").textContent = m; $("#verr").classList.toggle("hidden", !m); };
  drop.onclick = () => input.click();
  drop.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  input.onclick = e => e.stopPropagation();
  input.onchange = () => { choose(input.files[0]); input.value = ""; };
  ["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", ev => choose(ev.dataTransfer.files[0]));
  $("#vthr").oninput = e => $("#vthrv").textContent = Number(e.target.value).toFixed(2);

  function say(part, text) {
    $("#vprog").classList.remove("hidden"); $("#vprog .progress div").style.width = (part * 100).toFixed(1) + "%"; $("#vprog .note").textContent = text;
  }
  function busy(on) {
    $("#vgo").disabled = on || !file; $("#vgo").innerHTML = on ? '<span class="spinner"></span>Checking…' : "Check video";
    $("#vstop").classList.toggle("hidden", !on); if (!on) $("#vprog").classList.add("hidden");
  }
  $("#vstop").onclick = () => job && fetch(`/api/video/${job}/stop`, {method: "POST"});
  $("#vgo").onclick = async () => {
    const fd = new FormData();
    fd.append("title", $("#vtitle").value); fd.append("rooms", $("#vrooms").value); fd.append("threshold", $("#vthr").value); fd.append("video", file);
    fail(""); busy(true); say(0, "Reading the video…");
    try {
      const r = await fetch("/api/video", {method: "POST", body: fd}), d = await r.json();
      if (!r.ok) throw new Error(d.error || r.statusText);
      job = d.job;
      const t0 = Date.now();
      for (;;) {
        await new Promise(ok => setTimeout(ok, 700));
        const s = await (await fetch("/api/video/" + job)).json();
        if (s.state === "done") { show(s.result); loadHistory(); break; }
        if (s.state === "cancelled") { fail("Stopped. No report was saved."); break; }
        if (s.state !== "running") throw new Error(s.error || "The check failed.");
        if (s.length) {
          const part = Math.min(s.t / s.length, 1), left = part > .05 ? (Date.now() - t0) / 1000 * (1 - part) / part : 0;
          say(part, `${clock(s.t)} of ${clock(s.length)} checked · ${s.frames} frames · ${s.found} ${s.found === 1 ? "place" : "places"} marked so far${left > 2 ? ` · about ${left > 90 ? Math.round(left / 60) + " min" : Math.round(left) + " s"} left` : ""}`);
        }
      }
    } catch (e) { fail(e.message); }
    job = null; busy(false);
  };

  window.videoCard = x => {
    const times = x.visits.map(([a, b]) => clock(a) === clock(b) ? clock(a) : `${clock(a)} to ${clock(b)}`).join(" and again ");
    const also = x.also.length ? `<br>Also seen here: ${esc(x.also.map(k => k.label).join(", "))}` : "";
    return `<div class="card">
      <div class="pic" data-marked="${x.marked_url}" data-orig="${x.image_url}"><img src="${x.marked_url}" alt=""><span>marked · click for original</span></div>
      <div class="body"><h3 style="word-break:normal">${x.room ? esc(x.room) + " · " : ""}${times}</h3>
        <span class="badge s-${x.status}">${x.sure ? "Possible defect" : "Please check"}${x.primary === "check" ? "" : ": " + esc(x.primary_label)}</span>
        ${bar(x.primary_label, x.confidence, COL[x.primary], x.low_priority)}
        <div class="meta">${x.frames > 1 ? `Seen in ${x.frames} frames` : "Seen in one frame only"}${x.visits.length > 1 ? `, filmed ${x.visits.length} times` : ""} · picture at ${clock(x.t_best)}${also}</div>
      </div></div>`;
  };
})();
