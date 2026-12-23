/* "Is this right?" under every photo, on the upload page and in every report (old reports too).
   Answers are sent to the local app only; corrected photos are kept for the next training. */
(function () {
  const CHOICES = [["plain", "No defect (clean wall, tile or marble)"], ["crack", "Crack"],
    ["honeycombing", "Honeycombing (exposed stones)"], ["peeling", "Peeling"],
    ["stain", "Stain / mark"], ["spalling", "Spalling"], ["algae", "Algae"],
    ["not_a_wall", "Not a wall (door, window, fan ...)"], ["skip", "Can't tell / bad photo"]];
  const NAME = Object.fromEntries(CHOICES);
  const css = document.createElement("style");
  css.textContent = `.fb{margin-top:10px;padding-top:9px;border-top:1px solid #e4e7eb;font-size:13px;display:flex;gap:7px;align-items:center;flex-wrap:wrap}
    .fb button,.fb select{font:inherit;padding:4px 11px;border-radius:7px;border:1px solid #9aa5b1;background:#fff;color:#1f2933;cursor:pointer;max-width:100%}
    .fb .ok{color:#03543f;font-weight:600}.fb .bad{color:#b91c1c;font-weight:600}@media print{.fb{display:none}}`;
  document.head.append(css);

  function photoOf(card) {
    const pic = card.querySelector(".pic");
    const link = [...card.querySelectorAll("a")].find(a => a.textContent.trim() === "original");
    const url = pic ? pic.dataset.orig : link && link.href;
    const m = url && new URL(url, location.href).pathname.match(/^\/reports\/([^/]+)\/(images\/[^/]+)$/);
    return m && {report: decodeURIComponent(m[1]), image: decodeURIComponent(m[2])};
  }
  function el(tag, text, cls) { const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; return e; }

  function draw(box, photo, saved) {
    box.textContent = "";
    if (saved) {
      const right = saved.answer === "right";
      box.append(el("span", right ? "✓ You marked this as right" : saved.answer === "skip" ? "Set aside: can't tell" :
        "✓ Corrected to: " + (NAME[saved.answer] || saved.answer), "ok"));
      const change = el("button", "Change"); change.onclick = () => draw(box, photo, null); box.append(change);
      return;
    }
    const yes = el("button", "Yes"), no = el("button", "No");
    box.append(el("b", "Is this right?"), yes, no);
    yes.onclick = () => send(box, photo, "right");
    no.onclick = () => {
      const pick = el("select"); pick.setAttribute("aria-label", "Correct answer");
      pick.append(new Option("What is it really?", ""));
      CHOICES.forEach(([v, t]) => pick.append(new Option(t, v)));
      pick.onchange = () => pick.value && send(box, photo, pick.value);
      no.replaceWith(pick); yes.remove(); pick.focus();
    };
  }
  async function send(box, photo, answer) {
    try {
      const r = await fetch("/api/feedback", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({...photo, answer})});
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || r.statusText);
      draw(box, photo, {answer});
    } catch (e) { box.append(el("span", "Not saved: " + e.message, "bad")); }
  }
  window.attachFeedback = async function () {
    const cards = [...document.querySelectorAll(".card")].map(c => [c, photoOf(c)]).filter(([c, p]) => p && !c.querySelector(".fb"));
    if (!cards.length) return;
    let saved = {};
    try { saved = await (await fetch("/api/feedback?report=" + encodeURIComponent(cards[0][1].report))).json(); } catch (e) { return; }
    cards.forEach(([card, photo]) => {
      const box = el("div", "", "fb"); (card.querySelector(".body") || card).append(box);
      draw(box, photo, saved[photo.image]);
    });
  };
  if (location.pathname.startsWith("/reports/")) window.attachFeedback();
})();
