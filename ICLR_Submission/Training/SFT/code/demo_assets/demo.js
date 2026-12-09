/* Review state and export.
   Answers live in the reviewer's own browser until they export; nothing is
   sent anywhere. Storage can throw outright (private windows, blocked site
   data, thumbnail capture), so every read and write is guarded and the page
   renders correctly with no stored value. */

(function () {
  "use strict";

  var KEY = "trustmed-outcome-review-v1";
  var forms = Array.prototype.slice.call(
    document.querySelectorAll("form.review"));

  function load() {
    try {
      return JSON.parse(localStorage.getItem(KEY) || "{}") || {};
    } catch (e) {
      return {};
    }
  }

  function save(state) {
    try {
      localStorage.setItem(KEY, JSON.stringify(state));
    } catch (e) { /* answers still work for this sitting */ }
  }

  var state = load();

  function readForm(form) {
    var out = { call: null, workup: null, note: "" };
    var checkedCall = form.querySelector('input[name$="_call"]:checked');
    var checkedWork = form.querySelector('input[name$="_workup"]:checked');
    var note = form.querySelector("textarea");
    if (checkedCall) { out.call = checkedCall.value; }
    if (checkedWork) { out.workup = checkedWork.value; }
    if (note) { out.note = note.value; }
    return out;
  }

  function applyForm(form, saved) {
    if (!saved) { return; }
    if (saved.call) {
      var c = form.querySelector('input[name$="_call"][value="' +
        saved.call + '"]');
      if (c) { c.checked = true; }
    }
    if (saved.workup) {
      var w = form.querySelector('input[name$="_workup"][value="' +
        saved.workup + '"]');
      if (w) { w.checked = true; }
    }
    var note = form.querySelector("textarea");
    if (note && saved.note) { note.value = saved.note; }
  }

  function answered(entry) {
    return !!(entry && (entry.call || entry.workup ||
      (entry.note && entry.note.trim())));
  }

  function refresh() {
    var done = 0;
    forms.forEach(function (form) {
      var entry = state[form.dataset.case];
      var card = form.closest(".case");
      if (answered(entry)) {
        done += 1;
        if (card) { card.classList.add("reviewed"); }
      } else if (card) {
        card.classList.remove("reviewed");
      }
    });
    var el = document.getElementById("done");
    if (el) { el.textContent = String(done); }
    return done;
  }

  forms.forEach(function (form) {
    applyForm(form, state[form.dataset.case]);
    form.addEventListener("input", function () {
      state[form.dataset.case] = readForm(form);
      save(state);
      refresh();
    });
    form.addEventListener("submit", function (ev) { ev.preventDefault(); });
  });

  refresh();

  /* ---------------- export ---------------- */

  function payload() {
    var nameEl = document.getElementById("reviewer");
    return {
      pack: "TrustMed SFT outcome review",
      exported_at: new Date().toISOString(),
      reviewer: nameEl ? nameEl.value.trim() : "",
      cases: forms.map(function (form) {
        var entry = state[form.dataset.case] || {};
        var card = form.closest(".case");
        return {
          case_id: form.dataset.case,
          pmcid: form.dataset.pmcid,
          outcome_type: card ? card.dataset.group : "",
          call: entry.call || null,
          workup: entry.workup || null,
          note: (entry.note || "").trim()
        };
      })
    };
  }

  function filename() {
    return "trustmed-review-" + new Date().toISOString().slice(0, 10) + ".json";
  }

  function say(message) {
    var el = document.getElementById("exportmsg");
    if (el) { el.textContent = message; }
  }

  function showFallback(text) {
    var box = document.getElementById("fallback");
    var area = document.getElementById("fallbacktext");
    if (area) { area.value = text; }
    if (box) { box.open = true; }
  }

  function viaAnchor(text) {
    try {
      var blob = new Blob([text], { type: "application/json" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = filename();
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
      return true;
    } catch (e) {
      return false;
    }
  }

  function copyToClipboard(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return Promise.reject(new Error("no clipboard"));
  }

  function exportReview() {
    var done = refresh();
    var text = JSON.stringify(payload(), null, 2);
    showFallback(text);

    if (done === 0) {
      say("Nothing filled in yet: the file below would be empty.");
      return;
    }

    var note = done + " of " + forms.length + " cases";

    if (window.claude && typeof window.claude.use === "function") {
      window.claude.use("downloads").then(function (downloads) {
        if (!downloads) { throw new Error("unavailable"); }
        return downloads.save({ filename: filename(), data: text });
      }).then(function () {
        say("Saved: " + note + ".");
      }).catch(function () {
        copyToClipboard(text).then(function () {
          say("Copied to your clipboard: " + note +
            ". Paste it into an email or a file.");
        }).catch(function () {
          say("Could not save a file here. Your answers are in the box " +
            "below - select all and copy.");
        });
      });
      return;
    }

    if (viaAnchor(text)) {
      say("Downloaded: " + note + ".");
      return;
    }

    copyToClipboard(text).then(function () {
      say("Copied to your clipboard: " + note + ".");
    }).catch(function () {
      say("Your answers are in the box below - select all and copy.");
    });
  }

  ["export", "export2"].forEach(function (id) {
    var btn = document.getElementById(id);
    if (btn) { btn.addEventListener("click", exportReview); }
  });
}());
