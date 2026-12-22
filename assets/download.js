/* Download page: marks the row of the system the visitor seems to use and shows one recommended button.
   No network (the links are static), no storage, no tracking. Without JavaScript the table works the same. */
(function () {
  function guess() {
    var ua = navigator.userAgent || "";
    var plat = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
    var both = plat + " " + ua;
    if (/Android|iPhone|iPad|iPod|CrOS/i.test(both)) return null; // Buriti is for computers
    var os = /Win/i.test(plat) || /Windows/i.test(ua) ? "windows" : /Mac/i.test(plat) || /Mac OS X/i.test(ua) ? "macos" : /Linux|X11/i.test(both) ? "linux" : null;
    if (!os) return null;
    var arm = /arm|aarch64/i.test(both);
    // Safari and Firefox say "Intel" even on an Apple Silicon Mac: when the browser does not tell, a Mac is taken as Apple Silicon
    if (os === "macos" && !(navigator.userAgentData)) arm = true;
    return { os: os, arm: arm };
  }

  function show(id) {
    var row = document.querySelector('#dl-table tbody tr[data-id="' + id + '"]');
    var box = document.getElementById("dl-pick"), link = document.getElementById("dl-pick-link");
    if (!row || !box || !link) return;
    var a = row.querySelector("a");
    row.className = (row.className ? row.className + " " : "") + "recommended";
    link.href = a.href;
    link.textContent = row.getAttribute("data-label") + " \u00b7 " + a.textContent;
    box.hidden = false;
  }

  // First-start steps: one tab per system (Windows, macOS, Linux). Without JavaScript the three cards stay visible.
  function tabs(preferred) {
    var wrap = document.getElementById("os-tabs");
    if (!wrap || wrap.getAttribute("data-tabs")) return;
    var cards = Array.prototype.slice.call(wrap.querySelectorAll(":scope > .card[data-os]"));
    if (!cards.length) return;
    wrap.setAttribute("data-tabs", "1");
    var list = document.createElement("div");
    list.className = "os-tablist";
    list.setAttribute("role", "tablist");
    var btns = [];
    function select(i, focus) {
      cards.forEach(function (c, k) {
        var on = k === i;
        c.hidden = !on;
        btns[k].setAttribute("aria-selected", on ? "true" : "false");
        btns[k].tabIndex = on ? 0 : -1;
      });
      if (focus) btns[i].focus();
    }
    cards.forEach(function (c, i) {
      var h = c.querySelector("h3");
      var b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "tab");
      b.setAttribute("translate", "no");
      b.id = "os-tab-" + c.getAttribute("data-os");
      b.textContent = h ? h.textContent : c.getAttribute("data-os");
      c.setAttribute("role", "tabpanel");
      c.setAttribute("aria-labelledby", b.id);
      if (h) h.hidden = true; // the tab already names the system
      b.addEventListener("click", function () { select(i, false); });
      b.addEventListener("keydown", function (e) {
        var n = cards.length, to = -1;
        if (e.key === "ArrowRight") to = (i + 1) % n;
        else if (e.key === "ArrowLeft") to = (i + n - 1) % n;
        else if (e.key === "Home") to = 0;
        else if (e.key === "End") to = n - 1;
        if (to >= 0) { e.preventDefault(); select(to, true); }
      });
      btns.push(b);
      list.appendChild(b);
    });
    wrap.parentNode.insertBefore(list, wrap);
    wrap.className = (wrap.className ? wrap.className + " " : "") + "os-panels";
    var start = 0;
    cards.forEach(function (c, i) { if (c.getAttribute("data-os") === preferred) start = i; });
    select(start, false);
  }

  function init() {
    var g = guess();
    tabs(g ? g.os : "windows");
    if (!g) return;
    var id = g.os + "-" + (g.arm ? "arm64" : "x64");
    var uad = navigator.userAgentData;
    if (uad && uad.getHighEntropyValues) {
      // Chromium browsers can tell the real processor: ask, and fall back to the guess
      uad.getHighEntropyValues(["architecture"]).then(function (v) {
        var arm = String(v.architecture || "").toLowerCase().indexOf("arm") === 0;
        show(g.os + "-" + (v.architecture ? (arm ? "arm64" : "x64") : (g.arm ? "arm64" : "x64")));
      }, function () { show(id); });
    } else show(id);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
