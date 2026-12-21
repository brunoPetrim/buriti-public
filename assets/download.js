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

  function init() {
    var g = guess();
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
