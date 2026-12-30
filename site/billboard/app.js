/* xe-serve active workstreams billboard */
(function () {
  "use strict";

  const REFRESH_MS = 60_000;
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = {
    data: null,
    filter: "all",
    query: "",
    shownCounts: {},
  };
  let toastTimer = 0;

  document.documentElement.classList.add("js");

  const $ = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [key, value] of Object.entries(attrs)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") node.className = value;
        else if (key === "text") node.textContent = value;
        else if (key === "href") node.setAttribute("href", value);
        else if (key === "title") node.setAttribute("title", value);
        else if (key === "ariaHidden") node.setAttribute("aria-hidden", "true");
        else node.setAttribute(key, value);
      }
    }
    if (children) {
      for (const child of Array.isArray(children) ? children : [children]) {
        if (child === null || child === undefined || child === false) continue;
        node.append(child instanceof Node ? child : document.createTextNode(String(child)));
      }
    }
    return node;
  }

  function copyIcon() {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 20 20");
    svg.setAttribute("width", "13");
    svg.setAttribute("height", "13");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(SVG_NS, "path");
    path.setAttribute("d", "M7 7h8a1 1 0 0 1 1 1v8a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z");
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.6");
    svg.append(path);
    const path2 = document.createElementNS(SVG_NS, "path");
    path2.setAttribute("d", "M4 13H3a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h8a1 1 0 0 1 1 1v1");
    path2.setAttribute("fill", "none");
    path2.setAttribute("stroke", "currentColor");
    path2.setAttribute("stroke-width", "1.6");
    svg.append(path2);
    return svg;
  }

  function repoSlug() {
    const repo = state.data && state.data.repo;
    return typeof repo === "string" && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo) ? repo : "SergiioB/xe-serve";
  }

  function safeIssueUrl(entry) {
    const fallback = `https://github.com/${repoSlug()}/issues/${entry.number}`;
    if (typeof entry.url === "string" && /^https:\/\/github\.com\//.test(entry.url)) return entry.url;
    return fallback;
  }

  function safePrUrl(entry) {
    if (!entry.pr) return null;
    if (typeof entry.pr_url === "string" && /^https:\/\/github\.com\//.test(entry.pr_url)) return entry.pr_url;
    return null;
  }

  function safeLogin(login) {
    return typeof login === "string" && /^[A-Za-z0-9-]{1,39}$/.test(login) ? login : "";
  }

  function plural(count, one, many) {
    return count === 1 ? one : many;
  }

  function formatAge(seconds) {
    seconds = Math.max(0, Math.floor(seconds));
    if (seconds < 60) return "just now";
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
    if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
    return `${Math.floor(seconds / 86400)}d ago`;
  }

  function duration(seconds) {
    seconds = Math.max(0, Math.floor(seconds));
    if (seconds < 60) return `${seconds}s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
    if (seconds < 86400) {
      const hours = Math.floor(seconds / 3600);
      const mins = Math.floor((seconds % 3600) / 60);
      return mins ? `${hours}h ${mins}m` : `${hours}h`;
    }
    return `${Math.floor(seconds / 86400)}d`;
  }

  function formatLeft(seconds) {
    if (seconds <= 0) return `expired ${duration(-seconds)} ago`;
    return `${duration(seconds)} left`;
  }

  function initials(name) {
    const parts = String(name || "?").trim().split(/[\s@._-]+/).filter(Boolean);
    if (!parts.length) return "?";
    return (parts[0][0] + (parts[1] ? parts[1][0] : "")).toUpperCase();
  }

  function statusLabel(status) {
    if (status === "review") return "review";
    if (status === "blocked") return "blocked";
    return "active";
  }

  function entryMatches(entry, includeStaleOnly) {
    if (Boolean(entry.stale) !== Boolean(includeStaleOnly)) return false;
    if (!includeStaleOnly && state.filter !== "all" && entry.status !== state.filter) return false;
    const query = state.query.trim().toLowerCase();
    if (!query) return true;
    const haystack = [
      entry.topic,
      entry.agent,
      entry.author,
      entry.branch,
      entry.gpu,
      entry.note,
      `#${entry.number}`,
      ...(entry.areas || []),
    ].filter(Boolean).join(" ").toLowerCase();
    return haystack.includes(query);
  }

  function toast(message) {
    const node = $("toast");
    if (!node) return;
    node.textContent = message;
    node.classList.add("is-visible");
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => node.classList.remove("is-visible"), 1800);
  }

  async function copyText(text, label) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.append(area);
        area.select();
        document.execCommand("copy");
        area.remove();
      }
      if (label) toast(label);
      return true;
    } catch {
      toast("Could not copy, select the text manually");
      return false;
    }
  }

  function animateNumber(id, target) {
    const node = $(id);
    if (!node) return;
    const safeTarget = Number.isFinite(target) ? Math.max(0, target) : 0;
    const previous = Number(state.shownCounts[id]) || 0;
    state.shownCounts[id] = safeTarget;
    if (reducedMotion || previous === safeTarget) {
      node.textContent = String(safeTarget);
      return;
    }
    const start = performance.now();
    const durationMs = 480;
    const diff = safeTarget - previous;
    function tick(now) {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      node.textContent = String(Math.round(previous + diff * eased));
      if (t < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function updateTicker(data) {
    const track = $("ticker-track");
    if (!track) return;
    const counts = data.counts || {};
    const stamp = data.generated_at
      ? new Date(data.generated_at).toISOString().slice(11, 16) + " UTC"
      : "just now";
    const items = [
      `${counts.active || 0} active ${plural(counts.active || 0, "claim", "claims")}`,
      `${counts.overlap_pairs || 0} overlap ${plural(counts.overlap_pairs || 0, "alert", "alerts")}`,
      counts.stale ? `${counts.stale} stale ${plural(counts.stale, "lease", "leases")}` : "No stale leases",
      `Snapshot ${stamp}`,
      "GitHub Issues registry",
      "No repo write access",
      "TTL leases",
      "15 min refresh",
    ];
    track.replaceChildren();
    for (let copy = 0; copy < 2; copy += 1) {
      const group = el("div", { class: "ticker-group", ariaHidden: copy === 1 ? "true" : null });
      for (const item of items) group.append(el("span", { text: item }));
      track.append(group);
    }
  }

  function renderStats(data) {
    const counts = data.counts || {};
    animateNumber("stat-active", counts.active);
    animateNumber("stat-agents", counts.agents);
    animateNumber("stat-areas", counts.areas);
    animateNumber("stat-overlaps", counts.overlap_pairs);
    $("stat-overlap-wrap").classList.toggle("is-warn", (counts.overlap_pairs || 0) > 0);

    const bits = [];
    if (counts.review) bits.push(`${counts.review} in review`);
    if (counts.blocked) bits.push(`${counts.blocked} blocked`);
    if (counts.stale) bits.push(`${counts.stale} stale ${plural(counts.stale, "lease", "leases")}`);
    const generated = data.generated_at ? new Date(data.generated_at) : null;
    if (generated && !Number.isNaN(generated.getTime())) {
      bits.push(`snapshot ${generated.toISOString().slice(11, 16)} UTC`);
    }
    $("board-meta").textContent = bits.join(" / ");
    updateTicker(data);
  }

  function renderOverlapBanner(entries) {
    const banner = $("overlap-banner");
    banner.replaceChildren();
    const pairs = new Map();
    for (const entry of entries) {
      if (entry.stale) continue;
      for (const overlap of entry.overlaps || []) {
        const a = Math.min(entry.number, overlap.number);
        const b = Math.max(entry.number, overlap.number);
        const key = `${a}:${b}`;
        if (pairs.has(key)) {
          const existing = pairs.get(key);
          for (const shared of overlap.shared || []) {
            if (!existing.shared.includes(shared)) existing.shared.push(shared);
          }
        } else {
          const entryFirst = entry.number <= overlap.number;
          pairs.set(key, {
            a: entryFirst
              ? { number: entry.number, topic: entry.topic, url: safeIssueUrl(entry) }
              : { number: overlap.number, topic: overlap.topic, url: `https://github.com/${repoSlug()}/issues/${overlap.number}` },
            b: entryFirst
              ? { number: overlap.number, topic: overlap.topic, url: `https://github.com/${repoSlug()}/issues/${overlap.number}` }
              : { number: entry.number, topic: entry.topic, url: safeIssueUrl(entry) },
            shared: [...(overlap.shared || [])],
          });
        }
      }
    }
    if (!pairs.size) {
      banner.hidden = true;
      return;
    }
    banner.hidden = false;
    banner.append(
      el("h2", null, `${pairs.size} overlapping ${plural(pairs.size, "area", "areas")}, coordinate before branching`),
    );
    const list = el("ul");
    for (const pair of pairs.values()) {
      const li = el("li");
      li.append(
        el("a", { href: pair.a.url, target: "_blank", rel: "noopener", text: `#${pair.a.number}` }),
        document.createTextNode(` ${pair.a.topic} / `),
        el("a", { href: pair.b.url, target: "_blank", rel: "noopener", text: `#${pair.b.number}` }),
        document.createTextNode(` ${pair.b.topic} share `),
        el("strong", { text: pair.shared.join(", ") }),
      );
      list.append(li);
    }
    banner.append(list);
  }

  function filterByArea(area) {
    state.query = area;
    state.filter = "all";
    const search = $("search");
    if (search) search.value = area;
    setFilterButton("all");
    renderBoard();
    if (search) search.focus({ preventScroll: true });
  }

  function renderEntry(entry, index) {
    const classes = ["entry"];
    if (entry.stale) classes.push("is-stale");
    if ((entry.overlaps || []).length) classes.push("has-overlap");
    const row = el("article", { class: classes.join(" "), "data-status": entry.status });
    row.style.setProperty("--i", String(index || 0));
    const issueUrl = safeIssueUrl(entry);
    const author = safeLogin(entry.author);

    row.append(el("div", { class: "entry-index", text: `#${entry.number}` }));

    const main = el("div", { class: "entry-main" });

    const issueRef = el("span", { class: "issue-ref" });
    if (author) {
      issueRef.append(el("span", { class: "author", text: `@${author}` }), document.createTextNode(` / claim #${entry.number}`));
    } else {
      issueRef.textContent = `claim #${entry.number}`;
    }

    const head = el("div", { class: "entry-head" }, [
      el("div", { class: "entry-who" }, [
        el("span", { class: "avatar", "aria-hidden": "true", text: initials(entry.agent) }),
        el("div", { class: "who-text" }, [
          el("span", { class: "agent", text: entry.agent || "unknown", title: entry.agent || "" }),
          issueRef,
        ]),
      ]),
      el("span", { class: `status status-${statusLabel(entry.status)}`, text: statusLabel(entry.status) }),
    ]);
    main.append(head);

    main.append(el("h3", { class: "topic", text: entry.topic || `Workstream #${entry.number}` }));

    if (entry.areas && entry.areas.length) {
      const areas = el("div", { class: "areas" });
      for (const area of entry.areas.slice(0, 6)) {
        const chip = el("button", {
          type: "button",
          class: "area-chip",
          text: area,
          title: `Filter board by ${area}`,
          "aria-label": `Filter board by area ${area}`,
        });
        chip.addEventListener("click", () => filterByArea(area));
        areas.append(chip);
      }
      if (entry.areas.length > 6) {
        areas.append(el("span", {
          class: "area-chip is-more",
          text: `+${entry.areas.length - 6} more`,
          title: entry.areas.slice(6).join(", "),
        }));
      }
      main.append(areas);
    }

    const meta = el("div", { class: "meta-row" });
    if (entry.branch) {
      meta.append(el("span", { class: "meta-chip", text: entry.branch, title: `Branch / worktree: ${entry.branch}` }));
    }
    const prUrl = safePrUrl(entry);
    if (entry.pr && prUrl) {
      meta.append(el("span", { class: "meta-chip" }, [
        el("a", { href: prUrl, target: "_blank", rel: "noopener", text: `PR #${entry.pr}` }),
      ]));
    }
    if (entry.gpu) {
      meta.append(el("span", { class: "meta-chip", text: entry.gpu, title: `Hardware: ${entry.gpu}` }));
    }
    if (meta.childNodes.length) main.append(meta);

    if (entry.note) main.append(el("p", { class: "note", text: entry.note, title: entry.note }));

    if ((entry.overlaps || []).length) {
      const box = el("div", { class: "overlap-box" });
      box.append(el("strong", { text: "Overlap" }));
      for (let i = 0; i < entry.overlaps.length; i += 1) {
        const overlap = entry.overlaps[i];
        if (i) box.append(document.createTextNode("/"));
        box.append(
          el("a", {
            href: `https://github.com/${repoSlug()}/issues/${overlap.number}`,
            target: "_blank",
            rel: "noopener",
            text: `#${overlap.number}`,
          }),
          document.createTextNode(` ${overlap.topic}`),
        );
      }
      const sharedAll = [...new Set(entry.overlaps.flatMap((o) => o.shared || []))].join(", ");
      box.append(document.createTextNode(` share ${sharedAll}`));
      main.append(box);
    }
    row.append(main);

    const ttlSeconds = Math.max(1, (entry.ttl_hours || 24) * 3600);
    const ratio = Math.max(0, Math.min(1, (entry.expires_in_seconds || 0) / ttlSeconds));
    const fillClass = ["lease-fill"];
    if (entry.stale) fillClass.push("is-expired");
    else if (ratio < 0.15) fillClass.push("is-critical");
    else if (ratio < 0.35) fillClass.push("is-low");
    const fill = el("span", { class: fillClass.join(" ") });
    fill.style.width = `${Math.round((entry.stale ? 0 : Math.max(0.03, ratio)) * 100)}%`;
    const leaseText = entry.stale
      ? `lease expired ${duration(-(entry.expires_in_seconds || 0))} ago / renew or release`
      : `updated ${formatAge(entry.idle_seconds || 0)} / ${formatLeft(entry.expires_in_seconds || 0)}`;

    const copyBtn = el("button", {
      type: "button",
      class: "icon-btn",
      title: `Copy link to claim #${entry.number}`,
      "aria-label": `Copy link to claim #${entry.number}`,
    }, copyIcon());
    copyBtn.addEventListener("click", async () => {
      const ok = await copyText(issueUrl, `Copied link to claim #${entry.number}`);
      if (!ok) return;
      copyBtn.classList.add("is-copied");
      window.setTimeout(() => copyBtn.classList.remove("is-copied"), 1400);
    });

    row.append(el("div", { class: "entry-side" }, [
      el("div", { class: "lease" }, [
        el("div", { class: "lease-bar", role: "presentation" }, fill),
        el("div", { class: "lease-text", text: leaseText }),
      ]),
      el("div", { class: "entry-actions" }, [
        el("a", { class: "entry-link", href: issueUrl, target: "_blank", rel: "noopener", text: `Open claim #${entry.number} ↗` }),
        copyBtn,
      ]),
    ]));
    return row;
  }

  function setFilterButton(filter) {
    for (const other of document.querySelectorAll(".filter")) {
      const active = other.dataset.filter === filter;
      other.classList.toggle("is-active", active);
      other.setAttribute("aria-pressed", String(active));
    }
  }

  function renderBoard() {
    if (!state.data) return;
    const entries = Array.isArray(state.data.entries) ? state.data.entries : [];
    const fresh = entries.filter((e) => entryMatches(e, false));
    const stale = entries.filter((e) => entryMatches(e, true));

    const grid = $("board-grid");
    grid.replaceChildren();
    const empty = $("empty");
    const totalFresh = entries.filter((e) => !e.stale).length;
    if (!fresh.length) {
      grid.hidden = true;
      empty.hidden = false;
      const filtered = totalFresh > 0 || state.query.trim() !== "" || state.filter !== "all";
      $("empty-reset").hidden = !filtered || totalFresh === 0;
      if (totalFresh === 0) {
        $("empty-title").textContent = "Board is clear";
        $("empty-text").textContent = "No active workstreams right now. Claim one before you branch so others can see it.";
      } else {
        $("empty-title").textContent = "Nothing matches this view";
        $("empty-text").textContent = "Try another filter or clear the search to see every active claim.";
      }
    } else {
      empty.hidden = true;
      grid.hidden = false;
      fresh.forEach((entry, index) => grid.append(renderEntry(entry, index)));
    }
    $("board-count").textContent = totalFresh
      ? `${fresh.length}/${totalFresh} ${plural(totalFresh, "claim", "claims")}`
      : "0 claims";

    const staleSection = $("stale-section");
    const staleBoard = $("stale-board");
    staleBoard.replaceChildren();
    if (stale.length) {
      staleSection.hidden = false;
      $("stale-count").textContent = `${stale.length} ${plural(stale.length, "lease", "leases")}`;
      stale.forEach((entry, index) => staleBoard.append(renderEntry(entry, index)));
    } else {
      staleSection.hidden = true;
    }

    renderOverlapBanner(entries);
  }

  function renderRecent(data) {
    const items = Array.isArray(data.recently_closed) ? data.recently_closed : [];
    const section = $("recent-section");
    const list = $("recent-list");
    list.replaceChildren();
    if (!items.length) {
      section.hidden = true;
      return;
    }
    section.hidden = false;
    $("recent-count").textContent = `${items.length} in the last 48h`;
    for (const item of items) {
      const author = safeLogin(item.author);
      const metaBits = [item.agent || "unknown"];
      if (author) metaBits.push(`@${author}`);
      metaBits.push(`closed ${formatAge(item.closed_seconds_ago || 0)}`);
      list.append(el("li", { class: "recent-item" }, [
        el("span", { class: "recent-num", text: `#${item.number}` }),
        el("span", { class: "recent-main" }, [
          el("span", { class: "recent-topic", text: item.topic || `#${item.number}` }),
          el("span", { class: "recent-meta", text: metaBits.join(" / ") }),
        ]),
        el("a", { class: "recent-link", href: safeIssueUrl(item), target: "_blank", rel: "noopener", text: "Open ↗" }),
      ]));
    }
  }

  function setUpdatedLabel(text, offline) {
    $("updated-label").textContent = text;
    $("live-pill").classList.toggle("is-offline", Boolean(offline));
  }

  async function loadBoard() {
    try {
      const response = await fetch("./active.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      if (!data || !Array.isArray(data.entries)) throw new Error("invalid active.json");
      state.data = data;
      renderStats(data);
      renderBoard();
      renderRecent(data);
      const stamp = data.generated_at
        ? new Date(data.generated_at).toISOString().slice(11, 16) + " UTC"
        : "just now";
      setUpdatedLabel(`Live / ${stamp}`, false);
      document.documentElement.dataset.boardState = "ready";
    } catch (error) {
      setUpdatedLabel("Board unavailable", true);
      const grid = $("board-grid");
      grid.hidden = false;
      grid.replaceChildren(el("div", {
        class: "loading",
        text: `Could not load active.json (${error.message}). Retrying in 60s. You can also read the GitHub issues labeled active-workstream.`,
      }));
      $("empty").hidden = true;
      document.documentElement.dataset.boardState = "error";
    }
  }

  function switchGuide(name, focusTab) {
    for (const tab of document.querySelectorAll(".guide-tab")) {
      const active = tab.dataset.guide === name;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && focusTab) tab.focus();
    }
    const humans = $("guide-humans");
    const agents = $("guide-agents");
    if (humans) humans.hidden = name !== "humans";
    if (agents) agents.hidden = name !== "agents";
  }

  function bindReveals() {
    const items = [...document.querySelectorAll("[data-reveal]")];
    if (!items.length) return;
    if (reducedMotion || !("IntersectionObserver" in window)) {
      items.forEach((item) => item.classList.add("is-visible"));
      return;
    }
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      }
    }, { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });
    items.forEach((item) => observer.observe(item));
  }

  function bindControls() {
    for (const button of document.querySelectorAll(".filter")) {
      button.addEventListener("click", () => {
        state.filter = button.dataset.filter || "all";
        setFilterButton(state.filter);
        renderBoard();
      });
    }

    const search = $("search");
    search.addEventListener("input", () => {
      state.query = search.value || "";
      renderBoard();
    });

    const reset = $("empty-reset");
    reset.addEventListener("click", () => {
      state.query = "";
      state.filter = "all";
      search.value = "";
      setFilterButton("all");
      renderBoard();
      search.focus();
    });

    for (const button of document.querySelectorAll(".copy-btn")) {
      button.addEventListener("click", async () => {
        const target = $(button.dataset.copy);
        if (!target) return;
        const ok = await copyText(target.textContent, "Copied to clipboard");
        if (!ok) return;
        const original = button.textContent;
        button.textContent = "Done";
        button.classList.add("is-copied");
        window.setTimeout(() => {
          button.textContent = original;
          button.classList.remove("is-copied");
        }, 1500);
      });
    }

    const tabs = [...document.querySelectorAll(".guide-tab")];
    for (const tab of tabs) {
      tab.addEventListener("click", () => switchGuide(tab.dataset.guide, false));
      tab.addEventListener("keydown", (event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const index = tabs.indexOf(tab);
        const next = tabs[(index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
        switchGuide(next.dataset.guide, true);
      });
    }

    document.addEventListener("keydown", (event) => {
      const target = event.target;
      const typing = target instanceof HTMLElement && (
        target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable
      );
      if (event.key === "/" && !typing) {
        event.preventDefault();
        search.focus();
        search.select();
      } else if (event.key === "Escape" && document.activeElement === search && search.value) {
        search.value = "";
        state.query = "";
        renderBoard();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindReveals();
    bindControls();
    if (new URLSearchParams(window.location.search).get("guide") === "agents") switchGuide("agents", false);
    loadBoard();
    window.setInterval(() => {
      if (!document.hidden) loadBoard();
    }, REFRESH_MS);
  });
})();
