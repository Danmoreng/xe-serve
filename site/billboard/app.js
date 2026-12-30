/* xe-serve active workstreams billboard */
(function () {
  "use strict";

  const REFRESH_MS = 60_000;
  const SNAPSHOT_LIVE_MS = 35 * 60_000;
  const VALID_FILTERS = new Set(["all", "active", "review", "blocked", "overlaps"]);
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = {
    data: null,
    lastPayloadText: "",
    filter: "all",
    query: "",
    guide: "humans",
    settled: false,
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

  function safeNumber(value) {
    const n = Number(value);
    return Number.isInteger(n) && n > 0 ? n : null;
  }

  function safeIssueUrl(entry) {
    const num = safeNumber(entry && entry.number);
    const repo = repoSlug();
    const fallback = num ? `https://github.com/${repo}/issues/${num}` : `https://github.com/${repo}/issues`;
    if (
      typeof (entry && entry.url) === "string" &&
      /^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/issues\/\d+(?:[?#].*)?$/.test(entry.url)
    ) {
      return entry.url;
    }
    return fallback;
  }

  function safePrUrl(entry) {
    const pr = safeNumber(entry && entry.pr);
    if (!pr) return null;
    if (
      typeof (entry && entry.pr_url) === "string" &&
      /^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/pull\/\d+(?:[?#].*)?$/.test(entry.pr_url)
    ) {
      return entry.pr_url;
    }
    return `https://github.com/${repoSlug()}/pull/${pr}`;
  }

  function safeLogin(login) {
    return typeof login === "string" && /^[A-Za-z0-9-]{1,39}$/.test(login) ? login : "";
  }

  function parseDateSafe(value) {
    if (!value) return null;
    const d = new Date(value);
    return Number.isNaN(d.getTime()) ? null : d;
  }

  function formatUtcStamp(value, includeDate) {
    const d = parseDateSafe(value);
    if (!d) return "just now";
    const isoStr = d.toISOString();
    return includeDate ? `${isoStr.slice(0, 10)} ${isoStr.slice(11, 16)} UTC` : `${isoStr.slice(11, 16)} UTC`;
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

  function syncUrlState() {
    if (!window.history || !window.history.replaceState) return;
    try {
      const params = new URLSearchParams(window.location.search);
      const q = state.query.trim();
      if (q) params.set("q", q);
      else params.delete("q");
      if (state.filter && state.filter !== "all") params.set("status", state.filter);
      else params.delete("status");
      if (state.guide === "agents") params.set("guide", "agents");
      else params.delete("guide");
      const query = params.toString();
      const next = `${window.location.pathname}${query ? `?${query}` : ""}${window.location.hash}`;
      window.history.replaceState(null, "", next);
    } catch {
      // Ignore history errors on restricted origins.
    }
  }

  function entryMatches(entry, includeStaleOnly) {
    if (Boolean(entry.stale) !== Boolean(includeStaleOnly)) return false;
    if (!includeStaleOnly) {
      if (state.filter === "overlaps") {
        if (!Array.isArray(entry.overlaps) || !entry.overlaps.length) return false;
      } else if (state.filter !== "all" && entry.status !== state.filter) {
        return false;
      }
    }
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

  const countTimers = {};
  const countFrames = {};

  function animateNumber(id, target) {
    const node = $(id);
    if (!node) return;
    const safeTarget = Number.isFinite(target) ? Math.max(0, target) : 0;
    const previous = Number(state.shownCounts[id]) || 0;
    state.shownCounts[id] = safeTarget;
    if (countFrames[id]) {
      cancelAnimationFrame(countFrames[id]);
      delete countFrames[id];
    }
    if (countTimers[id]) {
      window.clearTimeout(countTimers[id]);
      delete countTimers[id];
    }
    if (reducedMotion || document.hidden || previous === safeTarget) {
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
      if (t < 1) {
        countFrames[id] = requestAnimationFrame(tick);
      } else {
        delete countFrames[id];
      }
    }
    countFrames[id] = requestAnimationFrame(tick);
    // Guarantee final value even if RAF is throttled in headless or background tabs.
    countTimers[id] = window.setTimeout(() => {
      if (countFrames[id]) {
        cancelAnimationFrame(countFrames[id]);
        delete countFrames[id];
      }
      node.textContent = String(safeTarget);
      delete countTimers[id];
    }, durationMs + 80);
  }

  function updateTicker(data) {
    const track = $("ticker-track");
    if (!track) return;
    const counts = data.counts || {};
    const stamp = formatUtcStamp(data.generated_at, false);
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
    const copies = reducedMotion ? 1 : 2;
    for (let copy = 0; copy < copies; copy += 1) {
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
    const generated = parseDateSafe(data.generated_at);
    if (generated) {
      const ageMs = Date.now() - generated.getTime();
      const showDate = ageMs > 24 * 3600_000 || ageMs < -3600_000;
      bits.push(`snapshot ${formatUtcStamp(generated, showDate)}`);
    }
    $("board-meta").textContent = bits.join(" / ");
    updateTicker(data);
  }

  function updateFilterCounts(entries) {
    const fresh = entries.filter((e) => !e.stale);
    const counts = {
      all: fresh.length,
      active: fresh.filter((e) => statusLabel(e.status) === "active").length,
      review: fresh.filter((e) => statusLabel(e.status) === "review").length,
      blocked: fresh.filter((e) => statusLabel(e.status) === "blocked").length,
      overlaps: fresh.filter((e) => Array.isArray(e.overlaps) && e.overlaps.length > 0).length,
    };
    const labels = {
      all: "All",
      active: "Active",
      review: "Review",
      blocked: "Blocked",
      overlaps: "Overlaps",
    };
    for (const button of document.querySelectorAll(".filter")) {
      const key = button.dataset.filter;
      if (!key || !(key in labels)) continue;
      if (key === "overlaps") {
        button.hidden = counts.overlaps === 0 && state.filter !== "overlaps";
      }
      const n = counts[key] || 0;
      button.replaceChildren(document.createTextNode(labels[key]));
      if (n > 0) {
        button.append(el("span", { class: "filter-count", text: String(n) }));
      }
    }
  }

  function renderOverlapBanner(entries) {
    const banner = $("overlap-banner");
    banner.replaceChildren();
    const pairs = new Map();
    for (const entry of entries) {
      if (entry.stale) continue;
      const entryNum = safeNumber(entry.number);
      if (!entryNum) continue;
      for (const overlap of entry.overlaps || []) {
        const otherNum = safeNumber(overlap && overlap.number);
        if (!otherNum) continue;
        const a = Math.min(entryNum, otherNum);
        const b = Math.max(entryNum, otherNum);
        const key = `${a}:${b}`;
        if (pairs.has(key)) {
          const existing = pairs.get(key);
          for (const shared of overlap.shared || []) {
            if (!existing.shared.includes(shared)) existing.shared.push(shared);
          }
        } else {
          const entryFirst = entryNum <= otherNum;
          const otherUrl = `https://github.com/${repoSlug()}/issues/${otherNum}`;
          pairs.set(key, {
            a: entryFirst
              ? { number: entryNum, topic: entry.topic, url: safeIssueUrl(entry) }
              : { number: otherNum, topic: overlap.topic, url: otherUrl },
            b: entryFirst
              ? { number: otherNum, topic: overlap.topic, url: otherUrl }
              : { number: entryNum, topic: entry.topic, url: safeIssueUrl(entry) },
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
      el("h3", null, `${pairs.size} overlapping ${plural(pairs.size, "area", "areas")}, coordinate before branching`),
    );
    const list = el("ul");
    for (const pair of pairs.values()) {
      const li = el("li");
      li.append(
        el("a", { href: pair.a.url, target: "_blank", rel: "noopener noreferrer", text: `#${pair.a.number}` }),
        document.createTextNode(` ${pair.a.topic} / `),
        el("a", { href: pair.b.url, target: "_blank", rel: "noopener noreferrer", text: `#${pair.b.number}` }),
        document.createTextNode(` ${pair.b.topic} share `),
        el("strong", { text: pair.shared.join(", ") }),
      );
      list.append(li);
    }
    banner.append(list);
  }

  function filterByArea(area) {
    const nextQuery = state.query.trim().toLowerCase() === area.toLowerCase() ? "" : area;
    state.query = nextQuery;
    state.filter = "all";
    const search = $("search");
    if (search) search.value = nextQuery;
    setFilterButton("all");
    syncUrlState();
    renderBoard();
    if (search) search.focus({ preventScroll: true });
  }

  function renderAreas(areaList) {
    const container = el("div", { class: "areas" });
    const activeQuery = state.query.trim().toLowerCase();
    const visibleLimit = 6;
    let expanded = false;

    function buildChip(area) {
      const selected = activeQuery !== "" && activeQuery === area.toLowerCase();
      const chip = el("button", {
        type: "button",
        class: selected ? "area-chip is-selected" : "area-chip",
        text: area,
        title: selected ? `Clear filter for ${area}` : `Filter board by ${area}`,
        "aria-label": selected ? `Clear filter for area ${area}` : `Filter board by area ${area}`,
        "aria-pressed": String(selected),
      });
      chip.addEventListener("click", () => filterByArea(area));
      return chip;
    }

    function draw() {
      container.replaceChildren();
      const slice = expanded ? areaList : areaList.slice(0, visibleLimit);
      for (const area of slice) container.append(buildChip(area));
      if (areaList.length > visibleLimit) {
        const remaining = areaList.length - visibleLimit;
        const toggle = el("button", {
          type: "button",
          class: "area-chip is-more",
          text: expanded ? "Show less" : `+${remaining} more`,
          "aria-expanded": String(expanded),
        });
        toggle.addEventListener("click", () => {
          expanded = !expanded;
          draw();
        });
        container.append(toggle);
      }
    }

    draw();
    return container;
  }

  function renderEntry(entry, index) {
    const classes = ["entry"];
    if (entry.stale) classes.push("is-stale");
    if ((entry.overlaps || []).length) classes.push("has-overlap");
    const row = el("article", { class: classes.join(" "), "data-status": statusLabel(entry.status) });
    row.style.setProperty("--i", String(index || 0));
    const issueUrl = safeIssueUrl(entry);
    const author = safeLogin(entry.author);
    const num = safeNumber(entry.number) || entry.number;

    row.append(el("div", { class: "entry-index", text: `#${num}` }));

    const main = el("div", { class: "entry-main" });

    const issueRef = el("span", { class: "issue-ref" });
    if (author) {
      issueRef.append(el("span", { class: "author", text: `@${author}` }), document.createTextNode(` / claim #${num}`));
    } else {
      issueRef.textContent = `claim #${num}`;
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

    main.append(el("h3", { class: "topic", text: entry.topic || `Workstream #${num}` }));

    if (Array.isArray(entry.areas) && entry.areas.length) {
      main.append(renderAreas(entry.areas));
    }

    const meta = el("div", { class: "meta-row" });
    if (entry.branch) {
      meta.append(el("span", { class: "meta-chip", text: entry.branch, title: `Branch / worktree: ${entry.branch}` }));
    }
    const prUrl = safePrUrl(entry);
    if (entry.pr && prUrl) {
      meta.append(el("span", { class: "meta-chip" }, [
        el("a", { href: prUrl, target: "_blank", rel: "noopener noreferrer", text: `PR #${safeNumber(entry.pr)}` }),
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
        const otherNum = safeNumber(overlap && overlap.number);
        if (!otherNum) continue;
        if (i) box.append(el("span", { ariaHidden: "true", text: "/" }));
        box.append(
          el("a", {
            href: `https://github.com/${repoSlug()}/issues/${otherNum}`,
            target: "_blank",
            rel: "noopener noreferrer",
            text: `#${otherNum}`,
          }),
          el("span", { text: overlap.topic }),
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
      title: `Copy link to claim #${num}`,
      "aria-label": `Copy link to claim #${num}`,
    }, copyIcon());
    copyBtn.addEventListener("click", async () => {
      const ok = await copyText(issueUrl, `Copied link to claim #${num}`);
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
        el("a", { class: "entry-link", href: issueUrl, target: "_blank", rel: "noopener noreferrer", text: `Open claim #${num} ↗` }),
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
    updateFilterCounts(entries);

    const fresh = entries.filter((e) => entryMatches(e, false));
    const stale = entries.filter((e) => entryMatches(e, true));

    const grid = $("board-grid");
    grid.classList.toggle("is-settled", state.settled);
    grid.replaceChildren();
    const empty = $("empty");
    const totalFresh = entries.filter((e) => !e.stale).length;
    const hasFilter = state.query.trim() !== "" || state.filter !== "all";
    if (!fresh.length) {
      grid.hidden = true;
      empty.hidden = false;
      $("empty-reset").hidden = !hasFilter;
      if (totalFresh === 0 && !hasFilter) {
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
    staleBoard.classList.toggle("is-settled", state.settled);
    staleBoard.replaceChildren();
    if (stale.length) {
      staleSection.hidden = false;
      $("stale-count").textContent = `${stale.length} ${plural(stale.length, "lease", "leases")}`;
      stale.forEach((entry, index) => staleBoard.append(renderEntry(entry, index)));
    } else {
      staleSection.hidden = true;
    }

    renderOverlapBanner(entries);
    state.settled = true;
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
      const links = el("span", { class: "recent-links" });
      const prUrl = safePrUrl(item);
      if (item.pr && prUrl) {
        links.append(el("a", {
          class: "recent-link",
          href: prUrl,
          target: "_blank",
          rel: "noopener noreferrer",
          text: `PR #${safeNumber(item.pr)} ↗`,
        }));
      }
      links.append(el("a", {
        class: "recent-link",
        href: safeIssueUrl(item),
        target: "_blank",
        rel: "noopener noreferrer",
        text: "Open ↗",
      }));
      list.append(el("li", { class: "recent-item" }, [
        el("span", { class: "recent-num", text: `#${safeNumber(item.number) || item.number}` }),
        el("span", { class: "recent-main" }, [
          el("span", { class: "recent-topic", text: item.topic || `#${item.number}` }),
          el("span", { class: "recent-meta", text: metaBits.join(" / ") }),
        ]),
        links,
      ]));
    }
  }

  function setUpdatedLabel(text, offline) {
    $("updated-label").textContent = text;
    $("live-pill").classList.toggle("is-offline", Boolean(offline));
  }

  function updateFreshnessPill(data) {
    const generated = parseDateSafe(data.generated_at);
    if (!generated) {
      setUpdatedLabel("Live / just now", false);
      return;
    }
    const ageMs = Date.now() - generated.getTime();
    if (ageMs >= -5 * 60_000 && ageMs <= SNAPSHOT_LIVE_MS) {
      setUpdatedLabel(`Live / ${formatUtcStamp(generated, false)}`, false);
    } else {
      const showDate = Math.abs(ageMs) > 24 * 3600_000;
      setUpdatedLabel(`Snapshot / ${formatUtcStamp(generated, showDate)}`, false);
    }
  }

  function renderLoadError(error) {
    const grid = $("board-grid");
    grid.hidden = false;
    const retryBtn = el("button", { type: "button", class: "btn btn-outline btn-sm", text: "Retry now" });
    retryBtn.addEventListener("click", () => loadBoard());
    const issuesUrl = `https://github.com/${repoSlug()}/issues?q=is%3Aissue+is%3Aopen+label%3Aactive-workstream`;
    grid.replaceChildren(el("div", { class: "board-error" }, [
      el("h3", { text: "Could not load active.json" }),
      el("p", { text: `${error.message}. Retrying automatically every 60s, or open the claims directly on GitHub.` }),
      el("div", { class: "empty-actions" }, [
        retryBtn,
        el("a", {
          class: "btn btn-solid btn-sm",
          href: issuesUrl,
          target: "_blank",
          rel: "noopener noreferrer",
          text: "Open GitHub claims ↗",
        }),
      ]),
    ]));
    $("empty").hidden = true;
  }

  async function loadBoard() {
    try {
      const response = await fetch("./active.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const rawText = await response.text();
      if (state.data && rawText === state.lastPayloadText) {
        updateFreshnessPill(state.data);
        return;
      }
      const data = JSON.parse(rawText);
      if (!data || !Array.isArray(data.entries)) throw new Error("invalid active.json");
      state.lastPayloadText = rawText;
      state.data = data;
      renderStats(data);
      renderBoard();
      renderRecent(data);
      updateFreshnessPill(data);
      document.documentElement.dataset.boardState = "ready";
    } catch (error) {
      if (state.data) {
        setUpdatedLabel("Offline / retrying", true);
        return;
      }
      setUpdatedLabel("Board unavailable", true);
      renderLoadError(error);
      document.documentElement.dataset.boardState = "error";
    }
  }

  function switchGuide(name, focusTab, syncUrl) {
    const safeName = name === "agents" ? "agents" : "humans";
    state.guide = safeName;
    for (const tab of document.querySelectorAll(".guide-tab")) {
      const active = tab.dataset.guide === safeName;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && focusTab) tab.focus();
    }
    const humans = $("guide-humans");
    const agents = $("guide-agents");
    if (humans) humans.hidden = safeName !== "humans";
    if (agents) agents.hidden = safeName !== "agents";
    if (syncUrl) syncUrlState();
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
        const next = button.dataset.filter || "all";
        state.filter = VALID_FILTERS.has(next) ? next : "all";
        setFilterButton(state.filter);
        syncUrlState();
        renderBoard();
      });
    }

    const search = $("search");
    search.addEventListener("input", () => {
      state.query = search.value || "";
      syncUrlState();
      renderBoard();
    });

    const reset = $("empty-reset");
    reset.addEventListener("click", () => {
      state.query = "";
      state.filter = "all";
      search.value = "";
      setFilterButton("all");
      syncUrlState();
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
      tab.addEventListener("click", () => switchGuide(tab.dataset.guide, false, true));
      tab.addEventListener("keydown", (event) => {
        let nextIndex = -1;
        const index = tabs.indexOf(tab);
        if (event.key === "ArrowRight") nextIndex = (index + 1) % tabs.length;
        else if (event.key === "ArrowLeft") nextIndex = (index - 1 + tabs.length) % tabs.length;
        else if (event.key === "Home") nextIndex = 0;
        else if (event.key === "End") nextIndex = tabs.length - 1;
        if (nextIndex === -1) return;
        event.preventDefault();
        switchGuide(tabs[nextIndex].dataset.guide, true, true);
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
        syncUrlState();
        renderBoard();
      }
    });
  }

  function applyInitialParams() {
    const params = new URLSearchParams(window.location.search);
    if (params.get("guide") === "agents") {
      switchGuide("agents", false, false);
    }
    const q = params.get("q");
    if (q) {
      state.query = q;
      const search = $("search");
      if (search) search.value = q;
    }
    const status = (params.get("status") || "").toLowerCase();
    if (VALID_FILTERS.has(status)) {
      state.filter = status;
      setFilterButton(status);
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindReveals();
    bindControls();
    applyInitialParams();
    loadBoard();
    window.setInterval(() => {
      if (!document.hidden) loadBoard();
    }, REFRESH_MS);
  });
})();
