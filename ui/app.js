(() => {
  const workstationRoot = document.getElementById("workstationRoot");
  const collapseRailBtn = document.getElementById("collapseRailBtn");
  const expandRailBtn = document.getElementById("expandRailBtn");
  const navBackBtn = document.getElementById("navBackBtn");
  const navFwdBtn = document.getElementById("navFwdBtn");
  const searchToggleBtn = document.getElementById("searchToggleBtn");
  const railSearchWrap = document.getElementById("railSearchWrap");
  const convSearchInput = document.getElementById("convSearchInput");
  const newChatBtn = document.getElementById("newChatBtn");
  const pinnedSection = document.getElementById("pinnedSection");
  const pinnedList = document.getElementById("pinnedList");
  const convList = document.getElementById("convList");
  const idleSectionLabel = document.getElementById("idleSectionLabel");
  const filterArchivedBtn = document.getElementById("filterArchivedBtn");
  const archivedCountBadge = document.getElementById("archivedCountBadge");
  const showMoreBtn = document.getElementById("showMoreBtn");

  const convContextMenu = document.getElementById("convContextMenu");
  const ctxSubmenu = document.getElementById("ctxSubmenu");
  const ctxPinLabel = document.getElementById("ctxPinLabel");
  const ctxUnreadLabel = document.getElementById("ctxUnreadLabel");
  const ctxArchiveLabel = document.getElementById("ctxArchiveLabel");

  const activeConvTitle = document.getElementById("activeConvTitle");
  const topGpuPill = document.getElementById("topGpuPill");
  const ollamaDot = document.getElementById("ollamaDot");
  const modelLabel = document.getElementById("modelLabel");
  const gpuSummary = document.getElementById("gpuSummary");

  const chatStream = document.getElementById("chatStream");
  const welcomeBlock = document.getElementById("welcomeBlock");
  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");
  const sendBtn = document.getElementById("sendBtn");
  const stopBtn = document.getElementById("stopBtn");
  const attachBtn = document.getElementById("attachBtn");
  const thinkToggleBtn = document.getElementById("thinkToggleBtn");
  const fileInput = document.getElementById("fileInput");
  const attachmentTray = document.getElementById("attachmentTray");
  const dropOverlay = document.getElementById("dropOverlay");

  const openKnowledgeBtn = document.getElementById("openKnowledgeBtn");
  const openMemoryBtn = document.getElementById("openMemoryBtn");
  const kbCountBadge = document.getElementById("kbCountBadge");
  const memCountBadge = document.getElementById("memCountBadge");
  const knowledgeModal = document.getElementById("knowledgeModal");
  const memoryModal = document.getElementById("memoryModal");
  const kbUploadBtn = document.getElementById("kbUploadBtn");
  const kbFileInput = document.getElementById("kbFileInput");
  const kbUploadStatus = document.getElementById("kbUploadStatus");
  const kbDocList = document.getElementById("kbDocList");
  const addLessonForm = document.getElementById("addLessonForm");
  const lessonInput = document.getElementById("lessonInput");
  const lessonList = document.getElementById("lessonList");
  const addNoteForm = document.getElementById("addNoteForm");
  const noteInput = document.getElementById("noteInput");
  const noteList = document.getElementById("noteList");
  const sandboxModalList = document.getElementById("sandboxModalList");
  const toastMsg = document.getElementById("toastMsg");

  const INITIAL_VISIBLE_IDLE = 6;
  let isBusy = false;
  let activeAbortController = null;
  let userStopped = false;
  let deepThinkEnabled = false;
  let stagedAttachments = [];
  let activeConversationId = null;
  let allConversations = [];
  let includeArchived = false;
  let archivedCount = 0;
  let showAllIdle = false;
  let searchQuery = "";
  let contextTargetConv = null;
  let activeSubmenuAction = null;
  let submenuCloseTimer = null;

  // Back / Forward navigation stack
  let navStack = [];
  let navIndex = -1;

  function showToast(text, isError = false) {
    toastMsg.textContent = text;
    toastMsg.classList.toggle("is-error", Boolean(isError));
    toastMsg.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      toastMsg.hidden = true;
    }, isError ? 3400 : 2200);
  }

  async function extractErrorMessage(res) {
    try {
      const data = await res.json();
      if (data && data.error) return String(data.error);
    } catch {}
    return `HTTP ${res.status}`;
  }

  async function copyTextToClipboard(text) {
    const value = String(text ?? "");
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(value);
        return true;
      } catch {
        // Fallback below when clipboard API is blocked (HTTP / unfocused tab / permission denied)
      }
    }
    const ta = document.createElement("textarea");
    ta.value = value;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    ta.style.top = "0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    ta.remove();
    return ok;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(text) {
    let out = escapeHtml(text);
    out = out.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img src="$2" alt="$1" loading="lazy" />');
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    out = out.replace(
      /\[([^\]]+)\]\(((?:https?:\/\/|\/api\/sandbox\/)[^\s)]+)\)/g,
      '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    return out;
  }

  function renderTable(tableLines) {
    const rows = tableLines
      .map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()))
      .filter((r) => r.length > 0);
    if (rows.length < 2) return tableLines.map((l) => `<p>${formatInline(l)}</p>`).join("");
    const head = rows[0];
    const bodyRows = rows.slice(1).filter((r) => !r.every((c) => /^[-:\s]+$/.test(c)));
    const thead = `<thead><tr>${head.map((h) => `<th>${formatInline(h)}</th>`).join("")}</tr></thead>`;
    const tbody = `<tbody>${bodyRows
      .map((r) => `<tr>${r.map((c) => `<td>${formatInline(c)}</td>`).join("")}</tr>`)
      .join("")}</tbody>`;
    return `<table>${thead}${tbody}</table>`;
  }

  function renderMarkdown(md) {
    if (!md) return "";
    const codeBlocks = [];
    const placeholderMd = String(md).replace(/```([\w+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(
        `<div class="code-block">` +
          `<div class="code-bar"><span>${escapeHtml(lang || "code")}</span><button type="button" class="copy-btn">Sao chép</button></div>` +
          `<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>` +
        `</div>`
      );
      return `@@CODEBLOCK_${idx}@@`;
    });

    const lines = placeholderMd.split(/\r?\n/);
    const html = [];
    let inUl = false;
    let inOl = false;
    let tableBuf = [];

    const closeLists = () => {
      if (inUl) { html.push("</ul>"); inUl = false; }
      if (inOl) { html.push("</ol>"); inOl = false; }
    };
    const flushTable = () => {
      if (tableBuf.length) {
        html.push(renderTable(tableBuf));
        tableBuf = [];
      }
    };

    for (const raw of lines) {
      const trimmed = raw.trim();
      if (trimmed.startsWith("|") && trimmed.endsWith("|") && trimmed.length > 2) {
        closeLists();
        tableBuf.push(trimmed);
        continue;
      }
      flushTable();

      const cbMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (cbMatch) {
        closeLists();
        html.push(codeBlocks[Number(cbMatch[1])]);
        continue;
      }
      if (!trimmed) {
        closeLists();
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        closeLists();
        const lv = hMatch[1].length;
        html.push(`<h${lv}>${formatInline(hMatch[2])}</h${lv}>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*+]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) { html.push("</ol>"); inOl = false; }
        if (!inUl) { html.push("<ul>"); inUl = true; }
        html.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (inUl) { html.push("</ul>"); inUl = false; }
        if (!inOl) { html.push("<ol>"); inOl = true; }
        html.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }
      closeLists();
      html.push(`<p>${formatInline(raw)}</p>`);
    }
    flushTable();
    closeLists();
    return html.join("");
  }

  function scrollToBottom() {
    chatStream.scrollTop = chatStream.scrollHeight;
  }

  /* --- Conversation Sidebar Rendering & Actions --- */
  function updateNavButtons() {
    navBackBtn.disabled = navIndex <= 0;
    navFwdBtn.disabled = navIndex < 0 || navIndex >= navStack.length - 1;
  }

  function pushNavHistory(cid) {
    if (!cid) return;
    if (navStack[navIndex] === cid) return;
    navStack = navStack.slice(0, navIndex + 1);
    navStack.push(cid);
    navIndex = navStack.length - 1;
    updateNavButtons();
  }

  function buildConvRow(c) {
    const li = document.createElement("li");
    li.className = "conv-item" +
      (c.id === activeConversationId ? " is-active" : "") +
      (c.unread ? " is-unread" : "") +
      (c.archived ? " is-archived" : "");
    li.dataset.id = c.id;

    if (c.unread) {
      const dot = document.createElement("span");
      dot.className = "unread-dot";
      dot.title = "Chưa đọc";
      li.appendChild(dot);
    }

    const titleSpan = document.createElement("span");
    titleSpan.className = "conv-title-text";
    titleSpan.textContent = c.title || "Cuộc trò chuyện mới";
    li.appendChild(titleSpan);

    const actions = document.createElement("span");
    actions.className = "conv-row-actions";
    actions.innerHTML =
      `<button type="button" class="row-act-btn act-archive" title="${c.archived ? "Bỏ lưu trữ" : "Archive (Ctrl+Alt+A)"}">` +
        `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="4" rx="1"/><path d="M5 8v11a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8"/><path d="M10 12h4"/></svg>` +
      `</button>` +
      `<button type="button" class="row-act-btn act-delete" title="Xóa hội thoại">` +
        `<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6M14 11v6"/></svg>` +
      `</button>` +
      `<button type="button" class="row-act-btn act-more" title="Tùy chọn hội thoại">` +
        `<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor"><circle cx="12" cy="5" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="12" cy="19" r="1.7"/></svg>` +
      `</button>`;
    li.appendChild(actions);

    li.addEventListener("click", (e) => {
      if (e.target.closest(".row-act-btn") || e.target.closest(".conv-rename-input")) return;
      selectConversation(c.id, true);
    });

    li.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      openContextMenu(c, e.clientX, e.clientY, li);
    });

    actions.querySelector(".act-archive").addEventListener("click", (e) => {
      e.stopPropagation();
      runConvAction("archive", { id: c.id });
    });

    actions.querySelector(".act-delete").addEventListener("click", (e) => {
      e.stopPropagation();
      runConvAction("delete", { id: c.id });
    });

    actions.querySelector(".act-more").addEventListener("click", (e) => {
      e.stopPropagation();
      const rect = e.currentTarget.getBoundingClientRect();
      openContextMenu(c, rect.right + 4, rect.top, li);
    });

    return li;
  }

  function renderConversationLists() {
    const pinned = allConversations.filter((c) => c.pinned);
    const idle = allConversations.filter((c) => !c.pinned);

    pinnedSection.hidden = pinned.length === 0;
    pinnedList.innerHTML = "";
    pinned.forEach((c) => pinnedList.appendChild(buildConvRow(c)));

    idleSectionLabel.textContent = includeArchived ? "Idle & Archived" : "Idle";
    filterArchivedBtn.classList.toggle("is-active", includeArchived);
    if (archivedCountBadge) {
      archivedCountBadge.textContent = String(archivedCount);
      archivedCountBadge.hidden = archivedCount === 0;
    }

    convList.innerHTML = "";
    const visibleIdle = showAllIdle ? idle : idle.slice(0, INITIAL_VISIBLE_IDLE);
    visibleIdle.forEach((c) => convList.appendChild(buildConvRow(c)));

    const hiddenCount = idle.length - INITIAL_VISIBLE_IDLE;
    if (hiddenCount > 0) {
      showMoreBtn.hidden = false;
      showMoreBtn.textContent = showAllIdle ? "Show Less" : `Show ${hiddenCount} More`;
    } else {
      showMoreBtn.hidden = true;
    }
  }

  async function refreshConversations() {
    try {
      const url = `/api/conversations?archived=${includeArchived ? "1" : "0"}&q=${encodeURIComponent(searchQuery)}`;
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) {
        showToast(`Không tải được danh sách hội thoại (${await extractErrorMessage(res)})`, true);
        return;
      }
      const data = await res.json();
      allConversations = data.conversations || [];
      archivedCount = Number(data.archived_count || 0);
      if (!activeConversationId) {
        activeConversationId = data.active_id || (allConversations[0] && allConversations[0].id);
      }
      renderConversationLists();
    } catch (err) {
      showToast(`Lỗi kết nối khi tải hội thoại: ${err.message}`, true);
    }
  }

  function renderMessagesForConversation(conv) {
    activeConversationId = conv.id;
    activeConvTitle.textContent = conv.title || "Cuộc trò chuyện mới";
    chatStream.querySelectorAll(".msg-row").forEach((n) => n.remove());

    const msgs = conv.messages || [];
    if (!msgs.length) {
      welcomeBlock.style.display = "block";
      return;
    }
    welcomeBlock.style.display = "none";
    for (const m of msgs) {
      if (m.role === "user") {
        appendUserMessage(m.content);
      } else {
        const row = document.createElement("div");
        row.className = "msg-row msg-ai";
        row.innerHTML = `<div class="prose">${renderMarkdown(m.content)}</div><div class="artifacts-wrap" hidden></div>`;
        chatStream.appendChild(row);
        if (m.artifacts && m.artifacts.length) {
          renderArtifactsIntoRow(row, m.artifacts);
        }
      }
    }
    scrollToBottom();
  }

  async function selectConversation(cid, recordHistory = true) {
    if (!cid || isBusy) return;
    try {
      const res = await fetch("/api/conversations/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "select",
          id: cid,
          include_archived: includeArchived,
          q: searchQuery,
        }),
      });
      if (!res.ok) {
        showToast(`Không mở được hội thoại (${await extractErrorMessage(res)})`, true);
        return;
      }
      const data = await res.json();
      if (data.conversation) {
        renderMessagesForConversation(data.conversation);
        if (recordHistory) pushNavHistory(data.conversation.id);
      }
      if (data.summary) {
        allConversations = data.summary.conversations || [];
        archivedCount = Number(data.summary.archived_count || 0);
        renderConversationLists();
      }
    } catch (err) {
      showToast(`Lỗi kết nối khi mở hội thoại: ${err.message}`, true);
    }
  }

  async function runConvAction(action, extra = {}) {
    closeContextMenu();
    const targetId = extra.id;
    const prevActiveId = activeConversationId;
    try {
      const res = await fetch("/api/conversations/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action,
          include_archived: includeArchived,
          q: searchQuery,
          ...extra,
        }),
      });
      if (!res.ok) {
        showToast(`Thao tác ${action} thất bại: ${await extractErrorMessage(res)}`, true);
        return null;
      }
      const data = await res.json();
      if (data.summary) {
        allConversations = data.summary.conversations || [];
        archivedCount = Number(data.summary.archived_count || 0);
      }
      const updated = data.conversation || null;
      if (action === "new" || action === "fork" || action === "split") {
        if (updated) {
          renderMessagesForConversation(updated);
          pushNavHistory(updated.id);
        }
      } else if (action === "delete") {
        if (updated && (targetId === prevActiveId || updated.id !== prevActiveId)) {
          renderMessagesForConversation(updated);
          pushNavHistory(updated.id);
        }
      } else if (updated && updated.id === activeConversationId) {
        if (updated.archived && !includeArchived) {
          const nextId = data.summary?.active_id;
          if (nextId && nextId !== updated.id) {
            await selectConversation(nextId, true);
          } else {
            await runConvAction("new");
          }
        } else {
          activeConvTitle.textContent = updated.title;
        }
      }
      renderConversationLists();

      if (action === "rename") showToast("Đã đổi tên hội thoại");
      if (action === "pin") showToast(updated?.pinned ? "Đã ghim hội thoại" : "Đã bỏ ghim hội thoại");
      if (action === "unread") showToast(updated?.unread ? "Đã đánh dấu chưa đọc" : "Đã đánh dấu đã đọc");
      if (action === "fork") showToast("Đã tách nhánh hội thoại (Fork)");
      if (action === "split") {
        if (extra._toastOverride) {
          showToast(extra._toastOverride);
        } else {
          showToast("Đã tách sang hội thoại mới (Split)");
        }
      }
      if (action === "archive") {
        showToast(updated?.archived ? "Đã lưu trữ hội thoại" : "Đã khôi phục hội thoại khỏi lưu trữ");
      }
      if (action === "delete") showToast("Đã xóa hội thoại");
      return data;
    } catch (err) {
      showToast(`Lỗi kết nối khi thực hiện ${action}: ${err.message}`, true);
      return null;
    }
  }

  /* --- Context Menu & Submenus (Rename, Pin, Mark Unread, Copy, Fork, Split, Archive, Delete) --- */
  function hideSubmenu() {
    clearTimeout(submenuCloseTimer);
    activeSubmenuAction = null;
    if (ctxSubmenu) {
      ctxSubmenu.hidden = true;
      ctxSubmenu.innerHTML = "";
    }
    convContextMenu.querySelectorAll(".has-submenu").forEach((el) => {
      el.classList.remove("is-submenu-open");
      el.setAttribute("aria-expanded", "false");
    });
  }

  function scheduleHideSubmenu() {
    clearTimeout(submenuCloseTimer);
    submenuCloseTimer = setTimeout(hideSubmenu, 140);
  }

  function buildSubmenuItems(action, conv) {
    const count = Number(conv.message_count || 0);
    if (action === "copy") {
      return [
        { subAction: "copy-markdown", label: "Copy Markdown", hint: "Định dạng # tiêu đề & nội dung" },
        { subAction: "copy-text", label: "Copy Text", hint: "Văn bản thuần dễ dán" },
        { subAction: "copy-json", label: "Copy JSON", hint: "Dữ liệu cấu trúc đầy đủ" },
        { subAction: "copy-title", label: "Copy Title", hint: "Chỉ sao chép tiêu đề" },
        { divider: true },
        { subAction: "export-md", label: "Export .md file", hint: "Tải xuống tệp Markdown" },
      ];
    }
    if (action === "fork") {
      const canForkPrev = count >= 4;
      return [
        { subAction: "fork-full", label: "Fork toàn bộ", hint: `${count} tin nhắn` },
        {
          subAction: "fork-prev",
          label: "Fork đến lượt trước",
          hint: canForkPrev ? "Bỏ lượt trao đổi cuối" : "Cần ít nhất 2 lượt",
          disabled: !canForkPrev,
        },
      ];
    }
    if (action === "split") {
      const canSplitTurns = count > 2;
      return [
        {
          subAction: "split-last",
          label: "Tách lượt cuối",
          hint: canSplitTurns ? "Chuyển cặp cuối sang mới" : (count === 0 ? "Hội thoại trống" : "Chỉ có 1 lượt — tạo bản tách"),
          disabled: count === 0,
        },
        {
          subAction: "split-half",
          label: "Tách đôi (50/50)",
          hint: canSplitTurns ? "Chia đều theo lượt trao đổi" : "Cần ít nhất 2 lượt",
          disabled: !canSplitTurns,
        },
      ];
    }
    return [];
  }

  function openSubmenu(action, anchorBtn) {
    if (!contextTargetConv || !ctxSubmenu) return;
    clearTimeout(submenuCloseTimer);
    if (activeSubmenuAction === action && !ctxSubmenu.hidden) return;

    const items = buildSubmenuItems(action, contextTargetConv);
    if (!items.length) return;

    convContextMenu.querySelectorAll(".has-submenu").forEach((el) => {
      const isMatch = el === anchorBtn;
      el.classList.toggle("is-submenu-open", isMatch);
      el.setAttribute("aria-expanded", String(isMatch));
    });

    activeSubmenuAction = action;
    ctxSubmenu.innerHTML = items.map((it) => {
      if (it.divider) return `<div class="ctx-divider"></div>`;
      return (
        `<button type="button" class="ctx-item" data-sub-action="${it.subAction}"${it.disabled ? " disabled" : ""}>` +
          `<span class="ctx-sub-stack">` +
            `<span>${escapeHtml(it.label)}</span>` +
            (it.hint ? `<span class="ctx-sub-hint">${escapeHtml(it.hint)}</span>` : "") +
          `</span>` +
        `</button>`
      );
    }).join("");

    ctxSubmenu.hidden = false;
    ctxSubmenu.style.left = "0px";
    ctxSubmenu.style.top = "0px";

    const anchorRect = anchorBtn.getBoundingClientRect();
    const subRect = ctxSubmenu.getBoundingClientRect();
    const subW = subRect.width || 216;
    const subH = subRect.height || 140;

    let left = anchorRect.right + 4;
    if (left + subW > window.innerWidth - 10) {
      left = Math.max(8, anchorRect.left - subW - 4);
    }
    let top = anchorRect.top - 4;
    if (top + subH > window.innerHeight - 10) {
      top = Math.max(8, window.innerHeight - subH - 10);
    }
    ctxSubmenu.style.left = `${left}px`;
    ctxSubmenu.style.top = `${top}px`;
  }

  function openContextMenu(conv, x, y, rowEl) {
    closeContextMenu();
    contextTargetConv = conv;
    rowEl.classList.add("menu-open");

    ctxPinLabel.textContent = conv.pinned ? "Unpin" : "Pin";
    ctxUnreadLabel.textContent = conv.unread ? "Mark Read" : "Mark Unread";
    ctxArchiveLabel.textContent = conv.archived ? "Unarchive" : "Archive";

    convContextMenu.hidden = false;
    const menuRect = convContextMenu.getBoundingClientRect();
    const menuW = menuRect.width || 228;
    const menuH = menuRect.height || 290;
    const left = Math.min(x, window.innerWidth - menuW - 10);
    const top = Math.min(y, window.innerHeight - menuH - 10);
    convContextMenu.style.left = Math.max(8, left) + "px";
    convContextMenu.style.top = Math.max(8, top) + "px";
  }

  function closeContextMenu() {
    hideSubmenu();
    convContextMenu.hidden = true;
    document.querySelectorAll(".conv-item.menu-open").forEach((el) => el.classList.remove("menu-open"));
    contextTargetConv = null;
  }

  function startInlineRename(conv) {
    closeContextMenu();
    const row = document.querySelector(`.conv-item[data-id="${conv.id}"]`);
    if (!row) return;
    const titleSpan = row.querySelector(".conv-title-text");
    if (!titleSpan) return;

    const input = document.createElement("input");
    input.type = "text";
    input.className = "conv-rename-input";
    input.value = conv.title;
    titleSpan.replaceWith(input);
    input.focus();
    input.select();

    let committed = false;
    const commit = async () => {
      if (committed) return;
      committed = true;
      const val = input.value.trim();
      if (val && val !== conv.title) {
        await runConvAction("rename", { id: conv.id, title: val });
      } else {
        renderConversationLists();
      }
    };

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); commit(); }
      if (e.key === "Escape") { committed = true; renderConversationLists(); }
    });
    input.addEventListener("blur", commit);
  }

  async function handleCopySubAction(subAction, target) {
    closeContextMenu();
    if (subAction === "copy-title") {
      const ok = await copyTextToClipboard(target.title || "");
      showToast(ok ? "Đã sao chép tiêu đề hội thoại" : "Trình duyệt chặn sao chép clipboard", !ok);
      return;
    }
    const fmt = subAction === "copy-text"
      ? "text"
      : subAction === "copy-json"
        ? "json"
        : "markdown";
    try {
      const res = await fetch(`/api/conversations/${encodeURIComponent(target.id)}/export?format=${fmt}`, {
        cache: "no-store",
      });
      if (!res.ok) {
        showToast(`Xuất hội thoại thất bại: ${await extractErrorMessage(res)}`, true);
        return;
      }
      const data = await res.json();
      const content = String(data.content ?? data.markdown ?? "");
      if (subAction === "export-md") {
        const safeName = (target.title || "conversation")
          .replace(/[<>:"/\\|?*\x00-\x1f]/g, "_")
          .trim()
          .slice(0, 60) || "conversation";
        const blob = new Blob([content || `# ${target.title || "Hội thoại"}\n`], {
          type: "text/markdown;charset=utf-8",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${safeName}.md`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        showToast("Đã xuất tệp Markdown (.md)");
        return;
      }
      const ok = await copyTextToClipboard(content || target.title || "");
      const label = fmt === "json" ? "JSON" : fmt === "text" ? "văn bản" : "Markdown";
      showToast(ok ? `Đã sao chép ${label} hội thoại` : "Trình duyệt chặn sao chép clipboard", !ok);
    } catch (err) {
      showToast(`Lỗi khi sao chép hội thoại: ${err.message}`, true);
    }
  }

  convContextMenu.addEventListener("mouseover", (e) => {
    const btn = e.target.closest(".ctx-item");
    if (!btn || !contextTargetConv) return;
    if (btn.classList.contains("has-submenu")) {
      openSubmenu(btn.dataset.action, btn);
    } else {
      scheduleHideSubmenu();
    }
  });

  convContextMenu.addEventListener("mouseleave", () => {
    scheduleHideSubmenu();
  });

  if (ctxSubmenu) {
    ctxSubmenu.addEventListener("mouseenter", () => {
      clearTimeout(submenuCloseTimer);
    });
    ctxSubmenu.addEventListener("mouseleave", () => {
      scheduleHideSubmenu();
    });
    ctxSubmenu.addEventListener("click", async (e) => {
      e.stopPropagation();
      const btn = e.target.closest(".ctx-item");
      if (!btn || btn.disabled || !contextTargetConv) return;
      const subAction = btn.dataset.subAction;
      const target = contextTargetConv;
      const count = Number(target.message_count || 0);

      if (subAction.startsWith("copy-") || subAction === "export-md") {
        await handleCopySubAction(subAction, target);
      } else if (subAction === "fork-full") {
        await runConvAction("fork", { id: target.id });
      } else if (subAction === "fork-prev") {
        if (count < 4) {
          showToast("Hội thoại cần ít nhất 2 lượt trao đổi để rẽ nhánh trước đó.", true);
          return;
        }
        await runConvAction("fork", { id: target.id, msg_index: Math.max(1, count - 3) });
      } else if (subAction === "split-last") {
        if (count === 0) {
          showToast("Hội thoại trống, chưa có tin nhắn để tách (Split).", true);
          return;
        }
        const msg = count <= 2
          ? "Hội thoại chỉ có 1 lượt — đã tách bản sao sang hội thoại mới."
          : "Đã tách lượt cuối sang hội thoại mới (Split).";
        await runConvAction("split", { id: target.id, _toastOverride: msg });
      } else if (subAction === "split-half") {
        if (count <= 2) {
          showToast("Hội thoại cần ít nhất 2 lượt trao đổi để tách đôi.", true);
          return;
        }
        let cut = Math.floor(count / 2);
        if (cut % 2 === 1) cut += 1;
        cut = Math.max(2, Math.min(count - 2, cut));
        await runConvAction("split", {
          id: target.id,
          msg_index: cut,
          _toastOverride: "Đã tách đôi hội thoại (Split 50/50).",
        });
      }
    });
  }

  convContextMenu.addEventListener("click", async (e) => {
    e.stopPropagation();
    const btn = e.target.closest(".ctx-item");
    if (!btn || !contextTargetConv) return;
    const act = btn.dataset.action;
    const target = contextTargetConv;

    if (act === "rename") {
      startInlineRename(target);
    } else if (act === "copy" || act === "fork" || act === "split") {
      openSubmenu(act, btn);
    } else {
      await runConvAction(act, { id: target.id });
    }
  });

  window.addEventListener("click", (e) => {
    if (!e.target.closest("#convContextMenu") && !e.target.closest("#ctxSubmenu")) {
      closeContextMenu();
    }
  });
  window.addEventListener("resize", closeContextMenu);
  document.querySelector(".conv-sections")?.addEventListener("scroll", closeContextMenu, { passive: true });

  /* --- Keyboard Shortcuts matching screenshot (Alt+Shift+P, Ctrl+Alt+A, Ctrl+K, Escape) --- */
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !convContextMenu.hidden) {
      e.preventDefault();
      closeContextMenu();
      return;
    }
    const keyLower = (e.key || "").toLowerCase();
    const shortcutTargetId = (contextTargetConv && !convContextMenu.hidden)
      ? contextTargetConv.id
      : activeConversationId;
    if (e.altKey && e.shiftKey && (e.code === "KeyP" || keyLower === "p")) {
      e.preventDefault();
      if (shortcutTargetId) runConvAction("pin", { id: shortcutTargetId });
    } else if (e.ctrlKey && e.altKey && (e.code === "KeyA" || keyLower === "a")) {
      e.preventDefault();
      if (shortcutTargetId) runConvAction("archive", { id: shortcutTargetId });
    } else if (e.ctrlKey && (e.code === "KeyK" || keyLower === "k")) {
      e.preventDefault();
      railSearchWrap.hidden = !railSearchWrap.hidden;
      if (!railSearchWrap.hidden) convSearchInput.focus();
    }
  });

  /* --- Sidebar Controls --- */
  collapseRailBtn.addEventListener("click", () => {
    workstationRoot.classList.add("rail-collapsed");
    expandRailBtn.hidden = false;
  });
  expandRailBtn.addEventListener("click", () => {
    workstationRoot.classList.remove("rail-collapsed");
    expandRailBtn.hidden = true;
  });
  navBackBtn.addEventListener("click", () => {
    if (navIndex > 0) {
      navIndex--;
      updateNavButtons();
      selectConversation(navStack[navIndex], false);
    }
  });
  navFwdBtn.addEventListener("click", () => {
    if (navIndex < navStack.length - 1) {
      navIndex++;
      updateNavButtons();
      selectConversation(navStack[navIndex], false);
    }
  });
  searchToggleBtn.addEventListener("click", () => {
    railSearchWrap.hidden = !railSearchWrap.hidden;
    if (!railSearchWrap.hidden) {
      convSearchInput.focus();
    } else {
      convSearchInput.value = "";
      searchQuery = "";
      refreshConversations();
    }
  });
  convSearchInput.addEventListener("input", () => {
    searchQuery = convSearchInput.value.trim();
    refreshConversations();
  });
  filterArchivedBtn.addEventListener("click", () => {
    includeArchived = !includeArchived;
    refreshConversations();
  });
  showMoreBtn.addEventListener("click", () => {
    showAllIdle = !showAllIdle;
    renderConversationLists();
  });
  newChatBtn.addEventListener("click", () => {
    if (!isBusy) runConvAction("new");
    messageInput.focus();
  });

  /* --- Streaming Chat & Inline Approval --- */
  const IMAGE_EXT_RE = /\.(png|jpe?g|webp|bmp|gif|tiff?)$/i;

  function isImageFilename(name) {
    return IMAGE_EXT_RE.test(String(name || "").trim());
  }

  function extractAttachedImagesFromText(text) {
    const raw = String(text || "");
    const m = raw.match(/\[Tệp đính kèm đã lưu trong workspace\/sandbox:\s*([^\]]+)\]/i);
    if (!m) return { cleanText: raw, images: [] };
    const names = m[1].split(",").map((s) => s.trim()).filter(Boolean);
    const images = names.filter(isImageFilename).map((rel) => ({ name: rel.split("/").pop(), rel_path: rel }));
    const cleanText = raw.replace(m[0], "").trim();
    return { cleanText, images };
  }

  function appendUserMessage(text, attachedImages = []) {
    welcomeBlock.style.display = "none";
    const row = document.createElement("div");
    row.className = "msg-row msg-user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";

    const parsed = extractAttachedImagesFromText(text);
    const seen = new Set();
    const images = [];
    for (const img of [...(attachedImages || []), ...parsed.images]) {
      if (!img || !img.rel_path || seen.has(img.rel_path)) continue;
      if (!isImageFilename(img.rel_path)) continue;
      seen.add(img.rel_path);
      images.push(img);
    }

    if (images.length) {
      const grid = document.createElement("div");
      grid.className = "user-img-grid";
      for (const img of images) {
        const link = document.createElement("a");
        link.href = `/api/sandbox/${encodeURIComponent(img.rel_path)}`;
        link.target = "_blank";
        link.rel = "noopener";
        link.className = "user-attach-link";
        const el = document.createElement("img");
        el.className = "user-attach-img";
        el.src = `/api/sandbox/${encodeURIComponent(img.rel_path)}?t=${Date.now()}`;
        el.alt = img.name || img.rel_path;
        el.loading = "lazy";
        link.appendChild(el);
        grid.appendChild(link);
      }
      bubble.appendChild(grid);
    }

    const displayBody = images.length ? parsed.cleanText : String(text || "");
    if (displayBody) {
      const textEl = document.createElement("div");
      textEl.className = "bubble-text";
      textEl.textContent = displayBody;
      bubble.appendChild(textEl);
    }

    row.appendChild(bubble);
    chatStream.appendChild(row);
    scrollToBottom();
  }

  function createStreamingAiRow() {
    const row = document.createElement("div");
    row.className = "msg-row msg-ai";
    row.innerHTML =
      `<div class="step-badges"></div>` +
      `<details class="thought-box" hidden><summary>Đang suy luận...</summary><div class="thought-content"></div></details>` +
      `<div class="thinking-line"><span class="pulse-dot"></span><span class="thinking-text">Đang phân tích yêu cầu...</span></div>` +
      `<div class="approval-slot"></div>` +
      `<div class="prose"></div>` +
      `<div class="artifacts-wrap" hidden></div>`;
    chatStream.appendChild(row);
    scrollToBottom();
    return row;
  }

  async function resolveApproval(approvalId, approved, cardEl) {
    cardEl.querySelectorAll("button").forEach((b) => (b.disabled = true));
    try {
      await fetch("/api/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: approvalId, approved }),
      });
      cardEl.innerHTML = `<p class="approval-title">${approved ? "Đã đồng ý chạy lệnh trên máy..." : "Đã bỏ qua lệnh này."}</p>`;
    } catch (err) {
      cardEl.innerHTML = `<p class="approval-title">Lỗi phản hồi xác nhận: ${escapeHtml(err.message)}</p>`;
    }
  }

  function mountApprovalCard(row, pending) {
    const slot = row.querySelector(".approval-slot");
    if (!slot || !pending) return;
    const cmdText = (pending.commands || []).join("\n");
    const card = document.createElement("div");
    card.className = "approval-card";
    card.innerHTML =
      `<p class="approval-title">LocalAI muốn chạy lệnh sau trên máy của bạn:</p>` +
      `<pre class="approval-cmd">${escapeHtml(cmdText)}</pre>` +
      `<div class="approval-actions">` +
        `<button type="button" class="btn-approve">Chạy lệnh</button>` +
        `<button type="button" class="btn-reject">Bỏ qua</button>` +
      `</div>`;
    card.querySelector(".btn-approve").addEventListener("click", () => resolveApproval(pending.id, true, card));
    card.querySelector(".btn-reject").addEventListener("click", () => resolveApproval(pending.id, false, card));
    slot.innerHTML = "";
    slot.appendChild(card);
    card.querySelector(".btn-approve").focus();
    scrollToBottom();
  }

  function renderArtifactsIntoRow(row, files) {
    const wrap = row.querySelector(".artifacts-wrap");
    if (!wrap || !files || !files.length) return;
    const hasPptx = files.some((f) => f.name.toLowerCase().endsWith(".pptx"));
    const visible = files.filter((f) => !(hasPptx && f.name.toLowerCase().endsWith(".json")));
    if (!visible.length) return;

    const images = visible.filter((f) => f.is_image);
    const docs = visible.filter((f) => !f.is_image);
    let html = "";
    for (const img of images) {
      html += `<img class="artifact-img" src="/api/sandbox/${encodeURIComponent(img.rel_path)}?t=${Date.now()}" alt="${escapeHtml(img.name)}" />`;
    }
    if (docs.length) {
      html += `<div class="artifact-cards">` +
        docs.map((d) =>
          `<a class="artifact-pill" href="/api/sandbox/${encodeURIComponent(d.rel_path)}" target="_blank">` +
            `<span>📄 ${escapeHtml(d.name)}</span><span class="drawer-meta">${d.size_kb} KB</span>` +
          `</a>`
        ).join("") +
        `</div>`;
    }
    wrap.innerHTML = html;
    wrap.hidden = false;
    scrollToBottom();
  }

  function setBusyState(busy) {
    isBusy = busy;
    sendBtn.hidden = busy;
    sendBtn.disabled = busy;
    if (stopBtn) {
      stopBtn.hidden = !busy;
      stopBtn.disabled = false;
    }
  }

  function stopActiveStream() {
    if (!isBusy) return;
    userStopped = true;
    if (stopBtn) stopBtn.disabled = true;
    if (activeAbortController) {
      try { activeAbortController.abort(); } catch {}
    }
    fetch("/api/chat/stop", { method: "POST" }).catch(() => {});
  }

  if (stopBtn) {
    stopBtn.addEventListener("click", stopActiveStream);
  }

  async function sendMessage(rawText) {
    let text = String(rawText || "").trim();
    if ((!text && !stagedAttachments.length) || isBusy) return;

    let displayMsg = text;
    let sentImages = [];
    if (stagedAttachments.length) {
      const names = stagedAttachments.map((f) => f.rel_path).join(", ");
      sentImages = stagedAttachments.filter((f) => f.is_image || isImageFilename(f.rel_path));
      const attachHeader = `[Tệp đính kèm đã lưu trong workspace/sandbox: ${names}]`;
      displayMsg = text ? `${text}\n\n📎 ${names}` : `📎 Xử lý tệp: ${names}`;
      text = text ? `${attachHeader}\n\n${text}` : `${attachHeader}\nHãy đọc và tóm tắt/phân tích tệp này giúp mình.`;
      stagedAttachments = [];
      renderAttachmentTray();
    }

    userStopped = false;
    activeAbortController = new AbortController();
    setBusyState(true);
    messageInput.value = "";
    autoResizeInput();

    appendUserMessage(displayMsg, sentImages);
    const row = createStreamingAiRow();
    const badgesEl = row.querySelector(".step-badges");
    const thoughtBox = row.querySelector(".thought-box");
    const thoughtSummary = thoughtBox.querySelector("summary");
    const thoughtContent = thoughtBox.querySelector(".thought-content");
    const statusLine = row.querySelector(".thinking-line");
    const statusText = row.querySelector(".thinking-text");
    const proseEl = row.querySelector(".prose");

    let answerBuffer = "";
    let thoughtBuffer = "";
    let renderScheduled = false;

    const markCancelled = () => {
      statusLine.style.display = "none";
      if (!thoughtBox.hidden) {
        thoughtBox.open = false;
        thoughtSummary.textContent = "Xem quá trình suy luận (đã dừng)";
      }
      if (answerBuffer) {
        proseEl.innerHTML = renderMarkdown(`${answerBuffer}\n\n*(Đã dừng phản hồi)*`);
      } else {
        proseEl.style.color = "var(--ink-secondary)";
        proseEl.textContent = "Đã dừng phản hồi.";
      }
    };

    const scheduleProseRender = () => {
      if (renderScheduled) return;
      renderScheduled = true;
      requestAnimationFrame(() => {
        renderScheduled = false;
        proseEl.innerHTML = renderMarkdown(answerBuffer);
        scrollToBottom();
      });
    };

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: activeAbortController.signal,
        body: JSON.stringify({
          message: text,
          conversation_id: activeConversationId,
          deep_think: deepThinkEnabled,
        }),
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let lineBuf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        lineBuf += decoder.decode(value, { stream: true });
        const parts = lineBuf.split("\n");
        lineBuf = parts.pop() || "";

        for (const rawLine of parts) {
          if (!rawLine.trim()) continue;
          let ev;
          try { ev = JSON.parse(rawLine); } catch { continue; }

          if (ev.type === "status") {
            statusLine.style.display = "inline-flex";
            statusText.textContent = ev.text || "Đang xử lý...";
          } else if (ev.type === "learned") {
            const b = document.createElement("span");
            b.className = "step-badge is-learned";
            b.textContent = "✦ Đã học & ghi nhớ quy tắc mới";
            badgesEl.appendChild(b);
          } else if (ev.type === "thinking_delta") {
            thoughtBox.hidden = false;
            if (!answerBuffer) thoughtBox.open = true;
            thoughtBuffer += ev.text || "";
            thoughtContent.textContent = thoughtBuffer;
            thoughtContent.scrollTop = thoughtContent.scrollHeight;
          } else if (ev.type === "tool_start") {
            statusLine.style.display = "inline-flex";
            statusText.textContent = ev.label || `Đang dùng ${ev.tool}...`;
            const b = document.createElement("span");
            b.className = "step-badge";
            b.textContent = ev.label || ev.tool;
            badgesEl.appendChild(b);
          } else if (ev.type === "approval_needed") {
            statusText.textContent = "Đang chờ bạn xác nhận lệnh...";
            mountApprovalCard(row, ev.pending);
          } else if (ev.type === "reset_answer") {
            answerBuffer = "";
            proseEl.innerHTML = "";
          } else if (ev.type === "token_delta") {
            if (!answerBuffer && !thoughtBox.hidden) {
              thoughtBox.open = false;
              thoughtSummary.textContent = "Xem quá trình suy luận";
            }
            statusLine.style.display = "none";
            answerBuffer += ev.text || "";
            scheduleProseRender();
          } else if (ev.type === "artifacts") {
            renderArtifactsIntoRow(row, ev.files);
          } else if (ev.type === "cancelled") {
            markCancelled();
          } else if (ev.type === "done") {
            statusLine.style.display = "none";
            if (!thoughtBox.hidden) {
              thoughtBox.open = false;
              thoughtSummary.textContent = "Xem quá trình suy luận";
            }
            proseEl.innerHTML = renderMarkdown(ev.reply || answerBuffer || "(Không có phản hồi)");
            if (ev.conversation_title) activeConvTitle.textContent = ev.conversation_title;
            if (ev.conversation_id) activeConversationId = ev.conversation_id;
          } else if (ev.type === "error") {
            statusLine.style.display = "none";
            proseEl.style.color = "var(--status-red)";
            proseEl.textContent = ev.error || "Đã xảy ra lỗi.";
          }
        }
      }
    } catch (err) {
      if (userStopped || err?.name === "AbortError") {
        markCancelled();
      } else {
        statusLine.style.display = "none";
        proseEl.style.color = "var(--status-red)";
        proseEl.textContent = `Mất kết nối tới LocalAI (${err.message}).`;
      }
    } finally {
      activeAbortController = null;
      userStopped = false;
      setBusyState(false);
      messageInput.focus();
      refreshConversations();
      pollSystemStatus();
    }
  }

  /* --- Attachments & Drag-Drop --- */
  async function uploadSandboxFiles(filesObj) {
    for (const f of Array.from(filesObj || [])) {
      try {
        const res = await fetch("/api/upload", {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(f.name) },
          body: f,
        });
        const data = await res.json();
        if (res.ok && data.uploaded) stagedAttachments.push(data.uploaded);
      } catch {}
    }
    renderAttachmentTray();
    pollSystemStatus();
  }

  function renderAttachmentTray() {
    if (!stagedAttachments.length) {
      attachmentTray.hidden = true;
      attachmentTray.innerHTML = "";
      return;
    }
    attachmentTray.hidden = false;
    attachmentTray.innerHTML = stagedAttachments
      .map((f, i) => {
        const thumb = (f.is_image || isImageFilename(f.rel_path))
          ? `<img class="attach-thumb" src="/api/sandbox/${encodeURIComponent(f.rel_path)}?t=${Date.now()}" alt="${escapeHtml(f.name)}" />`
          : `<span>📎</span>`;
        return (
          `<span class="attach-chip">${thumb}<span>${escapeHtml(f.name)} (${f.size_kb} KB)</span>` +
          `<button type="button" class="attach-remove" data-idx="${i}">×</button></span>`
        );
      }).join("");
  }

  messageInput.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const pastedFiles = [];
    for (const item of items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          const ext = (item.type.split("/")[1] || "png").replace(/[^a-z0-9]/gi, "");
          const fname = blob.name && blob.name !== "image.png"
            ? blob.name
            : `screenshot_${Date.now()}.${ext || "png"}`;
          pastedFiles.push(new File([blob], fname, { type: blob.type }));
        }
      }
    }
    if (pastedFiles.length) {
      e.preventDefault();
      uploadSandboxFiles(pastedFiles);
    }
  });

  attachmentTray.addEventListener("click", (e) => {
    const btn = e.target.closest(".attach-remove");
    if (!btn) return;
    stagedAttachments.splice(Number(btn.dataset.idx), 1);
    renderAttachmentTray();
  });

  attachBtn.addEventListener("click", () => fileInput.click());
  if (thinkToggleBtn) {
    thinkToggleBtn.addEventListener("click", () => {
      deepThinkEnabled = !deepThinkEnabled;
      thinkToggleBtn.classList.toggle("is-active", deepThinkEnabled);
      thinkToggleBtn.setAttribute("aria-pressed", String(deepThinkEnabled));
      showToast(
        deepThinkEnabled
          ? "Đã bật Suy luận sâu (Thinking)"
          : "Đã tắt Suy luận sâu (trả lời nhanh)"
      );
      messageInput.focus();
    });
  }
  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length) {
      uploadSandboxFiles(fileInput.files);
      fileInput.value = "";
    }
  });

  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer?.types?.includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    dropOverlay.classList.add("is-active");
  });
  window.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) e.preventDefault();
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropOverlay.classList.remove("is-active");
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropOverlay.classList.remove("is-active");
    if (e.dataTransfer?.files?.length) uploadSandboxFiles(e.dataTransfer.files);
  });

  /* --- Modals: Knowledge Base (RAG) & Learned Memory --- */
  openKnowledgeBtn.addEventListener("click", () => { knowledgeModal.hidden = false; });
  openMemoryBtn.addEventListener("click", () => { memoryModal.hidden = false; });
  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.closeModal).hidden = true;
    });
  });
  [knowledgeModal, memoryModal].forEach((m) => {
    m.addEventListener("click", (e) => { if (e.target === m) m.hidden = true; });
  });

  kbUploadBtn.addEventListener("click", () => kbFileInput.click());
  kbFileInput.addEventListener("change", async () => {
    const files = Array.from(kbFileInput.files || []);
    if (!files.length) return;
    kbUploadBtn.disabled = true;
    kbUploadStatus.textContent = "Đang băm đoạn & nhúng vector tri thức trên CPU...";
    let failedCount = 0;
    let lastError = "";
    for (const f of files) {
      try {
        const res = await fetch("/api/knowledge/upload", {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(f.name) },
          body: f,
        });
        let data = {};
        try { data = await res.json(); } catch {}
        if (!res.ok) {
          failedCount++;
          lastError = data.error || `HTTP ${res.status}`;
        }
      } catch (err) {
        failedCount++;
        lastError = err?.message || "Lỗi kết nối máy chủ";
      }
    }
    kbFileInput.value = "";
    kbUploadBtn.disabled = false;
    if (failedCount > 0) {
      const msg = `Nạp thất bại (${failedCount}/${files.length}): ${lastError}`;
      kbUploadStatus.textContent = msg;
      showToast(msg);
    } else {
      kbUploadStatus.innerHTML = "Đã học xong vào <code>workspace/knowledge</code>";
      showToast("Đã nạp tài liệu vào Kho tri thức RAG");
    }
    pollSystemStatus();
  });

  kbDocList.addEventListener("click", async (e) => {
    const btn = e.target.closest(".drawer-del");
    if (!btn) return;
    await fetch("/api/knowledge/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "remove", doc_name: btn.dataset.doc }),
    });
    pollSystemStatus();
  });

  addLessonForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = lessonInput.value.trim();
    if (!text) return;
    lessonInput.value = "";
    await fetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", kind: "lesson", text }),
    });
    pollSystemStatus();
  });

  addNoteForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = noteInput.value.trim();
    if (!text) return;
    noteInput.value = "";
    await fetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "add", kind: "note", text }),
    });
    pollSystemStatus();
  });

  [lessonList, noteList].forEach((ul) => {
    ul.addEventListener("click", async (e) => {
      const btn = e.target.closest(".drawer-del");
      if (!btn) return;
      await fetch("/api/memory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "remove", kind: btn.dataset.kind, index: Number(btn.dataset.idx) }),
      });
      pollSystemStatus();
    });
  });

  function renderDrawers(data) {
    const docs = data.knowledge_docs || [];
    const lessons = data.memory_lessons || [];
    const notes = data.memory_notes || [];
    const sfiles = data.sandbox_files || [];

    kbCountBadge.textContent = String(docs.length);
    memCountBadge.textContent = String(lessons.length + notes.length);

    kbDocList.innerHTML = docs.length
      ? docs.map((d) =>
          `<li class="drawer-item">` +
            `<span>📚 <strong>${escapeHtml(d.doc_name)}</strong></span>` +
            `<span class="drawer-meta">${d.chunk_count} đoạn · ${d.size_kb} KB ` +
              `<button type="button" class="drawer-del" data-doc="${escapeHtml(d.doc_name)}" title="Xóa tài liệu">×</button>` +
            `</span>` +
          `</li>`
        ).join("")
      : `<li class="drawer-item"><span class="drawer-meta">Chưa có tài liệu nào trong Kho tri thức.</span></li>`;

    lessonList.innerHTML = lessons.length
      ? lessons.map((l, i) =>
          `<li class="drawer-item"><span>⚡ ${escapeHtml(l)}</span>` +
          `<button type="button" class="drawer-del" data-kind="lesson" data-idx="${i}">×</button></li>`
        ).join("")
      : `<li class="drawer-item"><span class="drawer-meta">AI sẽ tự rút kinh nghiệm khi bạn góp ý.</span></li>`;

    noteList.innerHTML = notes.length
      ? notes.map((n, i) =>
          `<li class="drawer-item"><span>👤 ${escapeHtml(n)}</span>` +
          `<button type="button" class="drawer-del" data-kind="note" data-idx="${i}">×</button></li>`
        ).join("")
      : `<li class="drawer-item"><span class="drawer-meta">Chưa có hồ sơ cá nhân.</span></li>`;

    sandboxModalList.innerHTML = sfiles.length
      ? sfiles.map((f) =>
          `<li class="drawer-item">` +
            `<a href="/api/sandbox/${encodeURIComponent(f.rel_path)}" target="_blank">${escapeHtml(f.name)}</a>` +
            `<span class="drawer-meta">${f.size_kb} KB</span>` +
          `</li>`
        ).join("")
      : `<li class="drawer-item"><span class="drawer-meta">Hộp cát đang trống.</span></li>`;
  }

  async function pollSystemStatus() {
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      ollamaDot.classList.toggle("is-online", Boolean(data.ollama_online));
      ollamaDot.classList.toggle("is-offline", !data.ollama_online);
      modelLabel.textContent = data.model || "qwen3:14b";
      gpuSummary.textContent = data.gpu_summary || "";
      topGpuPill.textContent = `${data.model || "qwen3:14b"} · ${data.gpu_summary || "LocalAI · Ubuntu"}`;
      renderDrawers(data);
    } catch {
      ollamaDot.classList.remove("is-online");
      ollamaDot.classList.add("is-offline");
    }
  }

  function autoResizeInput() {
    messageInput.style.height = "auto";
    messageInput.style.height = Math.min(messageInput.scrollHeight, 180) + "px";
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(messageInput.value);
  });
  messageInput.addEventListener("input", autoResizeInput);
  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(messageInput.value);
    }
  });

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const p = chip.getAttribute("data-prompt");
      if (p) sendMessage(p);
    });
  });

  chatStream.addEventListener("click", async (e) => {
    const btn = e.target.closest(".copy-btn");
    if (!btn) return;
    const code = btn.closest(".code-block")?.querySelector("pre code")?.innerText || "";
    if (!code) return;
    const ok = await copyTextToClipboard(code);
    btn.textContent = ok ? "Đã chép" : "Lỗi chép";
    if (!ok) showToast("Trình duyệt chặn sao chép clipboard", true);
    setTimeout(() => (btn.textContent = "Sao chép"), 1500);
  });

  /* --- Initial Boot --- */
  (async () => {
    await refreshConversations();
    if (activeConversationId) {
      await selectConversation(activeConversationId, true);
    }
    await pollSystemStatus();
    setInterval(pollSystemStatus, 4500);
    messageInput.focus();
  })();
})();
