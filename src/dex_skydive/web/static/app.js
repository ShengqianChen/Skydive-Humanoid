(() => {
  const FINGER_NAMES = {
    TH: "拇指 TH",
    FF: "食指 FF",
    MF: "中指 MF",
    RF: "无名指 RF",
    LF: "小指 LF",
  };

  const KEY_ACTIONS = new Set([
    "[", "]", "\\",
    "1", "2", "3",
    "w", "a", "s", "d", "q", "e", "n", "m",
    "u", "i", "o", "j", "k", "l",
    "y", "7", "8", "9", "0",
    "z", "x",
    "c", "v",
    "f", "g", "r", "t",
    "p",
  ]);

  let currentState = null;
  let busy = false;
  let toastTimer = null;
  let shownFrameSeq = -1;
  let pendingFrameSeq = -1;
  let frameLoading = false;

  function requestFrame(seq) {
    if (seq == null || seq <= shownFrameSeq) return;
    pendingFrameSeq = Math.max(pendingFrameSeq, seq);
    if (frameLoading) return;
    const loadNext = () => {
      if (pendingFrameSeq <= shownFrameSeq) { frameLoading = false; return; }
      frameLoading = true;
      const targetSeq = pendingFrameSeq;
      const probe = new Image();
      probe.onload = () => {
        const el = document.getElementById("cam-rgbd");
        if (el) el.src = probe.src;
        shownFrameSeq = Math.max(shownFrameSeq, targetSeq);
        loadNext();
      };
      probe.onerror = () => { frameLoading = false; };
      probe.src = `/api/frame/rgbd?seq=${targetSeq}`;
    };
    loadNext();
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2000);
  }

  function flashButton(action) {
    const btn = document.querySelector(`[data-action="${action}"]`);
    if (!btn) return;
    btn.classList.add("flash");
    setTimeout(() => btn.classList.remove("flash"), 140);
  }

  async function sendAction(action, payload = {}) {
    if (busy) return;
    busy = true;
    flashButton(action);
    try {
      const resp = await fetch("/api/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, payload }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        showToast(err.detail || "动作执行失败");
        return;
      }
      const st = await resp.json();
      applyState(st);
    } catch {
      showToast("连接仿真服务失败");
    } finally {
      busy = false;
    }
  }

  async function resetTask(taskId = null, seed = null) {
    if (busy) return;
    busy = true;
    try {
      const body = {};
      if (taskId) body.task_id = taskId;
      if (seed !== null) body.seed = seed;
      const resp = await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (resp.ok) {
        applyState(await resp.json());
        showToast("场景已重置");
      }
    } finally {
      busy = false;
    }
  }

  function formatMetrics(st) {
    const m = st.metrics || {};
    if (st.task_id === "stand_pin") {
      const up = m.upright ? "竖立✓" : "未扶正";
      const zone = m.in_zone ? "靶盘内✓" : "待入盘";
      const rel = m.released ? "已松手✓" : "持握中";
      return `${up} | ${zone} | ${rel} | 稳定 ${m.hold_progress_s}/${m.hold_required_s}s | 步数 ${st.step_count}`;
    }
    if (st.task_id === "pick_place") {
      const zone = m.in_zone ? "托盘内✓" : "待入盘";
      const tbl = m.on_table ? "落桌✓" : "悬空";
      const rel = m.released ? "已松手✓" : "持握中";
      return `${zone} | ${tbl} | ${rel} | 稳定 ${m.hold_progress_s}/${m.hold_required_s}s | 步数 ${st.step_count}`;
    }
    return `t=${st.sim_time}s | 步数 ${st.step_count}`;
  }

  function applyState(st) {
    if (!st || !st.controller) return;
    currentState = st;
    if (st.frame_seq != null) requestFrame(st.frame_seq);
    const c = st.controller;

    const sel = document.getElementById("taskSelect");
    if (sel.value !== st.task_id && [...sel.options].some(o => o.value === st.task_id)) {
      sel.value = st.task_id;
    }
    document.getElementById("goalText").textContent = st.goal;

    const badge = document.getElementById("statusBadge");
    if (st.success) {
      badge.textContent = "任务成功 ✓";
      badge.className = "badge success";
    } else {
      badge.textContent = `进行中 · ${st.sim_time.toFixed(1)}s`;
      badge.className = "badge";
    }

    document.getElementById("frameLabel").textContent = c.frame_label;
    const cmode = c.control_mode || c.active_side;
    document.querySelectorAll(".side-btn").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.side === cmode);
    });
    document.querySelectorAll(".gear-btn:not(.side-btn)").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.action === c.gear);
    });

    const [x, y, z] = c.pos_xyz_mm;
    const [r, p, yaw] = c.rot_rpy_deg;
    const ik = c.ik_status || {};
    const guardTag = ik.collision_guarded ? " · 🛡️防自碰" : "";
    document.getElementById("poseText").textContent = `XYZ(${x}, ${y}, ${z}) · RPY(${r}°, ${p}°, ${yaw}°)${guardTag}`;

    document.getElementById("handSummary").textContent = `${c.preset_label} · ${c.curl_pct}%`;
    document.querySelectorAll(".preset-btn").forEach(btn => {
      btn.classList.toggle("active", btn.dataset.preset === c.preset);
    });

    document.getElementById("curlFill").style.width = `${c.curl_pct}%`;
    document.getElementById("curlLabel").textContent = `握紧 ${c.curl_pct}%`;

    // Finger LEDs & selected finger
    const contacts = st.contacts || {};
    let onObj = [];
    let onTable = [];
    Object.keys(FINGER_NAMES).forEach(code => {
      const led = document.getElementById(`led-${code}`);
      const status = contacts[code] || "none";
      if (led) led.className = status === "none" ? "led" : `led ${status}`;
      if (status === "object") onObj.push(code);
      if (status === "table") onTable.push(code);
    });

    document.querySelectorAll(".finger-chip").forEach(chip => {
      chip.classList.toggle("selected", chip.dataset.finger === c.selected_finger);
    });
    document.getElementById("selFingerLabel").textContent = FINGER_NAMES[c.selected_finger] || c.selected_finger;

    const pill = document.getElementById("contactPill");
    const rgbdBox = document.getElementById("rgbdBox");
    if (pill && rgbdBox) {
      if (onObj.length > 0) {
        pill.textContent = `${c.active_side_label} 触碰物体: ${onObj.join("+")}`;
        pill.className = "contact-pill on-obj";
        rgbdBox.classList.add("touching");
      } else if (onTable.length > 0) {
        pill.textContent = `${c.active_side_label} 触碰桌面: ${onTable.join("+")}`;
        pill.className = "contact-pill on-table";
        rgbdBox.classList.remove("touching");
      } else {
        pill.textContent = `${c.active_side_label} 未接触物体`;
        pill.className = "contact-pill";
        rgbdBox.classList.remove("touching");
      }
    }

    // GraspQP 22-DoF Hand-Only Cerebellum + 14-DoF QP-IK status
    const cb = st.cerebellum || {};
    const cerebPill = document.getElementById("cerebPill");
    if (cerebPill) {
      const sLbl = cmode === "both" ? "双手L+R" : (c.active_side === "left" ? "左手L" : "右手R");
      const ikMin = (ik.min_arm_arm_mm != null && ik.min_arm_arm_mm < 500) ? ` · 臂距${Math.round(ik.min_arm_arm_mm)}mm` : "";
      if (cb.slip_guard) {
        const efc = cb.last_e_fc != null ? ` · E_fc=${Number(cb.last_e_fc).toFixed(2)}` : "";
        const pen = cb.last_e_pen_mm != null ? ` · 穿模${Number(cb.last_e_pen_mm).toFixed(1)}mm` : "";
        cerebPill.textContent = `GraspQP ${sLbl} ✓ (${cb.last_contacts || 0}点${efc}${pen}${ikMin})`;
        cerebPill.className = "cereb-pill active";
      } else {
        cerebPill.textContent = `GraspQP ${sLbl} · ${cb.mode || "待命"} · QP-IK 14-DoF${ikMin}`;
        cerebPill.className = "cereb-pill";
      }
    }

    document.getElementById("metricLine").textContent = formatMetrics(st);
    document.getElementById("feedbackLine").textContent = `最新反馈：${st.last_message}`;
  }

  async function init() {
    const tResp = await fetch("/api/tasks");
    const tData = await tResp.json();
    const sel = document.getElementById("taskSelect");
    sel.innerHTML = "";
    for (const t of tData.tasks) {
      const opt = document.createElement("option");
      opt.value = t.task_id;
      opt.textContent = t.task_title;
      sel.appendChild(opt);
    }

    const sResp = await fetch("/api/state");
    applyState(await sResp.json());

    // Live SSE updates
    const es = new EventSource("/api/events");
    es.onmessage = (ev) => {
      try {
        applyState(JSON.parse(ev.data));
      } catch {}
    };

    // Button bindings
    document.querySelectorAll("[data-action]").forEach(btn => {
      btn.addEventListener("click", () => sendAction(btn.dataset.action));
    });

    document.querySelectorAll(".finger-chip").forEach(chip => {
      chip.addEventListener("click", () => sendAction("select_finger", { finger: chip.dataset.finger }));
    });

    document.getElementById("btnFrame").addEventListener("click", () => sendAction("tab"));
    document.getElementById("btnUndo").addEventListener("click", () => sendAction("p"));
    document.getElementById("btnHold").addEventListener("click", () => sendAction("esc"));
    document.getElementById("btnReset").addEventListener("click", () => resetTask(sel.value, currentState ? currentState.seed : 0));
    document.getElementById("btnTrace").addEventListener("click", () => {
      window.location.href = "/api/trace";
    });

    sel.addEventListener("change", () => resetTask(sel.value, 0));

    document.getElementById("btnPrompt").addEventListener("click", async () => {
      const text = await (await fetch("/api/prompt")).text();
      try {
        await navigator.clipboard.writeText(text);
        showToast("已复制 Skydive 操控说明，可直接粘贴给 Skydive");
      } catch {
        window.prompt("复制以下 Skydive 操控说明：", text);
      }
    });

    // Global keyboard shortcuts (same semantics as clicking buttons)
    window.addEventListener("keydown", (e) => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      if (e.key === " ") {
        e.preventDefault();
        sendAction("space");
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        sendAction("esc");
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        sendAction("tab");
        return;
      }
      if (e.shiftKey && (e.key === "R" || e.key === "r")) {
        e.preventDefault();
        resetTask(sel.value, currentState ? currentState.seed : 0);
        return;
      }
      const k = e.key.toLowerCase();
      if (KEY_ACTIONS.has(k)) {
        e.preventDefault();
        sendAction(k);
      }
    });
  }

  init().catch(() => showToast("初始化失败，请检查后端服务"));
})();
