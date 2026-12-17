(() => {
  const imgHead = document.getElementById("imgHead");
  const imgDepth = document.getElementById("imgDepth");
  const videoBtn = document.getElementById("videoBtn");
  const recStatus = document.getElementById("recStatus");
  const recControls = document.getElementById("recControls");
  const downloadClip = document.getElementById("downloadClip");
  const busyToast = document.getElementById("busyToast");

  const modeBadge = document.getElementById("modeBadge");
  const sceneSelector = document.getElementById("sceneSelector");
  const btnReset = document.getElementById("btnReset");
  const btnHold = document.getElementById("btnHold");
  const btnEstop = document.getElementById("btnEstop");
  const anchorFlowBar = document.getElementById("anchorFlowBar");
  const pillReady = document.getElementById("pillReady");
  const pillStanding = document.getElementById("pillStanding");
  const pillTracking = document.getElementById("pillTracking");
  const pillStopped = document.getElementById("pillStopped");
  const btnAnchorPrepare = document.getElementById("btnAnchorPrepare");
  const btnAnchorStart = document.getElementById("btnAnchorStart");
  const btnAnchorPause = document.getElementById("btnAnchorPause");
  const btnAnchorStop = document.getElementById("btnAnchorStop");
  const controlDeckButtons = Array.from(document.querySelectorAll(".control-deck button[data-action]"));
  const camTitleRgb = document.getElementById("camTitleRgb");
  const camSubRgb = document.getElementById("camSubRgb");
  const camTitleDepth = document.getElementById("camTitleDepth");
  const camSubDepth = document.getElementById("camSubDepth");

  const elStepCount = document.getElementById("valStepCount");
  const elStable = document.getElementById("valRobotStable");
  const elPelvisZ = document.getElementById("valPelvisZ");
  const elGrippers = document.getElementById("valGrippers");
  const elLastAction = document.getElementById("valLastAction");
  const elWarning = document.getElementById("valWarning");

  const tagWalkCm = document.getElementById("tagWalkCm");
  const tagSquatCm = document.getElementById("tagSquatCm");
  const tagRightCm = document.getElementById("tagRightCm");
  const tagLeftCm = document.getElementById("tagLeftCm");

  // Visual Proprioception HUD elements
  const imgPoseFront = document.getElementById("imgPoseFront");
  const imgPoseSide = document.getElementById("imgPoseSide");
  const svgFrontPose = document.getElementById("svgFrontPose");
  const svgSidePose = document.getElementById("svgSidePose");
  const svgTopRadar = document.getElementById("svgTopRadar");
  const hudFrontBadge = document.getElementById("hudFrontBadge");
  const hudSideBadge = document.getElementById("hudSideBadge");
  const hudRadarBadge = document.getElementById("hudRadarBadge");
  const hudHandsMeta = document.getElementById("hudHandsMeta");
  const pillHandLeft = document.getElementById("pillHandLeft");
  const pillHandRight = document.getElementById("pillHandRight");
  const fingersLeft = document.getElementById("fingersLeft");
  const fingersRight = document.getElementById("fingersRight");
  const hudReceiptBar = document.getElementById("hudReceiptBar");
  const hudReceiptTag = document.getElementById("hudReceiptTag");
  const hudReceiptText = document.getElementById("hudReceiptText");

  const FINGER_NAMES = ["拇", "食", "中", "无", "小"];

  const allButtons = Array.from(document.querySelectorAll("button[data-action]"));
  let isBusy = false;
  let currentBackend = "sim";
  let currentAnchorState = "TRACKING";
  let showOperatorBar = false;
  let livePollTimer = null;

  const gripLabelMapSim = {
    open: "张开",
    half: "预弯",
    grasp: "未抓住",
  };
  const gripLabelMapReal = {
    open: "张开",
    half: "预弯",
    grasp: "包握",
  };

  function applyAnchorGate() {
    if (currentBackend !== "real") {
      anchorFlowBar.hidden = true;
      btnEstop.hidden = true;
      controlDeckButtons.forEach((b) => { b.disabled = isBusy; });
      btnReset.disabled = isBusy;
      btnHold.disabled = isBusy;
      return;
    }

    // Skydive Safe Mode: hide lifecycle flow bar & Damp STOP button unless --show-operator-bar is set
    anchorFlowBar.hidden = !showOperatorBar;
    btnEstop.hidden = !showOperatorBar;

    const st = currentAnchorState || "READY_FOR_STAND";
    const isStopped = st === "STOPPED";
    const isTracking = st === "TRACKING";
    const isStanding = st === "STANDING";
    const isReady = st === "READY_FOR_STAND" || st === "INIT";

    if (showOperatorBar) {
      pillReady.classList.remove("active", "done");
      pillStanding.classList.remove("active", "done");
      pillTracking.classList.remove("active", "done");
      pillStopped.hidden = !isStopped;

      if (isReady || st === "PREPARING") {
        pillReady.classList.add("active");
      } else if (isStanding) {
        pillReady.classList.add("done");
        pillStanding.classList.add("active");
      } else if (isTracking) {
        pillReady.classList.add("done");
        pillStanding.classList.add("done");
        pillTracking.classList.add("active");
      }

      btnAnchorPrepare.disabled = isBusy || !isReady;
      btnAnchorStart.disabled = isBusy || !isStanding;
      btnAnchorPause.disabled = isBusy || !isTracking;
      btnAnchorStop.disabled = isStopped;
      btnEstop.disabled = isStopped;
    }

    // Anchor 1 real-robot safety gate: only unlock action buttons when explicitly in TRACKING
    controlDeckButtons.forEach((b) => { b.disabled = isBusy || !isTracking; });
    btnReset.disabled = isBusy || !isTracking;
    btnHold.disabled = isBusy || !isTracking;
  }

  function setBusy(busy, label = "") {
    isBusy = busy;
    allButtons.forEach((btn) => {
      // Never disable STOP / E-STOP buttons in real mode so operator can always interrupt!
      if (btn.id === "btnEstop" || btn.id === "btnAnchorStop") {
        btn.disabled = (currentBackend === "real" && currentAnchorState === "STOPPED");
        return;
      }
      btn.disabled = busy;
    });
    if (!busy) {
      applyAnchorGate();
    }
    if (busy) {
      busyToast.textContent = label
        ? `正在执行: ${label} ...`
        : currentBackend === "real" ? "真机执行动作中..." : "正在执行物理仿真...";
      busyToast.classList.add("show");
    } else {
      busyToast.classList.remove("show");
    }
  }

  function startRealLiveFeed() {
    if (livePollTimer !== null) return;
    imgHead.src = "/api/camera/head.mjpg";
    imgDepth.src = "/api/camera/depth.mjpg";
    let livePollInFlight = false;
    livePollTimer = window.setInterval(async () => {
      if (livePollInFlight || isBusy || currentBackend !== "real") return;
      livePollInFlight = true;
      try {
        const res = await fetch("/api/status", { cache: "no-store" });
        if (!res.ok) return;
        const data = await res.json();
        if (!isBusy) renderState(data);
      } catch (_) {
        // Ignore transient poll errors
      } finally {
        livePollInFlight = false;
      }
    }, 1000);
  }

  function fmtNum(v, d = 1) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(d) : "0.0";
  }

  function renderFrontPose(proprio) {
    if (!svgFrontPose || !proprio?.skeleton?.joints) return;
    const j = proprio.skeleton.joints;
    const tilt = Number(proprio.tilt_deg ?? 0);
    const roll = Number(proprio.skeleton.torso_roll_deg ?? 0);
    const pelvZ = Number(proprio.pelvis_z_cm ?? proprio.skeleton.pelvis_z_fk_cm ?? 79);

    hudFrontBadge.textContent = `倾角 ${fmtNum(tilt, 1)}° · 侧倾 ${roll >= 0 ? "+" : ""}${fmtNum(roll, 0)}°`;
    hudFrontBadge.className = "hud-badge " + (tilt > 10 ? "bad" : tilt > 5 ? "warn" : "ok");

    // Front view facing robot: Robot Right (-Y) is on screen-left, Robot Left (+Y) is on screen-right
    const P = (pt) => [108 + pt[1] * 138, 137 - pt[2] * 85];
    const pPelv = P(j.pelvis);
    const pTorso = P(j.torso);
    const pHead = P(j.head);
    const pLS = P(j.l_shoulder), pLE = P(j.l_elbow), pLW = P(j.l_wrist);
    const pRS = P(j.r_shoulder), pRE = P(j.r_elbow), pRW = P(j.r_wrist);
    const pLH = P(j.l_hip), pLK = P(j.l_knee), pLA = P(j.l_ankle);
    const pRH = P(j.r_hip), pRK = P(j.r_knee), pRA = P(j.r_ankle);

    const floorY = 137;
    const nomPelvY = 137 - 0.79 * 85;
    const pelvBarH = Math.max(4, floorY - pPelv[1]);
    const isSquat = pelvZ < 73;

    svgFrontPose.innerHTML = `
      <!-- Reference grid & floor -->
      <line x1="22" y1="${nomPelvY.toFixed(1)}" x2="198" y2="${nomPelvY.toFixed(1)}" stroke="#1e293b" stroke-width="1" stroke-dasharray="3,3"/>
      <line x1="18" y1="${floorY}" x2="202" y2="${floorY}" stroke="#334155" stroke-width="1.5"/>
      <line x1="108" y1="8" x2="108" y2="${floorY}" stroke="#17253d" stroke-width="1" stroke-dasharray="2,3"/>

      <!-- Left pelvis height gauge -->
      <rect x="8" y="${(floorY - 85 * 0.95).toFixed(1)}" width="6" height="${(85 * 0.95).toFixed(1)}" rx="3" fill="#0f172a" stroke="#243554" stroke-width="0.8"/>
      <rect x="9" y="${pPelv[1].toFixed(1)}" width="4" height="${pelvBarH.toFixed(1)}" rx="2" fill="${isSquat ? "#f59e0b" : "#38bdf8"}"/>
      <text x="17" y="${(pPelv[1] + 3).toFixed(1)}" fill="${isSquat ? "#fde68a" : "#7dd3fc"}" font-size="8.5" font-weight="700">${fmtNum(pelvZ, 0)}cm</text>

      <!-- Legs (capsules) -->
      <g stroke="#64748b" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round" fill="none">
        <polyline points="${pRH[0].toFixed(1)},${pRH[1].toFixed(1)} ${pRK[0].toFixed(1)},${pRK[1].toFixed(1)} ${pRA[0].toFixed(1)},${pRA[1].toFixed(1)}"/>
        <polyline points="${pLH[0].toFixed(1)},${pLH[1].toFixed(1)} ${pLK[0].toFixed(1)},${pLK[1].toFixed(1)} ${pLA[0].toFixed(1)},${pLA[1].toFixed(1)}"/>
      </g>
      <g stroke="#94a3b8" stroke-width="2" stroke-linecap="round">
        <line x1="${(pRA[0] - 8).toFixed(1)}" y1="${floorY - 1.5}" x2="${(pRA[0] + 8).toFixed(1)}" y2="${floorY - 1.5}"/>
        <line x1="${(pLA[0] - 8).toFixed(1)}" y1="${floorY - 1.5}" x2="${(pLA[0] + 8).toFixed(1)}" y2="${floorY - 1.5}"/>
      </g>

      <!-- Torso armor silhouette & pelvis -->
      <polygon points="${pRH[0].toFixed(1)},${pRH[1].toFixed(1)} ${pLH[0].toFixed(1)},${pLH[1].toFixed(1)} ${pLS[0].toFixed(1)},${pLS[1].toFixed(1)} ${pRS[0].toFixed(1)},${pRS[1].toFixed(1)}"
        fill="#1e293b" stroke="#64748b" stroke-width="1.6" stroke-linejoin="round"/>
      <line x1="${pPelv[0].toFixed(1)}" y1="${pPelv[1].toFixed(1)}" x2="${pHead[0].toFixed(1)}" y2="${(pHead[1] + 9).toFixed(1)}" stroke="#475569" stroke-width="2.2"/>
      <circle cx="${pPelv[0].toFixed(1)}" cy="${pPelv[1].toFixed(1)}" r="3.5" fill="#cbd5e1"/>

      <!-- Head + D435i visor -->
      <rect x="${(pHead[0] - 10).toFixed(1)}" y="${(pHead[1] - 10).toFixed(1)}" width="20" height="17" rx="6" fill="#1e293b" stroke="#94a3b8" stroke-width="1.6"/>
      <rect x="${(pHead[0] - 7).toFixed(1)}" y="${(pHead[1] - 4.5).toFixed(1)}" width="14" height="4" rx="2" fill="#38bdf8"/>

      <!-- Right Arm (Emerald, Viewer Left) -->
      <polyline points="${pRS[0].toFixed(1)},${pRS[1].toFixed(1)} ${pRE[0].toFixed(1)},${pRE[1].toFixed(1)} ${pRW[0].toFixed(1)},${pRW[1].toFixed(1)}"
        fill="none" stroke="#10b981" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="${pRS[0].toFixed(1)}" cy="${pRS[1].toFixed(1)}" r="3.5" fill="#065f46" stroke="#34d399" stroke-width="1.2"/>
      <circle cx="${pRE[0].toFixed(1)}" cy="${pRE[1].toFixed(1)}" r="3" fill="#065f46" stroke="#34d399" stroke-width="1.2"/>
      <circle cx="${pRW[0].toFixed(1)}" cy="${pRW[1].toFixed(1)}" r="5" fill="#34d399" stroke="#ecfdf5" stroke-width="1.3"/>
      <text x="${(pRW[0] - 13).toFixed(1)}" y="${(pRW[1] + 3).toFixed(1)}" fill="#6ee7b7" font-size="9.5" font-weight="800">R</text>

      <!-- Left Arm (Sky Blue, Viewer Right) -->
      <polyline points="${pLS[0].toFixed(1)},${pLS[1].toFixed(1)} ${pLE[0].toFixed(1)},${pLE[1].toFixed(1)} ${pLW[0].toFixed(1)},${pLW[1].toFixed(1)}"
        fill="none" stroke="#0ea5e9" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="${pLS[0].toFixed(1)}" cy="${pLS[1].toFixed(1)}" r="3.5" fill="#0c4a6e" stroke="#38bdf8" stroke-width="1.2"/>
      <circle cx="${pLE[0].toFixed(1)}" cy="${pLE[1].toFixed(1)}" r="3" fill="#0c4a6e" stroke="#38bdf8" stroke-width="1.2"/>
      <circle cx="${pLW[0].toFixed(1)}" cy="${pLW[1].toFixed(1)}" r="5" fill="#38bdf8" stroke="#f0f9ff" stroke-width="1.3"/>
      <text x="${(pLW[0] + 7).toFixed(1)}" y="${(pLW[1] + 3).toFixed(1)}" fill="#7dd3fc" font-size="9.5" font-weight="800">L</text>

      <!-- Orientation labels -->
      <text x="26" y="147" fill="#6ee7b7" font-size="8.5" font-weight="700">← 右臂(R)</text>
      <text x="148" y="147" fill="#7dd3fc" font-size="8.5" font-weight="700">左臂(L) →</text>
    `;
  }

  function renderSidePose(proprio) {
    if (!svgSidePose || !proprio?.skeleton?.joints) return;
    const j = proprio.skeleton.joints;
    const pitch = Number(proprio.skeleton.torso_pitch_deg ?? 0);
    const pelvZ = Number(proprio.pelvis_z_cm ?? proprio.skeleton.pelvis_z_fk_cm ?? 79);
    const camPitchDeg = Number(proprio.skeleton.d435i_pitch_deg ?? -45);
    const bounds = proprio.workspace_bounds || { x_min: 0.14, x_max: 0.48, z_lo: -0.08, z_hi: 0.24 };
    const clampedAll = new Set([
      ...(proprio.clamped_edges?.left || []),
      ...(proprio.clamped_edges?.right || []),
    ]);

    hudSideBadge.textContent = `前倾 ${pitch >= 0 ? "+" : ""}${fmtNum(pitch, 0)}° · 骨盆 ${fmtNum(pelvZ, 0)}cm`;
    hudSideBadge.className = "hud-badge " + (pelvZ < 73 ? "warn" : "ok");

    // Side view facing Right (+X -> screen right, +Z -> screen up)
    const P = (pt) => [64 + pt[0] * 140, 137 - pt[2] * 85];
    const pPelv = P(j.pelvis);
    const pTorso = P(j.torso);
    const pHead = P(j.head);
    const pCam = P(j.d435i || j.head);
    const pLS = P(j.l_shoulder), pLE = P(j.l_elbow), pLW = P(j.l_wrist);
    const pRS = P(j.r_shoulder), pRE = P(j.r_elbow), pRW = P(j.r_wrist);
    const pLH = P(j.l_hip), pLK = P(j.l_knee), pLA = P(j.l_ankle);
    const pRH = P(j.r_hip), pRK = P(j.r_knee), pRA = P(j.r_ankle);

    const floorY = 137;
    // D435i vertical FoV cone (43.2 deg = +/-21.6 deg around camPitchDeg)
    const rayLen = 128;
    const toRad = (deg) => (deg * Math.PI) / 180;
    const aTop = toRad(camPitchDeg + 21.6);
    const aMid = toRad(camPitchDeg);
    const aBot = toRad(camPitchDeg - 21.6);
    const rTop = [pCam[0] + rayLen * Math.cos(aTop), pCam[1] - rayLen * Math.sin(aTop)];
    const rMid = [pCam[0] + rayLen * Math.cos(aMid), pCam[1] - rayLen * Math.sin(aMid)];
    const rBot = [pCam[0] + rayLen * Math.cos(aBot), pCam[1] - rayLen * Math.sin(aBot)];

    // Safe D435i hand box in (x, z)
    const pelvZ_m = j.pelvis[2];
    const bx0 = 64 + bounds.x_min * 140;
    const bx1 = 64 + bounds.x_max * 140;
    const bzTop = 137 - (pelvZ_m + bounds.z_hi) * 85;
    const bzBot = 137 - (pelvZ_m + bounds.z_lo) * 85;

    const cTop = clampedAll.has("z_max") ? "#ef4444" : "#38bdf866";
    const cBot = clampedAll.has("z_min") ? "#ef4444" : "#38bdf866";
    const cFront = clampedAll.has("x_max") ? "#ef4444" : "#38bdf866";
    const cBack = clampedAll.has("x_min") ? "#ef4444" : "#38bdf866";

    svgSidePose.innerHTML = `
      <!-- D435i Vertical FoV Cone (43.2 deg) -->
      <polygon points="${pCam[0].toFixed(1)},${pCam[1].toFixed(1)} ${rTop[0].toFixed(1)},${rTop[1].toFixed(1)} ${rBot[0].toFixed(1)},${rBot[1].toFixed(1)}"
        fill="rgba(56, 189, 248, 0.12)" stroke="rgba(56, 189, 248, 0.35)" stroke-width="0.9"/>
      <line x1="${pCam[0].toFixed(1)}" y1="${pCam[1].toFixed(1)}" x2="${rMid[0].toFixed(1)}" y2="${rMid[1].toFixed(1)}"
        stroke="rgba(56, 189, 248, 0.35)" stroke-width="0.9" stroke-dasharray="3,3"/>

      <!-- Safe visible hand workspace box (X-Z) -->
      <line x1="${bx0.toFixed(1)}" y1="${bzTop.toFixed(1)}" x2="${bx1.toFixed(1)}" y2="${bzTop.toFixed(1)}" stroke="${cTop}" stroke-width="${clampedAll.has("z_max") ? 2.4 : 1.1}" stroke-dasharray="${clampedAll.has("z_max") ? "" : "3,2"}"/>
      <line x1="${bx0.toFixed(1)}" y1="${bzBot.toFixed(1)}" x2="${bx1.toFixed(1)}" y2="${bzBot.toFixed(1)}" stroke="${cBot}" stroke-width="${clampedAll.has("z_min") ? 2.4 : 1.1}" stroke-dasharray="${clampedAll.has("z_min") ? "" : "3,2"}"/>
      <line x1="${bx1.toFixed(1)}" y1="${bzTop.toFixed(1)}" x2="${bx1.toFixed(1)}" y2="${bzBot.toFixed(1)}" stroke="${cFront}" stroke-width="${clampedAll.has("x_max") ? 2.4 : 1.1}" stroke-dasharray="${clampedAll.has("x_max") ? "" : "3,2"}"/>
      <line x1="${bx0.toFixed(1)}" y1="${bzTop.toFixed(1)}" x2="${bx0.toFixed(1)}" y2="${bzBot.toFixed(1)}" stroke="${cBack}" stroke-width="${clampedAll.has("x_min") ? 2.4 : 1.1}" stroke-dasharray="${clampedAll.has("x_min") ? "" : "3,2"}"/>
      <text x="${(bx1 + 3).toFixed(1)}" y="${(bzTop + 8).toFixed(1)}" fill="#38bdf8" font-size="7.5" opacity="0.85">D435i视野区</text>

      <!-- Floor -->
      <line x1="14" y1="${floorY}" x2="218" y2="${floorY}" stroke="#334155" stroke-width="1.5"/>

      <!-- Far (Left) Leg & Arm -->
      <g opacity="0.62">
        <polyline points="${pLH[0].toFixed(1)},${pLH[1].toFixed(1)} ${pLK[0].toFixed(1)},${pLK[1].toFixed(1)} ${pLA[0].toFixed(1)},${pLA[1].toFixed(1)}"
          fill="none" stroke="#475569" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
        <polyline points="${pLS[0].toFixed(1)},${pLS[1].toFixed(1)} ${pLE[0].toFixed(1)},${pLE[1].toFixed(1)} ${pLW[0].toFixed(1)},${pLW[1].toFixed(1)}"
          fill="none" stroke="#0ea5e9" stroke-width="4.8" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="${pLW[0].toFixed(1)}" cy="${pLW[1].toFixed(1)}" r="4.3" fill="#38bdf8" stroke="#e0f2fe" stroke-width="1"/>
      </g>

      <!-- Torso & Head Profile -->
      <line x1="${pPelv[0].toFixed(1)}" y1="${pPelv[1].toFixed(1)}" x2="${pTorso[0].toFixed(1)}" y2="${pTorso[1].toFixed(1)}"
        stroke="#334155" stroke-width="12" stroke-linecap="round"/>
      <line x1="${pPelv[0].toFixed(1)}" y1="${pPelv[1].toFixed(1)}" x2="${pHead[0].toFixed(1)}" y2="${(pHead[1] + 6).toFixed(1)}"
        stroke="#64748b" stroke-width="8" stroke-linecap="round"/>
      <circle cx="${pPelv[0].toFixed(1)}" cy="${pPelv[1].toFixed(1)}" r="4" fill="#cbd5e1"/>
      <rect x="${(pHead[0] - 8).toFixed(1)}" y="${(pHead[1] - 10).toFixed(1)}" width="17" height="16" rx="6" fill="#1e293b" stroke="#94a3b8" stroke-width="1.6"/>
      <!-- D435i Camera Box on Forehead -->
      <rect x="${(pCam[0] - 3).toFixed(1)}" y="${(pCam[1] - 3).toFixed(1)}" width="7" height="6" rx="1.5" fill="#38bdf8" stroke="#e0f2fe" stroke-width="0.9"/>

      <!-- Near (Right) Leg & Arm -->
      <polyline points="${pRH[0].toFixed(1)},${pRH[1].toFixed(1)} ${pRK[0].toFixed(1)},${pRK[1].toFixed(1)} ${pRA[0].toFixed(1)},${pRA[1].toFixed(1)}"
        fill="none" stroke="#94a3b8" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="${(pRA[0] - 6).toFixed(1)}" y1="${floorY - 1.5}" x2="${(pRA[0] + 13).toFixed(1)}" y2="${floorY - 1.5}" stroke="#cbd5e1" stroke-width="2.6" stroke-linecap="round"/>

      <polyline points="${pRS[0].toFixed(1)},${pRS[1].toFixed(1)} ${pRE[0].toFixed(1)},${pRE[1].toFixed(1)} ${pRW[0].toFixed(1)},${pRW[1].toFixed(1)}"
        fill="none" stroke="#10b981" stroke-width="5.2" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="${pRW[0].toFixed(1)}" cy="${pRW[1].toFixed(1)}" r="4.8" fill="#34d399" stroke="#ecfdf5" stroke-width="1.3"/>
      <text x="${(pRW[0] + 6).toFixed(1)}" y="${(pRW[1] + 3).toFixed(1)}" fill="#6ee7b7" font-size="9" font-weight="800">R</text>
      <text x="${(pLW[0] + 6).toFixed(1)}" y="${(pLW[1] - 5).toFixed(1)}" fill="#7dd3fc" font-size="8.5" font-weight="800">L</text>

      <!-- Forward hint -->
      <text x="155" y="147" fill="#94a3b8" font-size="8.5" font-weight="700">前方 (+X) →</text>
    `;
  }

  function renderTopRadar(proprio) {
    if (!svgTopRadar || !proprio) return;
    const b = proprio.workspace_bounds || { x_min: 0.14, x_max: 0.48, y_base: 0.15, y_slope: 0.42, y_max: 0.32 };
    const lAct = proprio.hand_rel_actual?.left || [0.23, 0.16, 0.05];
    const rAct = proprio.hand_rel_actual?.right || [0.23, -0.16, 0.05];
    const lTgt = proprio.hand_rel_target?.left || lAct;
    const rTgt = proprio.hand_rel_target?.right || rAct;
    const lEdges = new Set(proprio.clamped_edges?.left || []);
    const rEdges = new Set(proprio.clamped_edges?.right || []);
    const anyClamped = lEdges.size > 0 || rEdges.size > 0;

    hudRadarBadge.textContent = anyClamped ? "⚠ 触及视野边界" : "D435i 70° 视野内";
    hudRadarBadge.className = "hud-badge " + (anyClamped ? "bad" : "ok");

    // Top-Down Ego mapping: +X forward -> UP, +Y left -> LEFT, -Y right -> RIGHT
    const P = (x, y) => [110 - y * 215, 126 - x * 195];
    const yOut = (x) => Math.min(b.y_max, b.y_base + b.y_slope * x);

    const pCam = P(0.05, 0.0);
    // 70 deg horizontal FoV fan (+/- 35 deg)
    const fanR = 0.56;
    const fanAng = (35 * Math.PI) / 180;
    const pFanL = P(0.05 + fanR * Math.cos(fanAng), +fanR * Math.sin(fanAng));
    const pFanR = P(0.05 + fanR * Math.cos(fanAng), -fanR * Math.sin(fanAng));

    // Safe frustum trapezoid corners
    const yNear = yOut(b.x_min);
    const yFar = yOut(b.x_max);
    const cNL = P(b.x_min, +yNear);
    const cNR = P(b.x_min, -yNear);
    const cFL = P(b.x_max, +yFar);
    const cFR = P(b.x_max, -yFar);

    const hitXMax = lEdges.has("x_max") || rEdges.has("x_max");
    const hitXMin = lEdges.has("x_min") || rEdges.has("x_min");
    const hitLeftOut = lEdges.has("y_out");
    const hitRightOut = rEdges.has("y_out");

    const pL = P(lAct[0], lAct[1]);
    const pR = P(rAct[0], rAct[1]);
    const pLT = P(lTgt[0], lTgt[1]);
    const pRT = P(rTgt[0], rTgt[1]);
    const distL = Math.hypot(lTgt[0] - lAct[0], lTgt[1] - lAct[1]);
    const distR = Math.hypot(rTgt[0] - rAct[0], rTgt[1] - rAct[1]);

    svgTopRadar.innerHTML = `
      <!-- Range guide lines -->
      <line x1="110" y1="10" x2="110" y2="132" stroke="#17253d" stroke-width="1" stroke-dasharray="2,3"/>
      <line x1="20" y1="${P(0.25, 0)[1].toFixed(1)}" x2="200" y2="${P(0.25, 0)[1].toFixed(1)}" stroke="#17253d" stroke-width="0.9"/>

      <!-- 70 deg D435i Horizontal FoV Fan -->
      <polygon points="${pCam[0].toFixed(1)},${pCam[1].toFixed(1)} ${pFanL[0].toFixed(1)},${pFanL[1].toFixed(1)} ${pFanR[0].toFixed(1)},${pFanR[1].toFixed(1)}"
        fill="rgba(56, 189, 248, 0.10)" stroke="rgba(56, 189, 248, 0.25)" stroke-width="0.9"/>

      <!-- Safe workspace trapezoid with per-edge red clamp alert -->
      <polygon points="${cNL[0].toFixed(1)},${cNL[1].toFixed(1)} ${cFL[0].toFixed(1)},${cFL[1].toFixed(1)} ${cFR[0].toFixed(1)},${cFR[1].toFixed(1)} ${cNR[0].toFixed(1)},${cNR[1].toFixed(1)}"
        fill="rgba(16, 185, 129, 0.06)"/>
      <line x1="${cFL[0].toFixed(1)}" y1="${cFL[1].toFixed(1)}" x2="${cFR[0].toFixed(1)}" y2="${cFR[1].toFixed(1)}" stroke="${hitXMax ? "#ef4444" : "#38bdf877"}" stroke-width="${hitXMax ? 3 : 1.2}"/>
      <line x1="${cNL[0].toFixed(1)}" y1="${cNL[1].toFixed(1)}" x2="${cNR[0].toFixed(1)}" y2="${cNR[1].toFixed(1)}" stroke="${hitXMin ? "#ef4444" : "#38bdf877"}" stroke-width="${hitXMin ? 3 : 1.2}"/>
      <line x1="${cNL[0].toFixed(1)}" y1="${cNL[1].toFixed(1)}" x2="${cFL[0].toFixed(1)}" y2="${cFL[1].toFixed(1)}" stroke="${hitLeftOut ? "#ef4444" : "#38bdf877"}" stroke-width="${hitLeftOut ? 3 : 1.2}"/>
      <line x1="${cNR[0].toFixed(1)}" y1="${cNR[1].toFixed(1)}" x2="${cFR[0].toFixed(1)}" y2="${cFR[1].toFixed(1)}" stroke="${hitRightOut ? "#ef4444" : "#38bdf877"}" stroke-width="${hitRightOut ? 3 : 1.2}"/>

      <!-- Robot shoulders & head silhouette -->
      <rect x="78" y="119" width="64" height="12" rx="6" fill="#1e293b" stroke="#64748b" stroke-width="1.4"/>
      <circle cx="110" cy="122" r="7" fill="#334155" stroke="#94a3b8" stroke-width="1.4"/>
      <polygon points="110,111 106,118 114,118" fill="#38bdf8"/>

      <!-- Optional target ghost rings if actual lags target -->
      ${distL > 0.025 ? `<circle cx="${pLT[0].toFixed(1)}" cy="${pLT[1].toFixed(1)}" r="6" fill="none" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="2,2"/>` : ""}
      ${distR > 0.025 ? `<circle cx="${pRT[0].toFixed(1)}" cy="${pRT[1].toFixed(1)}" r="6" fill="none" stroke="#34d399" stroke-width="1.2" stroke-dasharray="2,2"/>` : ""}

      <!-- Arm links from shoulders to live wrists -->
      <line x1="84" y1="123" x2="${pL[0].toFixed(1)}" y2="${pL[1].toFixed(1)}" stroke="#0ea5e9" stroke-width="2.4" stroke-opacity="0.75"/>
      <line x1="136" y1="123" x2="${pR[0].toFixed(1)}" y2="${pR[1].toFixed(1)}" stroke="#10b981" stroke-width="2.4" stroke-opacity="0.75"/>

      <!-- Live wrist dots -->
      <circle cx="${pL[0].toFixed(1)}" cy="${pL[1].toFixed(1)}" r="5.5" fill="#38bdf8" stroke="#f0f9ff" stroke-width="1.4"/>
      <text x="${(pL[0] - 13).toFixed(1)}" y="${(pL[1] + 3).toFixed(1)}" fill="#7dd3fc" font-size="9.5" font-weight="800">L</text>

      <circle cx="${pR[0].toFixed(1)}" cy="${pR[1].toFixed(1)}" r="5.5" fill="#34d399" stroke="#ecfdf5" stroke-width="1.4"/>
      <text x="${(pR[0] + 8).toFixed(1)}" y="${(pR[1] + 3).toFixed(1)}" fill="#6ee7b7" font-size="9.5" font-weight="800">R</text>

      <!-- Labels & live cm coordinates -->
      <text x="97" y="13" fill="#94a3b8" font-size="8.5" font-weight="700">↑ 前方</text>
      <text x="6" y="146" fill="#7dd3fc" font-size="8.2" font-family="Consolas,monospace">L(${(lAct[0]*100).toFixed(0)},${(lAct[1]*100).toFixed(0)},${(lAct[2]*100)>=0?"+":""}${(lAct[2]*100).toFixed(0)})</text>
      <text x="122" y="146" fill="#6ee7b7" font-size="8.2" font-family="Consolas,monospace">R(${(rAct[0]*100).toFixed(0)},${(rAct[1]*100).toFixed(0)},${(rAct[2]*100)>=0?"+":""}${(rAct[2]*100).toFixed(0)})</text>
    `;
  }

  function renderSingleHandFingers(container, pillEl, handData, side) {
    if (!container || !pillEl || !handData) return;
    const code = handData.status_code || "open";
    const label = handData.status_label || "张开";
    pillEl.textContent = label;
    pillEl.className = "hand-pill " + code;

    const closures = handData.finger_closure_5 || [0, 0, 0, 0, 0];
    const normals = handData.touch_normals_5 || [0, 0, 0, 0, 0];
    let html = "";
    for (let i = 0; i < 5; i++) {
      const pct = Math.max(4, Math.min(100, Number(closures[i] || 0)));
      const force = Number(normals[i] || 0);
      const ledCls = force > 120 ? "firm" : force > 10 ? "light" : "";
      const tip = `${FINGER_NAMES[i]}指: 闭合 ${pct.toFixed(0)}% · 法向力 ${force}`;
      html += `
        <div class="finger-col" title="${tip}">
          <span class="f-led ${ledCls}"></span>
          <div class="f-track">
            <div class="f-fill ${side}" style="height:${pct.toFixed(0)}%"></div>
          </div>
          <span class="f-lbl">${FINGER_NAMES[i]}</span>
        </div>
      `;
    }
    container.innerHTML = html;
  }

  function renderHandsAndReceipt(proprio, data) {
    if (!proprio) return;
    const hands = proprio.hands;
    if (hands) {
      const ht = (hands.hand_type || "Revo2").toUpperCase();
      hudHandsMeta.textContent = ht === "BRAINCO" ? "Revo2Touch 触觉" : ht === "BRAINCO_SIM" ? "仿真灵巧手" : ht;
      renderSingleHandFingers(fingersLeft, pillHandLeft, hands.left, "left");
      renderSingleHandFingers(fingersRight, pillHandRight, hands.right, "right");
    }

    const receipt = proprio.last_receipt || { level: "info", text: data.last_action || "已就绪" };
    const lvl = receipt.level || "info";
    const tagMap = { ok: "成功", warn: "提醒", error: "急停", info: "状态" };
    hudReceiptBar.className = "receipt-bar " + lvl;
    hudReceiptTag.textContent = tagMap[lvl] || "回执";
    hudReceiptText.textContent = receipt.text || data.last_action || "已就绪";
  }

  function renderProprioHUD(data) {
    const proprio = data.proprio;
    const imgs = data.images || {};
    if (imgs.pose_front && imgPoseFront) {
      imgPoseFront.src = imgs.pose_front;
      imgPoseFront.hidden = false;
      if (svgFrontPose) svgFrontPose.style.display = "none";
    } else if (imgPoseFront) {
      imgPoseFront.hidden = true;
      if (svgFrontPose) svgFrontPose.style.display = "block";
    }
    if (imgs.pose_side && imgPoseSide) {
      imgPoseSide.src = imgs.pose_side;
      imgPoseSide.hidden = false;
      if (svgSidePose) svgSidePose.style.display = "none";
    } else if (imgPoseSide) {
      imgPoseSide.hidden = true;
      if (svgSidePose) svgSidePose.style.display = "block";
    }

    if (!proprio) return;
    // Update Front/Side badges (and SVG fallback if 3D images are not available)
    if (imgs.pose_front && proprio.skeleton) {
      const tilt = Number(proprio.tilt_deg ?? 0);
      const roll = Number(proprio.skeleton.torso_roll_deg ?? 0);
      hudFrontBadge.textContent = `倾角 ${fmtNum(tilt, 1)}° · 侧倾 ${roll >= 0 ? "+" : ""}${fmtNum(roll, 0)}°`;
      hudFrontBadge.className = "hud-badge " + (tilt > 10 ? "bad" : tilt > 5 ? "warn" : "ok");
    } else {
      renderFrontPose(proprio);
    }
    if (imgs.pose_side && proprio.skeleton) {
      const pitch = Number(proprio.skeleton.torso_pitch_deg ?? 0);
      const pelvZ = Number(proprio.pelvis_z_cm ?? proprio.skeleton.pelvis_z_fk_cm ?? 79);
      hudSideBadge.textContent = `前倾 ${pitch >= 0 ? "+" : ""}${fmtNum(pitch, 0)}° · 骨盆 ${fmtNum(pelvZ, 0)}cm`;
      hudSideBadge.className = "hud-badge " + (pelvZ < 73 ? "warn" : "ok");
    } else {
      renderSidePose(proprio);
    }
    renderTopRadar(proprio);
    renderHandsAndReceipt(proprio, data);
  }

  function renderState(data) {
    currentBackend = data.backend || "sim";
    const isReal = currentBackend === "real";
    const hw = data.hardware || null;

    if (data.images && data.backend !== "real") {
      if (data.images.head) imgHead.src = data.images.head;
      if (data.images.depth) imgDepth.src = data.images.depth;
    }

    // Backend-specific UI controls
    sceneSelector.hidden = isReal;
    showOperatorBar = Boolean(isReal && hw?.show_operator_bar);
    btnEstop.hidden = !showOperatorBar;
    btnReset.textContent = isReal ? "回准备姿" : "重置场景";
    btnStepFine.textContent = isReal ? "精细 5cm" : "精细 2cm";
    btnStepMedium.textContent = isReal ? "标准 7cm" : "标准 4cm";
    btnStepLarge.textContent = isReal ? "大步 10cm" : "大步 7cm";

    modeBadge.classList.remove("real", "dryrun", "estopped");
    if (isReal && hw) {
      const camInfo = hw.camera || {};
      currentAnchorState = hw.anchor_state || (hw.estopped ? "STOPPED" : "READY_FOR_STAND");
      if (hw.estopped || currentAnchorState === "STOPPED") {
        modeBadge.textContent = "STOPPED · 阻尼退出";
        modeBadge.classList.add("estopped");
      } else if (hw.dry_run) {
        modeBadge.textContent = showOperatorBar
          ? `DRY-RUN · ${currentAnchorState} · ${hw.control_mode}`
          : currentAnchorState === "TRACKING"
            ? `DRY-RUN · Skydive 控制中`
            : `DRY-RUN · 等待人工终端启用 (${currentAnchorState})`;
        modeBadge.classList.add("dryrun");
      } else {
        modeBadge.textContent = showOperatorBar
          ? `REAL G1 · ${currentAnchorState} · ${hw.control_mode}`
          : currentAnchorState === "TRACKING"
            ? `REAL G1 · Skydive 控制中`
            : `REAL G1 · 等待人工终端启用 (${currentAnchorState})`;
        modeBadge.classList.add("real");
      }
      const camModel = camInfo.model || "Intel D455";
      camTitleRgb.textContent = `1. 头部实拍 RGB · ${camModel}`;
      camSubRgb.textContent = `${camInfo.device || camModel} · ${camInfo.fps ?? 0} fps`;
      camTitleDepth.textContent = `2. 头部深度 · ${camModel} Depth`;
      camSubDepth.textContent = `${camInfo.inpaint || "Raw Depth (无补洞)"} · 0.0~2.0m · scale=${camInfo.depth_scale ?? 0.001}m`;
      startRealLiveFeed();
    } else {
      currentAnchorState = "TRACKING";
      modeBadge.textContent = "SIM · MuJoCo Anchor 1";
      camTitleRgb.textContent = "1. 头部相机 RGB · D435i (koda_front)";
      camSubRgb.textContent = "机载第一人称彩色视角";
      camTitleDepth.textContent = "2. 头部相机深度 · D435i Depth";
      camSubDepth.textContent = "同视角真实深度（暖近 / 冷远）";
    }
    applyAnchorGate();

    // Sim-only background third-view recorder
    const rec = data.recording;
    if (rec) {
      recControls.hidden = false;
      const seconds = rec.seconds || 0;
      const minutes = String(Math.floor(seconds / 60)).padStart(2, "0");
      const remain = ((Math.floor(seconds * 10) % 600) / 10).toFixed(1).padStart(4, "0");
      recStatus.classList.toggle("active", rec.active);
      recStatus.textContent = rec.error
        ? "录制异常"
        : rec.active
        ? "录制中 " + minutes + ":" + remain
        : "已停止";
      recStatus.title = "按仿真时间录制 25 帧/秒，等待操作时暂停计时";
      videoBtn.dataset.action = rec.active ? "video_stop" : "video_start";
      videoBtn.textContent = rec.active ? "停止并保存" : "开始录制";
      videoBtn.title = rec.active ? "保存到项目的 recordings 文件夹" : "开始后台录像";
      downloadClip.hidden = !rec.latest;
      if (rec.latest) {
        downloadClip.href = "/recordings/" + encodeURIComponent(rec.latest);
        downloadClip.download = rec.latest;
        downloadClip.title = "下载上一段录像 " + rec.latest;
      }
    } else {
      recControls.hidden = true;
    }

    elStepCount.textContent = String(data.action_count ?? 0);
    elPelvisZ.textContent = `${data.pelvis_z_cm ?? "--"} cm`;
    elLastAction.textContent = data.last_action || "已就绪";
    const warning = rec?.error || data.warning;
    elWarning.textContent = warning ? `⚠ ${warning}` : "";

    tagWalkCm.textContent = String(data.walk_cm ?? 8);
    tagSquatCm.textContent = String(data.squat_cm ?? 5);
    tagRightCm.textContent = String(data.step_cm ?? 4);
    tagLeftCm.textContent = String(data.step_cm ?? 4);

    // Scene & Step chips highlight
    if (!isReal) {
      document.getElementById("btnSceneDrawer").classList.toggle("active", data.scene_name === "drawer");
      document.getElementById("btnScenePlate").classList.toggle("active", data.scene_name === "plate");
    }
    document.getElementById("btnStepFine").classList.toggle("active", data.step_profile === "fine");
    document.getElementById("btnStepMedium").classList.toggle("active", data.step_profile === "medium");
    document.getElementById("btnStepLarge").classList.toggle("active", data.step_profile === "large");

    // Gripper highlight
    const rg = data.right_gripper || "open";
    const lg = data.left_gripper || "open";
    const wrapped = data.task?.wrapped || [];
    const pHands = data.proprio?.hands;
    function handLabel(side, preset) {
      if (pHands?.[side]?.status_label) return pHands[side].status_label;
      if (isReal) return gripLabelMapReal[preset] || preset;
      if (!wrapped.includes(side)) return gripLabelMapSim[preset] || preset;
      return data.task.can_lifted ? "已提起" : "已包住";
    }
    const anyGrasped = wrapped.length > 0 || pHands?.left?.status_code === "grasped" || pHands?.right?.status_code === "grasped";
    elGrippers.textContent = `左 ${handLabel("left", lg)} · 右 ${handLabel("right", rg)}`;
    elGrippers.classList.toggle("ok", anyGrasped);
    document.getElementById("btnRightOpen").classList.toggle("grip-active", rg === "open");
    document.getElementById("btnRightHalf").classList.toggle("grip-active", rg === "half");
    document.getElementById("btnRightGrasp").classList.toggle("grip-active", rg === "grasp");

    document.getElementById("btnLeftOpen").classList.toggle("grip-active", lg === "open");
    document.getElementById("btnLeftHalf").classList.toggle("grip-active", lg === "half");
    document.getElementById("btnLeftGrasp").classList.toggle("grip-active", lg === "grasp");

    // Visual Proprioception HUD (Front/Side Full-Body + Top-Down Radar + Tactile + Receipt)
    renderProprioHUD(data);

    // Stability / IMU status
    const task = data.task || {};
    if (isReal && hw?.estopped) {
      elStable.textContent = "急停中";
      elStable.classList.remove("ok");
      elStable.classList.add("bad");
    } else if (isReal && hw) {
      elStable.textContent = task.robot_stable ? `正常 (倾角 ${hw.tilt_deg}°)` : `异常 (${hw.tilt_deg}°)`;
      elStable.classList.toggle("ok", !!task.robot_stable);
      elStable.classList.toggle("bad", !task.robot_stable);
    } else {
      elStable.textContent = task.robot_stable ? "稳定站立" : "已失衡";
      elStable.classList.toggle("ok", !!task.robot_stable);
      elStable.classList.toggle("bad", !task.robot_stable);
    }
  }

  async function sendAction(actionId, btnText) {
    if (isBusy && actionId !== "estop" && actionId !== "anchor_stop") return;
    setBusy(true, btnText);
    try {
      const url = actionId === "reset" ? "/api/reset" : (actionId === "estop" || actionId === "anchor_stop") ? "/api/estop" : "/api/action";
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: actionId }),
      });
      const data = await res.json();
      if (!res.ok) {
        elWarning.textContent = `⚠ ${data.error || "请求失败"}`;
      } else {
        renderState(data);
      }
    } catch (err) {
      elWarning.textContent = `⚠ 网络错误: ${err.message}`;
    } finally {
      setBusy(false);
    }
  }

  allButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const actionId = btn.getAttribute("data-action");
      sendAction(actionId, btn.textContent.trim());
    });
  });

  async function init() {
    setBusy(true, "加载初始状态");
    try {
      const res = await fetch("/api/state");
      const data = await res.json();
      renderState(data);
    } catch (err) {
      elWarning.textContent = `⚠ 初始化失败: ${err.message}`;
    } finally {
      setBusy(false);
    }
  }

  init();
})();
