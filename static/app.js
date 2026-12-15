(() => {
  const imgHead = document.getElementById("imgHead");
  const imgDepth = document.getElementById("imgDepth");
  const videoBtn = document.getElementById("videoBtn");
  const recStatus = document.getElementById("recStatus");
  const downloadClip = document.getElementById("downloadClip");
  const busyToast = document.getElementById("busyToast");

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

  const allButtons = Array.from(document.querySelectorAll("button[data-action]"));
  let isBusy = false;

  const gripLabelMap = {
    open: "张开",
    half: "预弯",
    grasp: "未抓住",
  };

  function setBusy(busy, label = "") {
    isBusy = busy;
    allButtons.forEach((btn) => {
      btn.disabled = busy;
    });
    if (busy) {
      busyToast.textContent = label ? `正在执行: ${label} ...` : "正在执行物理仿真...";
      busyToast.classList.add("show");
    } else {
      busyToast.classList.remove("show");
    }
  }

  function renderState(data) {
    if (data.images) {
      if (data.images.head) imgHead.src = data.images.head;
      if (data.images.depth) imgDepth.src = data.images.depth;
    }

    const rec = data.recording;
    if (rec) {
      const seconds = rec.seconds || 0;
      const minutes = String(Math.floor(seconds / 60)).padStart(2, '0');
      const remain = (Math.floor(seconds * 10) % 600 / 10).toFixed(1).padStart(4, '0');
      recStatus.classList.toggle("active", rec.active);
      recStatus.textContent = rec.error ? "录制异常" : rec.active
        ? "录制中 " + minutes + ":" + remain : "已停止";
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
    document.getElementById("btnSceneDrawer").classList.toggle("active", data.scene_name === "drawer");
    document.getElementById("btnScenePlate").classList.toggle("active", data.scene_name === "plate");
    document.getElementById("btnStepFine").classList.toggle("active", data.step_profile === "fine");
    document.getElementById("btnStepMedium").classList.toggle("active", data.step_profile === "medium");
    document.getElementById("btnStepLarge").classList.toggle("active", data.step_profile === "large");

    // Gripper highlight
    const rg = data.right_gripper || "open";
    const lg = data.left_gripper || "open";
    const wrapped = data.task?.wrapped || [];
    function handLabel(side, preset) {
      if (!wrapped.includes(side)) return gripLabelMap[preset] || preset;
      return data.task.can_lifted ? "已提起" : "已包住";
    }
    elGrippers.textContent = `左 ${handLabel("left", lg)} · 右 ${handLabel("right", rg)}`;
    elGrippers.classList.toggle("ok", wrapped.length > 0);
    document.getElementById("btnRightOpen").classList.toggle("grip-active", rg === "open");
    document.getElementById("btnRightHalf").classList.toggle("grip-active", rg === "half");
    document.getElementById("btnRightGrasp").classList.toggle("grip-active", rg === "grasp");

    document.getElementById("btnLeftOpen").classList.toggle("grip-active", lg === "open");
    document.getElementById("btnLeftHalf").classList.toggle("grip-active", lg === "half");
    document.getElementById("btnLeftGrasp").classList.toggle("grip-active", lg === "grasp");

    // Task & stability
    const task = data.task || {};
    elStable.textContent = task.robot_stable ? "稳定站立" : "已失衡";
    elStable.classList.toggle("ok", !!task.robot_stable);
    elStable.classList.toggle("bad", !task.robot_stable);
  }

  async function sendAction(actionId, btnText) {
    if (isBusy) return;
    setBusy(true, btnText);
    try {
      const url = actionId === "reset" ? "/api/reset" : "/api/action";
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
