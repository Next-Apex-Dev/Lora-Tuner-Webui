/* 训练平台前端逻辑 */
(function () {
  "use strict";

  var $ = function (id) { return document.getElementById(id); };
  var state = { jobId: null, job: null, es: null, logSeen: 0, losses: [], sys: null };

  // -------------------------------------------------- 工具
  function fmtBytes(n) {
    if (!n && n !== 0) return "—";
    if (n > 1073741824) return (n / 1073741824).toFixed(2) + " GB";
    if (n > 1048576) return (n / 1048576).toFixed(2) + " MB";
    if (n > 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }
  function fmtTime(ts) {
    if (!ts) return "—";
    var d = new Date(ts * 1000);
    return d.toLocaleTimeString("zh-CN", { hour12: false });
  }
  function fmtDur(sec) {
    if (sec === null || sec === undefined) return "—";
    if (!isFinite(sec) || sec < 0) return "—";
    if (sec < 60) return sec.toFixed(0) + " 秒";
    var m = Math.floor(sec / 60), s = Math.round(sec % 60);
    if (m < 60) return m + " 分 " + s + " 秒";
    return Math.floor(m / 60) + " 小时 " + (m % 60) + " 分";
  }
  function api(path, opts) {
    return fetch(path, opts).then(function (r) {
      return r.json().catch(function () { return { ok: false, error: "响应解析失败" }; });
    });
  }
  function setMsg(text, kind) {
    var el = $("formMsg");
    el.textContent = text || "";
    el.className = "msg" + (kind ? " " + kind : "");
  }

  // -------------------------------------------------- 系统信息
  function refreshSystem() {
    return api("/api/system").then(function (res) {
      if (!res || !res.ok) return;
      var s = res.system;
      state.sys = s;
      var pills = [];
      pills.push({ t: "设备: " + (s.device_decision || "cpu").toUpperCase(), c: s.device_decision === "cuda" ? "ok" : "" });
      var gpuNames = (s.gpus && s.gpus.length)
        ? s.gpus.map(function (g) { return g.name; }).join(", ")
        : "无";
      pills.push({ t: "GPU: " + gpuNames, c: (s.gpus && s.gpus.length) ? "ok" : "warn" });
      pills.push({ t: "内存 " + (s.memory.used_pct || 0).toFixed(0) + "% / " + (s.memory.total_gb || 0).toFixed(1) + "GB", c: (s.memory.used_pct || 0) >= s.mem_threshold ? "warn" : "" });
      pills.push({ t: "PyTorch " + (s.torch.installed ? s.torch.version : "未安装"), c: s.torch.installed ? "info" : "warn" });
      if (s.gpu_name && s.gpu_name !== "无") {
        pills.push({ t: "卡: " + s.gpu_name, c: "ok" });
      }
      pills.push({ t: "transformers " + (s.transformers ? "已安装" : "未安装"), c: s.transformers ? "info" : "warn" });
      pills.push({ t: "保护阈值 " + s.mem_threshold + "%", c: "info" });
      $("systemPills").innerHTML = pills.map(function (p) {
        return '<span class="pill ' + (p.c || "") + '">' + p.t + "</span>";
      }).join("");
    }).catch(function () {});
  }

  // -------------------------------------------------- 路径检测
  function inspect() {
    setMsg("检测中…");
    return api("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_dir: $("modelDir").value.trim(),
        dataset_path: $("datasetPath").value.trim(),
        device: $("device").value
      })
    }).then(function (res) {
      var mh = $("modelHint"), dh = $("datasetHint");
      mh.className = "hint"; dh.className = "hint";
      var msg = [];
      if (res.model) {
        mh.textContent = res.model.desc || "";
        mh.className = "hint " + (res.model.kind === "error" ? "err" : "ok");
      }
      if (res.dataset) {
        if (res.dataset.kind === "error") {
          dh.textContent = res.dataset.desc;
          dh.className = "hint err";
        } else {
          dh.textContent = "识别为 " + res.dataset.kind + "，共 " + res.dataset.count + " 条样本（字段：" + res.dataset.field + "）";
          dh.className = "hint ok";
        }
      }
      if (res.device) msg.push("设备：" + res.device.device.toUpperCase() + "（" + res.device.reason + "）");
      setMsg(msg.join("  |  "), "ok");
    }).catch(function (e) { setMsg("检测失败：" + e, "err"); });
  }

  // -------------------------------------------------- 启动训练
  function startTraining() {
    var modelDir = $("modelDir").value.trim();
    var datasetPath = $("datasetPath").value.trim();
    if (!modelDir) { setMsg("请填写模型权重文件夹路径", "err"); return; }
    if (!datasetPath) { setMsg("请填写数据集路径", "err"); return; }
    setMsg("正在启动训练…");
    $("startBtn").disabled = true;
    api("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_dir: modelDir,
        dataset_path: datasetPath,
        steps: parseInt($("steps").value, 10) || 1000,
        save_every: parseInt($("saveEvery").value, 10) || 50,
        batch_size: parseInt($("batchSize").value, 10) || 8,
        lr: parseFloat($("lr").value) || 0.002,
        device: $("device").value,
        engine: $("engine").value
      })
    }).then(function (res) {
      if (!res || !res.ok) {
        setMsg((res && res.error) || "启动失败", "err");
        $("startBtn").disabled = false;
        return;
      }
      state.jobId = res.job.id;
      state.losses = [];
      state.logSeen = 0;
      $("stopBtn").disabled = false;
      $("logBox").innerHTML = "";
      setMsg("任务已启动：" + state.jobId, "ok");
      applyJob(res.job);
      subscribe(state.jobId);
      pollLogs();
    }).catch(function (e) {
      setMsg("启动失败：" + e, "err");
      $("startBtn").disabled = false;
    });
  }

  // -------------------------------------------------- SSE 订阅
  function subscribe(jobId) {
    if (state.es) { try { state.es.close(); } catch (e) {} }
    var es = new EventSource("/api/jobs/" + jobId + "/events");
    state.es = es;
    es.onmessage = function (ev) {
      try { applyJob(JSON.parse(ev.data)); } catch (e) {}
    };
    es.onerror = function () { /* 由轮询兜底 */ };
  }

  // -------------------------------------------------- 轮询日志
  function pollLogs() {
    if (!state.jobId) return;
    api("/api/jobs/" + state.jobId + "/logs").then(function (res) {
      if (!res || !res.ok) return;
      var box = $("logBox");
      var logs = res.logs || [];
      var fresh = logs.filter(function (l) { return l.seq > state.logSeen; });
      if (!fresh.length) return;
      fresh.forEach(function (l) {
        state.logSeen = l.seq;
        var div = document.createElement("div");
        div.className = "log-line " + (l.level || "info");
        div.innerHTML = '<span class="log-time">' + fmtTime(l.ts) + "</span>" +
          escapeHtml(l.message);
        box.appendChild(div);
      });
      box.scrollTop = box.scrollHeight;
    }).catch(function () {});
  }

  function escapeHtml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // -------------------------------------------------- 应用任务状态
  function applyJob(job) {
    if (!job) return;
    state.job = job;
    var total = job.steps || 0;
    var step = job.step || 0;
    var pct = total ? Math.min(100, (step / total) * 100) : 0;
    $("progressFill").style.width = pct + "%";
    $("stepText").textContent = step + " / " + total + " 步";
    $("etaText").textContent = "ETA " + fmtDur(job.eta);
    $("lossVal").textContent = job.loss === null || job.loss === undefined ? "—" : Number(job.loss).toFixed(5);
    $("bestLoss").textContent = job.best_loss === null || job.best_loss === undefined ? "—" : Number(job.best_loss).toFixed(5);
    $("lrVal").textContent = job.lr_now ? Number(job.lr_now).toExponential(2) : "—";
    $("tpsVal").textContent = job.tokens_per_sec ? job.tokens_per_sec.toFixed(0) + " tok/s" : "—";
    $("stepTime").textContent = job.step_time ? (job.step_time * 1000).toFixed(0) + " ms" : "—";
    var engineName = (job.engine || "—").split("（")[0].split("(")[0].trim();
    $("engineVal").textContent = (job.device || "—") + " / " + engineName;

    var badge = $("statusBadge");
    var map = {
      pending: ["排队中", ""], running: ["运行中", "run"], stopping: ["终止中", "warn"],
      stopped: ["已终止", "warn"], completed: ["已完成", "run"], failed: ["失败", "err"]
    };
    var m = map[job.status] || ["空闲", ""];
    badge.textContent = m[0];
    badge.className = "status-badge " + m[1];
    $("stage").textContent = job.stage || "";

    // 内存仪表
    var mem = job.memory || {};
    var mp = mem.used_pct || 0;
    $("memPct").textContent = mp.toFixed(1) + "%";
    var fill = $("memFill");
    fill.style.width = Math.min(100, mp) + "%";
    fill.className = "gfill" + (mp >= (state.sys && state.sys.mem_critical || 97) ? " danger" : (mp >= (state.sys && state.sys.mem_threshold || 95) ? " warn" : ""));
    if (state.sys) {
      $("memMark").style.left = state.sys.mem_threshold + "%";
    }
    $("memFoot").textContent = "已用 " + (mem.used_gb || 0).toFixed(2) + " GB / 共 " +
      (mem.total_gb || 0).toFixed(2) + " GB，进程 RSS " + (mem.proc_rss_gb || 0).toFixed(2) + " GB";

    // GPU 仪表
    var gpus = (state.sys && state.sys.gpus) || [];
    if (gpus.length) {
      var g = gpus[0];
      $("gpuVal").textContent = (g.util || 0).toFixed(0) + "%";
      $("gpuFill").style.width = Math.min(100, g.util || 0) + "%";
      $("gpuFoot").textContent = g.name + " · 显存 " + (g.mem_used_mb || 0).toFixed(0) + "/" +
        (g.mem_total_mb || 0).toFixed(0) + " MB";
    } else {
      $("gpuVal").textContent = "无";
      $("gpuFill").style.width = "0%";
      $("gpuFoot").textContent = "未检测到 GPU（已自动使用 CPU）";
    }

    // 状态标记
    var th = job.throttle || {};
    var tf = $("throttleFlag");
    if (th.active) {
      tf.textContent = "限速：已降速至最低（等级 " + (th.level || 1) + "）";
      tf.className = "flag warn";
    } else {
      tf.textContent = "限速：正常";
      tf.className = "flag";
    }
    $("oomFlag").textContent = "OOM 保护：" + (job.oom_events || 0) + " 次";
    $("oomFlag").className = "flag" + ((job.oom_events || 0) > 0 ? " err" : "");
    var ck = job.checkpoints || [];
    $("ckptFlag").textContent = "检查点：" + ck.length;

    if (job.loss !== null && job.loss !== undefined) {
      state.losses.push({ s: job.step, l: Number(job.loss) });
      if (state.losses.length > 600) state.losses.shift();
      drawChart();
    }

    // 检查点列表
    var list = $("ckptList");
    if (ck.length) {
      list.innerHTML = ck.slice().reverse().map(function (c) {
        var links = (c.files || []).map(function (f) {
          return '<a href="/api/jobs/' + state.jobId + "/download/" + encodeURIComponent(f) + '">↓ ' + f + "</a>";
        }).join("　");
        return '<div class="ckpt"><div class="name">step ' + c.step + "</div>" +
          '<div class="meta">' + fmtTime(c.time) + " · " + fmtBytes(c.size) + "</div>" +
          '<div class="meta">' + links + "</div></div>";
      }).join("");
    }

    if (job.status === "completed" || job.status === "stopped" || job.status === "failed") {
      $("startBtn").disabled = false;
      $("stopBtn").disabled = true;
      if (state.es) { try { state.es.close(); } catch (e) {} state.es = null; }
    }
  }

  // -------------------------------------------------- Loss 曲线
  function drawChart() {
    var cv = $("lossChart");
    var ctx = cv.getContext("2d");
    var w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    var data = state.losses;
    if (data.length < 2) {
      ctx.fillStyle = "#5b6b82";
      ctx.font = "13px sans-serif";
      ctx.fillText("等待训练数据…", 16, h / 2);
      return;
    }
    var xs = data.map(function (d) { return d.s; });
    var ys = data.map(function (d) { return d.l; });
    var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
    var minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
    if (maxY - minY < 1e-9) { maxY = minY + 1e-6; minY = minY - 1e-6; }
    var pad = 26;
    function px(x) { return pad + (x - minX) / Math.max(1e-9, maxX - minX) * (w - pad * 2); }
    function py(y) { return h - pad - (y - minY) / Math.max(1e-9, maxY - minY) * (h - pad * 2); }
    // 网格
    ctx.strokeStyle = "#1b2534";
    ctx.lineWidth = 1;
    for (var i = 0; i <= 4; i++) {
      var gy = pad + i * (h - pad * 2) / 4;
      ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(w - pad, gy); ctx.stroke();
    }
    // 面积
    var grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "rgba(79,140,255,0.35)");
    grad.addColorStop(1, "rgba(79,140,255,0.02)");
    ctx.beginPath();
    ctx.moveTo(px(xs[0]), h - pad);
    data.forEach(function (d) { ctx.lineTo(px(d.s), py(d.l)); });
    ctx.lineTo(px(xs[xs.length - 1]), h - pad);
    ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();
    // 曲线
    ctx.beginPath();
    data.forEach(function (d, i) {
      var X = px(d.s), Y = py(d.l);
      if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
    });
    ctx.strokeStyle = "#4f8cff"; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = "#8798ae";
    ctx.font = "11px sans-serif";
    ctx.fillText("loss " + minY.toFixed(4), pad, 14);
    ctx.fillText(minY.toFixed(4) + " ~ " + maxY.toFixed(4), pad, h - 6);
    ctx.fillText("step " + minX, pad, h - 18);
    var t = "step " + maxX;
    ctx.fillText(t, w - pad - ctx.measureText(t).width, h - 18);
    $("lossNote").textContent = data.length + " 个采样点";
  }

  // -------------------------------------------------- 终止
  function stopTraining() {
    if (!state.jobId) return;
    // 直接终止，不弹确认框：保证「随时可停」是一步到位的
    $("stopBtn").disabled = true;
    api("/api/jobs/" + state.jobId + "/stop", { method: "POST" }).then(function (res) {
      setMsg(res && res.ok ? "已发送终止指令，正在安全停止…" : "终止失败", res && res.ok ? "ok" : "err");
    }).catch(function (e) { setMsg("终止失败：" + e, "err"); });
  }

  // -------------------------------------------------- 初始化
  document.addEventListener("DOMContentLoaded", function () {
    $("startBtn").addEventListener("click", startTraining);
    $("stopBtn").addEventListener("click", stopTraining);
    $("inspectBtn").addEventListener("click", inspect);
    refreshSystem();
    drawChart();
    setInterval(refreshSystem, 3000);
    setInterval(pollLogs, 2000);
  });
})();
