(() => {
  const el = id => document.getElementById(id);
  const image = el("v"), canvas = el("laneOverlay"), enabled = el("laneOn");
  const message = text => { el("laneMsg").textContent = text; };
  let saved, draft, start, editing = false;

  function paint() {
    const w = image.clientWidth, h = image.clientHeight;
    canvas.style.left = image.offsetLeft + "px";
    canvas.style.top = image.offsetTop + "px";
    canvas.width = w;
    canvas.height = h;
    if (!draft || (!enabled.checked && !editing)) return;
    const [l,t,r,b] = draft;
    const ctx = canvas.getContext("2d");
    ctx.lineWidth = 2;
    ctx.strokeStyle = editing ? "#ffd153" : "#64ffdb";
    ctx.setLineDash([7, 4]);
    ctx.strokeRect(l*w, t*h, (r-l)*w, (b-t)*h);
  }
  function drawMode(on) {
    editing = on;
    start = null;
    canvas.style.pointerEvents = on ? "auto" : "none";
    canvas.style.touchAction = "none";
    canvas.style.cursor = "crosshair";
    paint();
  }
  function point(e) {
    const rect = canvas.getBoundingClientRect();
    const clamp = v => Math.min(1, Math.max(0, v));
    return [clamp((e.clientX-rect.left)/rect.width), clamp((e.clientY-rect.top)/rect.height)];
  }
  function restore() {
    draft = saved.roi;
    enabled.checked = saved.enabled;
    el("laneAuto").checked = Boolean(saved.auto);
    el("laneRoll").value = saved.roll_deg ?? 0;
    el("laneRoll").disabled = Boolean(saved.auto);
    drawMode(false);
    message("");
  }
  enabled.onchange = paint;
  el("laneAuto").onchange = () => { el("laneRoll").disabled = el("laneAuto").checked; };
  el("laneDraw").onclick = () => {
    if (!image.naturalWidth) return message("Wait for a frame or upload a clip.");
    drawMode(true);
    message("Drag over the approach lane.");
  };
  canvas.onpointerdown = e => {
    canvas.setPointerCapture(e.pointerId);
    start = point(e);
  };
  canvas.onpointermove = e => {
    if (!start) return;
    const [a,b] = start, [x,y] = point(e);
    draft = [Math.min(a,x), Math.min(b,y), Math.max(a,x), Math.max(b,y)];
    paint();
  };
  canvas.onpointerup = e => {
    canvas.onpointermove(e);
    enabled.checked = true;
    drawMode(false);
    message("Save to apply this area.");
  };
  canvas.onpointercancel = () => saved && restore();
  el("laneCancel").onclick = () => saved && restore();
  el("laneSave").onclick = async () => {
    if (!draft) return;
    try {
      const zone = {enabled: enabled.checked, roi: draft};
      const angle = el("laneRoll").valueAsNumber;
      if (!Number.isFinite(angle) || Math.abs(angle) > 90) return message("Set tilt from -90 to 90 degrees.");
      if (el("laneAuto").checked) zone.auto = true;
      else if (angle || saved?.roll_deg === 0 || saved?.auto) zone.roll_deg = angle;
      const response = await fetch("/api/zone", {
        method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(zone)
      });
      if (!response.ok) return message(await response.text());
      saved = zone;
      drawMode(false);
      message("Saved for this camera.");
    } catch { message("Could not reach the camera service."); }
  };
  new ResizeObserver(paint).observe(image.parentElement);
  new ResizeObserver(paint).observe(image);
  window.updateLane = state => {
    if (!saved && state.zone) {
      saved = state.zone;
      restore();
    }
    const active = (state.active_plates || []).map(p =>
      p.conf_source === "ocr" ? p.text + " (OCR " + p.conf + ")" : p.text);
    el("laneActive").textContent = active.length ? "In view   " + active.join("   ·   ") : "";
    const d = state.diagnostics;
    if (!d?.resolution) {
      el("laneDebug").textContent = "Waiting for analysis";
      return;
    }
    const count = (n, name) => n + " " + name + (n === 1 ? "" : "s");
    const summary = [d.resolution.join(" × "), count(d.vehicles, "vehicle")];
    if (state.preview_fps) summary.push(state.preview_fps + " preview fps");
    if (d.ocr_available === false) summary.push("OCR unavailable");
    if (d.lane.roll_deg != null) summary.push((d.lane.auto ? "Auto " : "") + d.lane.roll_deg + "° tilt correction");
    if (d.clip_frame) summary.push("Frame " + d.clip_frame);
    if (!d.lane.enabled) summary.push("Distant search off");
    else if (d.lane.error) summary.push("Distant search failed (" + d.lane.error + ")");
    else summary.push(count(d.lane.tiles, "tile"), count(d.lane.candidates, "distant candidate"),
      d.timings.far_ms + " ms");
    const lines = [summary.join("   ·   ")];
    for (const p of d.plates) {
      lines.push([p.zone, p.size.join(" × ") + " px", p.status, count(p.reads, "matching read"),
        "sharpness " + (p.sharpness ?? "—")].join("   ·   "));
    }
    el("laneDebug").textContent = lines.join("\n");
  };
})();
