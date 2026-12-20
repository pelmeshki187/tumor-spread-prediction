"use strict";
const $ = (id) => document.getElementById(id);
const main = $("content");
const escapeText = (text) =>
  String(text ?? "Нет данных")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const number = (v, d = 0) =>
  v == null ? "—" : v.toLocaleString("ru-RU", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v) => number(100 * v, 2) + " %";
const interval = (r) => r.ci95.map((v) => number(v * 100, 2)).join("–") + " %";
const press = (el, on) => el.setAttribute("aria-pressed", String(on));
const paths = {
  search: '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
  chart: '<path d="M4 20V4m0 16h17M8 16v-4m5 4V6m5 10V9"/>',
  file: '<path d="M6 3h8l5 5v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Zm7 0v6h6M8 13h7m-7 4h5"/>',
  chat: '<path d="M5 18a3 3 0 0 1-2-3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3h-7l-6 4ZM8 9h8m-8 4h5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.5"/>',
  left: '<path d="m14 6-6 6 6 6"/>',
  right: '<path d="m10 6 6 6-6 6"/>',
  close: '<path d="M6 6l12 12M6 18 18 6"/>',
  send: '<path d="M12 20V4m-7 7 7-7 7 7"/>',
  cube: '<path d="m12 2 9 5v10l-9 5-9-5V7Zm0 10 9-5M3 7l9 5v10"/>',
  expand: '<path d="M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5"/>',
  focus: '<circle cx="12" cy="12" r="6"/><path d="M12 2v5m0 10v5M2 12h5m10 0h5"/>',
  layers: '<path d="m2 8 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5"/>',
  plus: '<path d="M5 12h14M12 5v14"/>',
  minus: '<path d="M5 12h14"/>',
  reset: '<path d="M4 10a8 8 0 1 1 2 8M4 4v6h6"/>',
};
const icon = (k) =>
  '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
  paths[k] +
  "</svg>";
const action = (id, name, key) =>
  `<button class="icon" id="${id}" title="${name}" aria-label="${name}">${icon(key)}</button>`;
let meta,
  cohort,
  selected,
  graph,
  afterLocal = false,
  revision = 0,
  detailVersion = 0,
  ids = [],
  renderMore;
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw Error("Данные недоступны");
  return r.json();
}
function reset(id = null) {
  if (!filtered && (id !== selected || cohort !== chatCohort)) chatContext = "";
  chatCohort = cohort;
  selected = id;
  graph = null;
  afterLocal = false;
  main.scrollTop = 0;
  press($("overview"), !id);
  for (const b of $("list").children) press(b, b.dataset.id === id);
  mobile(false);
}
const footer = (text) => `<footer>${text} · Версия ${escapeText(meta[cohort].version)}</footer>`;
function title(name, sub, extra = "") {
  return `<div class="heading"><div><h1>${escapeText(name)}</h1><p>${sub}</p></div>${extra}</div>`;
}
const timeline = (rows) =>
  '<ol class="timeline">' +
  rows
    .filter((a) => a[0] != null)
    .sort((a, b) => a[0] - b[0])
    .map(([d, label]) => `<li><span>День ${number(d)}</span>${label}</li>`)
    .join("") +
  "</ol>";
const facts = (rows) =>
  '<div class="facts">' +
  rows.map(([k, v]) => `<div><small>${k}</small><b>${escapeText(v)}</b></div>`).join("") +
  "</div>";
function drawChart() {
  if (!graph) return;
  const svg = $("curve"),
    w = svg.clientWidth,
    h = 240;
  const max = graph.at(-1)[3] > 0.2 ? 0.6 : 0.15;
  const x = (d) => 40 + ((w - 64) * d) / 1095.75,
    y = (v) => h - 32 - ((h - 48) * v) / max;
  const points = [[0, 0, 0, 0], ...graph, [1095.75, ...graph.at(-1).slice(1)]];
  const steps = (i) =>
    points.flatMap(([day, ...values], k) => [
      [x(day), y(points[Math.max(0, k - 1)][i])],
      [x(day), y(values[i - 1])],
    ]);
  const path = (a) => a.map((p) => p.map((v) => v.toFixed(2)).join(",")).join(" ");
  let axes = "";
  for (let i = 0; i <= 3; i++) {
    const Y = y((max * i) / 3),
      X = x(i * 365.25);
    axes += `<line class="grid" x1="40" x2="${w - 24}" y1="${Y}" y2="${Y}"/>
      <text x="32" y="${Y + 4}" text-anchor="end">${number((max * i * 100) / 3)}%</text>
      <text text-anchor="middle" x="${X}" y="${h - 8}">${i * 12}</text>`;
  }
  svg.innerHTML =
    axes +
    `<polygon class="band" points="${path([...steps(2), ...steps(3).reverse()])}"/>
    <polyline class="line" points="${path(steps(1))}"/><line id="guide" y1="12" y2="208"/><circle id="dot" r="5"/>`;
  function move(day) {
    const p = points.findLast((a) => a[0] <= day);
    $("dot").setAttribute("cx", x(day));
    $("dot").setAttribute("cy", y(p[1]));
    for (const k of ["x1", "x2"]) $("guide").setAttribute(k, x(day));
    $("readout").textContent =
      number(day / 30.4375, 1) + " мес. · " + pct(p[1]) + " · 95% ДИ " + interval({ ci95: p.slice(2) });
  }
  svg.onpointermove = (e) =>
    move(
      1095.75 * Math.min(1, Math.max(0, (e.clientX - svg.getBoundingClientRect().left - 40) / (w - 64))),
    );
  svg.onpointerleave = () => move(1095.75);
  move(1095.75);
}
window.addEventListener("resize", drawChart);
function scenarios(after = false) {
  reset();
  afterLocal = after;
  const data = meta.rueda.scenarios[after ? "outcomes_after_local" : "first_outcomes"];
  const r = data.estimates.distant;
  const labels = {
    local: "Локорегионарный рецидив",
    distant: "Отдалённый рецидив",
    local_and_distant_same_day: "Оба рецидива в один день",
    death: "Смерть до рецидива",
    event_free: "Без нового рецидива, жива",
  };
  main.innerHTML =
    title("Риск рецидива в группе", `Rueda · ${number(data.histories)} историй наблюдения · 3 года`) +
    `
    <div class="switch"><button id="first">От начала наблюдения</button><button id="after">После локорегионарного рецидива</button></div>
    <section class="panel chartbox"><h2>${after ? "Отдалённый рецидив после локорегионарного" : "Отдалённый рецидив как первое событие"}</h2>
      <div class="stat"><strong>${pct(r.probability)}</strong><span>95% ДИ ${interval(r)}</span></div>
      <svg id="curve" role="img" aria-label="Накопленная вероятность отдалённого рецидива в течение 36 месяцев"></svg>
      <div id="readout"></div><small>Под наблюдением в 0, 12, 24 и 36 месяцев · ${data.at_risk_by_year.map((n) => number(n)).join(" / ")}</small></section>
    <section><h2>Исходы к концу третьего года</h2><table><thead><tr><th>Исход</th><th>Вероятность</th><th>95% ДИ</th></tr></thead><tbody>
    ${Object.entries(data.estimates)
      .map(
        ([k, v]) => `<tr><td>${labels[k]}</td><td>${pct(v.probability)}</td><td>${interval(v)}</td></tr>`,
      )
      .join("")}</tbody></table></section>
    ${footer("Метод Аалена — Йохансена с учётом конкурирующих событий")}`;
  press($("first"), !after);
  press($("after"), after);
  $("first").onclick = () => scenarios(false);
  $("after").onclick = () => scenarios(true);
  graph = data.curve;
  drawChart();
}
function historyRueda(p) {
  main.innerHTML =
    title(p.id, "Rueda · История наблюдения", arrows()) +
    facts([
      ["Возраст при диагнозе, лет", number(p.age, 1)],
      ["Стадия", p.stage],
      ["Размер опухоли, мм", number(p.tumor_size_mm)],
      ["Статус ER", p.er_status],
    ]) +
    `<section class="panel"><h2>Ход наблюдения</h2>${timeline([
      [0, "Начало наблюдения"],
      [p.local_day, "Локорегионарный рецидив"],
      [p.distant_day, "Отдалённый рецидив"],
      [p.death_day, "Смерть"],
      [p.death_day == null ? p.followup_end_day : null, "Последний контакт"],
    ])}</section>
    <p>Доступны групповые оценки риска. Индивидуальный прогноз для этой пациентки не рассчитывался.</p>
    <button class="primary" id="back">Риск в группе</button>${footer("Rueda, таблица 5")}`;
  $("back").onclick = () =>
    scenarios(p.local_day != null && (p.distant_day == null || p.local_day < p.distant_day));
}
function benchmark() {
  reset();
  const { model, benchmark: b } = meta.duke;
  const r = b.models[model],
    delta = r["delta_vs_" + b.reference];
  const [lo, hi] = r.paired_fixed_oof_95;
  const volume = model === "D3" ? "из публикации" : "по маске сети";
  const labels = {
    D0: "Средний риск группы",
    D1: "Возраст",
    D2: "Объём",
    D3: "Возраст и объём",
    D5: "Возраст, объём и признаки МРТ",
  };
  main.innerHTML = `<h1>Сравнение моделей Duke</h1>
   <p>Риск отдалённого рецидива за три года после МРТ. Объём опухоли ${volume}.</p>
   ${facts([
     ["Пациенток в сравнении", b.eligible + " из " + b.total],
     ["Отдалённых рецидивов", b.events],
     ["Раннее цензурирование", b.early],
   ])}
   <figure><h2>Разность ошибок Бриера</h2>
   <p>«${labels[model]}» минус «${labels[b.reference]}»</p>
   <div class="stat"><strong>${number(delta, 5)}</strong><span>95% ДИ от ${number(lo, 5)} до ${number(hi, 5)}</span></div>
   <p>${hi < 0 ? "У модели «" + labels[model] + "» ошибка ниже в этом сравнении." : lo > 0 ? "У модели «" + labels[model] + "» ошибка выше в этом сравнении." : "Интервал включает ноль. Установить, какая модель точнее, не удалось."}
   Для расчёта интервала использовали 2 000 парных выборок. Прогнозы оставались неизменными.</p></figure>
   <section><h2>Результаты проверки на пяти блоках</h2>
   <table><thead><tr><th>Модель</th><th>Ошибка Бриера ↓</th><th>AUC ↑</th><th>Средний риск</th></tr></thead><tbody>
   ${Object.entries(b.models)
     .map(
       ([k, v]) =>
         `<tr><td>${labels[k]}</td><td>${number(v.brier, 5)}</td><td>${number(v.auc, 3)}</td><td>${pct(v.mean_risk)}</td></tr>`,
     )
     .join("")}</tbody></table>
   <p>Чем меньше ошибка Бриера, тем точнее вероятности. Чем выше площадь под ROC-кривой (AUC), тем лучше модель различает исходы.</p>
   <p>Частота отдалённых рецидивов с учётом цензурирования составляет ${pct(r.observed)}. Модели сравнивали на одной и той же группе. Резервные прогнозы в сравнение не включали.</p></section>
   ${footer("Взвешивание по обратной вероятности наблюдения (IPCW)")}`;
}
function arrows() {
  return `<div class="arrows">${action("prev", "Предыдущая история", "left")}${action("next", "Следующая история", "right")}</div>`;
}
function duke(p) {
  const hasStudy = p.study === "ready" || p.study === "empty";
  const automatic = meta.duke.model === "D5";
  const model = p.risk == null ? "D1" : meta.duke.model;
  const desc = {
    D1: "Только возраст",
    D3: "Возраст и опубликованный объём",
    D5: "Возраст, объём по маске и признаки МРТ",
  }[model];
  const note =
    p.study === "empty"
      ? "Маска пуста. Оценка по МРТ недоступна."
      : p.study === "missing"
        ? "Нет проверенной пары МРТ."
        : p.risk == null
          ? "Недостаточно данных для прогноза по объёму."
          : "";
  const max = Math.min(1, Math.max(0.1, Math.ceil(Math.max(p.risk, p.age_risk) * 10) / 10));
  const bar = (label, value, active) =>
    `<div class="row"><span>${label}</span><b>${pct(value)}</b></div><meter class="${active ? "active" : ""}" min="0" max="${max}" value="${value}" aria-label="${label}"></meter>`;
  main.innerHTML =
    title(p.id, `Duke · Исходная МРТ · Блок ${p.fold + 1} из 5`, arrows()) +
    `<div class="work ${hasStudy ? "" : "no-image"}">
      ${hasStudy ? '<div id="viewer" class="viewer">Загрузка МРТ…</div>' : ""}
      <div class="side">
        <section class="panel"><h2>Параметры исследования</h2>
          <dl><dt>Возраст при МРТ</dt><dd>${number(p.age, 1)} лет</dd>
          <dt>${automatic ? "Объём по маске" : "Опубликованный объём"}</dt><dd>${p.volume == null ? "—" : number(p.volume, 2) + " мл"}</dd>
          ${hasStudy ? "<dt>Сегментация</dt><dd>nnU-Net</dd>" : ""}</dl>
          ${note ? `<p class="notice">${note}</p>` : ""}</section>
        <section class="panel risk"><h2>Риск отдалённого рецидива</h2>
          <small>За 3 года от исходной МРТ</small>
          <div class="stat"><strong>${pct(p.risk ?? p.age_risk)}</strong></div>
          <p>${model} · ${desc}</p>
          ${p.risk != null ? bar("Только возраст", p.age_risk, false) + bar("С учётом МРТ", p.risk, true) + `<small>Шкала от 0 до ${number(max * 100)} %</small>` : ""}
          <button class="text" id="explain">Как рассчитан риск ${icon("right")}</button>
        </section>
      </div>
    </div>
    <details><summary>Что произошло после МРТ</summary>${timeline([
      [0, "Исходная МРТ"],
      [
        p.days,
        [
          "К последней оценке отдалённый рецидив не зарегистрирован",
          "Отдалённый рецидив",
          "Смерть до рецидива",
        ][p.event],
      ],
    ])}</details>
    <p class="fine">Прогноз получен без этой истории в обучении. Индивидуальный доверительный интервал не оценивался.</p>
    ${footer("Логистическая регрессия с L2 · Исследовательская оценка")}`;
  $("explain").onclick = () => openChat("Какая модель используется?");
  if (hasStudy) loadViewer(p);
}
async function loadViewer(p) {
  const host = $("viewer");
  try {
    const study = await api("/study?id=" + encodeURIComponent(p.id));
    if (host.isConnected) viewer(host, study, p.id);
    else host.resumeView = () => viewer(host, study, p.id);
  } catch {
    host.textContent = "Не удалось проверить МРТ. Повторно откройте историю.";
  }
}
function preview() {
  reset();
  const p = meta.pilot;
  main.innerHTML =
    title("Учебная МРТ", "I-SPY 2 · Экспертная разметка") +
    '<div class="viewer" id="viewer"></div><p>Учебная история из обучающей выборки I-SPY 2. Прогноз Duke к ней не относится.</p>';
  viewer($("viewer"), p, null);
}
function viewer(host, p, id) {
  const pilot = id === null,
    start = pilot ? p.start : 0,
    last = pilot ? p.stop - 1 : p.count - 1;
  const hasMask = pilot || p.counts.some((n) => n > 0);
  const endpoint = "?id=" + encodeURIComponent(id);
  let z = p.center,
    phase = 1,
    mask = hasMask,
    mode3 = false,
    part = "mesh",
    meshes = {},
    zoom = 1,
    serial = 0;
  let pan = [0, 0],
    angle = [-0.28, 0.4],
    drag = null;
  host.innerHTML = `
    <div class="tools"><div class="switch dark">
      <button id="pre">До контраста</button><button id="post">После</button></div>
      ${!pilot && hasMask ? `<button id="three">${icon("cube")} 3D</button>` : ""}
      ${action("expand", "На весь экран", "expand")}</div>
    <div id="frame" tabindex="0" aria-label="Область просмотра МРТ">
      <img id="image" alt="Аксиальный срез МРТ" draggable="false" hidden>
      <canvas hidden id="surface" aria-label="Поверхность автоматической маски"></canvas>
      <span id="status" role="status"></span>
      <div class="zoom">${action("zoomIn", "Приблизить", "plus")}${action("zoomOut", "Отдалить", "minus")}${action("reset", "Сбросить вид", "reset")}</div>
    </div>
    <div class="controls"><div class="row">
      <span id="sliceText"></span>
      <div class="switch dark" id="parts" hidden><button id="whole">Вся маска</button><button id="largest">Крупнейшая часть</button></div>
      <button id="center" title="Срез наибольшей площади маски">${icon("focus")} К очагу</button>
      <button id="overlay">${icon("layers")} ${pilot ? "Экспертная маска" : "Маска"}</button></div>
      <div class="track"><canvas id="marks" aria-hidden="true"></canvas>
      <input id="slice" type="range" min="${start}" max="${last}" value="${z}" aria-label="Номер среза"></div>
      <div class="row meta"><span id="sliceMeta"></span><span id="scale"></span></div></div>`;
  const img = $("image"),
    canvas = $("surface"),
    frame = $("frame"),
    slider = $("slice"),
    status = $("status");
  const marks = $("marks");
  marks.width = 1200;
  marks.height = 28;
  if (!pilot && hasMask) {
    const c = marks.getContext("2d");
    c.fillStyle = "#69d8ba";
    const max = Math.max(...p.counts);
    p.counts.forEach((v, i) => {
      if (v) c.fillRect((i * 1200) / p.count, 28, 1200 / p.count, -Math.max(4, (26 * v) / max));
    });
  }
  $("center").disabled = $("overlay").disabled = !hasMask;
  function paint() {
    if (!host.isConnected) return;
    const w = frame.clientWidth,
      h = frame.clientHeight;
    if (mode3 && meshes[part]) {
      drawMesh(canvas, meshes[part], angle, zoom, w, h);
    } else {
      const ratio = (img.naturalWidth * p.spacing[0]) / (img.naturalHeight * p.spacing[1]) || 1;
      const scale = Math.min(w / ratio, h) * zoom;
      img.width = Math.round(scale * ratio);
      img.height = Math.round(scale);
      img.style.transform = `translate(${pan[0]}px,${pan[1]}px)`;
    }
    $("scale").textContent = number(zoom * 100) + " %";
  }
  const obs = new ResizeObserver(() => {
    if (host.isConnected) paint();
    else obs.disconnect();
  });
  obs.observe(frame);
  host.resumeView = () => {
    obs.observe(frame);
    paint();
  };
  function resetView() {
    angle = [-0.28, 0.4];
    pan = [0, 0];
    zoom = 1;
    paint();
  }
  function setZoom(v) {
    zoom = Math.max(0.5, Math.min(5, v));
    paint();
  }
  async function show() {
    const token = ++serial;
    slider.value = z;
    press($("pre"), !mode3 && phase === 0);
    press($("post"), !mode3 && phase === 1);
    if ($("three")) press($("three"), mode3);
    press($("overlay"), mask);
    $("overlay").hidden = $("center").hidden = slider.parentElement.hidden = mode3;
    $("parts").hidden = !mode3;
    press($("whole"), part === "mesh");
    press($("largest"), part === "largest");
    $("sliceText").textContent = mode3 ? "3D" : `Срез ${z + 1} / ${last + 1}`;
    $("sliceMeta").textContent = mode3
      ? "Потяните для вращения"
      : `Шаг ${number(p.spacing[2], 2)} мм` + (pilot ? ` · доступно ${last - start + 1} срезов` : "");
    img.hidden = canvas.hidden = true;
    status.textContent = "Загрузка…";
    try {
      if (mode3) {
        if (!meshes[part]) {
          const required = part;
          const res = await fetch("/" + required + endpoint);
          if (!res.ok) throw Error();
          meshes[required] = parseMesh(await res.arrayBuffer());
        }
        if (token !== serial) return;
        canvas.hidden = false;
      } else {
        const src = pilot
          ? `/preview/${phase}-${z}-${+mask}.png`
          : `/slice${endpoint}&phase=${phase}&z=${z}&mask=${+mask}`;
        img.src = src;
        await img.decode();
        if (token !== serial) return;
        img.hidden = false;
      }
      status.textContent = "";
      paint();
    } catch {
      if (token === serial) status.textContent = "Изображение недоступно";
    }
  }
  $("whole").onclick = () => {
    part = "mesh";
    resetView();
    show();
  };
  $("largest").onclick = () => {
    part = "largest";
    resetView();
    show();
  };
  $("overlay").onclick = () => {
    mask = !mask;
    show();
  };
  $("center").onclick = () => {
    z = p.center;
    resetView();
    show();
  };
  $("pre").onclick = () => {
    phase = 0;
    mode3 = false;
    show();
  };
  $("post").onclick = () => {
    phase = 1;
    mode3 = false;
    show();
  };
  if ($("three"))
    $("three").onclick = () => {
      mode3 = !mode3;
      resetView();
      show();
    };
  $("zoomIn").onclick = () => setZoom(zoom + 0.25);
  $("zoomOut").onclick = () => setZoom(zoom - 0.25);
  $("reset").onclick = resetView;
  $("expand").onclick = async () => {
    if (document.fullscreenElement) await document.exitFullscreen();
    else if (host.requestFullscreen) await host.requestFullscreen();
    else host.classList.toggle("enlarged");
  };
  let scrub;
  slider.oninput = () => {
    z = Number(slider.value);
    clearTimeout(scrub);
    scrub = setTimeout(() => {
      if (host.isConnected) show();
    }, 60);
  };
  frame.onwheel = (e) => {
    e.preventDefault();
    setZoom(zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1));
  };
  frame.onpointerdown = (e) => {
    if (e.target.closest("button")) return;
    frame.setPointerCapture(e.pointerId);
    drag = [e.clientX, e.clientY];
  };
  frame.onpointermove = (e) => {
    if (!drag) return;
    const dx = e.clientX - drag[0],
      dy = e.clientY - drag[1];
    if (mode3) {
      angle[1] += dx / 100;
      angle[0] -= dy / 100;
    } else {
      pan[0] += dx;
      pan[1] += dy;
    }
    drag = [e.clientX, e.clientY];
    paint();
  };
  frame.onlostpointercapture = () => (drag = null);
  frame.onkeydown = (e) => {
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    const d = ["ArrowLeft", "ArrowDown"].includes(e.key) ? -1 : 1;
    if (mode3) {
      angle[1] += d * 0.2;
      paint();
    } else {
      z = Math.max(start, Math.min(last, z + d));
      show();
    }
  };
  show();
}
// Orthographic projection in physical coordinates. The z buffer resolves overlapping foci.
function parseMesh(buffer) {
  const n = new DataView(buffer).getUint32(0, true);
  const v = new Float32Array(buffer, 4, n * 6),
    faces = new Uint32Array(buffer, 4 + n * 24);
  let radius = 0;
  for (let i = 0; i < v.length; i += 6) radius = Math.max(radius, Math.hypot(v[i], v[i + 1], v[i + 2]));
  return { v, faces, radius, projected: new Float32Array(n * 4) };
}
function drawMesh(canvas, { v, faces, radius, projected: q }, angle, zoom, width, height) {
  const w = (canvas.width = Math.min(1000, width)),
    h = (canvas.height = Math.round((w * height) / width));
  const ctx = canvas.getContext("2d"),
    im = ctx.createImageData(w, h),
    depth = new Float32Array(w * h).fill(-Infinity);
  const ax = Math.cos(angle[0]),
    bx = Math.sin(angle[0]),
    ay = Math.cos(angle[1]),
    by = Math.sin(angle[1]);
  const s = (0.44 * zoom * Math.min(w, h)) / radius;
  for (let i = 0, j = 0; i < v.length; i += 6, j += 4) {
    const z = by * v[i] + ay * v[i + 2],
      nz = by * v[i + 3] + ay * v[i + 5];
    q[j] = w / 2 + s * (ay * v[i] - by * v[i + 2]);
    q[j + 1] = h / 2 + s * (ax * v[i + 1] - bx * z);
    q[j + 2] = bx * v[i + 1] + ax * z;
    const nx = ay * v[i + 3] - by * v[i + 5],
      ny = ax * v[i + 4] - bx * nz,
      normal = bx * v[i + 4] + ax * nz;
    q[j + 3] =
      0.22 + 0.66 * Math.max(0, -0.38 * nx - 0.64 * ny + 0.67 * normal) + 0.12 * (1 - Math.abs(normal));
  }
  for (let i = 0; i < faces.length; i += 3) {
    const a = 4 * faces[i],
      b = 4 * faces[i + 1],
      c = 4 * faces[i + 2];
    const x0 = q[a],
      y0 = q[a + 1],
      u = q[b] - x0,
      v1 = q[b + 1] - y0,
      r = q[c] - x0,
      t = q[c + 1] - y0;
    const det = u * t - r * v1;
    if (Math.abs(det) < 0.00001) continue;
    const right = Math.min(w - 1, Math.max(x0, q[b], q[c])),
      bottom = Math.min(h - 1, Math.max(y0, q[b + 1], q[c + 1]));
    const left = Math.max(0, Math.ceil(Math.min(x0, q[b], q[c])));
    for (let y = Math.max(0, Math.ceil(Math.min(y0, q[b + 1], q[c + 1]))); y <= bottom; y++) {
      for (let x = left; x <= right; x++) {
        const f = ((x - x0) * t - (y - y0) * r) / det,
          g = (u * (y - y0) - v1 * (x - x0)) / det,
          k = 1 - f - g;
        if (f < 0 || g < 0 || k < 0) continue;
        const index = y * w + x,
          z = k * q[a + 2] + f * q[b + 2] + g * q[c + 2];
        if (z <= depth[index]) continue;
        depth[index] = z;
        const l = k * q[a + 3] + f * q[b + 3] + g * q[c + 3],
          j = index * 4;
        im.data[j] = 24 + 116 * l * l;
        im.data[j + 1] = 239 * l;
        im.data[j + 2] = 211 * l;
        im.data[j + 3] = 255;
      }
    }
  }
  ctx.putImageData(im, 0, 0);
}
function mobile(open) {
  $("browse").setAttribute("aria-expanded", String(open));
  $("sidebar").classList.toggle("open", open);
}
$("browse").onclick = () => mobile(!$("sidebar").classList.contains("open"));
let parentStudy = "";
const upload = $("upload"),
  form = $("uploadForm");
function chooseFormat() {
  const multiple = $("format").value === "dicom";
  for (const id of ["preFile", "postFile"]) {
    $(id).value = "";
    $(id).multiple = multiple;
    $(id).accept = multiple ? "" : ".nii,.gz";
  }
  $("fileHint").textContent = multiple
    ? "Для каждой фазы выделите все срезы одной обычной MR-серии. Без архивов и многокадровых файлов."
    : "По одному трёхмерному тому на фазу. Оба файла должны иметь одинаковое расширение .nii или .nii.gz.";
}
$("format").onchange = chooseFormat;
function newStudy(patient = null) {
  mobile(false);
  parentStudy = patient?.family || "";
  form.reset();
  $("uploadError").textContent = "";
  $("uploadTitle").textContent = patient ? "Повторная МРТ" : "Новое исследование";
  $("visitInfo").textContent = patient
    ? "История " + parentStudy + ". Визит добавится к измерениям без пересчёта прогноза."
    : "Загрузите исходную МРТ до лечения. Для следующего визита откройте её карточку.";
  $("dayLabel").hidden = $("day").disabled = !patient;
  chooseFormat();
  if (!main.contains(form)) upload.showModal();
}
upload.oncancel = (e) => {
  if ($("submitStudy").disabled) e.preventDefault();
};
form.onsubmit = async (e) => {
  e.preventDefault();
  const button = $("submitStudy"),
    close = upload.querySelector(".close");
  if (button.disabled) return;
  const files = [Array.from($("preFile").files), Array.from($("postFile").files)];
  const all = files.flat(),
    error = $("uploadError");
  error.textContent = "";
  let format = $("format").value;
  if (format === "nii") {
    format = all[0].name.toLowerCase().endsWith(".nii.gz") ? "nii.gz" : "nii";
    if (!all.every((f) => f.name.toLowerCase().endsWith("." + format))) {
      error.textContent = "Выберите пару .nii или пару .nii.gz";
      return;
    }
  } else if (
    files.some((a) => a.length < 2 || a.length > 1024) ||
    all.some((f) => f.size > 16 * 1024 ** 2)
  ) {
    error.textContent = "Нужно от 2 до 1024 срезов в каждой серии, до 16 МиБ на срез.";
    return;
  }
  const header = new TextEncoder().encode(
    JSON.stringify({
      confirmed: $("consent").checked,
      format,
      sizes: files.map((a) => a.map((f) => f.size)),
      age: Number($("age").value),
      day: parentStudy ? Number($("day").value) : 0,
      parent: parentStudy,
    }),
  );
  const prefix = new DataView(new ArrayBuffer(4));
  prefix.setUint32(0, header.length);
  const body = new Blob([prefix, header, ...all], { type: "application/octet-stream" });
  if (body.size > 1024 ** 3 || all.some((f) => !f.size)) {
    error.textContent = "Проверьте размер файлов. Общий предел — 1 ГиБ.";
    return;
  }
  button.disabled = close.disabled = true;
  button.textContent = "Передача на сервер…";
  try {
    const response = await fetch("/api/upload", { method: "POST", body });
    const result = await response.json();
    if (!response.ok || !result.id) {
      error.textContent = result.error || "Не удалось сохранить исследование.";
      return;
    }
    directories.delete("uploads");
    if (!upload.contains(form)) upload.append(form);
    tabs.delete("uploads");
    upload.close();
    form.reset();
    if (cohort === "uploads") await activate("uploads", result.id);
  } catch {
    error.textContent = "Проверьте подключение и список загрузок перед повторной отправкой.";
  } finally {
    button.disabled = close.disabled = false;
    button.textContent = "Загрузить и обработать";
  }
};
function emptyUploads() {
  reset();
  document.querySelector(".layout").classList.add("firstStudy");
  main.innerHTML =
    '<div class="intake">' +
    title("Новое исследование", "Загрузите две фазы одной МРТ молочной железы до лечения.") +
    '<section id="inlineForm" class="panel"></section><p class="fine">После обработки можно проверить маску на срезах, открыть 3D-модель и добавить повторную МРТ из карточки исследования.</p></div>';
  $("inlineForm").append(form);
  $("dayLabel").hidden = $("day").disabled = true;
  parentStudy = "";
  if (!$("submitStudy").disabled) {
    form.reset();
    $("uploadError").textContent = "";
    chooseFormat();
  }
}
function uploaded(p) {
  const heading = title(p.id, p.day ? "Повторная МРТ · День " + number(p.day) : "Исходная МРТ", arrows());
  if (p.status !== "ready") {
    const failed = p.status === "failed";
    main.innerHTML =
      heading +
      '<section class="panel blank"><h2>' +
      escapeText(failed ? "Обработка остановлена" : p.progress || "В очереди на обработку") +
      "</h2><p>" +
      escapeText(
        p.error || "Можно открыть другую историю. Результат сохранится в разделе «Исследования».",
      ) +
      "</p></section>";
    if (!failed) {
      const turn = detailVersion;
      setTimeout(async function poll() {
        if (turn !== detailVersion) return;
        const next = await api("/api/uploads?id=" + encodeURIComponent(p.id)).catch(() => null);
        if (turn !== detailVersion) return;
        if (!next || next.status !== p.status || next.progress !== p.progress) openPatient(p.id);
        else setTimeout(poll, 4000);
      }, 4000);
    }
    return;
  }
  const measure = (v, n, unit) => (v == null ? "—" : number(v, n) + " " + unit);
  const note =
    p.study === "empty"
      ? "Маска пустая. Измерения и прогноз недоступны."
      : p.day
        ? "Прогноз рассчитывается только по исходной МРТ."
        : p.training_match
          ? "Совпадение с данными Duke. Откройте исходную запись в Duke."
          : "";
  main.innerHTML =
    heading +
    `<div class="work"><div id="viewer" class="viewer">Загрузка МРТ…</div>
  <div class="side"><section class="panel"><h2>Измерения по маске</h2><dl>
  <dt>Возраст при МРТ</dt><dd>${number(p.age, 1)} лет</dd>
  <dt>Объём</dt><dd>${measure(p.volume, 2, "мл")}</dd><dt>Диаметр крупнейшего очага</dt><dd>${measure(p.diameter, 1, "мм")}</dd></dl>
  <button class="text" id="repeat">Добавить повторную МРТ ${icon("plus")}</button></section>
  <section class="panel risk"><h2>Первый отдалённый рецидив</h2>
  ${p.risk == null ? `<p>${note}</p>` : `<small>За 3 года от исходной МРТ</small><div class="stat"><strong>${pct(p.risk)}</strong></div><p>D5 · Возраст, объём и признаки МРТ</p><button class="text" id="explain">Как рассчитан риск ${icon("right")}</button>`}
  <p class="fine">Исследовательская модель. На новых данных точность не проверена. Для медицинских решений не предназначена.</p></section></div></div>
  ${p.visits.length > 1 ? `<section class="panel visits"><h2>Измерения по визитам</h2>${p.visits.map((v) => `<button data-visit="${escapeText(v.id)}" aria-pressed="${v.id === p.id}"><span>День ${v.day}</span><span>${measure(v.volume, 2, "мл")}</span><span>${measure(v.diameter, 1, "мм")}</span></button>`).join("")}</section>` : ""}
  <footer>nnU-Net · D5 · Версия ${escapeText(p.version)}</footer>`;
  $("repeat").onclick = () => newStudy(p);
  if ($("explain")) $("explain").onclick = () => openChat("Какая модель используется?");
  main
    .querySelectorAll("[data-visit]")
    .forEach((b) => (b.onclick = () => activate("uploads", b.dataset.visit)));
  loadViewer(p);
}
function overview() {
  if (cohort === "uploads") return emptyUploads();
  ++detailVersion;
  if (cohort === "duke") benchmark();
  else scenarios();
}
async function openPatient(id) {
  const turn = ++detailVersion;
  reset(id);
  main.textContent = "Загрузка…";
  const p = await api("/api/" + cohort + "?id=" + encodeURIComponent(id)).catch(() => null);
  if (turn !== detailVersion) return;
  if (!p) {
    main.textContent = "Запись недоступна";
    return;
  }
  if (cohort === "duke") duke(p);
  else if (cohort === "uploads") uploaded(p);
  else historyRueda(p);
  const i = ids.indexOf(id);
  $("prev").disabled = i <= 0;
  $("next").disabled = i < 0 || i === ids.length - 1;
  $("prev").onclick = () => openPatient(ids[i - 1]);
  $("next").onclick = () => openPatient(ids[i + 1]);
  while ($("list").children.length <= i) renderMore();
  const b = $("list").children[i];
  if (b) b.scrollIntoView({ block: "nearest" });
}
async function search(initial = false, target = null) {
  const turn = ++revision,
    query = $("query").value.trim();
  ++detailVersion;
  ids = [];
  const all = await directory(cohort);
  const matches = all?.ids.filter((id) => id.toLowerCase().includes(query.toLowerCase()));
  const data = matches ? { ids: matches, count: matches.length } : null;
  if (turn !== revision) return;
  const list = $("list");
  list.replaceChildren();
  list.scrollTop = 0;
  if (!data) {
    main.textContent = "Реестр недоступен. Проверьте подключение.";
    return;
  }
  ids = data.ids;

  $("count").textContent = number(data.count);
  let index = 0;
  renderMore = () => {
    const end = Math.min(index + 60, ids.length);
    for (; index < end; index++) {
      const id = ids[index],
        b = document.createElement("button");
      b.dataset.id = id;
      b.innerHTML = icon("file") + escapeText(id) + icon("right");
      press(b, id === selected);
      b.onclick = () => openPatient(id);
      list.append(b);
    }
  };
  renderMore();
  list.onscroll = () => {
    if (list.scrollTop + list.clientHeight >= list.scrollHeight - 60) renderMore();
  };
  if (!ids.length) {
    list.textContent = cohort === "uploads" && !query ? "Нет исследований" : "Нет совпадений";
    if (cohort === "uploads") {
      if (query) {
        reset();
        main.textContent = "Исследований с таким кодом нет.";
      } else emptyUploads();
      return;
    }
    if (!initial && selected) {
      overview();
      if (matchMedia("(max-width:820px)").matches) mobile(true);
    }
    return;
  }
  if (target) await openPatient(target);
  else if ((initial && cohort === "duke" && meta.duke.imaging) || cohort === "uploads")
    await openPatient(ids[0]);
  else if (query && ids.length === 1) await openPatient(ids[0]);
  else if (initial || (selected && !ids.includes(selected))) {
    overview();
    if (!initial && matchMedia("(max-width:820px)").matches) mobile(true);
  }
}
const directories = new Map();
function directory(key) {
  if (!directories.has(key)) {
    const request = api("/api/" + key + "?q=").catch(() => {
      directories.delete(key);
      return null;
    });
    directories.set(key, request);
  }
  return directories.get(key);
}
const tabs = new Map(),
  chats = new Map();
function changeChat(key) {
  if (cohort === key) return;
  if (cohort)
    chats.set(cohort, {
      conversation,
      filtered,
      chatContext,
      items: Array.from($("messages").children),
      draft: $("question").value,
      scroll: $("messages").scrollTop,
    });
  const saved = chats.get(key);
  chats.delete(key);
  ++chatVersion;
  conversation = saved?.conversation || null;
  filtered = saved?.filtered || false;
  chatContext = saved?.chatContext || "";
  chatCohort = key;
  $("messages").replaceChildren(...(saved?.items || []));
  $("question").disabled = false;
  $("question").value = saved?.draft || "";
  $("clearChat").hidden = !saved?.items.length;
  $("chatHint").hidden = !!saved?.items.length;
}
function rememberView() {
  // Frozen cohorts can keep a single live view per tab. Unfinished uploads must keep polling.
  if (
    !cohort ||
    !main.querySelector("h1") ||
    (cohort === "uploads" && !$("repeat") && !main.contains(form))
  )
    return;
  const view = {
    inline: main.contains(form),
    nodes: [...main.childNodes],
    rows: [...$("list").childNodes],
    listTop: $("list").scrollTop,
    top: main.scrollTop,
    selected,
    ids,
    graph,
    afterLocal,
    renderMore,
    query: $("query").value,
    scroll: $("list").onscroll,
  };
  tabs.set(cohort, view);
  main.replaceChildren();
}
function restoreView(key) {
  const v = tabs.get(key);
  if (!v) return false;
  tabs.delete(key);
  selected = v.selected;
  ids = v.ids;
  graph = v.graph;
  afterLocal = v.afterLocal;
  renderMore = v.renderMore;
  $("list").replaceChildren(...v.rows);
  $("list").onscroll = v.scroll;
  $("list").scrollTop = v.listTop;
  $("query").value = v.query;
  $("count").textContent = number(ids.length);
  press($("overview"), !selected);
  main.replaceChildren(...v.nodes);
  document.querySelector(".layout").classList.toggle("firstStudy", v.inline);
  main.scrollTop = v.top;
  if (graph) drawChart();
  $("viewer")?.resumeView?.();
  return true;
}
async function activate(key, target = null) {
  if (cohort === key && !target) return;
  if (cohort !== key) rememberView();
  changeChat(key);
  if (target) tabs.delete(key);
  if (main.contains(form)) {
    upload.append(form);
    if (!$("submitStudy").disabled) form.reset();
  }
  document.querySelector(".layout").classList.remove("firstStudy");
  cohort = key;
  ++revision;
  ++detailVersion;
  mobile(false);
  ids = [];
  for (const name of ["rueda", "duke", "uploads", "pilot"]) press($(name), name === key);
  document.querySelector(".layout").classList.toggle("pilot", key === "pilot");
  $("assistant").hidden = key === "pilot";
  $("list").replaceChildren();
  $("count").textContent = "";
  const caption = {
    duke: "Пациенты Duke",
    uploads: "Загруженные МРТ",
    rueda: "Истории Rueda",
    pilot: "Просмотр",
  }[key];
  $("listTitle").textContent = caption;
  $("list").setAttribute("aria-label", caption);
  $("browse").textContent = caption;
  $("query").placeholder = "Поиск по коду";
  $("overview").innerHTML =
    key === "uploads"
      ? icon("plus") + "Новое исследование"
      : icon("chart") + (key === "duke" ? "Сравнение моделей" : "Риск в группе");
  if (!target && restoreView(key)) return;
  reset();
  $("query").value = "";
  main.replaceChildren();
  if (key === "pilot") {
    preview();
    return;
  }

  await search(true, target);
}
$("overview").onclick = () => (cohort === "uploads" ? newStudy() : overview());
$("query").oninput = () => search();
$("query").onkeydown = (e) => {
  if (e.key === "Enter" && ids.length) openPatient(ids[0]);
};
$("query").insertAdjacentHTML("beforebegin", icon("search"));
$("help").innerHTML = icon("info");
$("help").onclick = () => $("about").showModal();
$("assistant").insertAdjacentHTML("afterbegin", icon("chat"));
$("assistant").onclick = () => openChat();
document.querySelectorAll(".close").forEach((b) => {
  b.innerHTML = icon("close");
  b.onclick = () => b.closest("dialog").close();
});
document.querySelector("#ask button").innerHTML = icon("send");
let conversation = null,
  filtered = false,
  chatCohort,
  chatVersion = 0,
  chatContext = "";
function examples() {
  if (filtered)
    return ["Покажи все", "У кого из них был рецидив?", "Какой у них средний возраст?", "Сбрось фильтры"];
  if (cohort === "rueda")
    return selected
      ? ["Покажи историю", "Какая стадия?", "Какой размер опухоли?", "Сколько историй в базе?"]
      : ["Какой риск в группе?", "Как работает метод?", "Сколько историй в базе?", "Какие ограничения?"];
  if (cohort === "uploads")
    return selected
      ? ["Покажи измерения МРТ", "История визитов", "Какой риск?", "Какие ограничения?"]
      : ["Как загрузить МРТ?", "Обязательно ли указывать возраст?", "Сколько исследований загружено?"];
  const sample = "Найди пациенток старше 50 лет с объёмом больше 10 мл";
  return selected
    ? ["Какой риск?", "Почему такой прогноз?", "Сравни модели", sample]
    : [sample, "Сравни модели", "Сколько пациенток в группе?", "Какие ограничения?"];
}
function clearChat() {
  if (conversation)
    api("/api/assistant", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...conversation, clear: true }),
    }).catch(() => {});
  conversation = null;
  filtered = false;
  showExamples();
  ++chatVersion;
  $("messages").replaceChildren();
  $("question").disabled = false;
  $("question").value = "";
  $("clearChat").hidden = true;
  $("chatHint").hidden = false;
  $("question").focus();
}
$("clearChat").onclick = clearChat;
function openChat(question) {
  const next = JSON.stringify([cohort, selected, afterLocal]);
  if (chatContext !== next) {
    if (filtered && conversation?.cohort === cohort) {
      bubble(
        selected
          ? "Открыта запись " + selected + ". Условия поиска сохранены."
          : "Открыта группа. Условия поиска сохранены.",
        "transition",
      );
    } else clearChat();
  }
  chatContext = next;
  const chat = $("chat");
  if (!chat.open) chat.showModal();
  const group = { rueda: "Rueda", duke: "Duke", uploads: "Исследования" }[cohort];
  const view =
    cohort === "rueda"
      ? afterLocal
        ? "После локорегионарного рецидива"
        : "От начала наблюдения"
      : cohort === "duke"
        ? "Сравнение моделей"
        : "Загрузки";
  $("context").textContent = group + " · " + (selected || view);
  $("engine").textContent =
    (meta.assistantModel?.match(/Qwen3[ -][\d.]+B(?:[ -]A3B)?/i)?.[0] || meta.assistant) +
    " · Только чтение";
  $("chatHint").textContent =
    (selected
      ? "Спросите об открытой записи или найдите группу. "
      : "Можно задавать вопросы и уточнять условия. ") + "Не вводите имена и контакты.";
  showExamples();
  $("question").focus();
  if (question) send(question);
}
function showExamples() {
  $("suggestions").replaceChildren();
  for (const s of examples()) {
    const b = document.createElement("button");
    b.textContent = s;
    b.onclick = () => send(s);
    $("suggestions").append(b);
  }
}
$("chat").onclose = () => {
  if ($("question").disabled) {
    ++chatVersion;
    $("question").disabled = false;
    $("messages").lastChild.textContent = "Запрос прерван. Повторите вопрос.";
  }
};
function bubble(text, kind) {
  const item = document.createElement("div");
  item.className = kind;
  item.textContent = text;
  $("messages").append(item);
  item.scrollIntoView({ block: "nearest" });
  return item;
}
async function send(message) {
  if (!message.trim() || $("question").disabled) return;
  const turn = chatVersion;
  $("question").value = "";
  $("question").disabled = true;
  $("clearChat").hidden = false;
  $("chatHint").hidden = true;
  bubble(message, "user");
  const item = bubble("Проверяю…", "reply");
  const scope = { cohort, patient: selected, after: afterLocal };
  const timer = setTimeout(() => {
    if (turn === chatVersion) item.textContent = "Готовлю ответ на сервере…";
  }, 2500);
  try {
    const res = await api("/api/assistant", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        role: "auto",
        message,
        ...scope,
        carryFilters: filtered,
        context: conversation?.context,
      }),
    });
    if (turn !== chatVersion) return;
    item.textContent = res.text;
    if (res.status === "expired") {
      conversation = null;
      filtered = false;
    }
    if (res.context) {
      $("messages")
        .querySelectorAll(".allMatches, .proposal")
        .forEach((b) => b.remove());
      conversation = { ...scope, context: res.context };
      filtered = !!res.filtered;
    }
    showExamples();
    if (res.proposal) {
      const controls = document.createElement("div");
      controls.className = "results proposal";
      for (const [label, prompt] of [
        ["Применить", "Применить условия"],
        ["Отменить", "Отменить условия"],
      ]) {
        const button = document.createElement("button");
        button.textContent = label;
        button.onclick = () => send(prompt);
        controls.append(button);
      }
      item.append(controls);
    }
    if (res.explanation) {
      const note = document.createElement("div");
      note.className = "explanation";
      note.textContent = "Пояснение ИИ · " + res.explanation;
      item.append(note);
    }
    if (res.matches?.length) {
      const links = document.createElement("div");
      links.className = "results";
      const label = document.createElement("small");
      label.textContent = res.total > res.matches.length ? "Первые пять записей" : "Открыть запись";
      item.append(label);
      for (const id of res.matches) {
        const b = document.createElement("button");
        b.textContent = id;
        b.onclick = () => {
          $("chat").close();
          if (cohort === scope.cohort && ids.includes(id)) openPatient(id);
          else activate(scope.cohort, id);
        };
        links.append(b);
      }
      if (res.total > res.matches.length) {
        const all = document.createElement("button");
        all.className = "allMatches";
        all.textContent = "Показать все (" + number(res.total) + ")";
        all.onclick = () => send("Покажи все");
        links.append(all);
      } else if (res.total > 5) {
        label.textContent = "Все найденные записи · " + number(res.total);
        links.classList.add("expandedResults");
      }
      item.append(links);
    }
    if (res.source) {
      const source = document.createElement("small");
      const agent = ["risk", "method", "limits", "compare"].includes(res.tool) ? "Прогноз" : "Поиск";
      source.textContent = agent + " · " + res.source;
      item.append(source);
    }
    if (res.open) {
      $("chat").close();
      activate(res.cohort, res.open);
    }
  } catch {
    if (turn === chatVersion) item.textContent = "Не удалось получить ответ. Проверьте соединение.";
  } finally {
    clearTimeout(timer);
  }
  if (turn === chatVersion) {
    $("question").disabled = false;
    $("question").focus();
    $("messages").scrollTop = item.offsetTop;
  }
}
$("ask").onsubmit = (e) => {
  e.preventDefault();
  send($("question").value);
};
document.addEventListener("keydown", (e) => {
  if (document.querySelector("dialog[open]") || e.target.tagName === "INPUT") return;
  if (e.key === "/" && cohort !== "pilot" && !main.contains(form)) {
    e.preventDefault();
    mobile(true);
    $("query").focus();
  }
  if (e.key === "Escape") {
    mobile(false);
    $("viewer")?.classList.remove("enlarged");
  }
  if (["ArrowLeft", "ArrowRight"].includes(e.key) && $("frame") && e.target !== $("frame"))
    $("frame").onkeydown(e);
});
api("/api/meta")
  .then((data) => {
    meta = data;
    for (const key of ["duke", "uploads", "rueda"]) if (meta[key]) directory(key);
    for (const k of ["rueda", "duke", "uploads", "pilot"]) {
      $(k).hidden = !meta[k] || (k === "pilot" && !!(meta.duke || meta.rueda || meta.uploads));
      $(k).onclick = () => activate(k);
    }
    return activate(
      meta.duke?.imaging ? "duke" : ["rueda", "duke", "uploads", "pilot"].find((k) => meta[k]),
    );
  })
  .catch(() => {
    main.textContent = "Не удалось открыть реестр. Проверьте подключение.";
  });
