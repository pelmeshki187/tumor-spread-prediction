"use strict";
const $ = (id) => document.getElementById(id);
const main = $("content");
const escapeText = (text) =>
  String(text ?? "Нет данных")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
const number = (v, digits = 0) =>
  v == null
    ? "Нет данных"
    : v.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const pct = (v) => number(v * 100, 1) + " %";
const interval = (r) => r.ci95.map((v) => number(v * 100, 1)).join("–") + " %";
const press = (el, on) => el.setAttribute("aria-pressed", String(on));
let meta,
  cohort,
  selected,
  revision = 0,
  graph;
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw Error("Данные недоступны");
  return r.json();
}
function reset(id = null) {
  graph = null;
  selected = id;
  main.scrollTop = 0;
  press($("overview"), !id);
  for (const b of $("list").querySelectorAll("button")) press(b, b.textContent === id);
}
function footer(text) {
  return `<footer>${text}<br>Версия данных ${escapeText(meta[cohort].version)}<br>Только для исследований.</footer>`;
}
function drawChart() {
  if (!graph) return;
  const svg = $("curve"),
    w = svg.clientWidth,
    h = 212,
    x = (d) => 44 + ((w - 64) * d) / 1095.75;
  const ymax = graph.at(-1)[3] > 0.2 ? 0.6 : 0.15;
  const y = (p) => h - 32 - ((h - 44) * p) / ymax;
  const points = [[0, 0, 0, 0], ...graph, [1095.75, ...graph.at(-1).slice(1)]];
  const steps = (i) =>
    points.flatMap(([day, ...values], k) => {
      const X = x(day).toFixed(2);
      return [
        [X, y(points[Math.max(0, k - 1)][i]).toFixed(2)],
        [X, y(values[i - 1]).toFixed(2)],
      ];
    });
  const path = (a) => a.map((p) => p.join(",")).join(" ");
  let axes = "";
  for (let i = 0; i <= 3; i++) {
    const Y = y((ymax * i) / 3),
      X = x(i * 365.25);
    axes += `<line class="grid" x1="44" x2="${w - 20}" y1="${Y}" y2="${Y}"/>
      <text x="36" y="${Y + 4}" text-anchor="end">${number(((ymax * i) / 3) * 100)}%</text>
      <text text-anchor="middle" x="${X}" y="${h - 8}">${i * 12}</text>`;
  }
  svg.innerHTML =
    axes +
    `<polygon class="band" points="${path([...steps(2), ...steps(3).reverse()])}"/>
    <polyline class="line" points="${path(steps(1))}"/><circle id="dot" r="5" fill="#006958"/>`;
  function move(day) {
    const p = points.findLast((a) => a[0] <= day);
    $("dot").setAttribute("cx", x(day));
    $("dot").setAttribute("cy", y(p[1]));
    $("readout").textContent =
      number(day / 30.4375, 1) + " мес.  " + pct(p[1]) + "  (95% ДИ " + interval({ ci95: p.slice(2) }) + ")";
  }
  svg.onpointermove = (e) =>
    move(1095.75 * Math.min(1, Math.max(0, (e.clientX - svg.getBoundingClientRect().left - 44) / (w - 64))));
  svg.onpointerleave = () => move(1095.75);
  move(1095.75);
}
window.addEventListener("resize", drawChart);
function scenarios(after = false) {
  reset();
  const data = meta.rueda.scenarios[after ? "outcomes_after_local" : "first_outcomes"];
  const r = data.estimates.distant;
  const labels = {
    local: "Локорегионарный рецидив",
    distant: "Отдалённый рецидив",
    local_and_distant_same_day: "Оба рецидива в один день",
    death: "Смерть до рецидива",
    event_free: "Жива без нового рецидива",
  };
  main.innerHTML = `<h1>Рецидивы в когорте Rueda</h1>
    <p>Риск за три года. Историй наблюдения в группе — ${number(data.histories)}</p>
    <div class="switch"><button id="first">От начала наблюдения</button><button id="after">После локорегионарного рецидива</button></div>
    <figure><div class="row"><h2>${after ? "Отдалённый рецидив после локорегионарного" : "Отдалённый рецидив как первое событие"}</h2><small>Срок в месяцах</small></div>
    <div class="stat"><strong>${pct(r.probability)}</strong><span>95% ДИ ${interval(r)}</span></div>
    <svg id="curve" class="chart" height="212" role="img" aria-label="Накопленная вероятность отдалённого рецидива с 95% доверительным интервалом"></svg>
    <div id="readout"></div><small>Пациенток под риском в точке отсчёта и через 12, 24 и 36 месяцев: ${data.at_risk_by_year.map((n) => number(n)).join(" / ")}</small></figure>
    <section><h2>Исходы к концу третьего года</h2><table><thead><tr><th>Исход</th><th>Вероятность</th><th>95% ДИ</th></tr></thead><tbody>
    ${Object.entries(data.estimates)
      .map(([k, v]) => `<tr><td>${labels[k]}</td><td>${pct(v.probability)}</td><td>${interval(v)}</td></tr>`)
      .join("")}</tbody></table></section>
    ${footer("Метод Аалена — Йохансена с учётом конкурирующих событий")}`;
  press($("first"), !after);
  press($("after"), after);
  $("first").onclick = () => scenarios(false);
  $("after").onclick = () => scenarios(true);
  graph = data.curve;
  drawChart();
}
const facts = (rows) =>
  '<div class="facts">' +
  rows.map(([k, v]) => `<div><small>${k}</small><b>${escapeText(v)}</b></div>`).join("") +
  "</div>";
const timeline = (rows) =>
  '<ol class="timeline">' +
  rows
    .filter((a) => a[0] != null)
    .sort((a, b) => a[0] - b[0])
    .map(([d, label]) => `<li><span>День ${number(d)}</span>${label}</li>`)
    .join("") +
  "</ol>";
function historyRueda(p) {
  main.innerHTML = `<h1>${escapeText(p.id)}</h1><p>История наблюдения Rueda</p>
    ${facts([
      ["Возраст на момент диагноза, лет", number(p.age, 1)],
      ["Стадия", p.stage],
      ["Размер опухоли, мм", number(p.tumor_size_mm)],
      ["Статус ER", p.er_status],
    ])}
    <figure><h2>Ход наблюдения</h2>${timeline([
      [0, "Начало наблюдения"],
      [p.local_day, "Локорегионарный рецидив"],
      [p.distant_day, "Отдалённый рецидив"],
      [p.death_day, "Смерть"],
      [p.death_day == null ? p.followup_end_day : null, "Последний контакт"],
    ])}</figure>
    <p>Риск рассчитан для всей группы. Индивидуального прогноза для этой пациентки нет.</p>
    <button class="primary" id="back">Посмотреть риск в группе</button>${footer("Rueda, таблица 5")}`;
  $("back").onclick = () =>
    scenarios(p.local_day != null && (p.distant_day == null || p.local_day < p.distant_day));
}
function duke(p) {
  const model = meta.duke.model;
  const label =
    model === "D3" ? "Возраст и опубликованный объём" : "Возраст, объём по маске сети и признаки МРТ";
  const values = [
    ["Только возраст", p.age_risk],
    [label, p.risk],
  ];
  const max = Math.min(1, Math.max(0.1, Math.ceil(Math.max(p.risk, p.age_risk) * 10) / 10));
  main.innerHTML = `<h1>${escapeText(p.id)}</h1><p>Duke. Исходная МРТ. Блок ${p.fold + 1} из 5</p>
    ${facts([["Возраст при МРТ, лет", number(p.age, 1)], ...(model === "D3" ? [["Опубликованный объём, мл", number(p.volume, 2)]] : [])])}
    <figure><h2>Риск отдалённого рецидива за три года после МРТ</h2>
    <div class="stat"><strong>${pct(p.risk ?? p.age_risk)}</strong>${p.risk == null ? "Оценка только по возрасту" : label}</div>
    ${values.map(([k, v]) => (v == null ? "" : `<div class="row"><span>${k}</span><b>${pct(v)}</b></div><svg class="bar" aria-hidden="true"><rect width="100%" height="12" rx="4" fill="#e7eeeb"/><rect width="${(v / max) * 100}%" height="12" rx="4" fill="${k === "Только возраст" ? "#718982" : "#006958"}"/></svg>`)).join("")}
    <small>Шкала от 0 до ${pct(max)}. Данные этой пациентки не использовали при обучении моделей.</small></figure>
    ${p.risk == null ? '<div class="notice">Для прогноза с учётом МРТ не хватает данных. Риск рассчитан только по возрасту.</div>' : ""}
    <p>Снимки этой пациентки в реестре недоступны. Для индивидуального прогноза доверительный интервал не рассчитывали.</p>
    <details><summary>Что произошло после МРТ</summary>${timeline([
      [0, "Исходная МРТ"],
      [
        p.days,
        [
          "Последний контакт. К этому дню отдалённый рецидив не зарегистрирован.",
          "Отдалённый рецидив",
          "Смерть до рецидива",
        ][p.event],
      ],
    ])}</details>
    ${footer("Логистическая регрессия с квадратичным штрафом и поправкой на неполное наблюдение")}`;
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
function preview() {
  reset();
  const p = meta.pilot;
  main.innerHTML = `<h1>Исходная МРТ молочной железы</h1>
   <p>I-SPY 2, ${escapeText(p.id)} из обучающей выборки</p>
   <div class="switch"><button id="pre">До контраста</button><button id="post">После контраста</button></div>
   <div class="scan"><img id="image" alt="Аксиальный срез МРТ молочной железы"></div>
   <div class="row"><label for="slice" id="sliceText"></label><label><input id="overlay" type="checkbox" checked>Экспертная маска</label></div>
   <input id="slice" type="range" min="${p.start}" max="${p.stop - 1}" value="${p.center}">
   <p>Показаны срез с наибольшей площадью разметки и соседние срезы. Всего срезов — ${p.stop - p.start}. Шаг между ними — ${number(p.spacing[2], 1)} мм. Оранжевым выделена экспертная маска.</p>
   <footer>Это учебный пример из I-SPY 2. Прогноз Duke к нему не относится.</footer>`;
  let phase = 1;
  function show() {
    const z = Number($("slice").value);
    press($("pre"), phase === 0);
    press($("post"), phase === 1);
    $("image").src = "/preview/" + phase + "-" + z + "-" + Number($("overlay").checked) + ".png";
    $("image").onerror = () => {
      $("image").alt = "Срез недоступен";
    };
    $("sliceText").textContent = "Срез " + (z + 1) + " (" + (z - p.start + 1) + " из " + (p.stop - p.start) + ")";
  }
  $("pre").onclick = () => {
    phase = 0;
    show();
  };
  $("post").onclick = () => {
    phase = 1;
    show();
  };
  $("slice").oninput = show;
  $("overlay").onchange = show;
  show();
}
let detailVersion = 0;
async function openPatient(id) {
  const turn = ++detailVersion,
    section = cohort;
  graph = null;
  main.textContent = "Загрузка…";
  const p = await api("/api/" + cohort + "?id=" + encodeURIComponent(id)).catch(() => null);
  if (turn !== detailVersion || section !== cohort) return;
  reset(id);
  if (!p) {
    main.textContent = "Запись не найдена";
    return;
  }
  if (cohort === "duke") duke(p);
  else historyRueda(p);
}
async function search(initial = false) {
  const turn = ++revision;
  ++detailVersion;
  if (!initial) {
    reset();
    $("list").replaceChildren();
    press($("overview"), false);
    main.textContent = "Поиск…";
  }
  const data = await api("/api/" + cohort + "?q=" + encodeURIComponent($("query").value.trim())).catch(
    () => null,
  );
  if (turn !== revision) return;
  if (!data) {
    main.textContent = "Реестр недоступен. Проверьте, запущено ли приложение.";
    return;
  }
  $("count").textContent = number(data.count);
  const list = $("list");
  list.replaceChildren();
  list.scrollTop = 0;
  let index = 0;
  function more() {
    const end = Math.min(index + 60, data.ids.length);
    for (; index < end; index++) {
      const id = data.ids[index],
        b = document.createElement("button");
      b.textContent = id;
      press(b, id === selected);
      b.onclick = () => openPatient(id);
      list.append(b);
    }
  }
  more();
  list.onscroll = () => {
    if (
      (list.scrollHeight > list.clientHeight &&
        list.scrollTop + list.clientHeight >= list.scrollHeight - 60) ||
      (list.scrollWidth > list.clientWidth && list.scrollLeft + list.clientWidth >= list.scrollWidth - 60)
    )
      more();
  };
  if (!data.count) {
    list.textContent = "Нет совпадений";
    ++detailVersion;
    reset();
    main.innerHTML = "<h1>Запись не найдена</h1><p>Проверьте код или выберите другую группу.</p>";
    press($("overview"), false);
  }
  if (initial && cohort === "duke") benchmark();
  if (!initial && data.count) {
    if (!$("query").value.trim()) cohort === "duke" ? benchmark() : scenarios();
    else if (data.count === 1) await openPatient(data.ids[0]);
    else main.textContent = "Найдено записей: " + number(data.count) + ". Выберите код в списке.";
  }
}
async function activate(key) {
  cohort = key;
  ++revision;
  ++detailVersion;
  reset();
  for (const name of ["rueda", "duke", "pilot"]) press($(name), name === key);
  document.querySelector(".layout").classList.toggle("viewer", key === "pilot");
  $("list").replaceChildren();
  $("count").textContent = "";
  $("overview").textContent = key === "duke" ? "Сравнение моделей" : "Риск в группе";
  $("query").value = "";
  if (key === "pilot") {
    preview();
    return;
  }
  if (key === "rueda") scenarios();
  else main.textContent = "Загрузка…";
  await search(true);
}
$("overview").onclick = () => {
  ++detailVersion;
  cohort === "duke" ? benchmark() : scenarios();
};
$("query").oninput = () => search();
$("query").onkeydown = (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    search();
  }
};
api("/api/meta")
  .then((data) => {
    meta = data;
    for (const k of ["rueda", "duke", "pilot"]) {
      $(k).disabled = !meta[k];
      $(k).onclick = () => activate(k);
    }
    return activate(["rueda", "duke", "pilot"].find((k) => meta[k]));
  })
  .catch(() => {
    main.textContent = "Не удалось загрузить реестр. Проверьте локальные данные.";
  });
