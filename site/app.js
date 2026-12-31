import { assess, benzene, linkedS2, parseReading, predict } from "./model.js";
import { scoreCSV, exportCSV } from "./csv.js";
import { draw, timeText } from "./chart.js";

const $ = (id) => document.getElementById(id);
const labels = [
  "CO sensor",
  "Benzene",
  "NMHC sensor",
  "Nitrogen oxides",
  "NOₓ sensor",
  "Nitrogen dioxide",
  "NO₂ sensor",
  "O₃ sensor",
];
const units = ["S1", "µg/m³", "S2", "ppb", "S3", "µg/m³", "S4", "S5"];
const format = (n) => n.toFixed(2);
const sign = (n) => (n > 0 ? "+" : n < 0 ? "−" : "") + format(Math.abs(n));
const dateFormat = new Intl.DateTimeFormat("en-GB", {
  day: "numeric",
  month: "short",
  year: "numeric",
  timeZone: "UTC",
});
const dateText = (day) => dateFormat.format(new Date(day));
const unitHTML = " <span>mg/m³</span>";
const keys = ["estimator", "batch", "report"];
function navigate() {
  const current = keys.includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "estimator";
  for (const key of keys) {
    $(key).hidden = key !== current;
    const a = document.querySelector('nav a[href="#' + key + '"]');
    if (key === current) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", navigate);
for (const link of document.querySelectorAll('header a[href^="#"]')) {
  link.addEventListener("click", (event) => {
    if (link.hash === location.hash && !event.metaKey && !event.ctrlKey) {
      event.preventDefault();
      window.scrollTo(0, 0);
    }
  });
}
navigate();
for (const i of document.querySelectorAll("[data-icon]")) {
  i.outerHTML =
    '<svg class="icon" aria-hidden="true"><use href="./assets/icons.svg#' +
    i.dataset.icon +
    '"></use></svg>';
}
for (const btn of document.querySelectorAll("[data-open]"))
  btn.onclick = () => $(btn.dataset.open).showModal();
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.setAttribute("aria-label", dialog.querySelector("h2").textContent);
  dialog.querySelector(".close").onclick = () => dialog.close();
  dialog.onclick = (e) => {
    if (e.target === dialog && !dialog.matches(":hover")) dialog.close();
  };
}

function saveCSV(name, content) {
  const a = document.createElement("a");
  const url = URL.createObjectURL(
    new Blob([content], { type: "text/csv;charset=utf-8" }),
  );
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
async function load(url, json = true) {
  const res = await fetch("./" + url);
  if (!res.ok) throw new Error("Cannot load " + url);
  return json ? res.json() : res.text();
}

function explain(model, result) {
  // Split the total change in mg/m³ in proportion to the additive log terms.
  // This is the path integral along a straight line from the standardized origin.
  const base = Math.expm1(model.bias),
    change = result.value - base;
  const total = result.terms.reduce((a, b) => a + b, 0);
  const scale = Math.abs(total) < 1e-10 ? Math.exp(model.bias) : change / total;
  const effects = result.terms.map((term, i) => ({
    label: labels[i],
    value: term * scale,
  }));
  effects[1].label = "Benzene + S2";
  effects[1].value += effects.splice(2, 1)[0].value;
  effects.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const largest = Math.max(0.001, ...effects.map((e) => Math.abs(e.value)));
  $("breakdown").textContent =
    "The baseline at the training set’s average log readings is " +
    format(base) +
    " mg/m³. These inputs shift it to " +
    format(result.value) +
    " mg/m³.";
  $("effects").innerHTML = effects
    .map(({ label, value }) => {
      const width = (50 * Math.abs(value)) / largest;
      return `<div><span>${label}</span><div class="track"><i class="${value < 0 ? "down" : ""}" style="width:${width}%;left:${value < 0 ? 50 - width : 50}%"></i></div><strong>${sign(value)}</strong></div>`;
    })
    .join("");
  $("detail").showModal();
}

function estimator(model, samples) {
  const dates = Object.keys(samples);
  let day = dates[0],
    hour = 10,
    predictions,
    measured,
    result;
  const sample = () => samples[day][hour];
  const paintChart = () => draw($("trace"), predictions, measured, hour);
  const fields = model.features.map((name, i) => {
    const field = document.createElement("div");
    field.className = "field";
    const [min, max] = model.ranges[i];
    const label = labels[i] + " <small>" + units[i] + "</small>";
    field.innerHTML = `<div class="row"><label for="v${i}">${label}</label>
  <input type="number" id="v${i}" min="0" step="any" required inputmode="decimal" autocomplete="off"></div>
  <input type="range" aria-label="${labels[i]} slider" min="${min}" max="${max}" step="${i === 1 ? 0.1 : 1}">`;
    $("inputs").append(field);
    $("dictionary").insertAdjacentHTML(
      "beforeend",
      `<tr><td>${name}</td><td>${label}</td><td>${min}–${max}</td></tr>`,
    );
    const [number, slider] = field.querySelectorAll("input");
    number.oninput = update;
    slider.oninput = () => {
      number.value = slider.value;
      if ($("linked").checked) {
        if (i === 1)
          fields[2].number.value = linkedS2(model, Number(slider.value));
        if (i === 2)
          fields[1].number.value = Math.max(
            0.2,
            benzene(model, Number(slider.value)),
          ).toFixed(1);
      }
      update();
    };
    return { number, slider };
  });
  function update() {
    const values = fields.map(({ number, slider }, i) => {
      const v = parseReading(number.value),
        [min, max] = model.ranges[i];
      const valid = Number.isFinite(v) && v < 1e6;
      number.setAttribute("aria-invalid", String(!valid));
      if (valid) slider.value = v;
      slider.style.setProperty(
        "--fill",
        (100 * (slider.value - min)) / (max - min) + "%",
      );
      return v;
    });
    const edited = values.some((v, i) => v !== sample()[i]);
    const valid = values.every((v) => Number.isFinite(v) && v < 1e6);
    result = valid ? assess(model, values) : null;
    const message = !valid
      ? "Use nonnegative readings below 1,000,000 in every field."
      : result.value === null
        ? "These readings exceed the model’s limits. Check the units and input guide."
        : result.status === "Check benzene and S2 pairing"
          ? "Unusual benzene and S2 pairing. Try their linked sliders or reset the sample."
          : result.status === "OK"
            ? ""
            : result.status + ". Treat this estimate with extra caution.";
    const unsupported = !valid || result.value === null;
    $("input-message").textContent = message;
    $("input-message").hidden = !message;
    $("estimate").textContent = unsupported ? "—" : format(result.value);
    $("explain").disabled = unsupported;
    $("sensor-title").textContent = edited
      ? unsupported
        ? "Check inputs"
        : "CO · " + format(result.value) + " mg/m³"
      : "Sensor readings";
    $("sensor-title").parentElement.classList.toggle("edited", edited);
    $("sample-info").textContent = edited
      ? "Custom readings"
      : "Italy · " + dateText(day) + " · " + timeText(hour);
    $("comparison").innerHTML = !valid
      ? "Check your sensor readings"
      : unsupported
        ? "Beyond model limits"
        : edited
          ? message
            ? "Custom inputs · Check ranges"
            : "Custom inputs · Updated locally"
          : `Measured <b>${format(measured[hour])}</b> <span class="sep"></span> Difference <b>${sign(result.value - measured[hour])}</b>`;
    $("profile-hint").textContent = edited
      ? "Chart shows the original sample."
      : "Select an hour to load its readings.";
  }
  function selectHour(h) {
    hour = h;
    $("hour").value = hour;
    $("hour").setAttribute("aria-valuetext", timeText(hour));
    $("time").textContent = timeText(hour);
    $("chosen").innerHTML = format(predictions[hour]) + unitHTML;
    $("actual").innerHTML = format(measured[hour]) + unitHTML;
    fields.forEach(({ number }, i) => (number.value = sample()[i]));
    paintChart();
    update();
  }
  function setDay(d, h = hour) {
    day = d;
    $("date").value = d;
    $("date-label").textContent = dateText(d);
    predictions = samples[d].map(
      (row) => predict(model, row.slice(0, -1)).value,
    );
    measured = samples[d].map((row) => row.at(-1));
    selectHour(h);
  }
  $("date").replaceChildren(...dates.map((d) => new Option(dateText(d), d)));
  $("date").onchange = (e) => setDay(e.target.value);
  $("previous").onclick = () =>
    setDay(dates[(dates.indexOf(day) + dates.length - 1) % dates.length]);
  $("next").onclick = () =>
    setDay(dates[(dates.indexOf(day) + 1) % dates.length]);
  $("hour").oninput = (e) => selectHour(Number(e.target.value));
  $("hour").onclick = (e) => {
    if (e.detail > 0) selectHour(Number(e.target.value));
  };
  $("reset").onclick = () => selectHour(hour);
  $("shuffle").onclick = () => {
    const count = dates.length * 24;
    const index =
      (dates.indexOf(day) * 24 +
        hour +
        1 +
        Math.floor(Math.random() * (count - 1))) %
      count;
    setDay(dates[Math.floor(index / 24)], index % 24);
  };
  $("explain").onclick = () => explain(model, result);
  $("download-day").onclick = () => {
    const rows = samples[day].map((r, h) =>
      [day, timeText(h), ...r, predictions[h].toFixed(4)].join(","),
    );
    saveCSV(
      "airwatch-" + day + ".csv",
      [
        "date,hour," + model.features.join(",") + ",CO(GT),estimated_CO_mg_m3",
        ...rows,
      ].join("\r\n") + "\r\n",
    );
  };
  setDay(day);
  new ResizeObserver(paintChart).observe($("plot"));
}

function batch(model) {
  let run = 0;
  async function analyze(file) {
    const token = ++run;
    $("results").hidden = true;
    $("batch-message").textContent = "Reading CSV…";
    try {
      if (file?.size > 3000000)
        throw new Error("Please choose a CSV no larger than 3 MB.");
      const text = file ? await file.text() : await load("example.csv", false);
      if (run !== token) return;
      const scored = scoreCSV(model, text);
      const invalid = scored.filter((x) => x.value === null).length;
      const warnings = scored.filter(
        (x) => x.status !== "OK" && x.value !== null,
      ).length;
      $("file-title").textContent = file?.name || "example.csv";
      $("file-summary").textContent =
        `${scored.length} rows · ${invalid} skipped · ${warnings} with warnings${scored.length > 100 ? " · Showing the first 100 rows" : ""}`;
      $("rows").replaceChildren(
        ...scored.slice(0, 100).map((r) => {
          const tr = document.createElement("tr");
          for (const field of [
            r.line,
            r.value === null ? "—" : format(r.value),
            r.status,
          ]) {
            const td = document.createElement("td");
            td.textContent = field;
            tr.append(td);
          }
          return tr;
        }),
      );
      $("save-results").onclick = () =>
        saveCSV("airwatch-results.csv", exportCSV(scored));
      $("results").hidden = false;
      $("batch-message").textContent = "";
    } catch (e) {
      if (run === token) $("batch-message").textContent = e.message;
    }
  }
  $("browse").onclick = () => $("upload").click();
  $("upload").onchange = (e) => {
    if (e.target.files.length) analyze(e.target.files[0]);
    e.target.value = "";
  };
  $("example").onclick = () => analyze(null);
  const drop = $("drop");
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  };
  drop.ondragleave = () => drop.classList.remove("drag");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    if (e.dataTransfer.files.length) analyze(e.dataTransfer.files[0]);
  };
}

function reportCard(report) {
  const scores = report.metrics,
    deployed = scores["Log-Huber"];
  const gain = 100 * (1 - deployed.mae / scores["Random forest"].mae);
  $("performance").textContent =
    `Log-Huber averaged ${deployed.mae.toFixed(3)} mg/m³ of absolute error on the 2005 readings. That’s ${gain.toFixed(1)}% lower than a 100-tree random forest trained on the same 2004 rows. The original saved model’s split is unknown.`;
  for (const [name, m] of Object.entries(scores)) {
    const tr = document.createElement("tr");
    for (const item of [name, m.validationMae, m.mae, m.rmse, m.r2]) {
      const td = document.createElement("td");
      td.textContent = typeof item === "number" ? item.toFixed(3) : item;
      tr.append(td);
    }
    $("benchmarks").append(tr);
  }
}
try {
  const [model, samples, report] = await Promise.all(
    ["model", "samples", "report"].map((n) => load("assets/" + n + ".json")),
  );
  estimator(model, samples);
  batch(model);
  reportCard(report);
} catch (error) {
  $("failure").hidden = false;
  console.error(error);
}
