import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import {
  assess,
  predict,
  linkedS2,
  benzene,
  parseReading,
} from "../site/model.js";
import { scoreCSV, exportCSV } from "../site/csv.js";
import { line, timeText } from "../site/chart.js";

const read = (path) =>
  readFileSync(new URL("../site/" + path, import.meta.url), "utf8");
const model = JSON.parse(read("assets/model.json"));
const samples = JSON.parse(read("assets/samples.json"));
const report = JSON.parse(read("assets/report.json"));
const example = read("example.csv");
const header = model.features.join(",");
const initial = samples["2005-03-15"][10].slice(0, -1);

test("reference hour uses the eight predictors without CO ground truth", () => {
  assert.equal(initial.length, 8);
  assert.equal(model.features.includes(report.target), false);
  const result = assess(model, initial);
  assert.equal(result.status, "OK");
  assert.ok(Math.abs(result.value - 3.7955891257695233) < 1e-9);
  assert.equal(result.terms.length, 8);
  assert.throws(() => predict(model, [...initial, 4]), RangeError);
});

test("empty, negative, malformed or infinite readings cannot become predictions", () => {
  for (const raw of [
    "",
    " ",
    "NaN",
    "-200",
    "7d",
    "3.2.1",
    "1e600",
    "0x12",
    "=2",
  ]) {
    assert.throws(
      () => predict(model, [parseReading(raw), ...initial.slice(1)]),
      RangeError,
    );
  }
  assert.equal(parseReading(".25"), 0.25);
  assert.equal(parseReading("1.3e2"), 130);
});

test("warnings distinguish unusual pairs, range shifts and extreme extrapolation", () => {
  const edit = (i, v) =>
    assess(
      model,
      initial.map((x, j) => (j === i ? v : x)),
    );
  assert.match(edit(1, 4).status, /pairing/);
  assert.match(edit(3, 1).status, /training/);
  assert.equal(edit(2, 1e5).value, null);
  assert.equal(edit(0, 1e6).value, null);
});

test("the slider curve increases across its entire training interval", () => {
  const [low, high] = model.ranges[2];
  for (let i = low; i <= high; i++) {
    if (i > low) assert.ok(benzene(model, i) > benzene(model, i - 1));
    assert.equal(linkedS2(model, benzene(model, i)), i);
  }
  assert.equal(linkedS2(model, 1e4), high);
});

test("all chart days have 24 usable hours from the evaluation period", () => {
  assert.equal(Object.keys(samples).length, 14);
  for (const [date, rows] of Object.entries(samples)) {
    assert.ok(date >= report.cutoff);
    assert.equal(rows.length, 24);
    for (const row of rows) {
      assert.equal(row.length, 9);
      assert.ok(row.at(-1) >= 0);
      const result = assess(model, row.slice(0, -1));
      assert.ok(Number.isFinite(result.value) && result.value >= 0);
    }
  }
  assert.equal(timeText(0), "00:00");
  assert.equal(timeText(23), "23:00");
  assert.match(
    line([
      [0, 0],
      [3, 5],
      [6, 5],
      [9, 1],
    ]),
    /^M0,0 C.*9 1$/,
  );
});

test("the published comparison uses seven equally weighted validation months", () => {
  assert.equal(report.train + report.test, 6941);
  assert.equal(report.test, 1950);
  for (const m of Object.values(report.metrics)) {
    assert.equal(m.foldMae.length, 7);
    assert.ok(
      Math.abs(m.foldMae.reduce((a, b) => a + b) / 7 - m.validationMae) < 1e-12,
    );
    assert.ok(m.rmse >= m.mae);
    assert.ok(m.validationMae >= report.metrics[model.model].validationMae);
  }
});

test("sample CSV, estimator and result export agree", () => {
  const results = scoreCSV(model, example);
  assert.equal(results.length, 24);
  assert.equal(results[10].line, 12);
  assert.equal(results[10].value, predict(model, initial).value);
  assert.match(exportCSV(results), /12,3\.7956,OK\r\n/);
});

test("batch accepts reordered columns, extra fields, UCI decimals and UTF-8 BOM", () => {
  const labels = [...model.features]
    .reverse()
    .map((s) => '"' + s + '"')
    .join(";");
  const values = [...initial].reverse().join(";").replace(".", ",");
  const batch = scoreCSV(
    model,
    "\uFEFF" + labels + ";Comment\r\n" + values + ';"a;""b"""\r\n',
  );
  assert.equal(batch[0].value, predict(model, initial).value);
  const comma = scoreCSV(
    model,
    header + ",Note\n" + initial.join(",") + ',"=1,2"',
  );
  assert.doesNotMatch(exportCSV(comma), /=/);
});

test("batch preserves line numbers and isolates invalid data", () => {
  const text = [
    header,
    "",
    ...["", "-200", "1e6", '"broken', "oops", initial[0]].map((v) =>
      [v, ...initial.slice(1)].join(","),
    ),
    "7,3",
  ].join("\n");
  const rows = scoreCSV(model, text);
  assert.deepEqual(
    rows.map((r) => r.line),
    [3, 4, 5, 6, 7, 8, 9],
  );
  assert.deepEqual(
    rows.map((r) => r.value !== null),
    [false, false, false, false, false, true, false],
  );
  assert.match(exportCSV(rows), /5,,Beyond model limits/);
});

test("rejects ambiguous headers, empty data and more than 10,000 rows", () => {
  for (const text of [
    "",
    header,
    header + "," + model.features[0] + "\n" + initial.join(","),
  ]) {
    assert.throws(() => scoreCSV(model, text));
  }
  assert.throws(
    () =>
      scoreCSV(model, header + "\n" + (initial.join(",") + "\n").repeat(10001)),
    /10,000/,
  );
});

test("site resources resolve under a project subpath and all icons exist", () => {
  const html = read("index.html");
  const icons = read("assets/icons.svg");
  for (const [, url] of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    if (url.startsWith("https://") || url.startsWith("#")) continue;
    assert.ok(
      url.startsWith("./") &&
        existsSync(new URL("../site/" + url, import.meta.url)),
      url,
    );
  }
  for (const [, icon] of html.matchAll(/data-icon="([^"]+)"/g))
    assert.ok(icons.includes('id="' + icon + '"'), icon);
  const ids = [...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
  assert.equal(new Set(ids).size, ids.length);
  for (const [, id] of read("app.js").matchAll(/\$\(["']([^"']+)["']\)/g))
    assert.ok(ids.includes(id), id);
});
