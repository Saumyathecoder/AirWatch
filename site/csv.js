import { assess, parseReading } from "./model.js";

// One record per line. Support quoted fields, doubled quotes and UCI's decimal commas.
function fields(line, separator) {
  let row = [],
    field = "",
    quoted = false,
    closed = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quoted) {
      if (c !== '"') field += c;
      else if (line[i + 1] === '"') {
        field += '"';
        i++;
      } else {
        quoted = false;
        closed = true;
      }
    } else if (c === separator) {
      row.push(field.trim());
      field = "";
      closed = false;
    } else if (c === '"' && !field.trim() && !closed) {
      field = "";
      quoted = true;
    } else if (c === '"' || (closed && c.trim()))
      throw new Error("Malformed CSV quoting");
    else field += c;
  }
  if (quoted) throw new Error("Unclosed quoted field");
  row.push(field.trim());
  return row;
}

export function scoreCSV(model, text) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r\n?|\n/);
  const first = lines.shift();
  const separator = first.includes(";") ? ";" : ",";
  const headers = fields(first, separator);
  const indices = model.features.map((header) => {
    const i = headers.indexOf(header);
    if (i < 0 || headers.lastIndexOf(header) !== i)
      throw new Error(
        "Expected one column named " + header + ". Check the template.",
      );
    return i;
  });
  const results = [];
  for (const [i, line] of lines.entries()) {
    if (!line.trim()) continue;
    if (results.length >= 10000)
      throw new Error("Please use at most 10,000 rows.");
    const entry = { line: i + 2, status: "Invalid reading", value: null };
    try {
      const row = fields(line, separator);
      if (row.length !== headers.length)
        throw new Error("Unexpected column count");
      const values = indices.map((k) =>
        parseReading(separator === ";" ? row[k].replace(",", ".") : row[k]),
      );
      const { value, status } = assess(model, values);
      entry.status = status;
      entry.value = value;
    } catch (err) {
      if (!(err instanceof RangeError)) entry.status = err.message;
    }
    results.push(entry);
  }
  if (!results.length)
    throw new Error("Include at least one row below the header.");
  return results;
}
export function exportCSV(results) {
  return (
    [
      "source_line,estimated_CO_mg_m3,status",
      ...results.map((r) =>
        [r.line, r.value?.toFixed(4) ?? "", r.status].join(","),
      ),
    ].join("\r\n") + "\r\n"
  );
}
