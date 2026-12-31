// Use monotone cubic segments so a smooth line never overshoots its hourly endpoints.
export function line(points) {
  const slopes = points.slice(1).map((p, i) => p[1] - points[i][1]);
  function tangent(i) {
    if (i === 0) return slopes[0];
    if (i === points.length - 1) return slopes.at(-1);
    const a = slopes[i - 1],
      b = slopes[i];
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  }
  let d = "M" + points[0];
  for (let i = 1; i < points.length; i++) {
    const [x, y] = points[i - 1],
      [u, v] = points[i],
      dx = (u - x) / 3;
    d +=
      " C" +
      [x + dx, y + tangent(i - 1) / 3, u - dx, v - tangent(i) / 3, u, v].join(
        " ",
      );
  }
  return d;
}

export const timeText = (h) => String(h).padStart(2, "0") + ":00";
export function draw(svg, predictions, measured, hour) {
  const w = svg.clientWidth,
    h = svg.clientHeight;
  if (!w || !h) return;
  const left = 28,
    right = w - 13,
    bottom = h - 26,
    top = 29;
  const step = Math.max(
    1,
    Math.ceil(Math.max(...predictions, ...measured) / 4),
  );
  const x = (i) => left + (i * (right - left)) / 23,
    y = (v) => bottom - (v * (bottom - top)) / (4 * step);
  const curve = (values) => line(values.map((v, i) => [x(i), y(v)]));
  const grid = Array.from({ length: 5 }, (_, i) => {
    const height = y(step * i);
    return (
      '<text x="5" y="' +
      (height + 4) +
      '">' +
      step * i +
      '</text><path d="M' +
      left +
      " " +
      height +
      "H" +
      right +
      '" stroke="#dae4dc" stroke-dasharray="3 4"/>'
    );
  }).join("");
  const labels = (w < 370 ? [0, 6, 12, 18, 23] : [0, 4, 8, 12, 16, 20, 23])
    .map(
      (i) =>
        '<text x="' +
        x(i) +
        '" y="' +
        (h - 4) +
        '" text-anchor="middle">' +
        String(i).padStart(2, "0") +
        "</text>",
    )
    .join("");
  const path = curve(predictions),
    px = x(hour),
    badge = Math.max(left, Math.min(right - 46, px - 24));
  svg.setAttribute("viewBox", [0, 0, w, h].join(" "));
  svg.innerHTML = `<defs>
 <linearGradient id="area" x1="0" x2="0" y1="0" y2="1">
   <stop offset="0%" stop-color="#389362" stop-opacity=".25"/><stop offset="100%" stop-color="#389362" stop-opacity=".025"/>
 </linearGradient></defs>
 ${grid}${labels}
 <path d="${path} L${right},${bottom} H${left} Z" fill="url(#area)"/>
 <path d="${curve(measured)}" fill="none" stroke="#d79339" stroke-width="2.2" stroke-dasharray="5 5" stroke-linecap="round"/>
 <path d="${path}" fill="none" stroke="#19805e" stroke-width="2.8" stroke-linecap="round"/>
 <path d="M${px} 25V${bottom}" stroke="#4c775e" stroke-width="1" stroke-dasharray="4 3"/>
 <circle cx="${px}" cy="${y(measured[hour])}" r="4.5" fill="#d79339" stroke="white" stroke-width="2"/>
 <circle cx="${px}" cy="${y(predictions[hour])}" r="9" fill="#147657" opacity=".15"/>
 <circle cx="${px}" cy="${y(predictions[hour])}" r="5.5" fill="#147657" stroke="white" stroke-width="2.2"/>
 <rect x="${badge}" y="0" width="48" height="22" rx="7" fill="#164d3c"/>
 <text x="${badge + 24}" y="15" text-anchor="middle" class="tag">${timeText(hour)}</text>`;
}
