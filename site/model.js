// Mirror the scikit-learn pipeline in ml/train.py. Inputs always use model.features order.
export function predict(model, readings) {
  if (
    !Array.isArray(readings) ||
    readings.length !== model.features.length ||
    !readings.every((v) => Number.isFinite(v) && v >= 0)
  ) {
    throw new RangeError(
      "Enter eight nonnegative readings. Missing values are not supported.",
    );
  }
  const terms = readings.map(
    (value, i) =>
      ((Math.log1p(value) - model.center[i]) / model.scale[i]) *
      model.weights[i],
  );
  const logPrediction = terms.reduce((sum, n) => sum + n, model.bias);
  const value = Math.max(0, Math.expm1(logPrediction));
  if (!Number.isFinite(value))
    throw new RangeError("Readings exceed the supported scale.");
  return { value, terms };
}

export function benzene(model, s2) {
  return model.benzeneCurve.reduce((y, c) => y * s2 + c, 0);
}

// Invert the fitted monotonically increasing curve, only for the linked UI sliders.
export function linkedS2(model, concentration) {
  let [lo, hi] = model.ranges[2];
  for (let n = 0; n < 22; n++) {
    const middle = (lo + hi) / 2;
    if (benzene(model, middle) < concentration) lo = middle;
    else hi = middle;
  }
  return Math.round((lo + hi) / 2);
}

export function assess(model, readings) {
  const { value, terms } = predict(model, readings);
  // UI guardrails for extreme extrapolations, independent of the regression fit.
  if (readings.some((v) => v >= 1e6) || value > 2 * model.maxTarget)
    return { value: null, terms, status: "Beyond model limits" };
  const outside = readings.some(
    (v, i) => v < model.ranges[i][0] || v > model.ranges[i][1],
  );
  const mismatch = Math.abs(benzene(model, readings[2]) - readings[1]) > 1.5;
  const status = mismatch
    ? "Check benzene and S2 pairing"
    : value > model.maxTarget
      ? "Beyond recorded CO range"
      : outside
        ? "Outside training range"
        : "OK";
  return { value, terms, status };
}

export function parseReading(raw) {
  const text = raw?.trim() || "";
  if (!/^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(text)) return NaN;
  return Number(text);
}
