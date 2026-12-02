const NOUL_DEFAULT_CRITERIA = {
  false: "the statement does not hold for this state",
  true: "the statement holds for this state",
};

const KIND_HEADERS = {
  noul: "Decide whether the statement is true of the state.",
  choice: "Select exactly one option.",
  score: "Rate the state against the ordered levels below (lowest first).",
};

export function renderStrandsContent(content) {
  if (typeof content === "string") return content.trim();
  return JSON.stringify(content, null, 2);
}

function optionBlock(pairs) {
  const lines = [];
  const spans = [];
  let cursor = 0;
  pairs.forEach(([name, desc], i) => {
    const flat = String(desc ?? "").split(/\s+/).join(" ");
    const line = `${i + 1}. ${name}` + (flat ? ` \u2014 ${flat}` : "");
    lines.push(line);
    spans.push([cursor, cursor + line.length]);
    cursor += line.length + 1;
  });
  return { text: lines.join("\n"), spans };
}

function strandsQuestionPairs(question) {
  const instructions = renderStrandsContent(question.instructions);
  if (question.type === "noul") {
    const crit = { ...NOUL_DEFAULT_CRITERIA, ...(question.criteria ?? {}) };
    return {
      instructions,
      pairs: [["false", crit.false], ["true", crit.true]],
      slotLabels: ["false", "true"],
      slotDescriptions: [crit.false, crit.true],
      kind: "noul",
    };
  }
  if (question.type === "choice") {
    const pairs = question.criteria && typeof question.criteria === "object"
      && !Array.isArray(question.criteria)
      ? Object.entries(question.criteria).map(([k, v]) => [String(k), String(v ?? "")])
      : question.options.map((o) => [o, ""]);
    return {
      instructions,
      pairs,
      slotLabels: pairs.map(([k]) => k),
      slotDescriptions: pairs.map(([, v]) => v),
      kind: "choice",
    };
  }
  if (question.type === "score") {
    return {
      instructions,
      pairs: question.options.map((desc, i) => [String(i), desc]),
      slotLabels: question.options.map((_, i) => String(i)),
      slotDescriptions: [...question.options],
      kind: "score",
    };
  }
  throw new TypeError(`strands: unsupported question type ${question.type}`);
}

export function renderStrandsQuestion(question) {
  const {
    instructions, pairs, slotLabels, slotDescriptions, kind,
  } = strandsQuestionPairs(question);
  const header = KIND_HEADERS[kind];
  const block = optionBlock(pairs);
  const prefix = `<question type="${kind}">\n${header}\n${instructions}\n<options>\n`;
  const suffix = `</options>\n</question>\n<answer>`;
  const text = prefix + block.text + "\n" + suffix;
  const base = prefix.length;
  const chunks = [prefix, ...block.spans.map(([s, e]) => block.text.slice(s, e) + "\n"), suffix];
  return {
    text,
    chunks,
    slotLabels,
    slotDescriptions,
    kind,
    optionSpans: block.spans.map(([s, e]) => [base + s, base + e]),
  };
}

export function renderStrandsState(state) {
  return `<state>\n${renderStrandsContent(state)}\n</state>\n`;
}

export function strandsOptionTokenIndices(lineIds, chunkIds) {
  if (lineIds.length !== chunkIds.length) {
    throw new TypeError("strandsOptionTokenIndices: lineIds and chunkIds must align");
  }
  return lineIds.map((line, i) => {
    const chunk = chunkIds[i];
    if (line.length === 0 || chunk.length === 0) {
      throw new RangeError(`strands: option ${i} has no tokens left; the prompt was truncated through its option list`);
    }
    if (chunk.length > line.length) {
      for (let j = 0; j < line.length; j++) {
        if (chunk[j] !== line[j]) {
          throw new Error(`strands: option ${i} re-tokenised under its trailing newline; cannot place the readout`);
        }
      }
      return line.length - 1;
    }
    if (chunk.length < 2) {
      throw new RangeError(`strands: option ${i} has no tokens left; the prompt was truncated through its option list`);
    }
    return chunk.length - 2;
  });
}
