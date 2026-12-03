export function escapeKevText(text) {
  return String(text).replace(/<\|([A-Za-z0-9_]+)\|>/g, "<¦$1¦>");
}

function renderKevOption(question, label) {
  if (question.type === "choice") {
    const desc = question.criteria?.[label];
    if (desc != null && String(desc).trim() && String(desc).trim() !== label) {
      return `${label}: ${String(desc).trim()}`;
    }
  }
  return label;
}

export function packKevSequence({ stateText, questions, encode, delims, limits }) {
  const { state: STATE, question: Q, option_start: OPT, option_end: END, decide: DECIDE } = delims;

  const branches = [];
  let branchTokens = 0;
  for (const q of questions) {
    const instrIds = encode(q.instructions);
    const spans = q.options.map((label) => [OPT, ...encode(renderKevOption(q, label)), END]);
    const branch = [Q, ...instrIds, ...spans.flat(), DECIDE];
    if (branch.length > limits.max_branch_tokens) {
      throw new RangeError(
        `kev: question branch too long (${branch.length} > ${limits.max_branch_tokens} tokens)`,
      );
    }
    branches.push({ branch, instrIds, spans });
    branchTokens += branch.length;
  }

  const stateIds = encode(stateText);
  const stateRoom = limits.max_state_tokens - branchTokens - 1;
  if (stateRoom < 0) {
    throw new RangeError(
      `kev: questions need ${branchTokens} tokens, which leaves no room within ` +
      `max_state_tokens=${limits.max_state_tokens}`,
    );
  }
  const keptState = stateIds.slice(0, stateRoom);
  const truncated = keptState.length < stateIds.length;

  const tokens = [STATE, ...keptState];
  const groups = branches.map(({ branch, instrIds, spans }) => {
    const base = tokens.length;
    let cursor = 1 + instrIds.length;
    const ends = spans.map((s) => {
      cursor += s.length;
      return base + cursor - 1;
    });
    tokens.push(...branch);
    return ends;
  });
  return { tokens, groups, truncated };
}
