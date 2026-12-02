export function packDecision3Batch({ sequences, counts, padId }) {
  const B = sequences.length;
  const width = Math.max(...sequences.map((s) => s.length));
  const inputIds = new BigInt64Array(B * width).fill(BigInt(padId));
  const attention = new BigInt64Array(B * width);
  sequences.forEach((seq, b) => {
    seq.forEach((id, i) => {
      const pos = b * width + (width - seq.length) + i;
      inputIds[pos] = BigInt(id);
      attention[pos] = 1n;
    });
  });
  return { B, width, inputIds, attention, counts: [...counts] };
}
