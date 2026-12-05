export function normalize(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw Error("无效报告");
  const evidence = value.evidence ?? value.hits;
  if (!Array.isArray(evidence) || !evidence.every(x => x && typeof x.source === "string")) {
    throw Error("缺少有效的 evidence 或 hits 数组");
  }
  const trace = value.tool_trace ?? [];
  if (!Array.isArray(trace) || !trace.every(x => x && typeof x === "object")) throw Error("工具记录格式错误");
  return { evidence, trace, answer: typeof value.answer === "string" ? value.answer : "" };
}
export function evidenceText(item) {
  return typeof item.text === "string" ? item.text : JSON.stringify(item, null, 2);
}
export function filterEvidence(items, query) {
  const term = query.trim().toLowerCase();
  return items.filter(x => (x.source + "\n" + evidenceText(x)).toLowerCase().includes(term));
}
