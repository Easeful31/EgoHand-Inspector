import { normalize, evidenceText, filterEvidence } from "./report.mjs";
const $ = id => document.getElementById(id);
let raw, report;
function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}
async function request(path, options) {
  const response = await fetch(new URL("../" + path, location.href), options);
  if (!response.ok) throw Error("HTTP " + response.status);
  return response.json();
}
function render() {
  $("evidence").replaceChildren();
  for (const [i, item] of filterEvidence(report.evidence, $("filter").value).entries()) {
    const details = document.createElement("details");
    const title = document.createElement("summary");
    const content = document.createElement("pre");
    title.textContent = item.source;
    content.textContent = evidenceText(item);
    details.open = i === 0;
    details.append(title, content);
    $("evidence").append(details);
  }
  if (!$("evidence").children.length) $("evidence").textContent = "没有匹配的证据。";
}
function show(value, title) {
  report = normalize(value);
  raw = value;
  $("title").textContent = title;
  $("summary").textContent = [value.question, value.mode, report.evidence.length + " 条证据",
    Number.isInteger(value.rounds) ? value.rounds + " 轮模型调用" : ""].filter(Boolean).join(" · ");
  $("answer").textContent = report.answer;
  $("answer").hidden = !report.answer;
  $("filter").value = "";
  render();
  $("trace").replaceChildren();
  for (const item of report.trace) {
    const p = document.createElement("p");
    p.textContent = String(item.tool ?? "未知工具") + " · " + (item.ok === true ? "成功" : item.ok === false ? "失败" : "未知");
    $("trace").append(p);
  }
  $("trace-box").hidden = !report.trace.length;
  $("result").hidden = false;
}
async function busy(action) {
  $("submit").disabled = $("file").disabled = true;
  $("result").hidden = true;
  try { await action(); }
  catch (error) { message(error.message, true); }
  finally { $("submit").disabled = $("file").disabled = false; }
}
$("search").addEventListener("submit", event => {
  event.preventDefault();
  const query = $("query").value.trim();
  if (!query) return message("请输入关键词。", true);
  busy(async () => {
    message("正在检索…");
    const data = await request("retrieve", { method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ query, mode: $("mode").value }) });
    show({...data, question: query}, "检索结果");
    message("检索完成。");
  });
});
$("file").addEventListener("change", event => {
  const file = event.target.files[0];
  if (!file) return;
  busy(async () => {
    if (file.size > 5 * 1024 * 1024) throw Error("文件超过 5 MB");
    show(JSON.parse(await file.text()), "本地报告");
    message("已读取本地文件，未上传服务器。");
  }).finally(() => { $("file").value = ""; });
});
$("filter").addEventListener("input", () => { if (report) render(); });
$("save").addEventListener("click", () => {
  if (!raw) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(raw, null, 2)], {type:"application/json"}));
  const a = document.createElement("a");
  a.href = url; a.download = "egohand-evidence.json"; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
request("health").then(data => { $("health").textContent = data.status === "ok" ? "API 已连接" : "API 状态异常"; })
  .catch(() => { $("health").textContent = "API 未连接，可读取本地报告"; });
