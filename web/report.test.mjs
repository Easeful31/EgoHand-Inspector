import { test } from "node:test";
import assert from "node:assert/strict";
import { normalize, filterEvidence } from "./report.mjs";
test("search and report normalization", () => {
  const item = {source:"EXPERIMENTS.md:L1-L8", text:"Lego"};
  assert.deepEqual(normalize({hits:[item]}).evidence,[item]);
  assert.equal(normalize({evidence:[item],answer:"review"}).answer,"review");
});
test("filter source and text", () => {
  const items = [{source:"a",text:"Lego"},{source:"b",text:"lid"}];
  assert.deepEqual(filterEvidence(items," LEGO "),[items[0]]);
});
test("reject invalid report", () => {
  for (const x of [null,{}, {hits:[null]}, {evidence:[],tool_trace:"bad"}]) assert.throws(()=>normalize(x));
});
