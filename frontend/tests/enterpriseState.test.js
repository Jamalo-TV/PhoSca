import assert from "node:assert/strict";
import { test } from "node:test";
import { exportState, needsReview, orderCardState } from "../src/enterpriseState.js";

const page = (state, photos = []) => ({ state, photos });

test("the export button reflects processing, failure, required review and readiness", () => {
  const state = (pages, options) => exportState(pages, { hasTarget: true, ...options });
  assert.equal(state([page("processing"), page("check"), page("failed")]), "working");
  assert.equal(state([page("failed"), page("check")]), "failed");
  assert.equal(state([page("check"), page("ready", [{}])]), "check");
  assert.equal(state([page("uploaded")]), "waiting");
  assert.equal(state([page("ready", [{}])], { hasTarget: false }), "waiting");
  assert.equal(state([page("ready", [{}])]), "ready");
  assert.equal(state([page("ready", [{}])], { working: true, failed: true }), "working");
  assert.equal(state([page("ready", [{}])], { failed: true }), "failed");
});

test("the targeted review queue includes uncertain and failed pages in page order", () => {
  const pages = ["check", "ready", "failed", "queued", "uploaded", "check"].map(value => page(value));
  assert.deepEqual(pages.filter(needsReview).map(item => item.state), ["check", "failed", "check"]);
});

test("order cards use real processing and review status", () => {
  const order = { total_pages: 3, status: "completed", review_needed_count: 1 };
  assert.equal(orderCardState(order), "check");
  assert.equal(orderCardState({ ...order, status: "processing" }), "processing");
  assert.equal(orderCardState({ ...order, status: "failed" }), "failed");
  assert.equal(orderCardState({ ...order, review_needed_count: 0 }), "completed");
  assert.equal(orderCardState({ ...order, total_pages: 0, status: "pending" }), "empty");
});
