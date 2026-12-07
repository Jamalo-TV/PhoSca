import assert from "node:assert/strict";
import { test } from "node:test";
import { exportPhotosByStatus, needsReview, orderCardState } from "../src/enterpriseState.js";

const page = (state, photos = []) => ({ state, photos });

test("the export gallery keeps available crops in page order and skips missing or processing crops", () => {
  const saved = id => ({ id, image: `/crop-${id}.jpg`, number: 1 });
  const missing = { image: null };
  const pages = [page("check", [saved("review"), missing]), page("ready", [saved("ready")]), page("failed", [saved("failed")]),
    page("queued", [saved("queued")]), page("processing", [saved("processing")]), page("uploaded", [saved("uploaded")])]
    .map((item, index) => ({ ...item, number: index + 1 }));
  const groups = exportPhotosByStatus(pages);
  assert.deepEqual(groups.all.map(photo => [photo.id, photo.pageNumber, photo.ready]),
    [["review", 1, false], ["ready", 2, true], ["failed", 3, false]]);
  assert.deepEqual(groups.ready.map(photo => photo.id), ["ready"]);
  assert.deepEqual(groups.review.map(photo => photo.id), ["review", "failed"]);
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
