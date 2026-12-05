// Check that the in-browser tool (docs/tool.js) gives the same result as the
// Python tool for every listing in the lookup table.
// Run:  node tests/check_web.js      (after python src/export_web.py)
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const docs = path.join(__dirname, "..", "docs");
const ctx = { window: {} };
vm.createContext(ctx);
for (const f of ["data/model.js", "data/lookup.js", "tool.js"])
  vm.runInContext(fs.readFileSync(path.join(docs, f), "utf8"), ctx, { filename: f });
const { PriceTool, MODEL, LOOKUP } = ctx.window;
const tool = PriceTool.create(MODEL, LOOKUP);
const expected = JSON.parse(fs.readFileSync(path.join(__dirname, "web_expected.json"), "utf8"));

let checked = 0, mismatches = 0, maxDiff = 0;
for (const [id, exp] of Object.entries(expected)) {
  const { listing } = tool.lookup(id);
  let got;
  try { got = tool.flagListing(listing); } catch (e) { got = { error: e.message }; }
  checked++;
  let bad = false;
  if (exp.error || got.error) {
    bad = !(exp.error && got.error);
  } else {
    const diff = Math.abs(got.fair_price - exp.fair_price);
    maxDiff = Math.max(maxDiff, diff);
    bad = diff > 0.011 || got.flagged !== exp.flagged || got.confidence !== exp.confidence ||
          got.warnings.length !== exp.n_warnings;
  }
  if (bad && ++mismatches <= 5) console.log("MISMATCH", id, JSON.stringify(exp), JSON.stringify(got));
}

// Link parsing, including an ID larger than 2^53.
const url = "https://www.airbnb.com/rooms/1685621981563144939?adults=2&check_in=2027-05-25";
const idOk = tool.extractId(url) === "1685621981563144939" && tool.extractId("not a link") === null;

console.log(`checked ${checked} listings | mismatches: ${mismatches} | max fair-price difference: $${maxDiff.toFixed(4)} | link parsing: ${idOk ? "ok" : "FAILED"}`);
process.exit(mismatches || !idOk ? 1 : 0);
