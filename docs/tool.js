/* In-browser version of src/flag_tool.py.
 *
 * It mirrors the Python tool step by step (validation, feature building,
 * warnings) and evaluates the exported LightGBM trees. tests/check_web.js
 * checks that it gives the same result as Python for every listing.
 *
 * Usage:  const tool = PriceTool.create(window.MODEL, window.LOOKUP);
 *         tool.flagListing({price: 250, neighbourhood: "South End", ...})
 */
(function (root) {
  "use strict";

  const ROOM_TYPES = ["Entire home/apt", "Hotel room", "Private room", "Shared room"];
  const REQUIRED = { price: "number", neighbourhood: "string", room_type: "string",
                     accommodates: "number", bedrooms: "number", bathrooms_text: "string" };
  const OPTIONAL_NUMERIC = ["latitude", "longitude", "beds", "minimum_nights", "host_listings_count",
                            "host_years", "quote_month", "quote_nights"];
  const REVIEWS = ["rating", "accuracy", "cleanliness", "checkin", "communication", "location"];
  const CATEGORICAL = ["neighbourhood", "room_type", "property_type"];

  class InvalidListing extends Error {}

  const has = v => v !== undefined && v !== null;
  const isNumber = v => typeof v === "number" && Number.isFinite(v);
  const fmtG = v => String(Math.round(v * 1e6) / 1e6);

  function parseBathrooms(text) {
    const t = String(text || "").toLowerCase();
    const m = t.match(/(\d+(?:\.\d+)?)/);
    let n = m ? parseFloat(m[1]) : NaN;
    if (t.includes("half-bath")) n = 0.5;
    return [n, t.includes("shared") ? 1 : 0];
  }

  function create(MODEL, LOOKUP) {
    const F = MODEL.features;
    const fIndex = Object.fromEntries(F.map((f, i) => [f, i]));
    const trainNb = new Set(MODEL.train_neighbourhoods);
    const trainPt = new Set(MODEL.train_property_types);

    function validate(listing) {
      if (listing === null || typeof listing !== "object" || Array.isArray(listing))
        return ["listing must be an object"];
      const errors = [];
      for (const [field, type] of Object.entries(REQUIRED)) {
        const v = listing[field];
        if (!has(v) || v === "") errors.push(`missing required field '${field}'`);
        else if (type === "string" && typeof v !== "string") errors.push(`'${field}' must be text, got ${JSON.stringify(v)}`);
        else if (type === "number" && !isNumber(v)) errors.push(`'${field}' must be a number, got ${JSON.stringify(v)}`);
      }
      if (errors.length) return errors;
      if (listing.price <= 0) errors.push(`'price' must be positive, got ${listing.price}`);
      if (listing.price > 50000) errors.push(`'price' of ${listing.price} per night is not plausible`);
      if (listing.accommodates < 1 || listing.accommodates > 50)
        errors.push(`'accommodates' must be between 1 and 50, got ${listing.accommodates}`);
      if (listing.bedrooms < 0 || listing.bedrooms > 30)
        errors.push(`'bedrooms' must be between 0 and 30, got ${listing.bedrooms}`);
      if (!ROOM_TYPES.includes(listing.room_type))
        errors.push(`'room_type' must be one of ${ROOM_TYPES.join(", ")}, got '${listing.room_type}'`);
      if (Number.isNaN(parseBathrooms(listing.bathrooms_text)[0]))
        errors.push(`could not read a number of bathrooms from '${listing.bathrooms_text}' (try '1 bath')`);
      if (isNumber(listing.minimum_nights) && listing.minimum_nights >= 28)
        errors.push("the model only covers short stays (minimum nights < 28)");
      return errors;
    }

    function toFeatures(listing, warnings) {
      const row = Object.fromEntries(F.map(f => [f, NaN]));
      for (const k of ["neighbourhood", "room_type", "accommodates", "bedrooms"]) row[k] = listing[k];
      [row.bathrooms, row.bath_shared] = parseBathrooms(listing.bathrooms_text);

      for (const k of OPTIONAL_NUMERIC) {
        const v = listing[k];
        if (!has(v)) continue;
        if (isNumber(v)) row[k] = v;
        else warnings.push(`ignored '${k}': expected a number, got ${JSON.stringify(v)}`);
      }
      for (const k of ["instant_bookable", "host_is_superhost"]) if (has(listing[k])) row[k] = listing[k] ? 1 : 0;

      row.property_type = listing.property_type ||
        (listing.room_type === "Entire home/apt" ? "Entire rental unit" : "Private room in rental unit");
      if (!has(listing.property_type)) warnings.push(`no 'property_type' given; assumed '${row.property_type}'`);

      const reviews = listing.review_scores || {};
      for (const k of REVIEWS) {
        const v = reviews[k];
        if (has(v) && isNumber(v) && v >= 0 && v <= 5) row["review_" + k] = v;
        else if (has(v)) warnings.push(`ignored review score '${k}'=${JSON.stringify(v)}: must be a number from 0 to 5`);
      }
      row.has_reviews = Number.isNaN(row.review_rating) ? 0 : 1;

      // Amenities: either the full list (like the Python tool) or 0/1 flags + a total count (web form).
      if (Array.isArray(listing.amenities)) {
        const text = listing.amenities.map(a => String(a).toLowerCase());
        row.n_amenities = text.length;
        for (const [col, needle] of Object.entries(MODEL.amenities))
          row["am_" + col] = text.some(a => a.includes(needle)) ? 1 : 0;
      } else if (listing.amenity_flags) {
        for (const col of Object.keys(MODEL.amenities)) row["am_" + col] = listing.amenity_flags[col] ? 1 : 0;
        if (isNumber(listing.n_amenities)) row.n_amenities = listing.n_amenities;
        else warnings.push("total number of amenities not given; a typical value was used");
      } else {
        warnings.push("no 'amenities' list given; amenity effects use typical values");
      }

      // Same rule as Python: only features never missing in training get a median; the rest stay missing.
      for (const f of F) if (!CATEGORICAL.includes(f) && Number.isNaN(row[f]) && f in MODEL.medians) row[f] = MODEL.medians[f];
      if (Number.isNaN(row.review_rating) && Object.keys(reviews).length === 0)
        warnings.push("no review scores given; treated as a listing with no reviews yet");

      if (!trainNb.has(listing.neighbourhood))
        warnings.push(`unknown neighbourhood '${listing.neighbourhood}'; location is judged by coordinates only`);
      if (!trainPt.has(row.property_type)) warnings.push(`property type '${row.property_type}' was not seen in training`);
      for (const k of ["bedrooms", "accommodates", "bathrooms"]) {
        const hi = MODEL.p99[k];
        if (row[k] > hi) warnings.push(`${k}=${fmtG(row[k])} is above 99% of training listings (${fmtG(hi)}); ` +
          "large homes are under-predicted, so the flag is unreliable");
      }
      const box = MODEL.boston_box;
      if (has(listing.latitude) && has(listing.longitude) &&
          !(row.latitude >= box.lat[0] && row.latitude <= box.lat[1] && row.longitude >= box.lon[0] && row.longitude <= box.lon[1]))
        warnings.push("coordinates are outside Boston; the model only covers Boston listings");
      if (listing.room_type === "Hotel room" || listing.room_type === "Shared room")
        warnings.push(`few '${listing.room_type}' listings in training; expect large errors`);
      else if (String(row.property_type).toLowerCase().includes("hotel"))
        warnings.push(`property type '${row.property_type}' is a hotel; the model under-prices hotels, expect large errors`);
      return row;
    }

    // ---- LightGBM tree evaluation (same rules as LightGBM's C++ predictor)
    function vectorize(row) {
      return F.map(f => {
        if (!CATEGORICAL.includes(f)) return row[f];
        const code = MODEL.categories[f].indexOf(String(row[f]));
        return code < 0 ? NaN : code;
      });
    }
    function evalTree(nodes, x) {
      let i = 0;
      for (;;) {
        const n = nodes[i];
        if (typeof n === "number") return n;
        const [feat, thr, defaultLeft, missing, left, right] = n;
        let v = x[feat], goLeft;
        if (Array.isArray(thr)) {                      // categorical split
          if (Number.isNaN(v)) { if (missing === "NaN") { i = right; continue; } v = 0; }
          const c = Math.trunc(v);
          goLeft = c >= 0 && thr.includes(c);
        } else {                                       // numerical split
          if (Number.isNaN(v) && missing !== "NaN") v = 0;
          if ((missing === "Zero" && Math.abs(v) <= 1e-35) || (missing === "NaN" && Number.isNaN(v))) goLeft = !!defaultLeft;
          else goLeft = v <= thr;
        }
        i = goLeft ? left : right;
      }
    }
    function predictLog(row) {
      const x = vectorize(row);
      let s = 0;
      for (const t of MODEL.trees) s += evalTree(t, x);
      return s;
    }

    function flagListing(listing) {
      const errors = validate(listing);
      if (errors.length) throw new InvalidListing(errors.join("; "));
      const warnings = [];
      const row = toFeatures(listing, warnings);
      const fair = Math.exp(predictLog(row));
      const score = Math.log(listing.price) - Math.log(fair);
      const unreliable = warnings.some(w => w.includes("unreliable") || w.includes("outside Boston") || w.includes("large errors"));
      return {
        price: listing.price,
        fair_price: Math.round(fair * 100) / 100,
        pct_above_fair: Math.round((Math.exp(score) - 1) * 1000) / 10,
        flag_threshold_pct: Math.round((Math.exp(MODEL.threshold_log) - 1) * 1000) / 10,
        flagged: score > MODEL.threshold_log,
        confidence: unreliable ? "low" : "normal",
        warnings,
      };
    }

    // ---- link lookup
    function extractId(text) {
      const s = String(text || "").trim();
      const m = s.match(/airbnb\.[a-z.]+\/rooms\/(?:plus\/)?(\d+)/i) || s.match(/^(\d{4,25})$/);
      return m ? m[1] : null;   // kept as a string: IDs exceed JS's safe-integer range
    }
    function lookup(id) {
      if (!LOOKUP || !LOOKUP.listings[id]) return null;
      const rec = Object.fromEntries(LOOKUP.schema.map((k, i) => [k, LOOKUP.listings[id][i]]));
      const listing = {};
      for (const k of ["price", "neighbourhood", "room_type", "property_type", "accommodates", "bedrooms",
                       "bathrooms_text", "latitude", "longitude", "beds", "minimum_nights", "host_listings_count",
                       "host_years", "quote_month", "quote_nights", "instant_bookable", "host_is_superhost"])
        if (has(rec[k])) listing[k] = rec[k];
      listing.amenity_flags = Object.fromEntries(LOOKUP.amenity_names.map((n, j) => [n, (rec.amenity_mask >> j) & 1]));
      listing.n_amenities = rec.n_amenities;
      listing.review_scores = {};
      LOOKUP.review_names.forEach((k, j) => { if (has(rec.reviews[j])) listing.review_scores[k] = rec.reviews[j]; });
      return { listing, name: rec.name, quote_checkin: rec.quote_checkin };
    }

    return { validate, flagListing, extractId, lookup, parseBathrooms, InvalidListing };
  }

  root.PriceTool = { create, InvalidListing, ROOM_TYPES };
})(typeof window !== "undefined" ? window : globalThis);
