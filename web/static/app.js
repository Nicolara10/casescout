/* CaseScout front end (ARCHITECTURE §13).
 *
 * Vanilla JS, no build step, no third-party code. Everything from the server (passages, cites,
 * court names, notices, ...) is UNTRUSTED TEXT: the DOM is built with createElement and
 * textContent only. There is no HTML-string sink anywhere in this file (a Python test greps for
 * them). The only URLs written to the page are built from a numeric id against a fixed origin, or
 * parsed and checked against a host allowlist (see safeCaseUrl / safeStatuteUrl).
 */
"use strict";

(function () {
  var REQUEST_TIMEOUT_MS = 150000; // the server's own run budget is ~120 s
  var CASE_ORIGIN = "https://www.courtlistener.com";
  // Exact hostnames only (looked up as own keys): never a suffix, prefix or pattern match.
  var STATUTE_HOSTS = { "www.govinfo.gov": true, "govinfo.gov": true };

  // Display text for the server's enum codes. The wording mirrors casescout.domain.templates
  // (a Python test fails if the two drift). Unknown codes fall back to a humanized code.
  var COURT_NAMES = {
    scotus: "Supreme Court of the United States",
    ca11: "Court of Appeals for the Eleventh Circuit",
    ca5: "Court of Appeals for the Fifth Circuit",
    flnd: "District Court, N.D. Florida",
    flmd: "District Court, M.D. Florida",
    flsd: "District Court, S.D. Florida",
    fla: "Supreme Court of Florida",
    fladistctapp: "Florida District Courts of Appeal"
  };
  var STATUS_LABELS = {
    BINDING: "Binding",
    PRESUMPTIVELY_FOLLOWED: "Presumptively followed",
    PERSUASIVE: "Persuasive only",
    UNDETERMINED: "Binding effect undetermined"
  };
  var STATUS_CLASSES = {
    BINDING: "badge-binding",
    PRESUMPTIVELY_FOLLOWED: "badge-presumptive",
    PERSUASIVE: "badge-persuasive",
    UNDETERMINED: "badge-undetermined"
  };
  var STATUS_TEXT = {
    BINDING: "Binding authority in your forum.",
    PRESUMPTIVELY_FOLLOWED: "Presumptively followed in your forum.",
    PERSUASIVE: "Persuasive authority only in your forum.",
    UNDETERMINED: "Binding effect in your forum could not be determined."
  };
  var BASIS_TEXT = {
    SAME_SYSTEM_SUPREME_COURT: "Basis: decision of the highest court of the forum's own system.",
    OWN_DISTRICT_DCA: "Basis: decision of the forum's own district court of appeal.",
    OTHER_OR_UNKNOWN_DISTRICT_DCA: "Basis: decision of another or unidentified district court of appeal.",
    SISTER_DCA: "Basis: decision of a sister district court of appeal.",
    SCOTUS_FEDERAL_QUESTION: "Basis: U.S. Supreme Court decision on a federal question.",
    CIRCUIT_PRIOR_PANEL: "Basis: published decision of the controlling federal circuit.",
    ERIE_STATE_AUTHORITY: "Basis: state authority applied by a federal court on state law.",
    NOT_BINDING_COURT: "Basis: this court's decisions do not bind your forum.",
    NON_PRECEDENTIAL: "Basis: non-precedential decision.",
    INSUFFICIENT_INPUT: "Basis: forum, district, or law type not sufficiently identified.",
    FORUM_NOT_CONFIRMED: "Basis: your court was not selected, so binding effect was not determined.",
    PLURALITY_OPINION: "Basis: the excerpt is from a plurality opinion, so binding effect was not determined."
  };
  var CONDITION_TEXT = {
    SUBJECT_TO_SCOTUS: "Subject to controlling U.S. Supreme Court authority.",
    INTER_DISTRICT_CONFLICT_UNCHECKED: "Binds absent an inter-district conflict; conflicts were not checked.",
    ABSENT_INTERVENING_STATE_AUTHORITY: "Binding absent intervening Florida authority.",
    ABSENT_CONTRARY_STATE_HIGH_COURT_INDICATION: "Followed unless there is persuasive indication the Florida Supreme Court would decide otherwise."
  };
  var GOOD_LAW_LABELS = {
    NO_NEGATIVE_SIGNAL_FOUND: "No negative signal found",
    POSSIBLE_NEGATIVE_TREATMENT: "Possible negative treatment: verify",
    UNKNOWN: "Treatment not checked"
  };
  var GOOD_LAW_CLASSES = {
    NO_NEGATIVE_SIGNAL_FOUND: "chip-clear",
    POSSIBLE_NEGATIVE_TREATMENT: "chip-caution",
    UNKNOWN: "chip-unknown"
  };
  // Step 18d (audit H3): the card has TWO separate parts. The VERIFIED EXCERPT is provable: its text
  // appears word for word in the court's opinion. The MODEL ASSESSMENT (which side the excerpt
  // favors, how relevant it is) is the model's opinion and is always labelled so. The wording of
  // every table below mirrors casescout.domain.templates; a Python test fails if they drift.
  var STANCE_TEXT = {
    SUPPORTS_USER: "Model assessment (not verified): this excerpt appears to favor your position. Read it in context.",
    SUPPORTS_OPPONENT: "Model assessment (not verified): this excerpt appears to favor the opposing position. Read it in context.",
    NEUTRAL: "Model assessment (not verified): this excerpt is relevant but does not clearly favor either side. Read it in context."
  };
  var EXCERPT_TEXT = {
    VERIFIED: "Verified excerpt: this text appears word for word in the court's opinion. Whether it states the court's holding was not verified.",
    PLURALITY: "This excerpt is from a plurality opinion, which is not a majority opinion of the court.",
    NESTED: "Case names and citations in this text are the court's own and were not independently checked; a citation marked as found in the local corpus was matched by its reporter citation only."
  };
  var FRAMING_TEXT = {
    PARTY_ARGUMENT: "This excerpt may describe a party's argument rather than the court's own reasoning; read it in context.",
    REJECTION: "This excerpt is near language suggesting the court may be rejecting a position; read it in context.",
    HYPOTHETICAL: "This excerpt is near hypothetical language, such as assuming a point without deciding it; read it in context.",
    SEPARATE_WRITING_REFERENCE: "This excerpt refers to a separate opinion, such as a dissent or concurrence; read it in context.",
    LOWER_COURT: "This excerpt may describe a lower court's ruling rather than this court's own; read it in context."
  };
  var FRAMING_LABELS = {
    PARTY_ARGUMENT: "May describe a party's argument",
    REJECTION: "Near language the court may reject",
    HYPOTHETICAL: "Near hypothetical language",
    SEPARATE_WRITING_REFERENCE: "Refers to a separate opinion",
    LOWER_COURT: "May describe a lower court's ruling"
  };
  var ROLE_LABELS = {
    COURT: "Opinion of the court",
    PLURALITY: "Plurality opinion"
  };
  var ROLE_CLASSES = {
    COURT: "badge-court",
    PLURALITY: "badge-plurality"
  };
  var NESTED_LABELS = {
    IN_CORPUS: "found in the local corpus",
    NOT_CHECKED: "not independently checked"
  };
  var PART_HEADINGS = {
    EXCERPT: "Verified excerpt",
    ASSESSMENT: "Model assessment (not verified)",
    RELEVANCE: "Relevance (model-assessed): "
  };
  var COLUMN_TITLES = {
    SUPPORT: "May help you (model-assessed)",
    OPPOSE: "Opposing side may cite (model-assessed)"
  };
  var EMPTY_TEXT = {
    SUPPORT: "No cases that may help you were found.",
    OPPOSE: "No cases the opposing side may cite were found."
  };

  var GOOD_LAW_TEXT = {
    NO_NEGATIVE_SIGNAL_FOUND: "No negative treatment signal was found by the heuristic check.",
    UNKNOWN: "Negative treatment was not checked or could not be resolved.",
    POSSIBLE_NEGATIVE_TREATMENT: "Possible negative treatment was detected; verify before relying on it."
  };

  // Friendly messages keyed by the server's fixed problem code, then by HTTP status.
  var PROBLEM_MESSAGES = {
    invalid_request: "The request was not accepted. Describe the situation (at most 4000 characters), keep the side under 200 characters, and choose your court only from the list.",
    body_too_large: "The request was too large. Please shorten the description.",
    too_many_requests: "The service is busy with other searches. Please try again in a moment.",
    budget_exhausted: "A research quota is used up for now. Please try again later.",
    source_error: "A legal source could not be reached. Please try again.",
    source_not_found: "A legal source had no such record. Please try again.",
    llm_error: "The analysis service failed. Please try again.",
    llm_output_invalid: "The analysis service returned something unusable. Please try again."
  };
  var STATUS_MESSAGES = {
    400: "The request was not accepted.",
    413: "The request was too large. Please shorten the description.",
    422: "The request was not accepted. Describe the situation (at most 4000 characters), keep the side under 200 characters, and choose your court only from the list.",
    429: "The service is busy with other searches. Please try again in a moment.",
    // Not assumed to be a budget problem: the budget wording needs the problem code (above).
    503: "The service is temporarily unavailable. Please try again later."
  };

  // ---- small DOM helpers (textContent only) ---------------------------------------------

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function has(map, key) {
    return typeof key === "string" && Object.prototype.hasOwnProperty.call(map, key);
  }

  function humanize(code) {
    return typeof code === "string" ? code.replace(/_/g, " ").toLowerCase() : "unknown";
  }

  function asArray(value) {
    return Array.isArray(value) ? value : [];
  }

  function isObject(value) {
    return value !== null && typeof value === "object" && !Array.isArray(value);
  }

  // ---- link safety ----------------------------------------------------------------------

  // A CourtListener URL is built from the numeric cluster id against a fixed origin. The
  // server's own `url` field is deliberately ignored.
  function safeCaseUrl(clusterId) {
    if (typeof clusterId !== "number" || !Number.isSafeInteger(clusterId) || clusterId <= 0) {
      return null;
    }
    return CASE_ORIGIN + "/opinion/" + String(clusterId) + "/";
  }

  // A statute link is shown only if it parses as plain https on an allowlisted host.
  function safeStatuteUrl(raw) {
    if (typeof raw !== "string" || raw.length > 2048) {
      return null;
    }
    var parsed;
    try {
      parsed = new URL(raw);
    } catch (err) {
      return null;
    }
    if (parsed.protocol !== "https:" || parsed.username || parsed.password || parsed.port) {
      return null;
    }
    if (!has(STATUTE_HOSTS, parsed.hostname)) {
      return null;
    }
    return parsed.href;
  }

  function externalLink(href, label) {
    var a = el("a", "cl-link", label);
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }

  // ---- rendering ------------------------------------------------------------------------

  function formatCitation(c) {
    if (!isObject(c)) {
      return "";
    }
    return [c.volume, c.reporter, c.page].filter(function (p) {
      return typeof p === "string" && p;
    }).join(" ");
  }

  function courtLabel(caseData) {
    var id = caseData.court_id;
    var name = has(COURT_NAMES, id) ? COURT_NAMES[id] : String(id || "Unknown court");
    if (id === "fladistctapp" && typeof caseData.fl_district === "number") {
      name += ", District " + String(caseData.fl_district);
    }
    return name;
  }

  function caseHeader(caseData) {
    var frag = document.createDocumentFragment();
    frag.appendChild(el("h3", "case-name", caseData.case_name || "Unnamed case"));
    var cites = asArray(caseData.citations).map(formatCitation).filter(Boolean);
    frag.appendChild(el("p", "cite", cites.length ? cites.join("; ") : "No reporter citation"));
    var line = courtLabel(caseData);
    if (typeof caseData.date_filed === "string" && caseData.date_filed) {
      line += " · filed " + caseData.date_filed;
    }
    if (typeof caseData.precedential_status === "string" && caseData.precedential_status) {
      line += " · " + caseData.precedential_status;
    }
    frag.appendChild(el("p", "court", line));
    return frag;
  }

  function caseLink(caseData, label) {
    var href = safeCaseUrl(caseData.cluster_id);
    if (!href) {
      return null;
    }
    return externalLink(href, label || "View on CourtListener");
  }

  function bindingBlock(binding, role) {
    var box = el("div", "binding");
    if (!isObject(binding)) {
      return box;
    }
    var badges = el("div", "badges");
    var status = binding.status;
    var badgeClass = has(STATUS_CLASSES, status) ? STATUS_CLASSES[status] : "badge-undetermined";
    var badge = el("span", "badge " + badgeClass, has(STATUS_LABELS, status) ? STATUS_LABELS[status] : humanize(status));
    badge.title = has(STATUS_TEXT, status) ? STATUS_TEXT[status] : "";
    badges.appendChild(badge);
    box.appendChild(badges);

    if (has(BASIS_TEXT, binding.basis)) {
      box.appendChild(el("p", "explanation", BASIS_TEXT[binding.basis]));
    }
    // A plurality is never described as binding: the server already strips its conditions; the page
    // also declines to show any for a role other than the opinion of the court.
    var conditions = role === "COURT" || role === undefined ? asArray(binding.conditions) : [];
    if (conditions.length) {
      var list = el("ul", "conditions");
      conditions.forEach(function (code) {
        list.appendChild(el("li", "", has(CONDITION_TEXT, code) ? CONDITION_TEXT[code] : humanize(code)));
      });
      box.appendChild(list);
    }
    return box;
  }

  function goodLawChip(goodLaw) {
    var status = isObject(goodLaw) ? goodLaw.status : "UNKNOWN";
    var chip = el(
      "span",
      "chip " + (has(GOOD_LAW_CLASSES, status) ? GOOD_LAW_CLASSES[status] : "chip-unknown"),
      has(GOOD_LAW_LABELS, status) ? GOOD_LAW_LABELS[status] : "Treatment not checked"
    );
    if (has(GOOD_LAW_TEXT, status)) {
      chip.title = GOOD_LAW_TEXT[status];
    }
    return chip;
  }

  // ---- the two parts of a card -------------------------------------------------------------

  // The nested authorities of ONE displayed text (the excerpt, or its greyed context), as validated
  // [start, end) ranges. The server counts CODE POINTS (Python string indices), so the text is split
  // with Array.from (code points), never sliced in UTF-16 units: a character outside the Basic
  // Multilingual Plane (an emoji, say) before a citation cannot shift a link or marker onto other
  // text. Anything out of range, overlapping or of an unknown part is skipped, never guessed at.
  function nestedRanges(excerpt, part, length) {
    var ranges = [];
    asArray(excerpt.nested).forEach(function (n) {
      if (!isObject(n) || !Number.isSafeInteger(n.start) || !Number.isSafeInteger(n.end)) {
        return;
      }
      if ((n.part === undefined ? "EXCERPT" : n.part) !== part) {
        return;
      }
      if (n.start < 0 || n.end <= n.start || n.end > length) {
        return;
      }
      ranges.push(n);
    });
    ranges.sort(function (a, b) {
      return a.start - b.start;
    });
    var kept = [];
    var cursor = 0;
    ranges.forEach(function (n) {
      if (n.start >= cursor) {
        kept.push(n);
        cursor = n.end;
      }
    });
    return kept;
  }

  // One nested mention: a found citation links (by its numeric cluster id only, and the link text is
  // the reporter citation, never a case name); anything else is underlined AND tagged in words as
  // not independently checked. Never shown as verified authority.
  function nestedMention(n, mention) {
    if (n.status === "IN_CORPUS") {
      var link = caseLink({ cluster_id: n.cluster_id }, mention);
      if (link) {
        link.className += " nested nested-found";
        link.title = NESTED_LABELS.IN_CORPUS;
        return [link];
      }
    }
    var mark = el("span", "nested nested-unchecked", mention);
    mark.title = NESTED_LABELS.NOT_CHECKED;
    return [mark, el("span", "nested-tag", " [" + NESTED_LABELS.NOT_CHECKED + "]")];
  }

  // Fill ``node`` with ``text``, marking the nested mentions of ``part``.
  function fillText(node, text, excerpt, part) {
    var chars = Array.from(text);
    var cursor = 0;
    function plain(from, to) {
      if (to > from) {
        node.appendChild(el("span", "", chars.slice(from, to).join("")));
      }
    }
    nestedRanges(excerpt, part, chars.length).forEach(function (n) {
      plain(cursor, n.start);
      nestedMention(n, chars.slice(n.start, n.end).join("")).forEach(function (child) {
        node.appendChild(child);
      });
      cursor = n.end;
    });
    plain(cursor, chars.length);
  }

  function excerptText(excerpt) {
    var span = isObject(excerpt.span) ? excerpt.span : {};
    var text = typeof span.text === "string" ? span.text : "";
    var quote = el("blockquote", "passage");
    if (isObject(excerpt.context_before) && typeof excerpt.context_before.text === "string") {
      var before = el("span", "ctx ctx-before");
      fillText(before, excerpt.context_before.text, excerpt, "BEFORE");
      quote.appendChild(before);
    }
    var body = el("span", "excerpt-text");
    if (!text) {
      body.appendChild(el("span", "", "(no excerpt)"));
    } else {
      fillText(body, text, excerpt, "EXCERPT");
    }
    quote.appendChild(body);
    if (isObject(excerpt.context_after) && typeof excerpt.context_after.text === "string") {
      var after = el("span", "ctx ctx-after");
      fillText(after, excerpt.context_after.text, excerpt, "AFTER");
      quote.appendChild(after);
    }
    return quote;
  }

  // PART A: provable. The exact court-authored text, the writing role, framing flags, nested cites.
  function excerptPart(excerpt) {
    var part = el("div", "part part-excerpt");
    part.appendChild(el("h4", "part-title", PART_HEADINGS.EXCERPT));
    if (!isObject(excerpt)) {
      part.appendChild(el("p", "empty", "(no excerpt)"));
      return part;
    }
    var role = excerpt.role;
    var flags = el("div", "badges");
    var roleBadge = el(
      "span",
      "badge " + (has(ROLE_CLASSES, role) ? ROLE_CLASSES[role] : "badge-plurality"),
      has(ROLE_LABELS, role) ? ROLE_LABELS[role] : humanize(role)
    );
    if (role === "PLURALITY") {
      roleBadge.title = EXCERPT_TEXT.PLURALITY;
    }
    flags.appendChild(roleBadge);
    var cues = asArray(excerpt.framing).filter(function (cue) {
      return has(FRAMING_LABELS, cue);
    });
    cues.forEach(function (cue) {
      var chip = el("span", "chip chip-framing", FRAMING_LABELS[cue]);
      chip.title = FRAMING_TEXT[cue];
      flags.appendChild(chip);
    });
    part.appendChild(flags);

    part.appendChild(excerptText(excerpt));
    part.appendChild(el("p", "explanation", EXCERPT_TEXT.VERIFIED));
    if (role === "PLURALITY") {
      part.appendChild(el("p", "explanation plurality-note", EXCERPT_TEXT.PLURALITY));
    }
    cues.forEach(function (cue) {
      part.appendChild(el("p", "explanation framing-note", FRAMING_TEXT[cue]));
    });
    // The blanket caveat shows whenever ANY name or citation is marked (excerpt or context), so
    // nothing the parser found, or missed past its cap, reads as checked.
    if (asArray(excerpt.nested).some(isObject)) {
      part.appendChild(el("p", "explanation nested-note", EXCERPT_TEXT.NESTED));
    }
    return part;
  }

  // PART B: NOT provable. The model's opinion of which side the excerpt favors, always labelled.
  function assessmentPart(assessment) {
    var part = el("div", "part part-assessment");
    part.appendChild(el("h4", "part-title", PART_HEADINGS.ASSESSMENT));
    if (!isObject(assessment)) {
      return part;
    }
    var stance = assessment.stance;
    part.appendChild(
      el("p", "assessment-note", has(STANCE_TEXT, stance) ? STANCE_TEXT[stance] : humanize(stance))
    );
    if (typeof assessment.relevance === "number" && isFinite(assessment.relevance)) {
      var pct = Math.max(0, Math.min(100, Math.round(assessment.relevance * 100)));
      part.appendChild(el("p", "explanation", PART_HEADINGS.RELEVANCE + String(pct) + "%"));
    }
    return part;
  }

  function rankedCard(item) {
    var card = el("article", "card");
    var caseData = isObject(item.case) ? item.case : {};
    card.appendChild(caseHeader(caseData));

    card.appendChild(excerptPart(item.excerpt));
    card.appendChild(assessmentPart(item.assessment));

    card.appendChild(
      bindingBlock(item.binding, isObject(item.excerpt) ? item.excerpt.role : undefined)
    );

    var chips = el("div", "badges");
    chips.appendChild(goodLawChip(item.good_law));
    card.appendChild(chips);
    if (isObject(item.good_law) && typeof item.good_law.caution === "string" && item.good_law.caution) {
      card.appendChild(el("p", "caution-note", item.good_law.caution));
    }
    var link = caseLink(caseData);
    if (link) {
      card.appendChild(link);
    }
    return card;
  }

  function column(modifier, title, items, emptyText) {
    var col = el("section", "column " + modifier);
    col.appendChild(el("h2", "", title));
    if (!items.length) {
      col.appendChild(el("p", "empty", emptyText));
    }
    items.forEach(function (item) {
      if (isObject(item)) {
        col.appendChild(rankedCard(item));
      }
    });
    return col;
  }

  function issueBlock(issue) {
    var box = el("section", "panel issue");
    box.appendChild(el("h2", "section-title", "What CaseScout understood"));
    if (!isObject(issue)) {
      return box;
    }
    var dl = el("dl");
    function row(label, value) {
      dl.appendChild(el("dt", "", label));
      dl.appendChild(el("dd", "", value));
    }
    row("Law type", humanize(issue.law_type));
    if (isObject(issue.forum)) {
      var forum = humanize(issue.forum.system) + ", " + humanize(issue.forum.level);
      if (typeof issue.forum.fl_district === "number") {
        forum += ", district " + String(issue.forum.fl_district);
      }
      if (typeof issue.forum.federal_district === "string") {
        forum += ", " + issue.forum.federal_district.toUpperCase();
      }
      if (typeof issue.forum.federal_circuit === "string") {
        forum += ", " + issue.forum.federal_circuit.toUpperCase();
      }
      // Provenance (Step 18b): only a court the user selected counts as confirmed.
      forum += issue.forum_provenance === "USER_SELECTED" ? " (you selected)" : " (not confirmed)";
      row("Forum", forum);
    }
    row("Your side", humanize(issue.user_side));
    var terms = asArray(issue.area_terms).map(humanize);
    row("Issues", terms.length ? terms.join(", ") : "none identified");
    row("Your description", issue.user_input_echo || "");
    box.appendChild(dl);
    return box;
  }

  // Statute currency (Step 18a): the edition and the date it is current through, from the server's
  // typed fields. Only a plain integer year and a YYYY-MM-DD date are shown; anything else, or an
  // absent value, is reported as unknown rather than implied to be current.
  function currencyLine(statute) {
    var edition =
      typeof statute.edition_year === "number" && isFinite(statute.edition_year)
        ? "Edition " + String(Math.floor(statute.edition_year))
        : "Edition unknown";
    var through =
      typeof statute.current_through === "string" &&
      /^\d{4}-\d{2}-\d{2}$/.test(statute.current_through)
        ? statute.current_through
        : "";
    return through
      ? edition + "; current through " + through + "."
      : edition + "; currency unknown. Confirm the current text.";
  }

  function statuteBlock(statute) {
    var box = el("article", "statute");
    if (!isObject(statute)) {
      return box;
    }
    if (statute.kind === "federal") {
      box.appendChild(el("h3", "", String(statute.title) + " U.S.C. § " + String(statute.section)));
      if (statute.heading) {
        box.appendChild(el("p", "", statute.heading));
      }
      box.appendChild(el("p", "statute-currency", currencyLine(statute)));
      if (statute.text) {
        var details = el("details");
        details.appendChild(el("summary", "", "Show text"));
        details.appendChild(el("p", "statute-text", statute.text));
        box.appendChild(details);
      }
      var href = safeStatuteUrl(statute.source_url);
      if (href) {
        box.appendChild(externalLink(href, "View source"));
      }
    } else {
      box.appendChild(el("h3", "", statute.citation_text || "Cited statute"));
      box.appendChild(el("p", "empty", "Cited in an opinion; the statute text was not retrieved."));
    }
    return box;
  }

  function otherCandidates(items) {
    var box = el("section", "other");
    box.appendChild(el("h2", "section-title", "Other candidates (not analyzed)"));
    items.forEach(function (caseData) {
      if (!isObject(caseData)) {
        return;
      }
      var card = el("article", "card");
      card.appendChild(caseHeader(caseData));
      var link = caseLink(caseData);
      if (link) {
        card.appendChild(link);
      }
      box.appendChild(card);
    });
    return box;
  }

  function number(value) {
    return typeof value === "number" && isFinite(value) ? value : 0;
  }

  function smallPrint(data) {
    var usage = isObject(data.usage) ? data.usage : {};
    var ver = isObject(data.verification) ? data.verification : {};
    var parts = [];
    parts.push("Corpus as of: " + (typeof data.corpus_as_of === "string" ? data.corpus_as_of : "unknown") + ".");
    parts.push(
      "Verification: " + number(ver.citations_verified) + " of " + number(ver.citations_checked) +
      " citations verified, " + number(ver.quotes_verified) + " excerpts matched the court's text (not a finding that the court adopted them), " +
      number(ver.items_dropped) + " items dropped."
    );
    parts.push(
      "Usage: " + number(usage.llm_calls) + " model calls, " + number(usage.remote_requests) +
      " remote requests, " + number(usage.elapsed_seconds).toFixed(1) + " s."
    );
    if (typeof data.request_id === "string") {
      parts.push("Request " + data.request_id + ".");
    }
    return el("p", "smallprint", parts.join(" "));
  }

  function renderResults(data) {
    var root = document.getElementById("results");
    clear(root);
    if (!isObject(data)) {
      throw new Error("bad response");
    }
    var supporting = asArray(data.supporting);
    var opposing = asArray(data.opposing);
    var notices = asArray(data.notices);

    root.appendChild(issueBlock(data.issue));

    var cols = el("div", "columns");
    cols.appendChild(column("column-support", COLUMN_TITLES.SUPPORT, supporting, EMPTY_TEXT.SUPPORT));
    cols.appendChild(column("column-oppose", COLUMN_TITLES.OPPOSE, opposing, EMPTY_TEXT.OPPOSE));
    root.appendChild(cols);

    var unclassified = asArray(data.unclassified_candidates);
    if (unclassified.length) {
      root.appendChild(otherCandidates(unclassified));
    }

    var statutes = asArray(data.statutes);
    var statutesBox = el("section", "statutes");
    statutesBox.appendChild(el("h2", "section-title", "Statutes"));
    if (!statutes.length) {
      statutesBox.appendChild(el("p", "empty", "No statutes were identified."));
    }
    statutes.forEach(function (s) {
      statutesBox.appendChild(statuteBlock(s));
    });
    root.appendChild(statutesBox);

    var noticeBox = el("section", "notices");
    noticeBox.appendChild(el("h2", "section-title", "Notices"));
    if (!notices.length) {
      noticeBox.appendChild(el("p", "empty", "No notices."));
    }
    notices.forEach(function (n) {
      noticeBox.appendChild(el("p", "notice", typeof n === "string" ? n : ""));
    });
    root.appendChild(noticeBox);

    root.appendChild(smallPrint(data));
    root.hidden = false;
  }

  // ---- status / errors ------------------------------------------------------------------

  function showStatus(message, isError) {
    var box = document.getElementById("status");
    box.textContent = message;
    box.className = isError ? "banner banner-error" : "banner";
    box.hidden = !message;
  }

  function problemMessage(status, problem) {
    if (isObject(problem) && has(PROBLEM_MESSAGES, problem.code)) {
      return PROBLEM_MESSAGES[problem.code];
    }
    if (has(STATUS_MESSAGES, String(status))) {
      return STATUS_MESSAGES[String(status)];
    }
    if (status >= 500) {
      return "Something went wrong on the server. Please try again.";
    }
    return "The request could not be completed.";
  }

  // ---- submit ---------------------------------------------------------------------------

  function setBusy(busy) {
    var button = document.getElementById("submit");
    button.disabled = busy;
    button.textContent = busy ? "Researching…" : "Research";
  }

  function onSubmit(event) {
    event.preventDefault();
    var situation = document.getElementById("situation").value;
    var side = document.getElementById("side").value;
    // Optional: "" (Not specified) is sent as null. The server accepts only its fixed list of
    // courts and rejects anything else with a 422.
    var forum = document.getElementById("forum").value || null;
    if (!situation.trim()) {
      showStatus("Please describe the situation first.", true);
      return;
    }
    if (document.getElementById("submit").disabled) {
      return;
    }

    setBusy(true);
    showStatus("Researching… (this can take up to ~2 minutes)", false);
    var previous = document.getElementById("results");
    clear(previous); // no stale results behind the in-flight state or an error
    previous.hidden = true;

    var controller = new AbortController();
    var timer = setTimeout(function () {
      controller.abort();
    }, REQUEST_TIMEOUT_MS);

    fetch("/research", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ situation: situation, side: side, forum: forum }),
      credentials: "same-origin",
      cache: "no-store",
      signal: controller.signal
    })
      .then(function (response) {
        return response.text().then(function (text) {
          var body = null;
          try {
            body = JSON.parse(text);
          } catch (err) {
            body = null;
          }
          return { ok: response.ok, status: response.status, body: body };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          showStatus(problemMessage(result.status, result.body), true);
          return;
        }
        try {
          renderResults(result.body);
        } catch (err) {
          showStatus("The results could not be displayed. Please try again.", true);
          return;
        }
        showStatus("", false);
      })
      .catch(function (err) {
        var timedOut = err && err.name === "AbortError";
        showStatus(
          timedOut
            ? "The search took too long and was stopped. Please try again."
            : "Could not reach the server. Please try again.",
          true
        );
      })
      .then(function () {
        clearTimeout(timer);
        setBusy(false);
      });
  }

  function onInput() {
    var area = document.getElementById("situation");
    document.getElementById("situation-count").textContent = String(area.value.length);
  }

  document.getElementById("research-form").addEventListener("submit", onSubmit);
  document.getElementById("situation").addEventListener("input", onInput);
  onInput();
  // The page ships with the button disabled and the controls UNNAMED (no name attributes) inside a
  // method="post" form, so if this script never runs, a native submit can neither fire nor put the
  // description in a URL (history, access logs). Submission is enabled only once the handler is
  // attached.
  document.getElementById("submit").disabled = false;
})();
