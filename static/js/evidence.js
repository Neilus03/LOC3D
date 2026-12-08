"use strict";

// Reuse the reported values in the static page for each protocol and click budget.
const resultUnits = [];
for (const unit of document.querySelectorAll("[data-evidence]")) {
  const controls = unit.querySelector(".ev-controls");
  const resultId = unit.querySelector(".ev-header")?.id;
  if (!controls || !resultId) continue;
  const selects = [...controls.querySelectorAll("select:not([data-click-budget])")];
  const clickBudget = controls.querySelector("[data-click-budget]");
  const panels = [...unit.querySelectorAll(":scope > .ev-panel")];
  const defaults = {case: selects.map(select => select.value), clicks: clickBudget?.value};

  function showCondition() {
    const selection = selects.map(select => select.value).join(" ");
    for (const panel of panels) panel.hidden = panel.dataset.case !== selection;
  }
  function showMetric() {
    if (clickBudget) {
      for (const score of unit.querySelectorAll("[data-clicks]")) {
        score.hidden = score.dataset.clicks !== clickBudget.value;
      }
      for (const label of unit.querySelectorAll("[data-click-metric]")) {
        label.textContent = `IoU@${clickBudget.value}`;
      }
    }
  }

  const share = document.createElement("button");
  share.type = "button";
  share.className = "ev-share";
  share.textContent = "Copy result link";
  const feedback = document.createElement("span");
  feedback.className = "ev-share-status";
  feedback.setAttribute("role", "status");
  const field = document.createElement("input");
  field.className = "ev-share-field";
  field.type = "text";
  field.readOnly = true;
  field.hidden = true;
  field.setAttribute("aria-label", "Link to this quantitative result");
  controls.append(share, feedback, field);

  function clearShare() {
    feedback.textContent = "";
    field.hidden = true;
  }
  function render() {
    showCondition();
    showMetric();
    clearShare();
  }
  function optionExists(select, value) {
    return [...select.options].some(option => option.value === value);
  }
  function restore(params) {
    selects.forEach((select, i) => { select.value = defaults.case[i]; });
    if (clickBudget) clickBudget.value = defaults.clicks;
    if (params.get("result") === resultId) {
      const condition = params.get("case");
      const values = condition?.split(" ") || [];
      if (panels.some(panel => panel.dataset.case === condition) && values.length === selects.length &&
          values.every((value, i) => optionExists(selects[i], value))) {
        values.forEach((value, i) => { selects[i].value = value; });
      }
      const clicks = params.get("clicks");
      if (clickBudget && optionExists(clickBudget, clicks)) clickBudget.value = clicks;
      const disclosure = unit.closest("details");
      if (disclosure) disclosure.open = true;
    }
    render();
  }
  function resultURL() {
    const url = new URL(location.pathname, location.href);
    url.hash = resultId;
    url.searchParams.set("result", resultId);
    url.searchParams.set("case", selects.map(select => select.value).join(" "));
    if (clickBudget) url.searchParams.set("clicks", clickBudget.value);
    return url;
  }

  for (const select of controls.querySelectorAll("select")) {
    // The result URL restores these controls together with the matching score panel.
    select.setAttribute("autocomplete", "off");
    select.addEventListener("change", render);
  }
  share.addEventListener("click", async () => {
    const href = resultURL().href;
    clearShare();
    try {
      await navigator.clipboard.writeText(href);
      feedback.textContent = "Link copied";
    } catch {
      field.value = href;
      field.hidden = false;
      field.focus();
      field.select();
      feedback.textContent = "Copy the selected link.";
    }
  });

  controls.hidden = false;
  resultUnits.push({restore});
}

function restoreResultState() {
  const params = new URLSearchParams(location.search);
  for (const result of resultUnits) result.restore(params);
}
window.addEventListener("popstate", restoreResultState);
window.addEventListener("pageshow", event => {
  if (event.persisted) restoreResultState();
});
restoreResultState();

for (const diagram of document.querySelectorAll("[data-method]")) {
  const group = diagram.querySelector(".ev-method-choices");
  const buttons = [...group.querySelectorAll("button")];
  const panels = [...diagram.querySelectorAll("[data-view]")];
  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const other of buttons) other.setAttribute("aria-pressed", String(other === button));
      for (const panel of panels) panel.hidden = panel.dataset.view !== button.dataset.proposal;
    });
  }
  group.hidden = false;
}
