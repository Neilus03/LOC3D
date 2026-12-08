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

  function render() {
    showCondition();
    showMetric();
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
  for (const select of controls.querySelectorAll("select")) {
    // The result URL restores these controls together with the matching score panel.
    select.setAttribute("autocomplete", "off");
    select.addEventListener("change", render);
  }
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
  const play = document.createElement("button");
  play.type = "button";
  play.textContent = "Play walkthrough";
  let step = 0, timer;
  function show(index) {
    step = index;
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(i === step)));
    for (const panel of panels) panel.hidden = panel.dataset.view !== buttons[step].dataset.proposal;
  }
  function stop() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = "Play walkthrough";
  }
  buttons.forEach((button, i) => button.addEventListener("click", () => { stop(); show(i); }));
  play.addEventListener("click", () => {
    if (timer !== undefined) { stop(); return; }
    show(0);
    play.textContent = "Pause walkthrough";
    timer = setInterval(() => {
      if (step === buttons.length - 1) stop();
      else show(step + 1);
    }, 3800);
  });
  group.append(play);
  group.hidden = false;
}
