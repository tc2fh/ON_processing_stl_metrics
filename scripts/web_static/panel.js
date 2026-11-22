/* Live control panel: renders the flow, oxygen and imaging state pushed over SSE and posts actions. */
(() => {
  "use strict";

  /** Initialize the panel once the document has been parsed.
   * @returns {void}
   */
  function start() {
    const HIDDEN_KEY = "oxygen-panel-hidden";
    const CONNECTION_LOST = "Connection lost, reconnecting...";
    const DETAILS_HINT = "Click a vessel in the viewer to show its details.";
    const panel = document.getElementById("panel");
    const showButton = document.getElementById("show");
    const toggleButton = document.getElementById("toggle");
    const viewer = document.getElementById("viewer");
    const title = document.getElementById("title");
    const colorbars = document.getElementById("colorbars");
    const flowSection = document.getElementById("flow");
    const flowSummary = document.getElementById("flow-summary");
    const flowStatus = document.getElementById("flow-status");
    const flowSolver = document.getElementById("flow-solver");
    const flowViscosity = document.getElementById("flow-viscosity");
    const flowPhase = document.getElementById("flow-phase");
    const flowHematocrit = document.getElementById("flow-hematocrit");
    const flowRun = document.getElementById("flow-run");
    const flowDetails = document.getElementById("flow-details");
    const oxygenSection = document.getElementById("oxygen");
    const oxygenSelect = document.getElementById("oxygen-result");
    const oxygenLoad = document.getElementById("oxygen-load");
    const oxygenStatus = document.getElementById("oxygen-status");
    const oxygenConvergence = document.getElementById("oxygen-convergence");
    const oxygenSummary = document.getElementById("oxygen-summary");
    const oxygenSpacing = document.getElementById("oxygen-spacing");
    const oxygenBand = document.getElementById("oxygen-band");
    const oxygenCapillaries = document.getElementById("oxygen-capillaries");
    const oxygenDevice = document.getElementById("oxygen-device");
    const oxygenRun = document.getElementById("oxygen-run");
    const oxygenRecompute = document.getElementById("oxygen-recompute");
    const oxygenNote = document.getElementById("oxygen-note");
    const imagingSection = document.getElementById("imaging");
    const imagingFiles = document.getElementById("imaging-files");
    const imagingCache = document.getElementById("imaging-cache");

    let state = null;
    let viewerSet = false;
    let disconnected = false;
    let flowLocalError = "";
    let oxygenLocalError = "";
    let lastSolvers = null;
    let lastFlow = null;
    let lastResults = null;
    let lastCurrent = null;
    let lastDevices = null;
    let lastOptions = null;
    let optionsTimer = 0;

    /** Read the saved hidden flag, tolerating unavailable localStorage.
     * @returns {boolean} True when the panel should start hidden.
     */
    function readPanelHidden() {
      try {
        return localStorage.getItem(HIDDEN_KEY) === "1";
      } catch (error) {
        return false;
      }
    }

    /** Save the hidden flag, tolerating unavailable localStorage.
     * @param {boolean} hidden - Whether the panel is hidden.
     * @returns {void}
     */
    function storePanelHidden(hidden) {
      try {
        localStorage.setItem(HIDDEN_KEY, hidden ? "1" : "0");
      } catch (error) {
        // Storage may be unavailable; the toggle still works for this page.
      }
    }

    /** Apply the hidden state to the panel and the narrow show strip.
     * @param {boolean} hidden - Whether the panel is hidden.
     * @returns {void}
     */
    function applyPanelHidden(hidden) {
      panel.hidden = hidden;
      showButton.hidden = !hidden;
      toggleButton.setAttribute("aria-expanded", String(!hidden));
    }

    /** Format a tick value with at most three significant digits and no trailing zeros.
     * @param {number} value - The numeric value to format.
     * @returns {string} The formatted value.
     */
    function formatValue(value) {
      return String(parseFloat(value.toPrecision(3)));
    }

    /** Build one labelled colour bar with its five tick labels.
     * @param {{label: string, low: number, high: number, stops: string[]}} bar - One colour bar state.
     * @returns {HTMLElement} The colour bar block.
     */
    function renderColorbar(bar) {
      const block = document.createElement("div");
      block.className = "colorbar";
      const label = document.createElement("div");
      label.className = "cb-label";
      label.textContent = bar.label;
      const gradient = document.createElement("div");
      gradient.className = "cb-bar";
      gradient.style.background = `linear-gradient(to right, ${bar.stops.join(", ")})`;
      const ticks = document.createElement("div");
      ticks.className = "cb-ticks";
      for (let index = 0; index < 5; index += 1) {
        const tick = document.createElement("span");
        tick.className = "cb-tick";
        if (index === 0) {
          tick.classList.add("cb-tick-first");
        } else if (index === 4) {
          tick.classList.add("cb-tick-last");
        } else {
          tick.classList.add("cb-tick-mid");
        }
        if (index > 0 && index < 4) {
          tick.style.left = `${index * 25}%`;
        }
        const value = bar.low + ((bar.high - bar.low) * index) / 4;
        tick.textContent = formatValue(value);
        ticks.appendChild(tick);
      }
      block.append(label, gradient, ticks);
      return block;
    }

    /** Show a section's error, progress or connection message in its status line.
     * @param {HTMLElement} line - The section's status line.
     * @param {object|null} section - The section's state, or null when hidden.
     * @param {string} localError - The error of the section's last refused action, or "".
     * @returns {void}
     */
    function renderStatus(line, section, localError) {
      let message = "";
      let isError = false;
      if (localError) {
        message = localError;
        isError = true;
      } else if (section && section.error) {
        message = section.error;
        isError = true;
      } else if (section && section.status) {
        message = section.status;
      } else if (disconnected) {
        message = CONNECTION_LOST;
      }
      line.textContent = message;
      line.classList.toggle("error", isError);
      line.hidden = message === "";
    }

    /** Render the blood flow section and hide it when the state has no flow data.
     * @param {object|null} flow - The blood flow section state, or null when hidden.
     * @returns {void}
     */
    function renderFlow(flow) {
      if (!flow) {
        flowSection.hidden = true;
        lastSolvers = null;
        lastFlow = null;
        return;
      }
      flowSection.hidden = false;

      flowSummary.textContent = flow.summary;
      flowSummary.hidden = flow.summary === "";
      flowSummary.classList.toggle("warning", flow.not_converged === true);

      const solvers = JSON.stringify(flow.solvers);
      if (solvers !== lastSolvers) {
        // rebuilt only when the list changes, so an open drop-down survives other updates
        const kept = flowSolver.value;
        flowSolver.replaceChildren();
        for (const name of flow.solvers) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          flowSolver.appendChild(option);
        }
        flowSolver.value = flow.solvers.includes(kept) ? kept : flow.solver;
        lastSolvers = solvers;
      }

      // a control follows the state only when that field changed, so unsent edits survive
      if (lastFlow === null || flow.solver !== lastFlow.solver) {
        flowSolver.value = flow.solver;
      }
      if (lastFlow === null || flow.viscosity !== lastFlow.viscosity) {
        flowViscosity.checked = flow.viscosity;
      }
      if (lastFlow === null || flow.phase_separation !== lastFlow.phase_separation) {
        flowPhase.checked = flow.phase_separation;
      }
      if (lastFlow === null || flow.hematocrit !== lastFlow.hematocrit) {
        flowHematocrit.value = String(flow.hematocrit);
      }
      lastFlow = {
        solver: flow.solver,
        viscosity: flow.viscosity,
        phase_separation: flow.phase_separation,
        hematocrit: flow.hematocrit,
      };

      if (flow.running) {
        flowLocalError = "";
      }
      flowSolver.disabled = flow.running;
      flowViscosity.disabled = flow.running;
      flowPhase.disabled = flow.running;
      flowHematocrit.disabled = flow.running;
      flowRun.disabled = false;
      flowRun.textContent = flow.running ? "Cancel" : "Run";

      if (flow.details === "") {
        flowDetails.textContent = DETAILS_HINT;
        flowDetails.classList.add("hint");
      } else {
        flowDetails.textContent = flow.details;
        flowDetails.classList.remove("hint");
      }

      renderStatus(flowStatus, flow, flowLocalError);
    }

    /** Render the oxygen section and hide it when the state has no oxygen data.
     * @param {object|null} oxygen - The oxygen section state, or null when hidden.
     * @returns {void}
     */
    function renderOxygen(oxygen) {
      if (!oxygen) {
        oxygenSection.hidden = true;
        lastResults = null;
        lastCurrent = null;
        lastDevices = null;
        lastOptions = null;
        return;
      }
      oxygenSection.hidden = false;

      const results = JSON.stringify(oxygen.results);
      if (results !== lastResults) {
        // rebuilt only when the list changes, so an open drop-down survives other updates
        const kept = oxygenSelect.value;
        oxygenSelect.replaceChildren();
        for (const name of oxygen.results) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          oxygenSelect.appendChild(option);
        }
        if (oxygen.results.length === 0) {
          const option = document.createElement("option");
          option.textContent = "No results found";
          option.disabled = true;
          oxygenSelect.appendChild(option);
        }
        oxygenSelect.value = oxygen.results.includes(kept)
          ? kept
          : oxygen.current || oxygen.results[0] || "";
        lastResults = results;
      }
      if (oxygen.current !== lastCurrent && oxygen.current !== null && oxygen.results.includes(oxygen.current)) {
        oxygenSelect.value = oxygen.current;
      }
      lastCurrent = oxygen.current;

      const devices = JSON.stringify(oxygen.devices);
      if (devices !== lastDevices) {
        // rebuilt only when the list changes, so an open drop-down survives other updates
        const kept = oxygenDevice.value;
        oxygenDevice.replaceChildren();
        for (const name of oxygen.devices) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          oxygenDevice.appendChild(option);
        }
        oxygenDevice.value = oxygen.devices.includes(kept) ? kept : oxygen.device;
        lastDevices = devices;
      }

      // a control follows the state only when that field changed, so unsent edits survive
      if (lastOptions === null || oxygen.spacing !== lastOptions.spacing) {
        oxygenSpacing.value = String(oxygen.spacing);
      }
      if (lastOptions === null || oxygen.band !== lastOptions.band) {
        oxygenBand.value = String(oxygen.band);
      }
      if (lastOptions === null || oxygen.capillaries !== lastOptions.capillaries) {
        oxygenCapillaries.checked = oxygen.capillaries;
      }
      if (lastOptions === null || oxygen.device !== lastOptions.device) {
        oxygenDevice.value = oxygen.device;
      }
      lastOptions = {
        spacing: oxygen.spacing,
        band: oxygen.band,
        capillaries: oxygen.capillaries,
        device: oxygen.device,
      };

      if (oxygen.busy || oxygen.running) {
        oxygenLocalError = "";
      }

      oxygenSelect.disabled = oxygen.busy || oxygen.running;
      oxygenLoad.disabled = oxygen.busy || oxygen.running;
      oxygenLoad.textContent = oxygen.busy ? "Loading..." : "Load";

      oxygenSpacing.disabled = oxygen.running;
      oxygenBand.disabled = oxygen.running;
      oxygenCapillaries.disabled = oxygen.running;
      oxygenDevice.disabled = oxygen.running;

      oxygenRecompute.hidden = oxygen.running || !oxygen.saved;
      oxygenRun.textContent = oxygen.running
        ? "Cancel"
        : oxygen.saved ? "Show saved result" : "Run whole tree";
      oxygenRun.disabled = !oxygen.running && oxygen.can_run !== true;
      oxygenRecompute.disabled = oxygen.can_run !== true;

      const note = typeof oxygen.note === "string" ? oxygen.note : "";
      oxygenNote.textContent = note;
      oxygenNote.hidden = note === "";

      oxygenConvergence.textContent = "NOT CONVERGED: do not interpret these values";
      oxygenConvergence.hidden = oxygen.converged !== false;

      oxygenSummary.textContent = oxygen.summary;
      oxygenSummary.hidden = oxygen.summary === "";

      renderStatus(oxygenStatus, oxygen, oxygenLocalError);
    }

    /** Render the whole panel from one server state object.
     * @param {object} next - The complete panel state received over SSE.
     * @returns {void}
     */
    function render(next) {
      state = next;
      if (!viewerSet) {
        viewer.src = next.viewer_url;
        viewerSet = true;
      }
      title.textContent = next.title;

      colorbars.replaceChildren();
      for (const bar of next.colorbars) {
        colorbars.appendChild(renderColorbar(bar));
      }
      colorbars.hidden = next.colorbars.length === 0;

      renderFlow(next.flow);
      renderOxygen(next.oxygen);
      const imaging = next.imaging || null;
      imagingSection.hidden = imaging === null;
      imagingFiles.textContent = imaging ? imaging.files.join("\n") : "";
      imagingCache.textContent = imaging ? imaging.cache : "";
    }

    /** POST a JSON action and return its error text, or an empty string on success.
     * @param {string} url - The relative action URL.
     * @param {object} body - The JSON body to send.
     * @returns {Promise<string>} Resolves with the error message, or "" on success.
     */
    async function postAction(url, body) {
      try {
        const response = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        let payload = null;
        try {
          payload = await response.json();
        } catch (error) {
          payload = null;
        }
        if (!response.ok) {
          return payload && payload.error ? payload.error : `Request failed (HTTP ${response.status})`;
        }
        if (payload && payload.error) {
          return payload.error;
        }
        return "";
      } catch (error) {
        return "Request failed: network error";
      }
    }

    /** Run or cancel blood flow with the current control values.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function runFlow() {
      const flow = state ? state.flow : null;
      if (!flow) {
        return;
      }
      flowLocalError = "";
      let error = "";
      if (flow.running) {
        error = await postAction("api/flow/cancel", {});
      } else {
        const value = Number(flowHematocrit.value);
        error = await postAction("api/flow/run", {
          solver: flowSolver.value,
          viscosity: flowViscosity.checked,
          phase_separation: flowPhase.checked,
          hematocrit: Number.isFinite(value) ? value : flow.hematocrit,
        });
      }
      if (error) {
        flowLocalError = error;
        renderStatus(flowStatus, state && state.flow, flowLocalError);
      }
    }

    /** POST the selected oxygen result name and show any immediate load failure.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function loadSelected() {
      const name = oxygenSelect.value;
      if (!name) {
        return;
      }
      oxygenLocalError = "";
      const error = await postAction("api/oxygen/load", { name });
      if (error) {
        oxygenLocalError = error;
        renderStatus(oxygenStatus, state && state.oxygen, oxygenLocalError);
      }
    }

    /** Read the run options from the controls, falling back to the state for empty number fields.
     * @returns {{spacing: number, band: number, capillaries: boolean, device: string}} The option values.
     */
    function oxygenOptions() {
      const oxygen = state ? state.oxygen : null;
      const spacing = oxygenSpacing.value === "" ? oxygen.spacing : Number(oxygenSpacing.value);
      const band = oxygenBand.value === "" ? oxygen.band : Number(oxygenBand.value);
      return {
        spacing: Number.isFinite(spacing) ? spacing : oxygen.spacing,
        band: Number.isFinite(band) ? band : oxygen.band,
        capillaries: oxygenCapillaries.checked,
        device: oxygenDevice.value || oxygen.device,
      };
    }

    /** POST the current run options so the server updates the saved flag and the note.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function postOptions() {
      const oxygen = state ? state.oxygen : null;
      if (!oxygen) {
        return;
      }
      oxygenLocalError = "";
      const error = await postAction("api/oxygen/options", oxygenOptions());
      if (error) {
        oxygenLocalError = error;
        renderStatus(oxygenStatus, state && state.oxygen, oxygenLocalError);
      }
    }

    /** Send the run options at once, cancelling a pending debounced send.
     * @returns {void}
     */
    function sendOptions() {
      clearTimeout(optionsTimer);
      optionsTimer = 0;
      postOptions();
    }

    /** Send the run options 400 ms after the last edit of a number field.
     * @returns {void}
     */
    function scheduleOptions() {
      clearTimeout(optionsTimer);
      optionsTimer = setTimeout(() => {
        optionsTimer = 0;
        postOptions();
      }, 400);
    }

    /** Run, recompute or cancel the whole-tree oxygen run with the current option values.
     * @param {boolean} recompute - Whether Recompute was pressed instead of the run button.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function runOxygen(recompute) {
      const oxygen = state ? state.oxygen : null;
      if (!oxygen) {
        return;
      }
      clearTimeout(optionsTimer);
      optionsTimer = 0;
      oxygenLocalError = "";
      let error = "";
      if (oxygen.running) {
        error = await postAction("api/oxygen/cancel", {});
      } else {
        error = await postAction("api/oxygen/run", { ...oxygenOptions(), recompute });
      }
      if (error) {
        oxygenLocalError = error;
        renderStatus(oxygenStatus, state && state.oxygen, oxygenLocalError);
      }
    }

    toggleButton.addEventListener("click", () => {
      const hidden = !panel.hidden;
      applyPanelHidden(hidden);
      storePanelHidden(hidden);
    });

    showButton.addEventListener("click", () => {
      applyPanelHidden(false);
      storePanelHidden(false);
    });

    flowRun.addEventListener("click", () => {
      runFlow();
    });

    oxygenLoad.addEventListener("click", () => {
      loadSelected();
    });

    for (const control of [oxygenSpacing, oxygenBand, oxygenCapillaries, oxygenDevice]) {
      control.addEventListener("change", sendOptions);
    }
    for (const control of [oxygenSpacing, oxygenBand]) {
      control.addEventListener("input", scheduleOptions);
    }

    oxygenRun.addEventListener("click", () => {
      runOxygen(false);
    });

    oxygenRecompute.addEventListener("click", () => {
      runOxygen(true);
    });

    applyPanelHidden(readPanelHidden());

    const events = new EventSource("api/events");
    events.onmessage = (event) => {
      disconnected = false;
      render(JSON.parse(event.data));
    };
    events.onerror = () => {
      if (events.readyState !== EventSource.OPEN) {
        disconnected = true;
        renderStatus(flowStatus, state && state.flow, flowLocalError);
        renderStatus(oxygenStatus, state && state.oxygen, oxygenLocalError);
      }
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
