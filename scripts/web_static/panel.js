/* Live control panel: renders state pushed over SSE and posts load requests. */
(() => {
  "use strict";

  /** Initialize the panel once the document has been parsed.
   * @returns {void}
   */
  function start() {
    const HIDDEN_KEY = "oxygen-panel-hidden";
    const CONNECTION_LOST = "Connection lost, reconnecting...";
    const panel = document.getElementById("panel");
    const showButton = document.getElementById("show");
    const toggleButton = document.getElementById("toggle");
    const viewer = document.getElementById("viewer");
    const title = document.getElementById("title");
    const select = document.getElementById("result");
    const loadButton = document.getElementById("load");
    const statusLine = document.getElementById("status");
    const convergence = document.getElementById("convergence");
    const colorbars = document.getElementById("colorbars");
    const summary = document.getElementById("summary");

    let state = null;
    let viewerSet = false;
    let disconnected = false;
    let localError = "";
    let lastResults = "";
    let lastCurrent = null;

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

    /** Show the error, progress or connection message in the status line.
     * @returns {void}
     */
    function renderStatus() {
      let message = "";
      let isError = false;
      if (disconnected) {
        message = CONNECTION_LOST;
      } else if (localError) {
        message = localError;
        isError = true;
      } else if (state && state.error) {
        message = state.error;
        isError = true;
      } else if (state && state.status) {
        message = state.status;
      }
      statusLine.textContent = message;
      statusLine.classList.toggle("error", isError);
      statusLine.hidden = message === "";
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

      const results = JSON.stringify(next.results);
      if (results !== lastResults) {
        // rebuilt only when the list changes, so an open drop-down survives other updates
        const kept = select.value;
        select.replaceChildren();
        for (const name of next.results) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          select.appendChild(option);
        }
        if (next.results.length === 0) {
          const option = document.createElement("option");
          option.textContent = "No results found";
          option.disabled = true;
          select.appendChild(option);
        }
        select.value = next.results.includes(kept) ? kept : next.current || next.results[0] || "";
        lastResults = results;
      }
      if (next.current !== lastCurrent && next.current !== null && next.results.includes(next.current)) {
        select.value = next.current;
      }
      lastCurrent = next.current;
      if (next.busy) {
        localError = "";
      }

      select.disabled = next.busy;
      loadButton.disabled = next.busy;
      loadButton.textContent = next.busy ? "Loading..." : "Load";

      convergence.textContent = "NOT CONVERGED: do not interpret these values";
      convergence.hidden = next.converged !== false;

      colorbars.replaceChildren();
      for (const bar of next.colorbars) {
        colorbars.appendChild(renderColorbar(bar));
      }
      colorbars.hidden = next.colorbars.length === 0;

      summary.textContent = next.summary;
      summary.hidden = next.summary === "";

      renderStatus();
    }

    /** POST the selected result name and show any immediate load failure.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function loadSelected() {
      const name = select.value;
      if (!name) {
        return;
      }
      localError = "";
      try {
        const response = await fetch("api/load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name }),
        });
        let payload = null;
        try {
          payload = await response.json();
        } catch (error) {
          payload = null;
        }
        if (!response.ok) {
          localError = payload && payload.error ? payload.error : `Load failed (HTTP ${response.status})`;
          renderStatus();
        } else if (payload && payload.error) {
          localError = payload.error;
          renderStatus();
        }
      } catch (error) {
        localError = "Load failed: network error";
        renderStatus();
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

    loadButton.addEventListener("click", () => {
      loadSelected();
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
        renderStatus();
      }
    };
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
