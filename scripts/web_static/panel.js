/* Live control panel: renders the flow, box, oxygen and imaging state pushed over SSE and posts actions. */
(() => {
  "use strict";

  /** Initialize the panel once the document has been parsed.
   * @returns {void}
   */
  function start() {
    const HIDDEN_KEY = "oxygen-panel-hidden";
    const CONNECTION_LOST = "Connection to the viewer lost, reconnecting...";
    const SIGNED_OUT = "The connection to the viewer was closed: the sign-in has probably expired. Reload the page to "
      + "sign in again.";
    const RESTARTED = "The viewer no longer answers at this address: it was probably restarted. Open its new address.";
    const RETRY_MS = [1000, 2000, 5000, 10000, 30000];
    const WHEEL_SCALE = 0.5; // the share of a wheel event's delta that zooms (about 2.8 mouse notches per factor 2)
    const DETAILS_HINT = "Click a vessel in the viewer to show its details.";
    const panel = document.getElementById("panel");
    const showButton = document.getElementById("show");
    const toggleButton = document.getElementById("toggle");
    const viewer = document.getElementById("viewer");
    const hover = document.getElementById("hover");
    const title = document.getElementById("title");
    const colorbars = document.getElementById("colorbars");
    const flowSection = document.getElementById("flow");
    const flowSummary = document.getElementById("flow-summary");
    const flowWarningsRow = document.getElementById("flow-warnings-row");
    const flowWarningsCount = document.getElementById("flow-warnings-count");
    const flowWarningsToggle = document.getElementById("flow-warnings-toggle");
    const flowWarnings = document.getElementById("flow-warnings");
    const flowStatus = document.getElementById("flow-status");
    const flowSolver = document.getElementById("flow-solver");
    const flowViscosity = document.getElementById("flow-viscosity");
    const flowPhase = document.getElementById("flow-phase");
    const flowHematocrit = document.getElementById("flow-hematocrit");
    const flowRun = document.getElementById("flow-run");
    const flowDetails = document.getElementById("flow-details");
    const viewOnlyNote = document.getElementById("view-only");
    const boxSection = document.getElementById("box");
    const boxRegion = document.getElementById("box-region");
    const boxSpacing = document.getElementById("box-spacing");
    const boxInlet = document.getElementById("box-inlet");
    const boxConsumption = document.getElementById("box-consumption");
    const boxDevice = document.getElementById("box-device");
    const boxRun = document.getElementById("box-run");
    const boxStatus = document.getElementById("box-status");
    const boxSummary = document.getElementById("box-summary");
    const boxWarningsRow = document.getElementById("box-warnings-row");
    const boxWarningsCount = document.getElementById("box-warnings-count");
    const boxWarningsToggle = document.getElementById("box-warnings-toggle");
    const boxWarnings = document.getElementById("box-warnings");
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
    const imagingVolume = document.getElementById("imaging-volume");
    const imagingStatus = document.getElementById("imaging-status");
    const imagingCache = document.getElementById("imaging-cache");

    let state = null;
    let ownDetails = ""; // a view-only page's last clicked vessel (its clicks do not change the shared state)
    let viewerSet = false;
    let retries = 0;
    const connection = document.getElementById("connection");
    const connectionText = document.getElementById("connection-text");
    const reloadButton = document.getElementById("reload");
    const localErrors = { flow: "", box: "", oxygen: "", imaging: "" };
    const optionsTimers = { box: 0, oxygen: 0 };
    let lastSolvers = null;
    let lastFlow = null;
    let lastBox = null;
    let lastBoxDevices = null;
    let lastResults = null;
    let lastCurrent = null;
    let lastDevices = null;
    let lastOptions = null;
    let lastImaging = null;
    let warningsOpen = false;
    let boxWarningsOpen = false;
    let hoverPollTimer = 0;
    let hoverTimer = 0;
    let hoverLatest = null;
    let hoverLastSent = 0;
    let hoverRequest = 0;
    let hoverSubscribed = false;
    let pointerWatched = false;
    let pointerTarget = null;
    let pressPoint = null;
    // the last hovered mouse position (global coordinates), the fallback of mousePosition
    let pointerPosition = null;
    let viewTimer = 0;
    let lastView = null;
    const busyButtons = new Set();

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

    /** Show a section's error or progress message in its status line.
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
      }
      line.textContent = message;
      line.classList.toggle("error", isError);
      line.hidden = message === "";
    }

    /** Show text in the hover line, hiding the line when the text is empty.
     * @param {string} text - The line to show, or "" to hide it.
     * @returns {void}
     */
    function showHover(text) {
      hover.textContent = text;
      hover.hidden = text === "";
    }

    /** Describe the line along which the view under the mouse picks a vessel (napari's picking): a 2D view's normal
     * (its slice view's z axis: the 2D views draw the vessels of the whole depth), or for the 3D view the ray from the
     * camera through the mouse position (the point neuroglancer found under the mouse lies on the ray of its own
     * pixel): the position is projected with the view's view-projection matrix (whose world coordinates are the
     * global ones) and its pixel unprojected at the near and far planes, with the size of a screen pixel at the
     * position's depth.
     * @param {number[]} position - The mouse position, global coordinates.
     * @returns {{normal: number[]|null, ray: object|null}} The normal or the ray ({origin, direction, pixel}).
     */
    function viewGeometry(position) {
      const none = { normal: null, ray: null };
      if (!pointerTarget) {
        return none;
      }
      try {
        for (const panel of viewer.contentWindow.viewer.display.panels) {
          if (!panel.element || !panel.element.contains(pointerTarget)) {
            continue;
          }
          if (panel.sliceView) {
            const q = panel.sliceView.navigationState.pose.orientation.orientation;
            const normal = [
              2 * (q[0] * q[2] + q[3] * q[1]),
              2 * (q[1] * q[2] - q[3] * q[0]),
              1 - 2 * (q[0] * q[0] + q[1] * q[1]),
            ];
            return { normal, ray: null };
          }
          if (!panel.projectionParameters) {
            return none;
          }
          const p = panel.projectionParameters.value;
          const rect = panel.element.getBoundingClientRect();
          const transform = (m, v) => {
            const w = m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15];
            return [0, 1, 2].map((i) => (m[i] * v[0] + m[4 + i] * v[1] + m[8 + i] * v[2] + m[12 + i]) / w);
          };
          const [x, y, depth] = transform(p.viewProjectionMat, position);
          const near = transform(p.invViewProjectionMat, [x, y, -1]);
          const far = transform(p.invViewProjectionMat, [x, y, 1]);
          const here = transform(p.invViewProjectionMat, [x, y, depth]);
          const next = transform(p.invViewProjectionMat, [x + (2 * p.visibleWidthFraction) / rect.width, y, depth]);
          const pixel = Math.hypot(next[0] - here[0], next[1] - here[1], next[2] - here[2]);
          const direction = [far[0] - near[0], far[1] - near[1], far[2] - near[2]];
          if (![...near, ...direction, pixel].every(Number.isFinite) || !(pixel > 0)) {
            return none;
          }
          return { normal: null, ray: { origin: near, direction, pixel } };
        }
      } catch (error) {
        // The viewer internals may change; the server then picks the vessel nearest the position.
      }
      return none;
    }

    /** Send the latest hover position and the view's picking line (viewGeometry), showing the answer unless a
     * newer request replaced it.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function sendHover() {
      hoverTimer = 0;
      const position = hoverLatest;
      hoverLatest = null;
      if (!position || !state || !state.flow) {
        return;
      }
      hoverLastSent = Date.now();
      const counter = ++hoverRequest;
      try {
        const response = await fetch("api/flow/hover", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ position, ...viewGeometry(position) }),
        });
        const payload = await response.json();
        if (counter !== hoverRequest) {
          return;
        }
        if (!response.ok) {
          showHover("");
          return;
        }
        const text = payload && typeof payload.text === "string" ? payload.text : "";
        showHover(text);
      } catch (error) {
        if (counter === hoverRequest) {
          showHover("");
        }
      }
    }

    /** Follow the viewer mouse state, clearing when inactive and throttling hover requests.
     * @returns {void}
     */
    function onHoverChange() {
      try {
        const mouseState = viewer.contentWindow.viewer.mouseState;
        if (!mouseState.active) {
          pointerPosition = null;
          hoverLatest = null;
          clearTimeout(hoverTimer);
          hoverTimer = 0;
          hoverRequest += 1;
          showHover("");
          return;
        }
        const position = mouseState.position;
        if (!position || position.length < 3) {
          return;
        }
        hoverLatest = [Number(position[0]), Number(position[1]), Number(position[2])];
        pointerPosition = hoverLatest;
        if (!hoverTimer) {
          const wait = Math.max(0, hoverLastSent + 250 - Date.now());
          hoverTimer = setTimeout(sendHover, wait);
        }
      } catch (error) {
        // The viewer internals may change; hover is optional.
      }
    }

    /** Remember the element under the mouse, so a hover or click can find its panel.
     * @param {MouseEvent} event - The viewer's mousemove event.
     * @returns {void}
     */
    function onPointerMove(event) {
      pointerTarget = event.target;
    }

    /** Return the mouse position in global coordinates now: neuroglancer updates its mouse state lazily (on the next
     * frame), so it is brought up to date first, as neuroglancer's own actions do; the last hovered position is the
     * fallback.
     * @returns {number[]|null} [x, y, z], or null when the mouse is not over data.
     */
    function mousePosition() {
      try {
        const mouseState = viewer.contentWindow.viewer.mouseState;
        if (typeof mouseState.updateUnconditionally === "function") {
          mouseState.updateUnconditionally();
        }
        const position = mouseState.position;
        if (mouseState.active && position && position.length >= 3) {
          return [Number(position[0]), Number(position[1]), Number(position[2])];
        }
      } catch (error) {
        // The viewer internals may change; the last hovered position remains.
      }
      return pointerPosition;
    }

    /** Remember the client point and the mouse position of a left button press for the following click test
     * (capture phase: before neuroglancer handles the press, which leaves its mouse state inactive).
     * @param {MouseEvent} event - The viewer's mousedown event.
     * @returns {void}
     */
    function onPointerDown(event) {
      const position = event.button === 0 ? mousePosition() : null;
      pressPoint = event.button === 0 ? {
        x: event.clientX,
        y: event.clientY,
        position,
        geometry: position ? viewGeometry(position) : null,
      } : null;
    }

    /** POST the mouse position and the view's picking line (viewGeometry) of a press as a pick, ignoring refused
     * picks.
     * @param {{position: number[]|null, geometry: object|null}} press - The press (onPointerDown).
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function pick(press) {
      if (!state || !state.flow || !press.position) {
        return;
      }
      const body = { position: press.position, ...press.geometry };
      try {
        const response = await fetch("api/flow/pick", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const payload = await response.json();
        if (state && state.view_only && typeof payload.details === "string") {
          ownDetails = payload.details;
          render(state);
        }
      } catch (error) {
        // A click beside a vessel is normal; pick errors are ignored.
      }
    }

    /** Treat a left release near its press, without modifier keys, as a click that picks a vessel.
     * @param {MouseEvent} event - The viewer's mouseup event.
     * @returns {void}
     */
    function onPointerUp(event) {
      const press = pressPoint;
      pressPoint = null;
      if (!press || event.button !== 0) {
        return;
      }
      if (event.shiftKey || event.ctrlKey || event.altKey) {
        return;
      }
      if (Math.abs(event.clientX - press.x) > 4 || Math.abs(event.clientY - press.y) > 4) {
        return;
      }
      pick(press);
    }

    /** POST the xy view's pixel size when it changes, so the server can size the box. */
    function reportBoxView() {
      const box = state ? state.box : null;
      if (!box || state.view_only) {
        return;
      }
      let width = null;
      let height = null;
      try {
        for (const panel of viewer.contentWindow.viewer.display.panels) {
          const slice = panel.sliceView;
          if (!slice) {
            continue;
          }
          const q = slice.navigationState.pose.orientation.orientation;
          if (Math.abs(q[0]) < 1e-6 && Math.abs(q[1]) < 1e-6 && Math.abs(q[2]) < 1e-6) {
            const p = slice.projectionParameters.value;
            width = Number.isFinite(p.width) ? p.width : null;
            height = Number.isFinite(p.height) ? p.height : null;
            break;
          }
        }
      } catch (error) {
        // Treat an unreadable viewer as having no xy panel.
        width = null;
        height = null;
      }
      const key = `${width}x${height}`;
      if (key === lastView) {
        return;
      }
      lastView = key;
      postAction("api/box/view", { width, height });
    }

    /** Poll the iframe after its load for window.viewer, subscribe to mouse state changes and report the xy size.
     * @returns {void}
     */
    function watchHover() {
      try {
        const doc = viewer.contentDocument;
        if (doc && doc.head && !doc.getElementById("panel-tweaks")) {
          const style = doc.createElement("style");
          style.id = "panel-tweaks";
          style.textContent =
            '.neuroglancer-layer-list-panel-item > input[type="checkbox"] { display: none; }\n' +
            '.neuroglancer-layer-list-panel-item[data-visible="false"] ' +
            '.neuroglancer-layer-list-panel-item-name { opacity: 0.45; }\n' +
            "li[data-panel-hidden] { display: none !important; }";
          doc.head.appendChild(style);
          // Neuroglancer's own "Connecting to / Disconnected from Python server" line is hidden: behind a proxy that
          // holds back streams (a Cloudflare quick tunnel) its state stream never reports itself open although every
          // update arrives, and the panel's connection banner already says when the server cannot be reached.
          const hideConnection = () => {
            for (const item of doc.querySelectorAll("li:not([data-panel-hidden])")) {
              if (/^(Connecting to|Disconnected from) Python server/.test(item.textContent || "")) {
                item.setAttribute("data-panel-hidden", "");
              }
            }
          };
          new MutationObserver(hideConnection).observe(doc.body || doc.documentElement, {
            childList: true, subtree: true, characterData: true,
          });
          hideConnection();
          // A wheel step zooms by about 1.28 (neuroglancer's own step, exp(deltaY / 200), is 1.65 for a mouse notch
          // of 100 px): the event is replaced by one with WHEEL_SCALE times its delta. Shift (slices, one per step
          // whatever the delta) and Alt (depth range) wheels pass unchanged.
          const copies = new WeakSet();
          doc.addEventListener("wheel", (event) => {
            if (copies.has(event) || event.shiftKey || event.altKey) {
              return;
            }
            event.preventDefault();
            event.stopImmediatePropagation();
            const copy = new viewer.contentWindow.WheelEvent("wheel", {
              bubbles: true, cancelable: true, composed: true, view: viewer.contentWindow,
              deltaX: event.deltaX * WHEEL_SCALE, deltaY: event.deltaY * WHEEL_SCALE, deltaZ: event.deltaZ,
              deltaMode: event.deltaMode, clientX: event.clientX, clientY: event.clientY, screenX: event.screenX,
              screenY: event.screenY, ctrlKey: event.ctrlKey, metaKey: event.metaKey, buttons: event.buttons,
            });
            copies.add(copy);
            event.target.dispatchEvent(copy);
          }, { capture: true, passive: false });
        }
      } catch (error) {
        // The iframe document may be unreachable; the page works without the tweaks.
      }
      if (hoverSubscribed) {
        return;
      }
      clearTimeout(hoverPollTimer);
      hoverPollTimer = 0;
      const deadline = Date.now() + 60000;
      /** Poll once for the viewer object and reschedule until the deadline.
       * @returns {void}
       */
      function poll() {
        hoverPollTimer = 0;
        let found = false;
        try {
          const viewerObject = viewer.contentWindow.viewer;
          found = Boolean(viewerObject);
          const doc = viewer.contentDocument;
          if (found && doc && !pointerWatched) {
            // capture phase: neuroglancer stops the propagation of the button events it handles
            doc.addEventListener("mousemove", onPointerMove, true);
            doc.addEventListener("mousedown", onPointerDown, true);
            doc.addEventListener("mouseup", onPointerUp, true);
            pointerWatched = true;
          }
          const mouseState = viewerObject.mouseState;
          if (mouseState && mouseState.changed && typeof mouseState.changed.add === "function") {
            mouseState.changed.add(onHoverChange);
            hoverSubscribed = true;
          }
        } catch (error) {
          // The iframe may be navigating; keep polling.
        }
        if (found && !viewTimer) {
          reportBoxView();
          viewTimer = setInterval(reportBoxView, 500);
        }
        if (hoverSubscribed && pointerWatched) {
          return;
        }
        if (Date.now() < deadline) {
          hoverPollTimer = setTimeout(poll, 200);
        }
      }
      poll();
    }

    /** Show a section's solver warnings collapsed to a count with a Show/Hide toggle.
     * @param {HTMLElement} row - The warnings row container.
     * @param {HTMLElement} count - The warning count label.
     * @param {HTMLElement} toggle - The Show/Hide button.
     * @param {HTMLElement} listing - The warning text block.
     * @param {object} section - The section state holding warnings and not_converged.
     * @param {boolean} open - Whether the listing was open before this render.
     * @returns {boolean} The open state after this render.
     */
    function renderWarnings(row, count, toggle, listing, section, open) {
      const warnings = Array.isArray(section.warnings) ? section.warnings : [];
      if (warnings.length === 0) {
        open = false;
      }
      row.hidden = warnings.length === 0;
      count.textContent = `${warnings.length} solver warning(s)`;
      count.classList.toggle("warning", section.not_converged === true);
      listing.textContent = warnings.join("\n");
      listing.hidden = warnings.length === 0 || !open;
      toggle.textContent = open ? "Hide" : "Show";
      return open;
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
        showHover("");
        return;
      }
      flowSection.hidden = false;

      flowSummary.textContent = flow.summary;
      flowSummary.hidden = flow.summary === "";
      flowSummary.classList.toggle("warning", flow.not_converged === true);

      warningsOpen = renderWarnings(
        flowWarningsRow,
        flowWarningsCount,
        flowWarningsToggle,
        flowWarnings,
        flow,
        warningsOpen,
      );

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
        localErrors.flow = "";
      }
      flowSolver.disabled = flow.running;
      flowViscosity.disabled = flow.running;
      flowPhase.disabled = flow.running;
      flowHematocrit.disabled = flow.running;
      flowRun.disabled = busyButtons.has(flowRun);
      flowRun.textContent = flow.running ? "Cancel" : "Run";

      const details = state && state.view_only ? ownDetails : flow.details;
      if (details === "") {
        flowDetails.textContent = DETAILS_HINT;
        flowDetails.classList.add("hint");
      } else {
        flowDetails.textContent = details;
        flowDetails.classList.remove("hint");
      }

      renderStatus(flowStatus, flow, localErrors.flow);
    }

    /** Render the box section and hide it when the state has no box data.
     * @param {object|null} box - The box section state, or null when hidden.
     * @returns {void}
     */
    function renderBox(box) {
      if (!box) {
        boxSection.hidden = true;
        lastBox = null;
        lastBoxDevices = null;
        return;
      }
      // a view-only page shows the box section only for a result: its controls are hidden there
      boxSection.hidden = state.view_only === true && !box.summary;

      const problem = typeof box.problem === "string" ? box.problem : "";
      boxRegion.textContent = problem === "" ? box.region : `${box.region}\n${problem}`;
      // a problem is a hint (zoom in or out, show an xy view), not an error: neutral colour, Run disabled
      if (problem === "" && box.slow === true) {
        boxRegion.style.color = "#e67e22";
      } else {
        boxRegion.style.color = "";
      }

      const devices = JSON.stringify(box.devices);
      if (devices !== lastBoxDevices) {
        // rebuilt only when the list changes, so an open drop-down survives other updates
        const kept = boxDevice.value;
        boxDevice.replaceChildren();
        for (const name of box.devices) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          boxDevice.appendChild(option);
        }
        boxDevice.value = box.devices.includes(kept) ? kept : box.device;
        lastBoxDevices = devices;
      }

      // a control follows the state only when that field changed, so unsent edits survive
      if (lastBox === null || box.spacing !== lastBox.spacing) {
        boxSpacing.value = String(box.spacing);
      }
      if (lastBox === null || box.inlet !== lastBox.inlet) {
        boxInlet.value = String(box.inlet);
      }
      if (lastBox === null || box.consumption !== lastBox.consumption) {
        boxConsumption.value = String(box.consumption);
      }
      if (lastBox === null || box.device !== lastBox.device) {
        boxDevice.value = box.device;
      }
      lastBox = {
        spacing: box.spacing,
        inlet: box.inlet,
        consumption: box.consumption,
        device: box.device,
      };

      if (box.running) {
        localErrors.box = "";
      }
      boxSpacing.disabled = box.running;
      boxInlet.disabled = box.running;
      boxConsumption.disabled = box.running;
      boxDevice.disabled = box.running;
      boxRun.disabled = busyButtons.has(boxRun) || (!box.running && problem !== "");
      boxRun.textContent = box.running ? "Cancel" : "Run";

      boxSummary.textContent = box.summary;
      boxSummary.hidden = box.summary === "";
      boxSummary.classList.toggle("warning", box.not_converged === true);

      boxWarningsOpen = renderWarnings(
        boxWarningsRow,
        boxWarningsCount,
        boxWarningsToggle,
        boxWarnings,
        box,
        boxWarningsOpen,
      );

      renderStatus(boxStatus, box, localErrors.box);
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
        localErrors.oxygen = "";
      }

      oxygenSelect.disabled = oxygen.busy || oxygen.running;
      oxygenLoad.disabled = busyButtons.has(oxygenLoad) || oxygen.busy || oxygen.running;
      oxygenLoad.textContent = oxygen.busy ? "Loading..." : "Load";

      oxygenSpacing.disabled = oxygen.running;
      oxygenBand.disabled = oxygen.running;
      oxygenCapillaries.disabled = oxygen.running;
      oxygenDevice.disabled = oxygen.running;

      oxygenRecompute.hidden = oxygen.running || !oxygen.saved;
      oxygenRun.textContent = oxygen.running
        ? "Cancel"
        : oxygen.saved ? "Show saved result" : "Run whole tree";
      oxygenRun.disabled = busyButtons.has(oxygenRun) || (!oxygen.running && oxygen.can_run !== true);
      oxygenRecompute.disabled = busyButtons.has(oxygenRecompute) || oxygen.can_run !== true;

      const note = typeof oxygen.note === "string" ? oxygen.note : "";
      oxygenNote.textContent = note;
      oxygenNote.hidden = note === "";

      oxygenConvergence.textContent = "NOT CONVERGED: do not interpret these values";
      oxygenConvergence.hidden = oxygen.converged !== false;

      oxygenSummary.textContent = oxygen.summary;
      oxygenSummary.hidden = oxygen.summary === "";

      renderStatus(oxygenStatus, oxygen, localErrors.oxygen);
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
      document.body.classList.toggle("view-only", next.view_only === true);
      viewOnlyNote.hidden = next.view_only !== true;

      colorbars.replaceChildren();
      for (const bar of next.colorbars) {
        colorbars.appendChild(renderColorbar(bar));
      }
      colorbars.hidden = next.colorbars.length === 0;

      renderFlow(next.flow);
      renderBox(next.box);
      renderOxygen(next.oxygen);
      const imaging = next.imaging || null;
      imagingSection.hidden = imaging === null;
      imagingFiles.textContent = imaging ? imaging.files.join("\n") : "";
      imagingCache.textContent = imaging ? imaging.cache : "";
      if (imaging) {
        // follows the state only when the value changed, so an unsent edit survives
        if (lastImaging === null || imaging.volume !== lastImaging) {
          imagingVolume.checked = imaging.volume;
        }
        lastImaging = imaging.volume;
        renderStatus(imagingStatus, imaging, localErrors.imaging);
      } else {
        lastImaging = null;
        renderStatus(imagingStatus, null, "");
      }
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

    /** Run one action once, keeping its button disabled until the answer arrives, then re-render the state.
     * @param {HTMLButtonElement} button - The button that started the action.
     * @param {() => Promise<void>} action - The action to run once.
     * @returns {Promise<void>} Resolves when the action has answered.
     */
    async function runAction(button, action) {
      if (button.disabled) {
        return;
      }
      busyButtons.add(button);
      button.disabled = true;
      try {
        await action();
      } finally {
        busyButtons.delete(button);
        if (state) {
          render(state);
        } else {
          button.disabled = false;
        }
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
      localErrors.flow = "";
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
        localErrors.flow = error;
        renderStatus(flowStatus, state && state.flow, localErrors.flow);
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
      localErrors.oxygen = "";
      const error = await postAction("api/oxygen/load", { name });
      if (error) {
        localErrors.oxygen = error;
        renderStatus(oxygenStatus, state && state.oxygen, localErrors.oxygen);
      }
    }

    /** Read one number control, falling back to the state value when empty or not finite.
     * @param {HTMLInputElement} input - The number control.
     * @param {number} fallback - The state value to use instead.
     * @returns {number} The finite option value.
     */
    function numberOption(input, fallback) {
      const value = input.value === "" ? fallback : Number(input.value);
      return Number.isFinite(value) ? value : fallback;
    }

    /** Read the whole-tree run options from the controls, falling back to the state for empty fields.
     * @returns {{spacing: number, band: number, capillaries: boolean, device: string}} The option values.
     */
    function oxygenOptions() {
      const oxygen = state ? state.oxygen : null;
      return {
        spacing: numberOption(oxygenSpacing, oxygen.spacing),
        band: numberOption(oxygenBand, oxygen.band),
        capillaries: oxygenCapillaries.checked,
        device: oxygenDevice.value || oxygen.device,
      };
    }

    /** Read the box run options from the controls, falling back to the state for empty fields.
     * @returns {{spacing: number, inlet: number, consumption: number, device: string}} The option values.
     */
    function boxOptions() {
      const box = state ? state.box : null;
      return {
        spacing: numberOption(boxSpacing, box.spacing),
        inlet: numberOption(boxInlet, box.inlet),
        consumption: numberOption(boxConsumption, box.consumption),
        device: boxDevice.value || box.device,
      };
    }

    /** POST run options for one section and show any immediate failure.
     * @param {string} url - The options action URL.
     * @param {string} key - The state key of the section ("box" or "oxygen").
     * @param {HTMLElement} status - The section's status line.
     * @param {object} options - The option values to post.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function postOptions(url, key, status, options) {
      const section = state ? state[key] : null;
      if (!section) {
        return;
      }
      localErrors[key] = "";
      const error = await postAction(url, options);
      if (error) {
        localErrors[key] = error;
        renderStatus(status, section, localErrors[key]);
      }
    }

    /** Send the run options at once, cancelling a pending debounced send.
     * @param {string} key - The state key of the section ("box" or "oxygen").
     * @param {string} url - The options action URL.
     * @param {HTMLElement} status - The section's status line.
     * @param {() => object} readOptions - Reads the option values when the request is sent.
     * @returns {void}
     */
    function sendOptions(key, url, status, readOptions) {
      clearTimeout(optionsTimers[key]);
      optionsTimers[key] = 0;
      postOptions(url, key, status, readOptions());
    }

    /** Send the run options 400 ms after the last edit of a number field.
     * @param {string} key - The state key of the section ("box" or "oxygen").
     * @param {string} url - The options action URL.
     * @param {HTMLElement} status - The section's status line.
     * @param {() => object} readOptions - Reads the option values when the timer fires.
     * @returns {void}
     */
    function scheduleOptions(key, url, status, readOptions) {
      clearTimeout(optionsTimers[key]);
      optionsTimers[key] = setTimeout(() => {
        optionsTimers[key] = 0;
        postOptions(url, key, status, readOptions());
      }, 400);
    }

    /** Run or cancel the box with the current option values.
     * @returns {Promise<void>} Resolves when the request has been handled.
     */
    async function runBox() {
      const box = state ? state.box : null;
      if (!box) {
        return;
      }
      clearTimeout(optionsTimers.box);
      optionsTimers.box = 0;
      localErrors.box = "";
      let error = "";
      if (box.running) {
        error = await postAction("api/box/cancel", {});
      } else {
        error = await postAction("api/box/run", boxOptions());
      }
      if (error) {
        localErrors.box = error;
        renderStatus(boxStatus, state && state.box, localErrors.box);
      }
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
      clearTimeout(optionsTimers.oxygen);
      optionsTimers.oxygen = 0;
      localErrors.oxygen = "";
      let error = "";
      if (oxygen.running) {
        error = await postAction("api/oxygen/cancel", {});
      } else {
        error = await postAction("api/oxygen/run", { ...oxygenOptions(), recompute });
      }
      if (error) {
        localErrors.oxygen = error;
        renderStatus(oxygenStatus, state && state.oxygen, localErrors.oxygen);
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
      runAction(flowRun, runFlow);
    });

    flowWarningsToggle.addEventListener("click", () => {
      warningsOpen = !warningsOpen;
      flowWarnings.hidden = !warningsOpen;
      flowWarningsToggle.textContent = warningsOpen ? "Hide" : "Show";
    });

    boxRun.addEventListener("click", () => {
      runAction(boxRun, runBox);
    });

    boxWarningsToggle.addEventListener("click", () => {
      boxWarningsOpen = !boxWarningsOpen;
      boxWarnings.hidden = !boxWarningsOpen;
      boxWarningsToggle.textContent = boxWarningsOpen ? "Hide" : "Show";
    });

    viewer.addEventListener("load", watchHover);

    oxygenLoad.addEventListener("click", () => {
      runAction(oxygenLoad, loadSelected);
    });

    imagingVolume.addEventListener("change", async () => {
      localErrors.imaging = "";
      renderStatus(imagingStatus, state && state.imaging, localErrors.imaging);
      const error = await postAction("api/imaging/volume", { on: imagingVolume.checked });
      if (error) {
        localErrors.imaging = error;
        renderStatus(imagingStatus, state && state.imaging, localErrors.imaging);
      }
    });

    for (const control of [oxygenSpacing, oxygenBand, oxygenCapillaries, oxygenDevice]) {
      control.addEventListener("change", () => {
        sendOptions("oxygen", "api/oxygen/options", oxygenStatus, oxygenOptions);
      });
    }
    for (const control of [oxygenSpacing, oxygenBand]) {
      control.addEventListener("input", () => {
        scheduleOptions("oxygen", "api/oxygen/options", oxygenStatus, oxygenOptions);
      });
    }

    for (const control of [boxSpacing, boxInlet, boxConsumption, boxDevice]) {
      control.addEventListener("change", () => {
        sendOptions("box", "api/box/options", boxStatus, boxOptions);
      });
    }
    for (const control of [boxSpacing, boxInlet, boxConsumption]) {
      control.addEventListener("input", () => {
        scheduleOptions("box", "api/box/options", boxStatus, boxOptions);
      });
    }

    oxygenRun.addEventListener("click", () => {
      runAction(oxygenRun, () => runOxygen(false));
    });

    oxygenRecompute.addEventListener("click", () => {
      runAction(oxygenRecompute, () => runOxygen(true));
    });

    applyPanelHidden(readPanelHidden());

    /** Show the connection banner over the panel, or hide it.
     * @param {string} text - The message, or "" to hide the banner.
     * @param {boolean} final - Whether only a reload can help (the banner then offers one).
     * @returns {void}
     */
    function showConnection(text, final) {
      connectionText.textContent = text;
      connection.classList.toggle("error", final);
      reloadButton.hidden = !final;
      connection.hidden = text === "";
    }

    /** Keep the panel state current by long polling (api/state?after=VERSION answers when the state changes), each
     * answer a complete response, so it also passes proxies that hold back streams. The request does not follow
     * redirects: a redirect, 401 or 403 is a lost sign-in (a tunnel's access gate such as Cloudflare Access sends the
     * browser to its sign-in origin) and 404 a restarted viewer (new token), which only a reload or the new address
     * mends, so polling stops and the banner says so; anything else (5xx from a tunnel whose origin is down, a
     * network error) is retried, later each time, with "reconnecting" shown.
     * @returns {Promise<void>} Resolves only when polling stops for good.
     */
    async function poll() {
      let version = -1;
      for (;;) {
        let status = 0;
        let payload = null;
        try {
          const response = await fetch(`api/state?after=${version}`, { cache: "no-store", redirect: "manual" });
          status = response.type === "opaqueredirect" ? 302 : response.status;
          payload = response.ok ? await response.json() : null;
        } catch (error) {
          status = 0;
        }
        if (status === 302 || status === 401 || status === 403 || status === 404) {
          showConnection(status === 404 ? RESTARTED : SIGNED_OUT, true);
          return;
        }
        if (payload === null) {
          showConnection(CONNECTION_LOST, false);
          await new Promise((resolve) => setTimeout(resolve, RETRY_MS[Math.min(retries, RETRY_MS.length - 1)]));
          retries += 1;
          continue;
        }
        retries = 0;
        showConnection("", false);
        if (payload.version !== version) {
          version = payload.version;
          render(payload.state);
        }
      }
    }

    reloadButton.addEventListener("click", () => {
      window.location.reload();
    });
    poll();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
