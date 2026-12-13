/* ==========================================================================
   CaptureIQ3D — Web Frontend Application Logic
   All API calls, DOM updates, and event wiring.
   ========================================================================== */

(function () {
    "use strict";

    // --- State -----------------------------------------------------------
    let selectedProjectId = null;
    let activeJobId = null;
    let currentSessionId = null;
    let pollTimer = null;
    let currentResults = null;

    // --- Helpers ---------------------------------------------------------
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    function setStatusBadge(online) {
        const el = $("#server-status");
        if (!el) return;
        el.className = online ? "status-badge online" : "status-badge offline";
        el.textContent = online ? "\u25cf Online" : "\u25cf Offline";
    }

    function setStatusText(el, text, type) {
        if (!el) return;
        el.textContent = text;
        el.className = "status-text" + (type ? " " + type : "");
    }

    function toast(message, type) {
        const container = $("#toast-container");
        if (!container) return;
        const el = document.createElement("div");
        el.className = "toast toast-" + (type || "info");
        el.textContent = message;
        container.appendChild(el);
        setTimeout(() => {
            el.style.opacity = "0";
            el.style.transition = "opacity 0.3s ease";
            setTimeout(() => el.remove(), 300);
        }, 4000);
    }

    function api(path, options) {
        return fetch(path, Object.assign({ credentials: "same-origin" }, options)).then((res) => {
            if (!res.ok) {
                return res.json().catch(() => ({})).then((body) => {
                    throw new Error(body.detail || body.error || `API ${res.status}: ${res.statusText}`);
                });
            }
            return res.json();
        });
    }

    function statusPill(status) {
        const cls = {
            imported: "pill-imported", scanning: "pill-scanning",
            scan_completed: "pill-complete", analyzing: "pill-analyzing",
            complete: "pill-complete", error: "pill-error",
            pending: "pill-pending", running: "pill-analyzing",
            completed: "pill-success", cancelled: "", failed: "pill-error",
        };
        const c = cls[status] || "pill-imported";
        return `<span class="pill ${c}">${status}</span>`;
    }

    // --- DOM refs --------------------------------------------------------
    function dom() {
        return {
            projectPath: $("#project-path"),
            btnImport: $("#btn-import"),
            importStatus: $("#import-status"),
            btnRefresh: $("#btn-refresh"),
            projectCount: $("#project-count"),
            projectsBody: $("#projects-body"),
            configInfo: $("#config-info"),
            btnAnalyze: $("#btn-analyze"),
            btnCancel: $("#btn-cancel"),
            btnResume: $("#btn-resume"),
            progressBarFill: $("#progress-bar-fill"),
            progressPercent: $("#progress-percent"),
            progressMessage: $("#progress-message"),
            resultsContent: $("#results-content"),
            resultsActions: $("#results-actions"),
        };
    }

    // --- Step 1: Import --------------------------------------------------
    function importProject() {
        const d = dom();
        const path = d.projectPath.value.trim();
        if (!path) {
            setStatusText(d.importStatus, "Please enter a directory path.", "error");
            return;
        }

        d.btnImport.disabled = true;
        setStatusText(d.importStatus, "Importing project...", "loading");

        api("/api/projects", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ directory: path }),
        })
            .then((project) => {
                setStatusText(d.importStatus, `Imported project ${project.id}`, "success");
                toast(`Project imported: ${project.id}`, "success");
                d.projectPath.value = "";
                selectedProjectId = project.id;
                refreshProjects();
            })
            .catch((err) => {
                setStatusText(d.importStatus, `Import failed: ${err.message}`, "error");
                toast(`Import failed: ${err.message}`, "error");
            })
            .finally(() => { d.btnImport.disabled = false; });
    }

    // --- Step 2: Refresh Projects List -----------------------------------
    function refreshProjects() {
        const d = dom();
        api("/api/projects")
            .then((projects) => {
                if (!Array.isArray(projects) || projects.length === 0) {
                    d.projectsBody.innerHTML = `<tr class="empty-row"><td colspan="6" class="empty-cell">No projects imported yet.</td></tr>`;
                    d.projectCount.textContent = "0 projects";
                    return [];
                }

                d.projectCount.textContent = `${projects.length} project${projects.length !== 1 ? "s" : ""}`;

                d.projectsBody.innerHTML = projects.map((p) => {
                    const isSelected = p.id === selectedProjectId ? ' style="background:rgba(74,158,237,0.12);"' : "";
                    return `<tr${isSelected}>
                        <td><code>${escapeHtml(p.id)}</code></td>
                        <td title="${escapeAttr(p.directory)}" style="max-width:260px;overflow:hidden;text-overflow:ellipsis;">${escapeHtml(p.directory)}</td>
                        <td>${statusPill(p.status)}</td>
                        <td>${p.image_count || "?"}</td>
                        <td>${formatDate(p.created_at)}</td>
                        <td><button class="btn btn-sm btn-secondary btn-select" data-id="${escapeAttr(p.id)}" ${selectedProjectId === p.id ? "disabled" : ""}>Select</button></td>
                    </tr>`;
                }).join("");

                // Wire up select buttons
                $$(".btn-select").forEach((btn) => {
                    btn.addEventListener("click", () => {
                        selectedProjectId = btn.dataset.id;
                        d.configInfo.textContent = `Configuring analysis for project ${selectedProjectId}`;
                        refreshProjects();
                    });
                });

                // Keep the configuration heading in sync when a project is
                // auto-selected after import (its Select button is disabled).
                if (selectedProjectId && projects.some((p) => p.id === selectedProjectId)) {
                    d.configInfo.textContent = `Configuring analysis for project ${selectedProjectId}`;
                }

                return projects;
            })
            .catch((err) => {
                d.projectsBody.innerHTML = `<tr class="empty-row"><td colspan="6" class="empty-cell">Failed to load: ${escapeHtml(err.message)}</td></tr>`;
            });
    }

    // --- Step 3: Start Analysis ------------------------------------------
    function startAnalysis() {
        const d = dom();
        if (!selectedProjectId) {
            toast("Select a project first.", "info");
            return;
        }

        const config = {
            detector: $("#detector").value,
            n_features: parseInt($("#n-features").value, 10) || 4096,
            contrast_threshold: parseFloat($("#contrast-threshold").value) || 0.04,
            match_threshold: parseInt($("#match-threshold").value, 10) || 30,
            max_subset_size: parseInt($("#max-subset-size").value, 10) || 100,
            epsilon_greedy: parseFloat($("#epsilon-greedy").value) || 0.1,
            candidate_strategy: $("#candidate-strategy").value,
        };

        d.btnAnalyze.disabled = true;
        setStatusText(d.importStatus, "Starting analysis...", "loading");

        api(`/api/analysis/start?project_id=${encodeURIComponent(selectedProjectId)}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(config),
        })
            .then((job) => {
                activeJobId = job.id;
                toast(`Analysis started: ${job.id}`, "success");
                d.btnCancel.disabled = false;
                startPolling(job.id);
            })
            .catch((err) => {
                setStatusText(d.importStatus, `Start failed: ${err.message}`, "error");
                toast(`Start failed: ${err.message}`, "error");
                d.btnAnalyze.disabled = false;
            });
    }

    function cancelAnalysis() {
        if (!activeJobId) return;
        const d = dom();

        api(`/api/analysis/cancel/${encodeURIComponent(activeJobId)}`, { method: "POST" })
            .then(() => {
                toast("Analysis cancelled.", "info");
                stopPolling();
                d.btnCancel.disabled = true;
                d.btnResume.disabled = false;
                d.btnResume.disabled = false;
            })
            .catch((err) => {
                toast(`Cancel failed: ${err.message}`, "error");
            });
    }

    function resumeAnalysis() {
        if (!activeJobId) return;
        const d = dom();
        d.btnResume.disabled = true;
        api(`/api/analysis/resume/${encodeURIComponent(activeJobId)}`, { method: "POST" })
            .then((job) => {
                activeJobId = job.id;
                d.btnCancel.disabled = false;
                toast("Analysis resumed from checkpoint.", "success");
                startPolling(job.id);
            })
            .catch((err) => toast(`Resume failed: ${err.message}`, "error"));
    }

    // --- Step 4: Progress Polling ----------------------------------------
    function startPolling(jobId) {
        const d = dom();
        stopPolling();

        d.progressMessage.textContent = "Starting...";
        d.progressBarFill.style.width = "0%";
        d.progressPercent.textContent = "0%";

        pollTimer = setInterval(() => {
            api(`/api/analysis/${encodeURIComponent(jobId)}/progress`)
                .then((data) => {
                    if (!data || data.status === "completed") {
                        stopPolling();
                        const pct = data ? (data.progress_percent || 100) : 100;
                        updateProgress(pct, data?.message || "Analysis complete");
                        d.btnCancel.disabled = true;
                        refreshProjects();
                        loadResultsForProject(selectedProjectId);
                        return;
                    }

                    if (data.status === "failed" || data.status === "cancelled") {
                        stopPolling();
                        updateProgress(data.progress_percent || 0, `Failed: ${data.message || data.status}`);
                        d.btnCancel.disabled = true;
                        toast(`Analysis ${data.status}: ${data.message}`, "error");
                        return;
                    }

                    updateProgress(data.progress_percent || 0, data.message || "Processing...");
                })
                .catch(() => {
                    // Silently ignore transient network errors during polling
                });
        }, 1500);
    }

    function stopPolling() {
        if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    }

    function updateProgress(pct, message) {
        const d = dom();
        pct = Math.max(0, Math.min(100, pct));
        d.progressBarFill.style.width = `${pct}%`;
        d.progressPercent.textContent = `${Math.round(pct)}%`;
        d.progressMessage.textContent = message;
    }

    // --- Step 5: Load Results --------------------------------------------
    function loadResultsForProject(projectId) {
        const d = dom();
        // Query existing analysis jobs for this project
        api(`/api/analysis/list?project_id=${encodeURIComponent(projectId)}`)
            .then((jobs) => {
                if (!jobs || !jobs.length) {
                    loadResults(projectId);
                    return;
                }

                // Find completed job (most recent)
                const completed = jobs.filter(j => j.status === "completed").sort((a, b) => new Date(b.finished_at || 0) - new Date(a.finished_at || 0));
                if (!completed.length) return;

                // Load results using the job_id as session_id
                loadResults(completed[0].id);
            })
            .catch(() => {});
    }

    function loadResults(sessionId) {
        const d = dom();
        currentResults = null;
        currentSessionId = sessionId;

        api(`/api/results/${encodeURIComponent(sessionId)}`)
            .then((results) => {
                currentResults = results;
                renderResults(results);
                d.resultsActions.classList.remove("hidden");
            })
            .catch((err) => {
                d.resultsContent.innerHTML = `<p style="text-align:center;padding:2rem;color:var(--color-danger)">Failed to load results: ${escapeHtml(err.message)}</p>`;
            });
    }

    function renderResults(results) {
        const d = dom();
        if (!results || !d.resultsContent) return;

        const qualityScores = results.quality_scores || [];
        const selectedSubset = results.selected_subset || [];
        const readinessScore = results.readiness_score;

        let html = `
            <div class="result-summary">
                <h3>Session: ${escapeHtml(results.session_id || "")}</h3>
                <div class="result-stats">
                    <div class="result-stat">
                        <span class="result-stat-value">${qualityScores.length}</span>
                        <span class="result-stat-label">Images Analyzed</span>
                    </div>
                    <div class="result-stat">
                        <span class="result-stat-value">${selectedSubset.length}</span>
                        <span class="result-stat-label">Selected Images</span>
                    </div>
                    ${readinessScore != null ? `
                    <div class="result-stat">
                        <span class="result-stat-value">${(readinessScore * 100).toFixed(1)}%</span>
                        <span class="result-stat-label">Pair Verification Rate</span>
                    </div>` : ""}
                </div>
            </div>`;

        if (selectedSubset.length > 0) {
            html += `<div class="result-subset">
                <h4>Selected Subset (${selectedSubset.length})</h4>
                <div class="subset-list">${selectedSubset.map((img) => `<div class="subset-item">${escapeHtml(img)}</div>`).join("")}</div>
            </div>`;
        }

        const graphStats = results.graph_stats || {};
        const edgeDetails = results.edge_details || [];
        if (edgeDetails.length > 0 || graphStats.n_images) {
            const nodes = [];
            edgeDetails.forEach((edge) => {
                if (!nodes.includes(edge.node_a)) nodes.push(edge.node_a);
                if (!nodes.includes(edge.node_b)) nodes.push(edge.node_b);
            });
            (qualityScores || []).forEach((score) => {
                const name = score.filename || score.image || score.file;
                if (name && !nodes.includes(name)) nodes.push(name);
            });
            const positions = new Map();
            nodes.forEach((name, i) => {
                const angle = nodes.length > 1 ? (2 * Math.PI * i / nodes.length) - Math.PI / 2 : 0;
                positions.set(name, {
                    x: 300 + 220 * Math.cos(angle),
                    y: 170 + 120 * Math.sin(angle),
                });
            });
            const edgesSvg = edgeDetails.map((edge) => {
                const a = positions.get(edge.node_a);
                const b = positions.get(edge.node_b);
                if (!a || !b) return "";
                return `<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}" stroke="#4a9eed" stroke-width="2" opacity="0.65"><title>${escapeHtml(edge.node_a)} - ${escapeHtml(edge.node_b)}: ${edge.weight} inliers</title></line>`;
            }).join("");
            const nodesSvg = nodes.map((name) => {
                const pos = positions.get(name);
                const selected = selectedSubset.includes(name);
                return `<g><circle cx="${pos.x}" cy="${pos.y}" r="${selected ? 10 : 7}" fill="${selected ? "#55c2a8" : "#7f8fa6"}"><title>${escapeHtml(name)}</title></circle><text x="${pos.x}" y="${pos.y + 18}" text-anchor="middle" fill="#dbe7f3" font-size="9">${escapeHtml(name.split(/[\\\\/]/).pop().slice(0, 18))}</text></g>`;
            }).join("");
            html += `<div class="result-subset">
                <h4>Coverage Graph</h4>
                <p style="color:#9fb0c4;margin-bottom:.5rem;">Verified edges: ${graphStats.n_edges || 0} · Components: ${graphStats.n_components || 0} · Largest component: ${graphStats.largest_component_size || 0}</p>
                <svg viewBox="0 0 600 340" role="img" aria-label="Coverage graph visualization" style="width:100%;max-width:600px;height:auto;background:#101827;border-radius:.5rem;">${edgesSvg}${nodesSvg}</svg>
            </div>`;
            if (edgeDetails.length > 0) {
                html += `<div style="margin-top:1rem;"><h4 style="font-size:0.9rem;color:#fff;margin-bottom:0.5rem;">Verified Pair Matches</h4>
                    <table class="data-table"><thead><tr><th>Image A</th><th>Image B</th><th>Inliers</th><th>Inlier Ratio</th></tr></thead><tbody>
                    ${edgeDetails.slice(0,100).map((edge) => `<tr><td>${escapeHtml(edge.node_a)}</td><td>${escapeHtml(edge.node_b)}</td><td>${edge.weight}</td><td>${typeof edge.inlier_ratio === "number" ? edge.inlier_ratio.toFixed(4) : "-"}</td></tr>`).join("")}
                    </tbody></table></div>`;
                const first = edgeDetails[0];
                html += `<div class="result-subset" style="margin-top:1rem;"><h4>Match Preview</h4>
                    <div style="display:flex;gap:1rem;align-items:center;flex-wrap:wrap;">
                        <figure style="margin:0"><img src="/api/results/${encodeURIComponent(currentSessionId)}/thumbnail/${encodeURIComponent(first.node_a)}" alt="${escapeHtml(first.node_a)}" style="width:220px;height:150px;object-fit:cover;border-radius:4px"><figcaption>${escapeHtml(first.node_a)}</figcaption></figure>
                        <span aria-label="Matched pair">↔</span>
                        <figure style="margin:0"><img src="/api/results/${encodeURIComponent(currentSessionId)}/thumbnail/${encodeURIComponent(first.node_b)}" alt="${escapeHtml(first.node_b)}" style="width:220px;height:150px;object-fit:cover;border-radius:4px"><figcaption>${escapeHtml(first.node_b)}</figcaption></figure>
                    </div></div>`;
                const benchmarkNodes = (qualityScores || []).map((score) => score.filename || score.image || score.file || "").filter(Boolean);
                const budget = Math.min(selectedSubset.length || 1, benchmarkNodes.length);
                const coveredBy = (subset) => edgeDetails.filter((edge) =>
                    subset.includes(edge.node_a) || subset.includes(edge.node_b)
                ).length;
                const greedyValue = edgeDetails.length ? coveredBy(selectedSubset) / edgeDetails.length : 0;
                const qualityRanked = [...(qualityScores || [])].sort((a, b) =>
                    (b.feature_count || 0) - (a.feature_count || 0)
                ).map((score) => score.filename || score.image || score.file || "").filter(Boolean).slice(0, budget);
                const qualityValue = edgeDetails.length ? coveredBy(qualityRanked) / edgeDetails.length : 0;
                let seed = 123456789;
                const pool = [...benchmarkNodes];
                const randomSubset = [];
                while (randomSubset.length < budget && pool.length) {
                    seed = (1103515245 * seed + 12345) % 2147483647;
                    randomSubset.push(pool.splice(seed % pool.length, 1)[0]);
                }
                const randomValue = edgeDetails.length ? coveredBy(randomSubset) / edgeDetails.length : 0;
                const benchmarks = [
                    ["Greedy", greedyValue, "#55c2a8"],
                    ["Random-k", randomValue, "#7f8fa6"],
                    ["Quality-only", qualityValue, "#dda15e"],
                ];
                const bars = benchmarks.map((item, i) =>
                    `<g><rect x="160" y="${32 + i * 48}" width="${Math.max(1, item[1] * 260)}" height="24" fill="${item[2]}"><title>${item[0]}: ${(item[1] * 100).toFixed(1)}%</title></rect><text x="0" y="${49 + i * 48}" fill="#dbe7f3" font-size="12">${item[0]}</text><text x="${430}" y="${49 + i * 48}" fill="#dbe7f3" font-size="12">${(item[1] * 100).toFixed(1)}%</text></g>`
                ).join("");
                html += `<div class="result-subset" style="margin-top:1rem;"><h4>Baseline Benchmark</h4><p style="color:#9fb0c4">Fixed budget k=${budget}; edge coverage is measured against verified graph edges.</p><svg viewBox="0 0 600 190" role="img" aria-label="Selector coverage comparison" style="width:100%;max-width:600px;height:auto;background:#101827;border-radius:.5rem;">${bars}</svg></div>`;
            }
        }

        if (qualityScores.length > 0) {
            html += `<div style="margin-top:1rem;"><h4 style="font-size:0.9rem;color:#fff;margin-bottom:0.5rem;">Analyzed Images</h4>`;
            html += `<table class="data-table"><thead><tr>
                <th>Preview</th><th>Image</th><th>Dimensions</th><th>Format</th><th>Features</th>
            </tr></thead><tbody>${qualityScores.map((s) => `<tr>
                <td><img src="/api/results/${encodeURIComponent(currentSessionId)}/thumbnail/${encodeURIComponent(s.filename || s.image || s.file || "")}" alt="${escapeHtml(s.filename || s.image || s.file || "Image")}" style="width:96px;height:64px;object-fit:cover;border-radius:4px;background:#243244"></td>
                <td style="font-family:monospace;font-size:0.82rem;word-break:break-all;">${escapeHtml(s.filename || s.image || s.file || "")}</td>
                <td>${s.width && s.height ? `${s.width} × ${s.height}` : "-"}</td>
                <td>${escapeHtml(s.format || "-")}</td>
                <td>${typeof s.feature_count === "number" ? s.feature_count : "-"}</td>
            </tr>`).join("")}</tbody></table></div>`;
        }

        d.resultsContent.innerHTML = html;
        d.resultsActions.classList.remove("hidden");
    }

    // --- Exports ----------------------------------------------------------
    function downloadExport(fmt) {
        if (!currentSessionId) {
            toast("Run an analysis before exporting.", "info");
            return;
        }
        const url = `/api/results/${encodeURIComponent(currentSessionId)}/export/${fmt}`;
        fetch(url)
            .then((resp) => {
                if (!resp.ok) {
                    return resp.json().then((body) => {
                        throw new Error(body.detail || `Export failed (${resp.status})`);
                    }).catch(() => {
                        throw new Error(`Export failed (${resp.status})`);
                    });
                }
                const disposition = resp.headers.get("Content-Disposition") || "";
                const match = disposition.match(/filename="?([^";]+)"?/);
                const filename = match ? match[1] : `captureiq_results.${fmt}`;
                return resp.blob().then((blob) => ({ blob, filename }));
            })
            .then(({ blob, filename }) => {
                const link = document.createElement("a");
                link.href = URL.createObjectURL(blob);
                link.download = filename;
                document.body.appendChild(link);
                link.click();
                link.remove();
                setTimeout(() => URL.revokeObjectURL(link.href), 1000);
                toast(`Exported ${fmt.toUpperCase()}.`, "success");
            })
            .catch((err) => toast(err.message, "error"));
    }

    // --- Utilities -------------------------------------------------------
    function escapeHtml(str) {
        if (!str) return "";
        return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }

    function escapeAttr(str) {
        if (!str) return "";
        return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
    }

    function formatDate(iso) {
        if (!iso) return "-";
        const d = new Date(iso);
        return isNaN(d.getTime()) ? escapeHtml(iso) : d.toLocaleString();
    }

    // --- Boot ------------------------------------------------------------
    function checkServer() {
        api("/api/status")
            .then(() => setStatusBadge(true))
            .catch(() => setStatusBadge(false));
    }

    function bindEvents() {
        dom().btnImport.addEventListener("click", importProject);
        dom().btnRefresh.addEventListener("click", refreshProjects);
        dom().btnAnalyze.addEventListener("click", startAnalysis);
        dom().btnCancel.addEventListener("click", cancelAnalysis);
        if (dom().btnResume) dom().btnResume.addEventListener("click", resumeAnalysis);
        $("#btn-reload-results").addEventListener("click", () => {
            if (selectedProjectId) loadResultsForProject(selectedProjectId);
        });
        ["csv", "json", "html", "pdf"].forEach((fmt) => {
            const button = $(`#btn-export-${fmt}`);
            if (button) button.addEventListener("click", () => downloadExport(fmt));
        });
        const datasetButton = $("#btn-export-dataset");
        if (datasetButton) {
            datasetButton.addEventListener("click", () => {
                if (!currentSessionId) {
                    toast("Run an analysis before exporting the selected dataset.", "info");
                    return;
                }
                const outputDir = window.prompt("Enter an output directory for the selected images:");
                if (!outputDir) return;
                api(`/api/results/${encodeURIComponent(currentSessionId)}/export-dataset`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ output_dir: outputDir }),
                }).then((result) => {
                    toast(`Exported ${result.exported_count} selected images.`, "success");
                }).catch((err) => toast(`Dataset export failed: ${err.message}`, "error"));
            });
        }
        const sessionExportButton = $("#btn-export-session");
        if (sessionExportButton) {
            sessionExportButton.addEventListener("click", () => {
                if (!currentSessionId) {
                    toast("Run an analysis before saving a session.", "info");
                    return;
                }
                fetch(`/api/results/${encodeURIComponent(currentSessionId)}/session-export`)
                    .then((resp) => {
                        if (!resp.ok) throw new Error(`Session export failed (${resp.status})`);
                        return resp.blob();
                    })
                    .then((blob) => {
                        const link = document.createElement("a");
                        link.href = URL.createObjectURL(blob);
                        link.download = `${currentSessionId}_session.json`;
                        document.body.appendChild(link);
                        link.click();
                        link.remove();
                        toast("Session snapshot saved.", "success");
                    })
                    .catch((err) => toast(err.message, "error"));
            });
        }
        const sessionImportFile = $("#session-import-file");
        const sessionImportButton = $("#btn-import-session");
        if (sessionImportButton && sessionImportFile) {
            sessionImportButton.addEventListener("click", () => sessionImportFile.click());
            sessionImportFile.addEventListener("change", () => {
                const file = sessionImportFile.files && sessionImportFile.files[0];
                if (!file) return;
                file.text().then((text) => {
                    const snapshot = JSON.parse(text);
                    return api("/api/results/session-import", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(snapshot),
                    });
                }).then((result) => {
                    toast("Session snapshot loaded.", "success");
                    refreshProjects();
                    loadResults(result.session_id);
                }).catch((err) => toast(`Session import failed: ${err.message}`, "error"));
            });
        }
        $("#btn-export-clipboard").addEventListener("click", () => {
            if (!currentResults || !currentResults.selected_subset?.length) {
                toast("No selected paths to export.", "info");
                return;
            }
            const text = currentResults.selected_subset.join("\n");
            navigator.clipboard.writeText(text).then(() => {
                toast("Paths copied to clipboard!", "success");
            }).catch(() => {
                toast("Clipboard write failed — check browser permissions.", "error");
            });
        });

        // Allow Enter key in path input
        dom().projectPath.addEventListener("keydown", (e) => {
            if (e.key === "Enter") importProject();
        });
    }

    function init() {
        bindEvents();
        checkServer();
        refreshProjects();

        // Re-check server status every 10s
        setInterval(checkServer, 10000);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
