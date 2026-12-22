(() => {
  "use strict";

  const state = {
    metadata: null,
    lastPrediction: null,
    defaultValues: null,
    camera: { yaw: 0.62, pitch: 0.36, zoom: 1.0 },
    dragging: false,
    lastPointer: { x: 0, y: 0 },
    projectedPoints: [],
  };

  const els = {
    form: document.getElementById("predictForm"),
    predictBtn: document.getElementById("predictBtn"),
    predictBtnText: document.getElementById("predictBtnText"),
    btnSpinner: document.getElementById("btnSpinner"),
    formError: document.getElementById("formError"),
    resetBtn: document.getElementById("resetBtn"),
    presetList: document.getElementById("presetList"),
    footerMeta: document.getElementById("footerMeta"),
    emptyState: document.getElementById("emptyState"),
    resultContent: document.getElementById("resultContent"),
    resultHero: document.getElementById("resultHero"),
    retentionSection: document.getElementById("retentionSection"),
    visualSection: document.getElementById("visualSection"),
    playbookSection: document.getElementById("playbookSection"),
    comparisonSection: document.getElementById("comparisonSection"),
    resSwatch: document.getElementById("resSwatch"),
    pbSwatch: document.getElementById("pbSwatch"),
    resClusterBadge: document.getElementById("resClusterBadge"),
    resFitBadge: document.getElementById("resFitBadge"),
    resClusterName: document.getElementById("resClusterName"),
    resClusterDesc: document.getElementById("resClusterDesc"),
    resProximity: document.getElementById("resProximity"),
    resNearestDist: document.getElementById("resNearestDist"),
    resMargin: document.getElementById("resMargin"),
    resPcaCoords: document.getElementById("resPcaCoords"),
    resShare: document.getElementById("resShare"),
    churnBadge: document.getElementById("churnBadge"),
    churnScore: document.getElementById("churnScore"),
    churnAction: document.getElementById("churnAction"),
    churnDrivers: document.getElementById("churnDrivers"),
    distanceBars: document.getElementById("distanceBars"),
    resChannels: document.getElementById("resChannels"),
    resTips: document.getElementById("resTips"),
    resTraits: document.getElementById("resTraits"),
    comparisonList: document.getElementById("comparisonList"),
    pcaCanvas: document.getElementById("pcaCanvas"),
    pcaTooltip: document.getElementById("pcaTooltip"),
    pcaLegend: document.getElementById("pcaLegend"),
    resetViewBtn: document.getElementById("resetViewBtn"),
    kpiStrip: document.getElementById("kpiStrip"),
    shareStackedBar: document.getElementById("shareStackedBar"),
    shareLegend: document.getElementById("shareLegend"),
    clusterCardsGrid: document.getElementById("clusterCardsGrid"),
    clusterTable: document.getElementById("clusterTable"),
    pipelineStrip: document.getElementById("pipelineStrip"),
    findingsGrid: document.getElementById("findingsGrid"),
    strategyTable: document.getElementById("strategyTable"),
  };

  function fmtCurrency(v) {
    return "$" + Math.round(Number(v) || 0).toLocaleString("en-US");
  }

  function fmtNum(v, decimals = 1) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getCluster(clusterId) {
    return state.metadata?.clusters.find((c) => c.id === clusterId) || null;
  }

  function getClusterColor(clusterId) {
    return getCluster(clusterId)?.color || "#545049";
  }

  function switchTab(target) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === target);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${target}`);
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (target === "predictor" && state.lastPrediction) {
      requestAnimationFrame(drawPcaScene);
    }
  }

  function initNavigation() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-nav]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        switchTab(el.dataset.nav);
      });
    });
  }

  function initChoices() {
    document.querySelectorAll(".choice-row").forEach((group) => {
      const field = group.dataset.field;
      const hidden = document.getElementById(field);
      group.querySelectorAll(".choice-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          group.querySelectorAll(".choice-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          if (hidden) hidden.value = btn.dataset.value;
        });
      });
    });
  }

  function setFormValues(values) {
    Object.entries(values).forEach(([key, val]) => {
      const input = document.getElementById(key);
      if (!input) return;
      input.value = String(val);
      const group = document.querySelector(`.choice-row[data-field="${key}"]`);
      if (group) {
        group.querySelectorAll(".choice-btn").forEach((btn) => {
          btn.classList.toggle("active", btn.dataset.value === String(val));
        });
      }
    });
  }

  function readFormValues() {
    const fd = new FormData(els.form);
    return {
      income: Number(fd.get("income")),
      age: Number(fd.get("age")),
      education: String(fd.get("education")),
      living_with: String(fd.get("living_with")),
      total_kids: Number(fd.get("total_kids")),
      total_spending: Number(fd.get("total_spending")),
      recency: Number(fd.get("recency")),
      customer_tenure_days: Number(fd.get("customer_tenure_days")),
      num_deals_purchases: Number(fd.get("num_deals_purchases")),
      num_web_purchases: Number(fd.get("num_web_purchases")),
      num_catalog_purchases: Number(fd.get("num_catalog_purchases")),
      num_store_purchases: Number(fd.get("num_store_purchases")),
      num_web_visits_month: Number(fd.get("num_web_visits_month")),
      complain: Number(fd.get("complain")),
      response: Number(fd.get("response")),
    };
  }

  function renderPresets() {
    els.presetList.innerHTML = "";
    (state.metadata?.presets || []).forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.innerHTML = `
        <span class="preset-dot" style="background:${getClusterColor(preset.cluster_hint)}"></span>
        <span>${esc(preset.label)}</span>
      `;
      btn.addEventListener("click", () => {
        setFormValues(preset.values);
        runPrediction();
      });
      els.presetList.appendChild(btn);
    });
  }

  function renderLegend() {
    const parts = state.metadata.clusters.map(
      (c) => `
      <span class="legend-item">
        <span class="legend-swatch" style="background:${c.color}"></span>
        <span>C${c.id} ${esc(c.short_name)}</span>
      </span>`
    );
    parts.push(`
      <span class="legend-item">
        <strong style="color:#191817;font-size:0.86rem;line-height:1;">★</strong>
        <span>Current profile</span>
      </span>
    `);
    els.pcaLegend.innerHTML = parts.join("");
  }

  function renderOverview() {
    const m = state.metadata;
    const p = m.pipeline_summary || {};
    els.kpiStrip.innerHTML = `
      <div class="sum-cell">
        <div class="sum-label">Modeled Customers</div>
        <div class="sum-value">${m.dataset_size.toLocaleString("en-US")}</div>
        <div class="sum-note">From ${(p.raw_records || 2240).toLocaleString("en-US")} raw records</div>
      </div>
      <div class="sum-cell">
        <div class="sum-label">Discovered Segments</div>
        <div class="sum-value">${m.n_clusters}</div>
        <div class="sum-note">Ward Agglomerative Linkage</div>
      </div>
      <div class="sum-cell">
        <div class="sum-label">PCA Variance Kept</div>
        <div class="sum-value">${fmtNum(m.pca_total_variance_pct, 1)}%</div>
        <div class="sum-note">${m.pca_variance_ratio.map((v) => `${v.toFixed(1)}%`).join(" / ")}</div>
      </div>
      <div class="sum-cell">
        <div class="sum-label">Model Inputs</div>
        <div class="sum-value">${m.n_features}</div>
        <div class="sum-note">Scaled numeric + one-hot features</div>
      </div>
    `;

    els.shareStackedBar.innerHTML = m.clusters
      .map(
        (c) =>
          `<div class="stacked-seg" style="width:${c.share_pct}%;background:${c.color}" title="C${c.id}: ${esc(c.name)} (${c.count} customers)">${c.share_pct >= 12 ? `${c.share_pct}%` : ""}</div>`
      )
      .join("");

    els.shareLegend.innerHTML = m.clusters
      .map(
        (c) => `
        <span class="legend-item">
          <span class="legend-swatch" style="background:${c.color};border-radius:2px;"></span>
          <span><strong>C${c.id} ${esc(c.short_name)}</strong> — ${c.count.toLocaleString("en-US")} (${c.share_pct}%)</span>
        </span>`
      )
      .join("");

    els.clusterCardsGrid.innerHTML = m.clusters
      .map((c) => {
        const s = c.stats || {};
        return `
        <article class="seg-card" style="border-top-color:${c.color}">
          <div class="sc-top">
            <div>
              <div class="kicker-line" style="margin-bottom:2px;">
                <span class="swatch-square" style="background:${c.color}"></span>
                <span>Cluster ${c.id} · ${esc(c.badge)}</span>
              </div>
              <h3>${esc(c.name)}</h3>
            </div>
            <div class="sc-count">
              <strong>${c.count.toLocaleString("en-US")}</strong>
              <span>${c.share_pct}% of base</span>
            </div>
          </div>
          <p class="sc-desc">${esc(c.description)}</p>
          <div class="sc-metrics">
            <div class="sc-metric"><span>Income</span><strong>${fmtCurrency(s.Income)}</strong></div>
            <div class="sc-metric"><span>Total spend</span><strong>${fmtCurrency(s.Total_spneding)}</strong></div>
            <div class="sc-metric"><span>Response</span><strong>${fmtNum((s.Response || 0) * 100, 1)}%</strong></div>
            <div class="sc-metric"><span>Kids</span><strong>${fmtNum(s.total_kids, 2)}</strong></div>
          </div>
          <p class="sc-focus"><strong>Strategic focus:</strong> ${esc(c.retention_focus)}</p>
          <div class="channel-row">
            ${c.recommended_channels.map((ch) => `<span class="channel-tag">${esc(ch)}</span>`).join("")}
          </div>
        </article>`;
      })
      .join("");

    const rows = [
      ["Customers", (c) => c.count.toLocaleString("en-US"), () => m.dataset_size.toLocaleString("en-US")],
      ["Avg Income", (c) => fmtCurrency(c.stats.Income), (o) => fmtCurrency(o.Income)],
      ["Avg Total Spending", (c) => fmtCurrency(c.stats.Total_spneding), (o) => fmtCurrency(o.Total_spneding)],
      ["Avg Age", (c) => `${fmtNum(c.stats.age, 1)} yrs`, (o) => `${fmtNum(o.age, 1)} yrs`],
      ["Avg Recency", (c) => `${fmtNum(c.stats.Recency, 1)} d`, (o) => `${fmtNum(o.Recency, 1)} d`],
      ["Avg Tenure", (c) => `${Math.round(c.stats.customer_tenure_days)} d`, (o) => `${Math.round(o.customer_tenure_days)} d`],
      ["Total Kids", (c) => fmtNum(c.stats.total_kids, 2), (o) => fmtNum(o.total_kids, 2)],
      ["Web Purchases", (c) => fmtNum(c.stats.NumWebPurchases, 1), (o) => fmtNum(o.NumWebPurchases, 1)],
      ["Store Purchases", (c) => fmtNum(c.stats.NumStorePurchases, 1), (o) => fmtNum(o.NumStorePurchases, 1)],
      ["Catalog Purchases", (c) => fmtNum(c.stats.NumCatalogPurchases, 1), (o) => fmtNum(o.NumCatalogPurchases, 1)],
      ["Deal Purchases", (c) => fmtNum(c.stats.NumDealsPurchases, 1), (o) => fmtNum(o.NumDealsPurchases, 1)],
      ["Web Visits / Mo", (c) => fmtNum(c.stats.NumWebVisitsMonth, 1), (o) => fmtNum(o.NumWebVisitsMonth, 1)],
      ["Response Rate", (c) => `${fmtNum(c.stats.Response * 100, 1)}%`, (o) => `${fmtNum(o.Response * 100, 1)}%`],
    ];

    els.clusterTable.innerHTML = `
      <thead>
        <tr>
          <th>Metric</th>
          ${m.clusters
            .map(
              (c) => `<th><span class="swatch-square" style="display:inline-block;background:${c.color};margin-right:6px;"></span>C${c.id} ${esc(c.short_name)}</th>`
            )
            .join("")}
          <th>All Customers</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            ([label, fn, oFn]) => `
          <tr>
            <td><strong>${esc(label)}</strong></td>
            ${m.clusters.map((c) => `<td>${fn(c)}</td>`).join("")}
            <td style="color:#847e74;">${oFn(m.overall_stats)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
  }

  function renderCaseStudy() {
    const m = state.metadata;
    const p = m.pipeline_summary || {};
    const c0 = getCluster(0);
    const c1 = getCluster(1);
    const c2 = getCluster(2);
    const c3 = getCluster(3);

    const outliersRemoved = (p.age_outliers_removed || 3) + (p.income_outliers_removed || 1);
    els.pipelineStrip.innerHTML = [
      ["01", (p.raw_records || 2240).toLocaleString("en-US"), "Raw records", `${p.raw_attributes || 22} customer attributes`],
      ["02", `-${(p.null_rows_removed || 24) + outliersRemoved}`, "Cleaning", `${p.null_rows_removed || 24} nulls · ${outliersRemoved} outliers removed`],
      ["03", `${p.encoded_features || 18}`, "Engineered features", "Age, tenure, spend, kids, OHE"],
      ["04", `${fmtNum(m.pca_total_variance_pct, 1)}%`, "3D PCA variance", `${m.pca_variance_ratio.map((v) => `${v.toFixed(1)}%`).join(" · ")}`],
      ["05", `k = ${m.n_clusters}`, "Ward clustering", `${m.dataset_size.toLocaleString("en-US")} customers grouped`],
    ]
      .map(
        ([idx, num, label, desc]) => `
      <div class="pipe-step">
        <div class="pipe-idx">${idx}</div>
        <div class="pipe-num">${num}</div>
        <div class="pipe-label">${label}</div>
        <div class="pipe-desc">${desc}</div>
      </div>`
      )
      .join("");

    const respRatio = (c3.stats.Response / c0.stats.Response).toFixed(1);
    const highValShare = (c1.share_pct + c3.share_pct).toFixed(1);
    els.findingsGrid.innerHTML = `
      <div class="finding-card">
        <div class="finding-metric" style="color:${c3.color}">${respRatio}×</div>
        <h3>Response efficiency gap</h3>
        <p>Solo Champions (C3) accept campaigns at <strong>${fmtNum(c3.stats.Response * 100, 1)}%</strong> versus just <strong>${fmtNum(c0.stats.Response * 100, 1)}%</strong> in Value Families (C0) — generic blasts misallocate budget.</p>
      </div>
      <div class="finding-card">
        <div class="finding-metric" style="color:${c1.color}">${highValShare}%</div>
        <h3>High-value customer core</h3>
        <p>Clusters C1 and C3 make up ${highValShare}% of customers (${c1.count + c3.count} shoppers) yet spend roughly <strong>$1,180–$1,200</strong> each — nearly 6× more than budget segments.</p>
      </div>
      <div class="finding-card">
        <div class="finding-metric" style="color:${c2.color}">${fmtNum(c2.stats.NumWebVisitsMonth, 1)} / mo</div>
        <h3>Window-shopping opportunity</h3>
        <p>Budget Solo shoppers (C2) visit the website more than any other group (${fmtNum(c2.stats.NumWebVisitsMonth, 1)} visits/month) while spending only ${fmtCurrency(c2.stats.Total_spneding)} — ideal for cart-recovery prompts.</p>
      </div>
      <div class="finding-card">
        <div class="finding-metric" style="color:${c0.color}">${c0.share_pct}%</div>
        <h3>Volume retention segment</h3>
        <p>Value Families (C0) is SmartCart's largest group (${c0.count} households). Protecting loyalty here relies on family bundles and pay-cycle promotions rather than luxury upsells.</p>
      </div>
    `;

    els.strategyTable.innerHTML = `
      <thead>
        <tr>
          <th>Segment</th>
          <th>Profile</th>
          <th>Primary Channel</th>
          <th>Marketing &amp; Retention Decision</th>
        </tr>
      </thead>
      <tbody>
        ${m.clusters
          .map(
            (c) => `
          <tr>
            <td><strong><span class="swatch-square" style="display:inline-block;background:${c.color};margin-right:6px;"></span>C${c.id} ${esc(c.name)}</strong></td>
            <td>${c.share_pct}% · ${fmtCurrency(c.stats.Income)} inc · ${fmtNum(c.stats.Response * 100, 1)}% resp</td>
            <td>${esc(c.recommended_channels.join(", "))}</td>
            <td>${esc(c.retention_focus)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
  }

  function renderPrediction(data) {
    state.lastPrediction = data;
    const p = data.profile;

    els.emptyState.hidden = true;
    els.resultContent.hidden = false;
    els.retentionSection.hidden = false;
    els.visualSection.hidden = false;
    els.playbookSection.hidden = false;
    els.comparisonSection.hidden = false;

    els.resultHero.style.borderLeftColor = p.color;
    els.resSwatch.style.background = p.color;
    els.resClusterBadge.textContent = `Cluster ${data.cluster_id} · ${p.badge}`;
    els.resFitBadge.textContent = data.fit_label;
    els.resClusterName.textContent = p.name;
    els.resClusterDesc.textContent = p.description;
    els.resProximity.textContent = `${fmtNum(data.proximity_pct, 1)}%`;
    els.resProximity.style.color = p.color;
    els.resNearestDist.textContent = fmtNum(data.nearest_distance, 3);
    els.resMargin.textContent = `+${fmtNum(data.margin_gap, 3)}`;
    els.resPcaCoords.textContent = data.pca_coordinates.map((v) => v.toFixed(2)).join(", ");
    els.resShare.textContent = `${p.share_pct}% (${p.count.toLocaleString("en-US")})`;

    // Churn / retention signal
    if (data.churn_risk) {
      const cr = data.churn_risk;
      els.churnBadge.textContent = cr.level;
      els.churnBadge.className = `ret-badge ${cr.tone}`;
      els.churnScore.textContent = `${cr.score} / 100 risk index`;
      els.churnAction.textContent = cr.action;
      els.churnDrivers.innerHTML = cr.drivers.map((d) => `<li>${esc(d)}</li>`).join("");
    }

    // Distance rows
    const maxDist = Math.max(...data.distances.map((d) => d.distance), 1);
    els.distanceBars.innerHTML = data.distances
      .map((d) => {
        const w = Math.max(6, Math.min(100, (d.distance / maxDist) * 100));
        return `
        <div>
          <div class="dist-row-head">
            <span class="dist-label">
              <span class="dot" style="background:${d.color}"></span>
              <span>C${d.cluster_id} ${esc(d.short_name)}</span>
              ${d.is_assigned ? `<em>Nearest</em>` : ""}
            </span>
            <span class="dist-val">${d.distance.toFixed(3)} · ${d.proximity_pct.toFixed(1)}%</span>
          </div>
          <div class="hairline-track">
            <div class="hairline-fill" style="width:${w}%;background:${d.color};opacity:${d.is_assigned ? 1 : 0.35}"></div>
          </div>
        </div>`;
      })
      .join("");

    // Highlighted Recommended Marketing Play
    els.playbookSection.style.borderColor = p.border;
    els.playbookSection.style.borderLeftColor = p.color;
    els.playbookSection.style.background = p.soft_bg;
    if (els.pbSwatch) els.pbSwatch.style.background = p.color;

    els.resChannels.innerHTML = p.recommended_channels
      .map((ch) => `<span class="channel-tag" style="background:${p.color};border-color:${p.color};">${esc(ch)}</span>`)
      .join("");
    els.resTips.innerHTML = p.marketing_tips
      .map(
        (t, idx) => `
        <div class="action-card">
          <span class="action-num" style="color:${p.color}">${String(idx + 1).padStart(2, "0")}</span>
          <p class="action-text">${esc(t)}</p>
        </div>`
      )
      .join("");
    els.resTraits.innerHTML = p.traits.map((t) => `<li>${esc(t)}</li>`).join("");

    // Comparison
    els.comparisonList.innerHTML = data.comparison
      .map((item) => {
        const isCurr = item.format === "currency";
        const custTxt = isCurr ? fmtCurrency(item.customer) : fmtNum(item.customer, 1);
        const avgTxt = isCurr ? fmtCurrency(item.cluster_avg) : fmtNum(item.cluster_avg, 1);
        const maxRef = Math.max(item.customer, item.cluster_avg, item.overall_avg, 1) * 1.15;
        const custPct = Math.min(100, Math.max(2, (item.customer / maxRef) * 100));
        const avgPct = Math.min(98, Math.max(2, (item.cluster_avg / maxRef) * 100));
        const delta = item.delta_pct;
        const cls = Math.abs(delta) < 5 ? "" : delta > 0 ? "pos" : "neg";
        const sign = delta > 0 ? "+" : "";
        return `
        <div class="comp-item">
          <div class="comp-head">
            <strong>${esc(item.label)}</strong>
            <span class="comp-delta ${cls}">${sign}${delta.toFixed(0)}%</span>
          </div>
          <div class="comp-sub">
            <span>Profile: ${custTxt}</span>
            <span>Segment avg: ${avgTxt}</span>
          </div>
          <div class="comp-track">
            <div class="comp-fill" style="width:${custPct}%;background:${p.color}"></div>
            <div class="comp-tick" style="left:${avgPct}%"></div>
          </div>
        </div>`;
      })
      .join("");

    requestAnimationFrame(drawPcaScene);
  }

  /* Warm editorial 3D PCA canvas */
  function project3D(x, y, z, w, h) {
    const { yaw, pitch, zoom } = state.camera;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const x1 = x * cosY - z * sinY;
    const z1 = x * sinY + z * cosY;
    const y2 = y * cosP - z1 * sinP;
    const z2 = y * sinP + z1 * cosP;

    const fov = 9.5;
    const scale = Math.min(w, h) * 0.145 * zoom * (fov / (fov + z2));
    return { sx: w / 2 + x1 * scale, sy: h / 2 - y2 * scale, depth: z2 };
  }

  function drawStar(ctx, cx, cy, outerR, innerR, color) {
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const r = i % 2 === 0 ? outerR : innerR;
      const a = (Math.PI / 5) * i - Math.PI / 2;
      const px = cx + Math.cos(a) * r;
      const py = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = "#191817";
    ctx.stroke();
    ctx.restore();
  }

  function drawPcaScene() {
    const canvas = els.pcaCanvas;
    if (!canvas || !state.metadata) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, rect.width || 460);
    const h = Math.max(220, rect.height || 275);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Subtle paper axes
    const origin = project3D(0, 0, 0, w, h);
    ctx.strokeStyle = "rgba(84, 80, 73, 0.22)";
    ctx.lineWidth = 1;
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#847e74";
    [
      [[3.6, 0, 0], "PC1"],
      [[0, 3.2, 0], "PC2"],
      [[0, 0, 3.2], "PC3"],
    ].forEach(([vec, label]) => {
      const pt = project3D(vec[0], vec[1], vec[2], w, h);
      ctx.beginPath();
      ctx.moveTo(origin.sx, origin.sy);
      ctx.lineTo(pt.sx, pt.sy);
      ctx.stroke();
      ctx.fillText(label, pt.sx + 4, pt.sy + 3);
    });

    const items = [];
    state.metadata.scatter_sample.forEach((pt) => {
      const pr = project3D(pt.x, pt.y, pt.z, w, h);
      items.push({
        type: "sample",
        sx: pr.sx,
        sy: pr.sy,
        depth: pr.depth,
        color: getClusterColor(pt.c),
        label: `C${pt.c} · ${fmtCurrency(pt.inc)} · Spend ${fmtCurrency(pt.spd)}`,
      });
    });

    state.metadata.clusters.forEach((c) => {
      const pr = project3D(c.centroid[0], c.centroid[1], c.centroid[2], w, h);
      items.push({
        type: "centroid",
        id: c.id,
        sx: pr.sx,
        sy: pr.sy,
        depth: pr.depth,
        color: c.color,
        label: `Centroid C${c.id}: ${c.name}`,
      });
    });

    let custPr = null;
    if (state.lastPrediction) {
      const [px, py, pz] = state.lastPrediction.pca_coordinates;
      custPr = project3D(px, py, pz, w, h);
      const target = getCluster(state.lastPrediction.cluster_id);
      if (target) {
        const cp = project3D(target.centroid[0], target.centroid[1], target.centroid[2], w, h);
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = target.color;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(custPr.sx, custPr.sy);
        ctx.lineTo(cp.sx, cp.sy);
        ctx.stroke();
        ctx.restore();
      }
    }

    items.sort((a, b) => b.depth - a.depth);
    state.projectedPoints = [];

    items.forEach((it) => {
      if (it.type === "sample") {
        ctx.beginPath();
        ctx.arc(it.sx, it.sy, 2.9, 0, Math.PI * 2);
        ctx.fillStyle = it.color;
        ctx.globalAlpha = 0.4;
        ctx.fill();
        ctx.globalAlpha = 1;
        state.projectedPoints.push({ sx: it.sx, sy: it.sy, r: 5, label: it.label });
      } else {
        ctx.save();
        ctx.translate(it.sx, it.sy);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = it.color;
        ctx.strokeStyle = "#faf9f6";
        ctx.lineWidth = 1.8;
        ctx.fillRect(-5.5, -5.5, 11, 11);
        ctx.strokeRect(-5.5, -5.5, 11, 11);
        ctx.restore();

        ctx.font = "700 10px 'Segoe UI', system-ui, sans-serif";
        ctx.fillStyle = "#191817";
        ctx.fillText(`C${it.id}`, it.sx + 9, it.sy + 3);
        state.projectedPoints.push({ sx: it.sx, sy: it.sy, r: 10, label: it.label });
      }
    });

    if (custPr && state.lastPrediction) {
      drawStar(ctx, custPr.sx, custPr.sy, 10.5, 4.5, state.lastPrediction.profile.color);
      state.projectedPoints.push({
        sx: custPr.sx,
        sy: custPr.sy,
        r: 13,
        label: `Current profile → C${state.lastPrediction.cluster_id} (${state.lastPrediction.profile.short_name})`,
      });
    }

    ctx.restore();
  }

  function initCanvas() {
    const canvas = els.pcaCanvas;
    canvas.addEventListener("pointerdown", (e) => {
      state.dragging = true;
      state.lastPointer = { x: e.clientX, y: e.clientY };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (state.dragging) {
        const dx = e.clientX - state.lastPointer.x;
        const dy = e.clientY - state.lastPointer.y;
        state.lastPointer = { x: e.clientX, y: e.clientY };
        state.camera.yaw += dx * 0.011;
        state.camera.pitch = Math.max(-1.25, Math.min(1.25, state.camera.pitch + dy * 0.011));
        drawPcaScene();
        els.pcaTooltip.hidden = true;
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let hit = null;
      let best = 14;
      for (let i = state.projectedPoints.length - 1; i >= 0; i--) {
        const pt = state.projectedPoints[i];
        const d = Math.hypot(mx - pt.sx, my - pt.sy);
        if (d < Math.max(pt.r, 8) && d < best) {
          best = d;
          hit = pt;
        }
      }
      if (hit) {
        els.pcaTooltip.hidden = false;
        els.pcaTooltip.textContent = hit.label;
        els.pcaTooltip.style.left = `${Math.min(rect.width - 175, Math.max(8, mx + 12))}px`;
        els.pcaTooltip.style.top = `${Math.max(8, my - 28)}px`;
      } else {
        els.pcaTooltip.hidden = true;
      }
    });
    canvas.addEventListener("pointerup", () => { state.dragging = false; });
    canvas.addEventListener("pointerleave", () => {
      state.dragging = false;
      els.pcaTooltip.hidden = true;
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        state.camera.zoom = Math.max(0.65, Math.min(2.2, state.camera.zoom - e.deltaY * 0.0008));
        drawPcaScene();
      },
      { passive: false }
    );
    els.resetViewBtn.addEventListener("click", () => {
      state.camera = { yaw: 0.62, pitch: 0.36, zoom: 1.0 };
      drawPcaScene();
    });
    window.addEventListener("resize", () => {
      if (state.lastPrediction) drawPcaScene();
    });
  }

  async function runPrediction() {
    els.formError.hidden = true;
    els.predictBtn.disabled = true;
    els.btnSpinner.hidden = false;
    els.predictBtnText.textContent = "Classifying…";

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readFormValues()),
      });
      const data = await res.json();
      if (!res.ok) {
        const msg =
          typeof data.detail === "string"
            ? data.detail
            : Array.isArray(data.detail)
            ? data.detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join(" · ")
            : "Prediction failed. Please check your input values.";
        throw new Error(msg);
      }
      renderPrediction(data);
    } catch (err) {
      els.formError.textContent = err.message || "Unable to reach ClusterIQ API.";
      els.formError.hidden = false;
    } finally {
      els.predictBtn.disabled = false;
      els.btnSpinner.hidden = true;
      els.predictBtnText.textContent = "Classify Customer";
    }
  }

  async function init() {
    initNavigation();
    initChoices();
    initCanvas();
    state.defaultValues = readFormValues();

    els.form.addEventListener("submit", (e) => {
      e.preventDefault();
      runPrediction();
    });
    els.resetBtn.addEventListener("click", () => {
      setFormValues(state.defaultValues);
      els.formError.hidden = true;
    });

    try {
      const res = await fetch("/api/clusters");
      if (!res.ok) throw new Error("Failed to load model metadata.");
      state.metadata = await res.json();

      els.footerMeta.textContent = `${state.metadata.algorithm} · PCA ${fmtNum(state.metadata.pca_total_variance_pct, 1)}% variance`;

      renderPresets();
      renderLegend();
      renderOverview();
      renderCaseStudy();

      await runPrediction();
    } catch (err) {
      els.formError.textContent = err.message || "Failed to initialize ClusterIQ.";
      els.formError.hidden = false;
    }
  }

  init();
})();
