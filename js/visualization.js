/**
 * Visualization Module - Custom Canvas & SVG rendering for ROC Curves,
 * Confusion Matrix Heatmaps, Feature Importances, and Residual Charts.
 */

class MLVisualizer {
  // --- 1. RENDER CONFUSION MATRIX HEATMAP ---
  static renderConfusionMatrix(containerId, matrix, targetLabels = { 0: "Class 0", 1: "Class 1" }) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const { tp, fp, tn, fn } = matrix;
    const total = tp + fp + tn + fn || 1;

    const percent = val => ((val / total) * 100).toFixed(1) + "%";

    container.innerHTML = `
      <div class="confusion-matrix-wrapper">
        <div class="cm-header-row">
          <div class="cm-corner">Actual \\ Predicted</div>
          <div class="cm-col-label">Predicted <strong>${targetLabels[0] || 'Negative'}</strong></div>
          <div class="cm-col-label">Predicted <strong>${targetLabels[1] || 'Positive'}</strong></div>
        </div>
        
        <div class="cm-body-row">
          <div class="cm-row-label">Actual <strong>${targetLabels[0] || 'Negative'}</strong></div>
          <div class="cm-cell true-neg" style="--intensity: ${tn / total}">
            <span class="cm-title">True Negative (TN)</span>
            <span class="cm-value">${tn}</span>
            <span class="cm-percent">${percent(tn)}</span>
          </div>
          <div class="cm-cell false-pos" style="--intensity: ${fp / total}">
            <span class="cm-title">False Positive (FP)</span>
            <span class="cm-value">${fp}</span>
            <span class="cm-percent">${percent(fp)}</span>
          </div>
        </div>

        <div class="cm-body-row">
          <div class="cm-row-label">Actual <strong>${targetLabels[1] || 'Positive'}</strong></div>
          <div class="cm-cell false-neg" style="--intensity: ${fn / total}">
            <span class="cm-title">False Negative (FN)</span>
            <span class="cm-value">${fn}</span>
            <span class="cm-percent">${percent(fn)}</span>
          </div>
          <div class="cm-cell true-pos" style="--intensity: ${tp / total}">
            <span class="cm-title">True Positive (TP)</span>
            <span class="cm-value">${tp}</span>
            <span class="cm-percent">${percent(tp)}</span>
          </div>
        </div>
      </div>
    `;
  }

  // --- 2. RENDER INTERACTIVE ROC CURVE ---
  static renderROCCurve(canvasId, rocPoints, aucScore) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const width = canvas.width = canvas.parentElement.clientWidth || 450;
    const height = canvas.height = 300;

    const margin = { top: 30, right: 30, bottom: 45, left: 55 };
    const chartW = width - margin.left - margin.right;
    const chartH = height - margin.top - margin.bottom;

    // Clear Canvas
    ctx.clearRect(0, 0, width, height);

    // Background Grid
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const x = margin.left + (chartW * i) / 5;
      const y = margin.top + (chartH * i) / 5;
      
      // Vertical grid
      ctx.beginPath();
      ctx.moveTo(x, margin.top);
      ctx.lineTo(x, margin.top + chartH);
      ctx.stroke();

      // Horizontal grid
      ctx.beginPath();
      ctx.moveTo(margin.left, y);
      ctx.lineTo(margin.left + chartW, y);
      ctx.stroke();
    }

    // Baseline (Random Guess line 45 degree)
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
    ctx.beginPath();
    ctx.moveTo(margin.left, margin.top + chartH);
    ctx.lineTo(margin.left + chartW, margin.top);
    ctx.stroke();
    ctx.restore();

    // Fill AUC Area under curve
    if (rocPoints && rocPoints.length > 0) {
      ctx.beginPath();
      ctx.moveTo(margin.left, margin.top + chartH);

      rocPoints.forEach(p => {
        const x = margin.left + p.fpr * chartW;
        const y = margin.top + chartH - p.tpr * chartH;
        ctx.lineTo(x, y);
      });

      ctx.lineTo(margin.left + chartW, margin.top + chartH);
      ctx.closePath();

      const gradient = ctx.createLinearGradient(0, margin.top, 0, margin.top + chartH);
      gradient.addColorStop(0, "rgba(56, 189, 248, 0.35)");
      gradient.addColorStop(1, "rgba(56, 189, 248, 0.02)");
      ctx.fillStyle = gradient;
      ctx.fill();

      // Draw ROC Line
      ctx.beginPath();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#38bdf8";

      rocPoints.forEach((p, idx) => {
        const x = margin.left + p.fpr * chartW;
        const y = margin.top + chartH - p.tpr * chartH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Axes Labels & Title
    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("False Positive Rate (1 - Specificity)", margin.left + chartW / 2, height - 10);

    ctx.save();
    ctx.translate(18, margin.top + chartH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("True Positive Rate (Sensitivity)", 0, 0);
    ctx.restore();

    // AUC Badge text inside chart
    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 13px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`AUC = ${aucScore.toFixed(3)}`, width - margin.right - 10, margin.top + 20);
  }

  // --- 3. RENDER FEATURE IMPORTANCE BAR CHART ---
  static renderFeatureImportance(containerId, importances, featureNames) {
    const container = document.getElementById(containerId);
    if (!container) return;

    if (!importances || importances.length === 0) {
      container.innerHTML = `<p class="muted">No feature importance data available.</p>`;
      return;
    }

    const sorted = importances
      .map(item => ({
        name: featureNames[item.index] || `Feature ${item.index + 1}`,
        score: item.importance
      }))
      .sort((a, b) => b.score - a.score);

    let html = `<div class="feature-importance-list">`;
    sorted.forEach(feat => {
      const pct = (feat.score * 100).toFixed(1);
      html += `
        <div class="fi-item">
          <div class="fi-header">
            <span class="fi-name">${feat.name}</span>
            <span class="fi-score">${pct}%</span>
          </div>
          <div class="fi-bar-bg">
            <div class="fi-bar-fill" style="width: ${pct}%"></div>
          </div>
        </div>
      `;
    });
    html += `</div>`;

    container.innerHTML = html;
  }

  // --- 4. RENDER REGRESSION ACTUAL VS PREDICTED SCATTER PLOT ---
  static renderActualVsPredicted(canvasId, y_true, y_pred) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const width = canvas.width = canvas.parentElement.clientWidth || 450;
    const height = canvas.height = 300;

    const margin = { top: 30, right: 30, bottom: 45, left: 55 };
    const chartW = width - margin.left - margin.right;
    const chartH = height - margin.top - margin.bottom;

    ctx.clearRect(0, 0, width, height);

    const allY = [...y_true, ...y_pred];
    const minVal = Math.min(...allY) * 0.9;
    const maxVal = Math.max(...allY) * 1.1;

    // Grid Lines
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const x = margin.left + (chartW * i) / 5;
      const y = margin.top + (chartH * i) / 5;
      ctx.beginPath(); ctx.moveTo(x, margin.top); ctx.lineTo(x, margin.top + chartH); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(margin.left, y); ctx.lineTo(margin.left + chartW, y); ctx.stroke();
    }

    // Perfect Fit Line (y = x)
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(234, 179, 8, 0.8)";
    ctx.beginPath();
    ctx.moveTo(margin.left, margin.top + chartH);
    ctx.lineTo(margin.left + chartW, margin.top);
    ctx.stroke();
    ctx.restore();

    // Data Points
    y_true.forEach((val, idx) => {
      const pred = y_pred[idx];
      const x = margin.left + ((val - minVal) / (maxVal - minVal)) * chartW;
      const y = margin.top + chartH - ((pred - minVal) / (maxVal - minVal)) * chartH;

      ctx.beginPath();
      ctx.arc(x, y, 5, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(168, 85, 247, 0.85)";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    // Axis Labels
    ctx.fillStyle = "#94a3b8";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Actual Target Values", margin.left + chartW / 2, height - 10);

    ctx.save();
    ctx.translate(18, margin.top + chartH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Predicted Target Values", 0, 0);
    ctx.restore();
  }
}
