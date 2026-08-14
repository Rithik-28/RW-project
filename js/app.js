/**
 * Application Orchestrator - Handles User Interactions, State Management,
 * Dataset Switching, Algorithm Training, and UI updates.
 */

let currentDatasetKey = "heart_disease";
let currentDataset = BENCHMARK_DATASETS.heart_disease;
let lastEvaluationResult = null;

// Initialize App on DOM Load
document.addEventListener("DOMContentLoaded", () => {
  setupEventListeners();
  onDatasetChange(currentDatasetKey);
});

// View Switching
function switchView(viewName) {
  document.querySelectorAll(".nav-btn").forEach(btn => btn.classList.remove("active"));
  document.getElementById(`tab-${viewName}`).classList.add("active");

  document.getElementById("view-workbench").style.display = viewName === "workbench" ? "grid" : "none";
  document.getElementById("view-arena").style.display = viewName === "arena" ? "grid" : "none";
  document.getElementById("view-guide").style.display = viewName === "guide" ? "grid" : "none";
}

// Event Listeners Setup
function setupEventListeners() {
  // Dataset change
  const datasetSelect = document.getElementById("dataset-select");
  datasetSelect.addEventListener("change", (e) => onDatasetChange(e.target.value));

  // Algorithm change
  const algoSelect = document.getElementById("algorithm-select");
  algoSelect.addEventListener("change", () => updateHyperparameterControls());

  // Slider Input updates
  const testSplitSlider = document.getElementById("param-test-split");
  testSplitSlider.addEventListener("input", (e) => {
    document.getElementById("val-test-split").textContent = `${e.target.value}%`;
  });

  const maxDepthSlider = document.getElementById("param-max-depth");
  maxDepthSlider.addEventListener("input", (e) => {
    document.getElementById("val-max-depth").textContent = e.target.value;
  });

  const numTreesSlider = document.getElementById("param-num-trees");
  numTreesSlider.addEventListener("input", (e) => {
    document.getElementById("val-num-trees").textContent = e.target.value;
  });

  const lrSlider = document.getElementById("param-lr");
  lrSlider.addEventListener("input", (e) => {
    document.getElementById("val-lr").textContent = e.target.value;
  });

  // Train button
  const trainBtn = document.getElementById("btn-train");
  trainBtn.addEventListener("click", () => trainAndEvaluateModel());
}

// Handle Dataset Switch
function onDatasetChange(key) {
  currentDatasetKey = key;
  currentDataset = BENCHMARK_DATASETS[key];

  // Update Dataset Info Card
  document.getElementById("ds-info-name").textContent = currentDataset.name;
  document.getElementById("ds-info-desc").textContent = currentDataset.description;
  document.getElementById("ds-info-meta").innerHTML = `
    <strong>Type:</strong> ${currentDataset.type.toUpperCase()} | 
    <strong>Samples:</strong> ${currentDataset.data.length} | 
    <strong>Features:</strong> ${currentDataset.featureNames.length}
  `;

  // Populate Algorithms select based on Classification vs Regression
  const algoSelect = document.getElementById("algorithm-select");
  algoSelect.innerHTML = "";

  if (currentDataset.type === "classification") {
    algoSelect.innerHTML = `
      <option value="logistic_regression">Logistic Regression</option>
      <option value="decision_tree" selected>Decision Tree Classifier</option>
      <option value="random_forest">Random Forest Classifier</option>
    `;
  } else {
    algoSelect.innerHTML = `
      <option value="linear_regression">Linear / Ridge Regression</option>
      <option value="decision_tree" selected>Decision Tree Regressor</option>
      <option value="random_forest">Random Forest Regressor</option>
    `;
  }

  renderDatasetPreviewTable();
  updateHyperparameterControls();
  trainAndEvaluateModel();
}

// Render Dataset Sample Table
function renderDatasetPreviewTable() {
  const container = document.getElementById("dataset-preview-table");
  const sampleData = currentDataset.data.slice(0, 8);
  const targetCol = currentDataset.target;

  let html = `<table class="ds-table"><thead><tr>`;
  currentDataset.featureNames.forEach(f => {
    html += `<th>${f}</th>`;
  });
  html += `<th><span class="target-badge">Target (${targetCol})</span></th></tr></thead><tbody>`;

  sampleData.forEach(row => {
    html += `<tr>`;
    currentDataset.featureNames.forEach(f => {
      html += `<td>${row[f]}</td>`;
    });
    html += `<td><strong>${row[targetCol]}</strong></td></tr>`;
  });

  html += `</tbody></table>`;
  container.innerHTML = html;
}

// Show/Hide relevant hyperparameter sliders based on selected algo
function updateHyperparameterControls() {
  const algo = document.getElementById("algorithm-select").value;

  const groupDepth = document.getElementById("group-max-depth");
  const groupTrees = document.getElementById("group-num-trees");
  const groupLr = document.getElementById("group-lr");

  groupDepth.style.display = (algo === "decision_tree" || algo === "random_forest") ? "block" : "none";
  groupTrees.style.display = (algo === "random_forest") ? "block" : "none";
  groupLr.style.display = (algo === "linear_regression" || algo === "logistic_regression") ? "block" : "none";
}

// Model Training & Evaluation Handler
function trainAndEvaluateModel() {
  const algo = document.getElementById("algorithm-select").value;
  const testSplitRatio = parseFloat(document.getElementById("param-test-split").value) / 100;
  const maxDepth = parseInt(document.getElementById("param-max-depth").value, 10);
  const numTrees = parseInt(document.getElementById("param-num-trees").value, 10);
  const learningRate = parseFloat(document.getElementById("param-lr").value);

  // Prepare Dataset Matrix X and Target Array y
  const X = currentDataset.data.map(row =>
    currentDataset.featureNames.map(f => row[f])
  );
  const y = currentDataset.data.map(row => row[currentDataset.target]);

  // Train / Test Split
  const { X_train, y_train, X_test, y_test } = MLEngine.trainTestSplit(X, y, testSplitRatio);

  let predictions = [];
  let probabilities = null;
  let featureImportance = [];

  const isClassification = currentDataset.type === "classification";

  // Fit Scaler for Linear models
  let scaler = null;
  let X_train_scaled = X_train;
  let X_test_scaled = X_test;

  if (algo === "linear_regression" || algo === "logistic_regression") {
    scaler = MLEngine.fitScaler(X_train);
    X_train_scaled = MLEngine.transformScaler(X_train, scaler);
    X_test_scaled = MLEngine.transformScaler(X_test, scaler);
  }

  // Model Training Dispatcher
  if (isClassification) {
    if (algo === "logistic_regression") {
      const model = MLEngine.trainLogisticRegression(X_train_scaled, y_train, learningRate, 300);
      predictions = model.predict(X_test_scaled);
      probabilities = model.predictProba(X_test_scaled);
      featureImportance = model.featureImportance;
    } else if (algo === "decision_tree") {
      const model = MLEngine.buildDecisionTree(X_train, y_train, maxDepth, true);
      predictions = model.predict(X_test);
      featureImportance = model.featureImportance;
    } else if (algo === "random_forest") {
      const model = MLEngine.trainRandomForest(X_train, y_train, numTrees, maxDepth, true);
      predictions = model.predict(X_test);
      probabilities = model.predictProba(X_test);
      featureImportance = model.featureImportance;
    }

    const evalResult = MLEngine.evaluateClassification(y_test, predictions, probabilities);
    lastEvaluationResult = evalResult;

    renderClassificationResults(evalResult, featureImportance);

  } else {
    // Regression
    if (algo === "linear_regression") {
      const model = MLEngine.trainLinearRegression(X_train_scaled, y_train, learningRate, 300);
      predictions = model.predict(X_test_scaled);
      featureImportance = model.featureImportance;
    } else if (algo === "decision_tree") {
      const model = MLEngine.buildDecisionTree(X_train, y_train, maxDepth, false);
      predictions = model.predict(X_test);
      featureImportance = model.featureImportance;
    } else if (algo === "random_forest") {
      const model = MLEngine.trainRandomForest(X_train, y_train, numTrees, maxDepth, false);
      predictions = model.predict(X_test);
      featureImportance = model.featureImportance;
    }

    const evalResult = MLEngine.evaluateRegression(y_test, predictions);
    lastEvaluationResult = evalResult;

    renderRegressionResults(evalResult, y_test, predictions, featureImportance);
  }
}

// Render Classification Metrics & Visualizations
function renderClassificationResults(evalResult, featureImportance) {
  const containerKPI = document.getElementById("metrics-cards-container");

  containerKPI.innerHTML = `
    <div class="metric-card">
      <div class="metric-title">Accuracy Score</div>
      <div class="metric-value">${(evalResult.accuracy * 100).toFixed(1)}%</div>
      <div class="metric-sub">Correct Classifications</div>
    </div>
    <div class="metric-card emerald">
      <div class="metric-title">Precision</div>
      <div class="metric-value">${(evalResult.precision * 100).toFixed(1)}%</div>
      <div class="metric-sub">True Positives / Predicted Positives</div>
    </div>
    <div class="metric-card purple">
      <div class="metric-title">Recall (Sensitivity)</div>
      <div class="metric-value">${(evalResult.recall * 100).toFixed(1)}%</div>
      <div class="metric-sub">True Positives / Actual Positives</div>
    </div>
    <div class="metric-card amber">
      <div class="metric-title">F1-Score</div>
      <div class="metric-value">${(evalResult.f1Score * 100).toFixed(1)}%</div>
      <div class="metric-sub">Harmonic Mean Precision & Recall</div>
    </div>
  `;

  // Update Viz titles
  document.getElementById("chart1-title").textContent = "Receiver Operating Characteristic (ROC) Curve";
  document.getElementById("chart1-subtitle").textContent = `AUC = ${evalResult.auc.toFixed(3)}`;
  document.getElementById("chart2-title").textContent = "Confusion Matrix Heatmap";

  // Hide/Show confusion matrix container vs canvas
  document.getElementById("container-confusion-matrix").style.display = "block";

  // Render Charts
  MLVisualizer.renderROCCurve("canvas-roc-actual", evalResult.rocPoints, evalResult.auc);
  MLVisualizer.renderConfusionMatrix("container-confusion-matrix", evalResult.confusionMatrix, currentDataset.targetLabels);
  MLVisualizer.renderFeatureImportance("container-feature-importance", featureImportance, currentDataset.featureNames);
}

// Render Regression Metrics & Visualizations
function renderRegressionResults(evalResult, y_test, predictions, featureImportance) {
  const containerKPI = document.getElementById("metrics-cards-container");

  containerKPI.innerHTML = `
    <div class="metric-card">
      <div class="metric-title">R² Score (Variance)</div>
      <div class="metric-value">${evalResult.r2Score.toFixed(3)}</div>
      <div class="metric-sub">Coefficient of Determination</div>
    </div>
    <div class="metric-card emerald">
      <div class="metric-title">RMSE Error</div>
      <div class="metric-value">${evalResult.rmse.toFixed(2)}</div>
      <div class="metric-sub">Root Mean Squared Error</div>
    </div>
    <div class="metric-card purple">
      <div class="metric-title">MSE Error</div>
      <div class="metric-value">${evalResult.mse.toFixed(2)}</div>
      <div class="metric-sub">Mean Squared Error</div>
    </div>
    <div class="metric-card amber">
      <div class="metric-title">MAE Error</div>
      <div class="metric-value">${evalResult.mae.toFixed(2)}</div>
      <div class="metric-sub">Mean Absolute Error</div>
    </div>
  `;

  // Update Viz titles
  document.getElementById("chart1-title").textContent = "Actual vs. Predicted Scatter Plot";
  document.getElementById("chart1-subtitle").textContent = `R² = ${evalResult.r2Score.toFixed(3)}`;
  document.getElementById("chart2-title").textContent = "Regression Feature Importance";

  // Hide Confusion Matrix in Regression mode
  document.getElementById("container-confusion-matrix").style.display = "none";

  // Render Scatter plot
  MLVisualizer.renderActualVsPredicted("canvas-roc-actual", y_test, predictions);
  MLVisualizer.renderFeatureImportance("container-feature-importance", featureImportance, currentDataset.featureNames);
}

// Model Comparison Arena Execution
function runComparisonArena() {
  const tbody = document.querySelector("#table-arena-results tbody");
  tbody.innerHTML = `<tr><td colspan="5" style="text-align: center;">Evaluating algorithms...</td></tr>`;

  const isClassification = currentDataset.type === "classification";
  const algos = isClassification 
    ? ["logistic_regression", "decision_tree", "random_forest"]
    : ["linear_regression", "decision_tree", "random_forest"];

  const X = currentDataset.data.map(row => currentDataset.featureNames.map(f => row[f]));
  const y = currentDataset.data.map(row => row[currentDataset.target]);

  const { X_train, y_train, X_test, y_test } = MLEngine.trainTestSplit(X, y, 0.25);
  const scaler = MLEngine.fitScaler(X_train);
  const X_train_scaled = MLEngine.transformScaler(X_train, scaler);
  const X_test_scaled = MLEngine.transformScaler(X_test, scaler);

  let resultsHtml = "";

  algos.forEach(algo => {
    const t0 = performance.now();
    let metricPrimary = "";
    let metricSecondary = "";

    if (isClassification) {
      let preds = [];
      let probs = null;
      if (algo === "logistic_regression") {
        const m = MLEngine.trainLogisticRegression(X_train_scaled, y_train, 0.1, 300);
        preds = m.predict(X_test_scaled);
        probs = m.predictProba(X_test_scaled);
      } else if (algo === "decision_tree") {
        const m = MLEngine.buildDecisionTree(X_train, y_train, 4, true);
        preds = m.predict(X_test);
      } else {
        const m = MLEngine.trainRandomForest(X_train, y_train, 15, 4, true);
        preds = m.predict(X_test);
        probs = m.predictProba(X_test);
      }
      const evalRes = MLEngine.evaluateClassification(y_test, preds, probs);
      const elapsed = (performance.now() - t0).toFixed(2);

      metricPrimary = `Accuracy: ${(evalRes.accuracy * 100).toFixed(1)}%`;
      metricSecondary = `AUC: ${evalRes.auc.toFixed(3)}`;

      resultsHtml += `
        <tr>
          <td><strong>${algo.toUpperCase().replace('_', ' ')}</strong></td>
          <td><span style="color: var(--accent-cyan); font-weight: 700;">${metricPrimary}</span></td>
          <td>${metricSecondary}</td>
          <td>${elapsed} ms</td>
          <td><span class="target-badge">Completed</span></td>
        </tr>
      `;
    } else {
      let preds = [];
      if (algo === "linear_regression") {
        const m = MLEngine.trainLinearRegression(X_train_scaled, y_train, 0.05, 300);
        preds = m.predict(X_test_scaled);
      } else if (algo === "decision_tree") {
        const m = MLEngine.buildDecisionTree(X_train, y_train, 4, false);
        preds = m.predict(X_test);
      } else {
        const m = MLEngine.trainRandomForest(X_train, y_train, 15, 4, false);
        preds = m.predict(X_test);
      }
      const evalRes = MLEngine.evaluateRegression(y_test, preds);
      const elapsed = (performance.now() - t0).toFixed(2);

      metricPrimary = `R² Score: ${evalRes.r2Score.toFixed(3)}`;
      metricSecondary = `RMSE: ${evalRes.rmse.toFixed(2)}`;

      resultsHtml += `
        <tr>
          <td><strong>${algo.toUpperCase().replace('_', ' ')}</strong></td>
          <td><span style="color: var(--accent-emerald); font-weight: 700;">${metricPrimary}</span></td>
          <td>${metricSecondary}</td>
          <td>${elapsed} ms</td>
          <td><span class="target-badge">Completed</span></td>
        </tr>
      `;
    }
  });

  tbody.innerHTML = resultsHtml;
}
