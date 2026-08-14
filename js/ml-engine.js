/**
 * Machine Learning Engine - Implements Linear Regression, Logistic Regression,
 * Decision Trees, Random Forests, train/test split, scaling, and metrics.
 */

class MLEngine {
  // Utility: Train / Test Split
  static trainTestSplit(X, y, testSize = 0.25, seed = 42) {
    const indices = Array.from({ length: X.length }, (_, i) => i);
    // Simple deterministic pseudo-random shuffle using seed
    let currentSeed = seed;
    const random = () => {
      const x = Math.sin(currentSeed++) * 10000;
      return x - Math.floor(x);
    };

    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }

    const testCount = Math.max(1, Math.floor(X.length * testSize));
    const trainIndices = indices.slice(0, indices.length - testCount);
    const testIndices = indices.slice(indices.length - testCount);

    return {
      X_train: trainIndices.map(i => X[i]),
      y_train: trainIndices.map(i => y[i]),
      X_test: testIndices.map(i => X[i]),
      y_test: testIndices.map(i => y[i])
    };
  }

  // Feature Normalization Standard Scaler (z-score)
  static fitScaler(X) {
    const numFeatures = X[0].length;
    const means = new Array(numFeatures).fill(0);
    const stds = new Array(numFeatures).fill(0);

    for (let j = 0; j < numFeatures; j++) {
      const col = X.map(row => row[j]);
      const mean = col.reduce((a, b) => a + b, 0) / col.length;
      const variance = col.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / col.length;
      means[j] = mean;
      stds[j] = Math.sqrt(variance) || 1e-5; // avoid div by zero
    }

    return { means, stds };
  }

  static transformScaler(X, scaler) {
    return X.map(row =>
      row.map((val, j) => (val - scaler.means[j]) / scaler.stds[j])
    );
  }

  // --- 1. LINEAR REGRESSION ---
  static trainLinearRegression(X, y, learningRate = 0.05, epochs = 250, l2Penalty = 0.01) {
    const numSamples = X.length;
    const numFeatures = X[0].length;
    let weights = new Array(numFeatures).fill(0);
    let bias = 0;
    const lossHistory = [];

    for (let epoch = 0; epoch < epochs; epoch++) {
      let dw = new Array(numFeatures).fill(0);
      let db = 0;
      let mse = 0;

      for (let i = 0; i < numSamples; i++) {
        let pred = bias;
        for (let j = 0; j < numFeatures; j++) {
          pred += weights[j] * X[i][j];
        }
        const error = pred - y[i];
        mse += Math.pow(error, 2);

        for (let j = 0; j < numFeatures; j++) {
          dw[j] += (2 / numSamples) * error * X[i][j];
        }
        db += (2 / numSamples) * error;
      }

      // Apply weights update + L2 Regularization (Ridge)
      for (let j = 0; j < numFeatures; j++) {
        weights[j] -= learningRate * (dw[j] + l2Penalty * weights[j]);
      }
      bias -= learningRate * db;
      lossHistory.push(mse / numSamples);
    }

    const predict = (X_in) => {
      return X_in.map(row => {
        let p = bias;
        for (let j = 0; j < numFeatures; j++) {
          p += weights[j] * row[j];
        }
        return p;
      });
    };

    // Calculate feature importance based on magnitude of standardized weights
    const featureImportance = weights.map((w, idx) => ({
      index: idx,
      importance: Math.abs(w)
    }));
    const maxImp = Math.max(...featureImportance.map(f => f.importance)) || 1;
    featureImportance.forEach(f => f.importance = f.importance / maxImp);

    return { predict, weights, bias, lossHistory, featureImportance };
  }

  // --- 2. LOGISTIC REGRESSION (Classification) ---
  static trainLogisticRegression(X, y, learningRate = 0.1, epochs = 300) {
    const numSamples = X.length;
    const numFeatures = X[0].length;
    let weights = new Array(numFeatures).fill(0);
    let bias = 0;
    const lossHistory = [];

    const sigmoid = z => 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, z))));

    for (let epoch = 0; epoch < epochs; epoch++) {
      let dw = new Array(numFeatures).fill(0);
      let db = 0;
      let logLoss = 0;

      for (let i = 0; i < numSamples; i++) {
        let z = bias;
        for (let j = 0; j < numFeatures; j++) {
          z += weights[j] * X[i][j];
        }
        const prob = sigmoid(z);
        const error = prob - y[i];

        const eps = 1e-15;
        const pBounded = Math.max(eps, Math.min(1 - eps, prob));
        logLoss += -(y[i] * Math.log(pBounded) + (1 - y[i]) * Math.log(1 - pBounded));

        for (let j = 0; j < numFeatures; j++) {
          dw[j] += error * X[i][j];
        }
        db += error;
      }

      for (let j = 0; j < numFeatures; j++) {
        weights[j] -= (learningRate / numSamples) * dw[j];
      }
      bias -= (learningRate / numSamples) * db;
      lossHistory.push(logLoss / numSamples);
    }

    const predictProba = (X_in) => {
      return X_in.map(row => {
        let z = bias;
        for (let j = 0; j < numFeatures; j++) {
          z += weights[j] * row[j];
        }
        return sigmoid(z);
      });
    };

    const predict = (X_in, threshold = 0.5) => {
      return predictProba(X_in).map(p => (p >= threshold ? 1 : 0));
    };

    const featureImportance = weights.map((w, idx) => ({
      index: idx,
      importance: Math.abs(w)
    }));
    const maxImp = Math.max(...featureImportance.map(f => f.importance)) || 1;
    featureImportance.forEach(f => f.importance = f.importance / maxImp);

    return { predict, predictProba, weights, bias, lossHistory, featureImportance };
  }

  // --- 3. DECISION TREE (Supports Regression & Classification) ---
  static buildDecisionTree(X, y, maxDepth = 4, isClassification = true, featureImportances = null) {
    if (!featureImportances) {
      featureImportances = new Array(X[0].length).fill(0);
    }

    const calculateGini = (targets) => {
      if (targets.length === 0) return 0;
      const count1 = targets.filter(v => v === 1).length;
      const p1 = count1 / targets.length;
      const p0 = 1 - p1;
      return 1 - (p0 * p0 + p1 * p1);
    };

    const calculateVariance = (targets) => {
      if (targets.length === 0) return 0;
      const mean = targets.reduce((a, b) => a + b, 0) / targets.length;
      return targets.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / targets.length;
    };

    const splitNode = (dataX, dataY, depth) => {
      const numSamples = dataX.length;
      const numFeatures = dataX[0] ? dataX[0].length : 0;

      // Leaf Node Termination
      if (
        depth >= maxDepth ||
        numSamples <= 2 ||
        (isClassification && (dataY.every(v => v === dataY[0])))
      ) {
        let val;
        if (isClassification) {
          const count1 = dataY.filter(v => v === 1).length;
          val = count1 >= dataY.length / 2 ? 1 : 0;
        } else {
          val = dataY.reduce((a, b) => a + b, 0) / (dataY.length || 1);
        }
        return { isLeaf: true, value: val };
      }

      let bestScore = isClassification ? Infinity : Infinity;
      let bestSplit = null;
      const currentImpurity = isClassification ? calculateGini(dataY) : calculateVariance(dataY);

      // Search for best feature and split point
      for (let j = 0; j < numFeatures; j++) {
        const featureValues = dataX.map(row => row[j]);
        const uniqueValues = [...new Set(featureValues)].sort((a, b) => a - b);

        for (let k = 0; k < uniqueValues.length - 1; k++) {
          const threshold = (uniqueValues[k] + uniqueValues[k + 1]) / 2;
          const leftIndices = [];
          const rightIndices = [];

          for (let i = 0; i < numSamples; i++) {
            if (dataX[i][j] <= threshold) leftIndices.push(i);
            else rightIndices.push(i);
          }

          if (leftIndices.length === 0 || rightIndices.length === 0) continue;

          const leftY = leftIndices.map(i => dataY[i]);
          const rightY = rightIndices.map(i => dataY[i]);

          let weightedImpurity;
          if (isClassification) {
            const giniLeft = calculateGini(leftY);
            const giniRight = calculateGini(rightY);
            weightedImpurity = (leftY.length / numSamples) * giniLeft + (rightY.length / numSamples) * giniRight;
          } else {
            const varLeft = calculateVariance(leftY);
            const varRight = calculateVariance(rightY);
            weightedImpurity = (leftY.length / numSamples) * varLeft + (rightY.length / numSamples) * varRight;
          }

          if (weightedImpurity < bestScore) {
            bestScore = weightedImpurity;
            bestSplit = {
              featureIndex: j,
              threshold: threshold,
              leftX: leftIndices.map(i => dataX[i]),
              leftY: leftY,
              rightX: rightIndices.map(i => dataX[i]),
              rightY: rightY,
              gain: currentImpurity - weightedImpurity
            };
          }
        }
      }

      if (!bestSplit) {
        let val = isClassification
          ? (dataY.filter(v => v === 1).length >= dataY.length / 2 ? 1 : 0)
          : dataY.reduce((a, b) => a + b, 0) / dataY.length;
        return { isLeaf: true, value: val };
      }

      // Track feature importance gain
      featureImportances[bestSplit.featureIndex] += (bestSplit.gain * numSamples);

      return {
        isLeaf: false,
        featureIndex: bestSplit.featureIndex,
        threshold: bestSplit.threshold,
        left: splitNode(bestSplit.leftX, bestSplit.leftY, depth + 1),
        right: splitNode(bestSplit.rightX, bestSplit.rightY, depth + 1)
      };
    };

    const treeRoot = splitNode(X, y, 0);

    const predictSingle = (node, sample) => {
      if (node.isLeaf) return node.value;
      if (sample[node.featureIndex] <= node.threshold) {
        return predictSingle(node.left, sample);
      } else {
        return predictSingle(node.right, sample);
      }
    };

    const predict = (X_in) => X_in.map(sample => predictSingle(treeRoot, sample));

    // Normalize feature importance
    const maxImp = Math.max(...featureImportances) || 1;
    const formattedImportance = featureImportances.map((imp, idx) => ({
      index: idx,
      importance: imp / maxImp
    }));

    return { predict, root: treeRoot, featureImportance: formattedImportance };
  }

  // --- 4. RANDOM FOREST (Ensemble of Trees) ---
  static trainRandomForest(X, y, numTrees = 10, maxDepth = 4, isClassification = true) {
    const trees = [];
    const numSamples = X.length;
    const featureCount = X[0].length;
    const combinedImportances = new Array(featureCount).fill(0);

    for (let t = 0; t < numTrees; t++) {
      // Bootstrap Aggregation (Bagging) sampling with replacement
      const sampleX = [];
      const sampleY = [];
      for (let i = 0; i < numSamples; i++) {
        const randIdx = Math.floor(Math.random() * numSamples);
        sampleX.push(X[randIdx]);
        sampleY.push(y[randIdx]);
      }

      const treeImportances = new Array(featureCount).fill(0);
      const treeModel = MLEngine.buildDecisionTree(sampleX, sampleY, maxDepth, isClassification, treeImportances);
      trees.push(treeModel);

      treeImportances.forEach((val, idx) => {
        combinedImportances[idx] += val;
      });
    }

    const predict = (X_in) => {
      const allPredictions = trees.map(tree => tree.predict(X_in));
      const finalPredictions = [];

      for (let i = 0; i < X_in.length; i++) {
        const samplePreds = allPredictions.map(p => p[i]);
        if (isClassification) {
          const count1 = samplePreds.filter(v => v === 1).length;
          finalPredictions.push(count1 >= numTrees / 2 ? 1 : 0);
        } else {
          const avg = samplePreds.reduce((a, b) => a + b, 0) / numTrees;
          finalPredictions.push(avg);
        }
      }
      return finalPredictions;
    };

    const predictProba = (X_in) => {
      if (!isClassification) return null;
      const allPredictions = trees.map(tree => tree.predict(X_in));
      return Array.from({ length: X_in.length }, (_, i) => {
        const samplePreds = allPredictions.map(p => p[i]);
        return samplePreds.filter(v => v === 1).length / numTrees;
      });
    };

    const maxImp = Math.max(...combinedImportances) || 1;
    const formattedImportance = combinedImportances.map((imp, idx) => ({
      index: idx,
      importance: imp / maxImp
    }));

    return { predict, predictProba, featureImportance: formattedImportance };
  }

  // --- PERFORMANCE EVALUATION METRICS ---
  static evaluateClassification(y_true, y_pred, y_prob = null) {
    let tp = 0, fp = 0, tn = 0, fn = 0;

    for (let i = 0; i < y_true.length; i++) {
      const actual = y_true[i];
      const predicted = y_pred[i];

      if (actual === 1 && predicted === 1) tp++;
      else if (actual === 0 && predicted === 1) fp++;
      else if (actual === 0 && predicted === 0) tn++;
      else if (actual === 1 && predicted === 0) fn++;
    }

    const total = y_true.length;
    const accuracy = (tp + tn) / (total || 1);
    const precision = tp / (tp + fp || 1);
    const recall = tp / (tp + fn || 1);
    const f1Score = (2 * precision * recall) / (precision + recall || 1);

    // Compute ROC Curve points (FPR vs TPR)
    const rocPoints = [];
    let auc = 0.5;

    if (y_prob) {
      const paired = y_true.map((val, idx) => ({ actual: val, prob: y_prob[idx] }));
      paired.sort((a, b) => b.prob - a.prob);

      const P = y_true.filter(v => v === 1).length || 1;
      const N = y_true.filter(v => v === 0).length || 1;

      let curTP = 0;
      let curFP = 0;
      rocPoints.push({ fpr: 0, tpr: 0 });

      let prevFPR = 0;
      let prevTPR = 0;
      auc = 0;

      for (let i = 0; i < paired.length; i++) {
        if (paired[i].actual === 1) curTP++;
        else curFP++;

        const fpr = curFP / N;
        const tpr = curTP / P;

        // Trapezoidal area for AUC
        auc += (fpr - prevFPR) * (tpr + prevTPR) / 2;
        rocPoints.push({ fpr, tpr });

        prevFPR = fpr;
        prevTPR = tpr;
      }
    } else {
      // Fallback ROC threshold curve
      const fpr = fp / (fp + tn || 1);
      const tpr = recall;
      rocPoints.push({ fpr: 0, tpr: 0 }, { fpr, tpr }, { fpr: 1, tpr: 1 });
      auc = 0.5 + (tpr - fpr) / 2;
    }

    return {
      accuracy,
      precision,
      recall,
      f1Score,
      confusionMatrix: { tp, fp, tn, fn },
      rocPoints,
      auc: Math.max(0, Math.min(1, auc))
    };
  }

  static evaluateRegression(y_true, y_pred) {
    const n = y_true.length;
    let sumErrorSq = 0;
    let sumAbsError = 0;
    let sumY = 0;

    for (let i = 0; i < n; i++) {
      const diff = y_pred[i] - y_true[i];
      sumErrorSq += diff * diff;
      sumAbsError += Math.abs(diff);
      sumY += y_true[i];
    }

    const mse = sumErrorSq / (n || 1);
    const rmse = Math.sqrt(mse);
    const mae = sumAbsError / (n || 1);

    const meanY = sumY / (n || 1);
    let totalVar = 0;
    for (let i = 0; i < n; i++) {
      totalVar += Math.pow(y_true[i] - meanY, 2);
    }

    const r2 = totalVar === 0 ? 1 : 1 - (sumErrorSq / totalVar);

    return { mse, rmse, mae, r2Score: Math.max(-1, r2) };
  }
}
