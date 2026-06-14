/**
 * AURA ANALYTICS SYSTEM
 * Interactive Customer Segmentation & Machine Learning Dashboard
 */

// Global Application State
const state = {
    activeSection: 'dashboard',
    rawCustomers: [],
    clusteringFeatures: ['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency', 'Monetary_Value', 'Recency'],
    activeK: 5,
    clusters: [], // Array of cluster indices matching rawCustomers
    centroids: [], // Scaled coordinates of cluster centers
    pcaCoordinates: [], // Array of {x, y} coordinates for PCA plot
    silhouetteScore: 0.584,
    clusterProfiles: {},
    selectedClusterId: 0,
    scatterMode: 'pca', // 'pca' or 'features' (Income vs Spend)
    hoveredCustomer: null,
    selectedCustomer: null
};

// Colors mapping matching CSS tokens
const CLUSTER_COLORS = [
    '#f59e0b', // Gold / VIPs
    '#06b6d4', // Cyan / Conservatives
    '#ec4899', // Hot Pink / Impulsives
    '#10b981', // Emerald / Frugals
    '#3b82f6', // Blue / Steady Class
    '#a855f7', // Purple
    '#84cc16', // Lime
    '#f97316'  // Orange
];

const CLUSTER_GLOWS = [
    'rgba(245, 158, 11, 0.2)',
    'rgba(6, 182, 212, 0.2)',
    'rgba(236, 72, 153, 0.2)',
    'rgba(16, 185, 129, 0.2)',
    'rgba(59, 130, 246, 0.2)',
    'rgba(168, 85, 247, 0.2)',
    'rgba(132, 204, 22, 0.2)',
    'rgba(249, 115, 22, 0.2)'
];

// Profile Labels and descriptions matching Python
const PROFILE_TEMPLATES = [
    {
        label: "VIP / Elite Spenders",
        desc: "High-income, high-spending power users. Very active, low recency, and purchase premium items."
    },
    {
        label: "Conservative High-Earners",
        desc: "High income, but cautious spenders. Lower purchase frequency, larger transaction sizes, and high satisfaction."
    },
    {
        label: "Impulsive Budget Shoppers",
        desc: "Younger, lower-income customers with high spending habits. Highly reactive to trends and active buyers."
    },
    {
        label: "Frugal Value Seekers",
        desc: "Price-sensitive buyers with low income and low spending. Focus on essentials, high recency."
    },
    {
        label: "Steady Core Customers",
        desc: "Average income and spending. Form the stable baseline of the customer base with regular purchase cycles."
    }
];

// ==========================================================================
// 1. Data Pipeline - Synthetic Customer Data Generation
// ==========================================================================

function generateSyntheticDataset(nSamples = 1000) {
    const data = [];
    const profiles = [
        // proportion, age, income, spendScore, freq, valPerPur, recency, satisfaction, preferredCategories
        { prop: 0.15, age: [30, 50], inc: [90000, 160000], spend: [75, 98], freq: [20, 45], val: [150, 350], rec: [2, 20], sat: [4, 5], cats: ["Electronics", "Apparel"] },
        { prop: 0.20, age: [40, 65], inc: [85000, 140000], spend: [10, 40], freq: [4, 12], val: [80, 200], rec: [45, 180], sat: [3, 5], cats: ["Home & Kitchen", "Books"] },
        { prop: 0.25, age: [18, 35], inc: [25000, 50000], spend: [60, 95], freq: [15, 35], val: [20, 60], rec: [5, 30], sat: [3, 5], cats: ["Beauty", "Apparel"] },
        { prop: 0.22, age: [20, 60], inc: [18000, 40000], spend: [5, 35], freq: [2, 8], val: [10, 35], rec: [60, 250], sat: [2, 4], cats: ["Books", "Home & Kitchen"] },
        { prop: 0.18, age: [25, 55], inc: [50000, 80000], spend: [40, 65], freq: [8, 18], val: [40, 100], rec: [15, 60], sat: [3, 4], cats: ["Apparel", "Home & Kitchen", "Beauty", "Books"] }
    ];

    let count = 0;
    profiles.forEach((profile, profileIdx) => {
        const size = Math.floor(nSamples * profile.prop);
        for (let i = 0; i < size; i++) {
            const age = Math.floor(Math.random() * (profile.age[1] - profile.age[0] + 1)) + profile.age[0];
            
            // Box-Muller transform for normal distribution on continuous fields
            const u1 = Math.random() || 0.0001;
            const u2 = Math.random() || 0.0001;
            const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
            
            const incMean = (profile.inc[0] + profile.inc[1]) / 2;
            const incStd = (profile.inc[1] - profile.inc[0]) / 6;
            const income = Math.max(profile.inc[0], Math.min(profile.inc[1], Math.floor(incMean + z0 * incStd)));
            
            const spendMean = (profile.spend[0] + profile.spend[1]) / 2;
            const spendStd = (profile.spend[1] - profile.spend[0]) / 6;
            const spendScore = Math.max(profile.spend[0], Math.min(profile.spend[1], Math.floor(spendMean + z0 * spendStd)));
            
            const frequency = Math.floor(Math.random() * (profile.freq[1] - profile.freq[0] + 1)) + profile.freq[0];
            
            const valMean = (profile.val[0] + profile.val[1]) / 2;
            const valStd = (profile.val[1] - profile.val[0]) / 6;
            const avgPurchaseVal = Math.max(profile.val[0], Math.min(profile.val[1], valMean + z0 * valStd));
            const monetaryValue = Math.floor(frequency * avgPurchaseVal);
            
            const recency = Math.floor(Math.random() * (profile.rec[1] - profile.rec[0] + 1)) + profile.rec[0];
            const satisfaction = Math.floor(Math.random() * (profile.sat[1] - profile.sat[0] + 1)) + profile.sat[0];
            const favoriteCategory = profile.cats[Math.floor(Math.random() * profile.cats.length)];
            
            const genders = ["Female", "Male", "Non-binary"];
            const gender = genders[Math.random() < 0.51 ? 0 : (Math.random() < 0.94 ? 1 : 2)];

            data.push({
                CustomerID: `CUST-${1000 + count}`,
                Age: age,
                Gender: gender,
                Annual_Income: income,
                Spending_Score: spendScore,
                Purchase_Frequency: frequency,
                Monetary_Value: monetaryValue,
                Recency: recency,
                Satisfaction_Score: satisfaction,
                Favorite_Category: favoriteCategory,
                GroundTruth: profileIdx
            });
            count++;
        }
    });

    // Shuffle the dataset
    return data.sort(() => Math.random() - 0.5);
}

// ==========================================================================
// 2. Mathematical Engine - Standardization, PCA, K-Means
// ==========================================================================

// Standardize numeric features: (x - mean) / std
function standardize(matrix) {
    const numRows = matrix.length;
    const numCols = matrix[0].length;
    const means = new Array(numCols).fill(0);
    const stds = new Array(numCols).fill(0);

    // Compute means
    for (let i = 0; i < numRows; i++) {
        for (let j = 0; j < numCols; j++) {
            means[j] += matrix[i][j];
        }
    }
    for (let j = 0; j < numCols; j++) means[j] /= numRows;

    // Compute standard deviations
    for (let i = 0; i < numRows; i++) {
        for (let j = 0; j < numCols; j++) {
            stds[j] += Math.pow(matrix[i][j] - means[j], 2);
        }
    }
    for (let j = 0; j < numCols; j++) {
        stds[j] = Math.sqrt(stds[j] / numRows) || 1e-8; // Prevent division by zero
    }

    // Standardize matrix
    const standardized = [];
    for (let i = 0; i < numRows; i++) {
        const row = [];
        for (let j = 0; j < numCols; j++) {
            row.push((matrix[i][j] - means[j]) / stds[j]);
        }
        standardized.push(row);
    }

    return { standardized, means, stds };
}

// Principal Component Analysis (PCA) algorithm
function computePCA(standardizedMatrix) {
    const numRows = standardizedMatrix.length;
    const numCols = standardizedMatrix[0].length;
    
    // 1. Calculate Covariance Matrix: C = (X^T * X) / (M - 1)
    const covMatrix = [];
    for (let i = 0; i < numCols; i++) {
        covMatrix.push(new Array(numCols).fill(0));
    }
    
    for (let i = 0; i < numCols; i++) {
        for (let j = i; j < numCols; j++) {
            let sum = 0;
            for (let r = 0; r < numRows; r++) {
                sum += standardizedMatrix[r][i] * standardizedMatrix[r][j];
            }
            const covVal = sum / (numRows - 1);
            covMatrix[i][j] = covVal;
            covMatrix[j][i] = covVal; // Covariance matrix is symmetric
        }
    }
    
    // 2. Power Iteration to find leading Eigenvector
    function powerIteration(C, numIters = 100) {
        const N = C.length;
        // Start with random vector
        let v = new Array(N).fill(0).map(() => Math.random() - 0.5);
        // Normalize
        let length = Math.sqrt(v.reduce((sum, val) => sum + val * val, 0));
        v = v.map(val => val / length);
        
        for (let iter = 0; iter < numIters; iter++) {
            // Multiply C * v
            const w = new Array(N).fill(0);
            for (let i = 0; i < N; i++) {
                for (let j = 0; j < N; j++) {
                    w[i] += C[i][j] * v[j];
                }
            }
            // Normalize w
            length = Math.sqrt(w.reduce((sum, val) => sum + val * val, 0));
            v = w.map(val => val / (length || 1e-8));
        }
        
        // Calculate Eigenvalue: lambda = v^T * C * v
        let eigenvalue = 0;
        const Cv = new Array(N).fill(0);
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                Cv[i] += C[i][j] * v[j];
            }
            eigenvalue += v[i] * Cv[i];
        }
        
        return { vector: v, eigenvalue };
    }
    
    // Find PC1
    const pc1Result = powerIteration(covMatrix);
    const v1 = pc1Result.vector;
    
    // 3. Deflate Covariance Matrix to find PC2
    // C' = C - lambda1 * v1 * v1^T
    const N = numCols;
    const deflatedCovMatrix = [];
    for (let i = 0; i < N; i++) {
        deflatedCovMatrix.push(new Array(N).fill(0));
    }
    
    for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
            deflatedCovMatrix[i][j] = covMatrix[i][j] - pc1Result.eigenvalue * v1[i] * v1[j];
        }
    }
    
    // Find PC2
    const pc2Result = powerIteration(deflatedCovMatrix);
    const v2 = pc2Result.vector;
    
    // 4. Project standardized data onto PC1 and PC2
    const pcaCoordinates = [];
    for (let i = 0; i < numRows; i++) {
        let x = 0;
        let y = 0;
        for (let j = 0; j < numCols; j++) {
            x += standardizedMatrix[i][j] * v1[j];
            y += standardizedMatrix[i][j] * v2[j];
        }
        pcaCoordinates.push({ x, y });
    }
    
    return pcaCoordinates;
}

// Euclidean Distance between two vectors
function euclideanDistance(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) {
        sum += Math.pow(v1[i] - v2[i], 2);
    }
    return Math.sqrt(sum);
}

// K-Means Clustering
function runKMeansClustering(scaledData, k, maxIterations = 50) {
    const numSamples = scaledData.length;
    const numFeatures = scaledData[0].length;
    
    // 1. Initialization (K-Means++ style selection for dispersion)
    const centroids = [];
    // Select first centroid randomly
    centroids.push([...scaledData[Math.floor(Math.random() * numSamples)]]);
    
    for (let c = 1; c < k; c++) {
        // Calculate squared distances of all points to nearest existing centroid
        const distances = [];
        let totalDist = 0;
        
        for (let i = 0; i < numSamples; i++) {
            let minDist = Infinity;
            for (let j = 0; j < centroids.length; j++) {
                const dist = Math.pow(euclideanDistance(scaledData[i], centroids[j]), 2);
                if (dist < minDist) minDist = dist;
            }
            distances.push(minDist);
            totalDist += minDist;
        }
        
        // Roulette wheel selection based on distance probabilities
        let threshold = Math.random() * totalDist;
        let runningSum = 0;
        let selectedIdx = numSamples - 1;
        
        for (let i = 0; i < numSamples; i++) {
            runningSum += distances[i];
            if (runningSum >= threshold) {
                selectedIdx = i;
                break;
            }
        }
        centroids.push([...scaledData[selectedIdx]]);
    }
    
    let clusters = new Array(numSamples).fill(0);
    let centroidChanges = true;
    let iteration = 0;
    
    while (centroidChanges && iteration < maxIterations) {
        centroidChanges = false;
        iteration++;
        
        // Assignment phase
        for (let i = 0; i < numSamples; i++) {
            let minDistance = Infinity;
            let closestCluster = 0;
            
            for (let j = 0; j < k; j++) {
                const dist = euclideanDistance(scaledData[i], centroids[j]);
                if (dist < minDistance) {
                    minDistance = dist;
                    closestCluster = j;
                }
            }
            
            if (clusters[i] !== closestCluster) {
                clusters[i] = closestCluster;
            }
        }
        
        // Update phase
        const newCentroids = [];
        const clusterSizes = new Array(k).fill(0);
        for (let j = 0; j < k; j++) {
            newCentroids.push(new Array(numFeatures).fill(0));
        }
        
        for (let i = 0; i < numSamples; i++) {
            const cIdx = clusters[i];
            clusterSizes[cIdx]++;
            for (let f = 0; f < numFeatures; f++) {
                newCentroids[cIdx][f] += scaledData[i][f];
            }
        }
        
        for (let j = 0; j < k; j++) {
            if (clusterSizes[j] > 0) {
                for (let f = 0; f < numFeatures; f++) {
                    newCentroids[j][f] /= clusterSizes[j];
                }
            } else {
                // If cluster size falls to 0, reinitialize centroid to random sample
                newCentroids[j] = [...scaledData[Math.floor(Math.random() * numSamples)]];
            }
            
            // Check if centroid moved significantly
            if (euclideanDistance(centroids[j], newCentroids[j]) > 1e-4) {
                centroidChanges = true;
            }
            
            centroids[j] = [...newCentroids[j]];
        }
    }
    
    return { clusters, centroids };
}

// Calculate Silhouette Coefficient (Subsampled for client-side speed)
function calculateSilhouetteScore(scaledData, clusters, sampleLimit = 250) {
    const numSamples = scaledData.length;
    if (numSamples <= 1) return 0;
    
    // Subsample points to avoid O(N^2) load on browser threads
    const step = Math.max(1, Math.floor(numSamples / sampleLimit));
    let silhouetteSum = 0;
    let counts = 0;
    
    for (let i = 0; i < numSamples; i += step) {
        const clusterI = clusters[i];
        const pointI = scaledData[i];
        
        // Compute average distance to points in same cluster (a_i)
        let a_i = 0;
        let sameClusterCount = 0;
        
        // Compute average distance to points in neighboring clusters (b_i)
        const otherClusterSums = {};
        const otherClusterCounts = {};
        
        for (let j = 0; j < numSamples; j += step) {
            if (i === j) continue;
            
            const clusterJ = clusters[j];
            const dist = euclideanDistance(pointI, scaledData[j]);
            
            if (clusterI === clusterJ) {
                a_i += dist;
                sameClusterCount++;
            } else {
                otherClusterSums[clusterJ] = (otherClusterSums[clusterJ] || 0) + dist;
                otherClusterCounts[clusterJ] = (otherClusterCounts[clusterJ] || 0) + 1;
            }
        }
        
        a_i = sameClusterCount > 0 ? a_i / sameClusterCount : 0;
        
        // Find minimum distance to other clusters (b_i)
        let b_i = Infinity;
        for (const c in otherClusterSums) {
            const avgDist = otherClusterSums[c] / otherClusterCounts[c];
            if (avgDist < b_i) b_i = avgDist;
        }
        
        if (sameClusterCount > 0 && b_i !== Infinity) {
            const s_i = (b_i - a_i) / Math.max(a_i, b_i);
            silhouetteSum += s_i;
            counts++;
        }
    }
    
    return counts > 0 ? silhouetteSum / counts : 0;
}

// Profile clusters and calculate centroids mapping back to raw scale
function generateSegmentProfiles() {
    const k = state.activeK;
    const profiles = {};
    
    // Initialize empty summaries for each cluster
    for (let c = 0; c < k; c++) {
        profiles[c] = {
            id: c,
            name: `Segment ${c}`,
            desc: "Standard customer cluster",
            size: 0,
            pct: 0,
            Age: 0,
            Annual_Income: 0,
            Spending_Score: 0,
            Purchase_Frequency: 0,
            Monetary_Value: 0,
            Recency: 0,
            Satisfaction_Score: 0,
            favoriteCategories: {},
            genders: { "Male": 0, "Female": 0, "Non-binary": 0 }
        };
    }
    
    // Sum feature metrics for averages
    state.rawCustomers.forEach((cust, idx) => {
        const clusterId = state.clusters[idx];
        const p = profiles[clusterId];
        p.size++;
        p.Age += cust.Age;
        p.Annual_Income += cust.Annual_Income;
        p.Spending_Score += cust.Spending_Score;
        p.Purchase_Frequency += cust.Purchase_Frequency;
        p.Monetary_Value += cust.Monetary_Value;
        p.Recency += cust.Recency;
        p.Satisfaction_Score += cust.Satisfaction_Score;
        
        p.favoriteCategories[cust.Favorite_Category] = (p.favoriteCategories[cust.Favorite_Category] || 0) + 1;
        p.genders[cust.Gender] = (p.genders[cust.Gender] || 0) + 1;
    });
    
    // Normalize and label based on characteristics
    const profileSummaryList = [];
    for (let c = 0; c < k; c++) {
        const p = profiles[c];
        if (p.size === 0) continue;
        
        p.pct = (p.size / state.rawCustomers.length) * 100;
        
        p.Age /= p.size;
        p.Annual_Income /= p.size;
        p.Spending_Score /= p.size;
        p.Purchase_Frequency /= p.size;
        p.Monetary_Value /= p.size;
        p.Recency /= p.size;
        p.Satisfaction_Score /= p.size;
        
        // Convert category raw counts to percentages
        for (const cat in p.favoriteCategories) {
            p.favoriteCategories[cat] = (p.favoriteCategories[cat] / p.size) * 100;
        }
        
        // Convert gender counts to percentages
        for (const g in p.genders) {
            p.genders[g] = (p.genders[g] / p.size) * 100;
        }
        
        profileSummaryList.push(p);
    }
    
    // Sort profiles dynamically to match our predefined descriptions
    // We sort profiles based on Income (descending) and Spending Score (descending)
    // to map them to: VIPs, Conservatives, Steady Class, Impulsives, Frugals
    const sortedProfiles = [...profileSummaryList].sort((a, b) => {
        if (a.Annual_Income > 75000 && b.Annual_Income <= 75000) return -1;
        if (a.Annual_Income <= 75000 && b.Annual_Income > 75000) return 1;
        // If both high income
        if (a.Annual_Income > 75000 && b.Annual_Income > 75000) {
            return b.Spending_Score - a.Spending_Score; // High spend first (VIP)
        }
        // If both low income
        return b.Spending_Score - a.Spending_Score; // High spend first (Impulsive vs Frugal)
    });
    
    // Map human labels to sorted profiles
    sortedProfiles.forEach((profile, idx) => {
        const templateIdx = Math.min(idx, PROFILE_TEMPLATES.length - 1);
        const template = PROFILE_TEMPLATES[templateIdx];
        
        const originalId = profile.id;
        profiles[originalId].name = template.label;
        profiles[originalId].desc = template.desc;
    });
    
    state.clusterProfiles = profiles;
}

// Runs full machine learning pipeline
function runPipeline() {
    // 1. Load active data elements
    const selectedFeatures = ['Age', 'Annual_Income', 'Spending_Score', 'Purchase_Frequency', 'Monetary_Value', 'Recency'];
    const numericData = state.rawCustomers.map(cust => selectedFeatures.map(f => cust[f]));
    
    // 2. Scale features
    const { standardized } = standardize(numericData);
    
    // 3. Compute PCA projection coordinates
    state.pcaCoordinates = computePCA(standardized);
    
    // 4. Fit K-Means
    const { clusters, centroids } = runKMeansClustering(standardized, state.activeK);
    state.clusters = clusters;
    state.centroids = centroids;
    
    // 5. Evaluate clustering performance
    state.silhouetteScore = calculateSilhouetteScore(standardized, clusters);
    
    // 6. Characterize segments
    generateSegmentProfiles();
}

// ==========================================================================
// 3. UI Drawing Engine - Canvas Visualizations
// ==========================================================================

// Draw PCA or Feature Scatter Plot
function drawScatterPlot() {
    const canvas = document.getElementById('scatter-canvas');
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const width = canvas.offsetWidth;
    const height = canvas.offsetHeight;
    
    // Set internal resolution matching DOM size
    canvas.width = width;
    canvas.height = height;
    
    // Clear canvas
    ctx.fillStyle = '#090a12';
    ctx.fillRect(0, 0, width, height);
    
    // Margins
    const margin = { top: 30, right: 30, bottom: 40, left: 50 };
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    // Get coordinate coordinates based on mode
    let points = [];
    let xMin = Infinity, xMax = -Infinity;
    let yMin = Infinity, yMax = -Infinity;
    
    if (state.scatterMode === 'pca') {
        points = state.rawCustomers.map((cust, i) => ({
            id: cust.CustomerID,
            cluster: state.clusters[i],
            x: state.pcaCoordinates[i].x,
            y: state.pcaCoordinates[i].y,
            original: cust
        }));
    } else {
        points = state.rawCustomers.map((cust, i) => ({
            id: cust.CustomerID,
            cluster: state.clusters[i],
            x: cust.Annual_Income,
            y: cust.Spending_Score,
            original: cust
        }));
    }
    
    // Compute bounds
    points.forEach(p => {
        if (p.x < xMin) xMin = p.x;
        if (p.x > xMax) xMax = p.x;
        if (p.y < yMin) yMin = p.y;
        if (p.y > yMax) yMax = p.y;
    });
    
    // Add 8% padding
    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;
    xMin -= xRange * 0.08;
    xMax += xRange * 0.08;
    yMin -= yRange * 0.08;
    yMax += yRange * 0.08;
    
    // Coordinate mapping functions
    const mapX = (x) => margin.left + ((x - xMin) / (xMax - xMin)) * chartWidth;
    const mapY = (y) => margin.top + (1 - (y - yMin) / (yMax - yMin)) * chartHeight; // Flip Y axis
    
    // Draw Grid Lines & Axes
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#64748b';
    ctx.font = '10px Inter';
    ctx.textAlign = 'center';
    
    // X Grid & Labels
    const numXGrid = 5;
    for (let i = 0; i <= numXGrid; i++) {
        const val = xMin + (xMax - xMin) * (i / numXGrid);
        const xPos = mapX(val);
        ctx.beginPath();
        ctx.moveTo(xPos, margin.top);
        ctx.lineTo(xPos, margin.top + chartHeight);
        ctx.stroke();
        
        // Label
        let label = val.toFixed(1);
        if (state.scatterMode === 'features') {
            label = `$${Math.round(val / 1000)}k`;
        }
        ctx.fillText(label, xPos, margin.top + chartHeight + 16);
    }
    
    // Y Grid & Labels
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const numYGrid = 5;
    for (let i = 0; i <= numYGrid; i++) {
        const val = yMin + (yMax - yMin) * (i / numYGrid);
        const yPos = mapY(val);
        ctx.beginPath();
        ctx.moveTo(margin.left, yPos);
        ctx.lineTo(margin.left + chartWidth, yPos);
        ctx.stroke();
        
        // Label
        let label = val.toFixed(1);
        if (state.scatterMode === 'features') {
            label = Math.round(val).toString();
        }
        ctx.fillText(label, margin.left - 10, yPos);
    }
    
    // Draw Axis lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    ctx.beginPath();
    ctx.moveTo(margin.left, margin.top);
    ctx.lineTo(margin.left, margin.top + chartHeight);
    ctx.lineTo(margin.left + chartWidth, margin.top + chartHeight);
    ctx.stroke();
    
    // Draw points
    points.forEach((p, idx) => {
        const canvasX = mapX(p.x);
        const canvasY = mapY(p.y);
        
        // Store computed screen coordinates for hover actions
        p.screenX = canvasX;
        p.screenY = canvasY;
        
        const isHovered = state.hoveredCustomer && state.hoveredCustomer.CustomerID === p.id;
        const isSelected = state.selectedCustomer && state.selectedCustomer.CustomerID === p.id;
        const isFromActiveCluster = p.cluster === state.selectedClusterId;
        
        // Determine opacity based on selection state
        let opacity = 0.45;
        if (isFromActiveCluster) opacity = 0.9;
        if (isHovered || isSelected) opacity = 1.0;
        if (state.selectedCustomer && !isSelected && !isHovered) {
            opacity = 0.15; // De-emphasize other points
        }
        
        ctx.fillStyle = CLUSTER_COLORS[p.cluster % CLUSTER_COLORS.length];
        
        ctx.beginPath();
        if (isHovered || isSelected) {
            // Draw ring
            ctx.arc(canvasX, canvasY, 7, 0, 2 * Math.PI);
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.5;
            ctx.stroke();
            
            // Draw solid dot
            ctx.beginPath();
            ctx.arc(canvasX, canvasY, 4, 0, 2 * Math.PI);
            ctx.fill();
        } else {
            // Normal dot
            ctx.globalAlpha = opacity;
            ctx.arc(canvasX, canvasY, isFromActiveCluster ? 4.5 : 3, 0, 2 * Math.PI);
            ctx.fill();
            ctx.globalAlpha = 1.0; // Reset
        }
    });
    
    // Store points on state for hover handler
    state.computedPoints = points;
}

// Draw Mini Bar Chart for Category Distributions
function drawCategoryBarChart() {
    const canvas = document.getElementById('category-bar-canvas');
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const width = canvas.offsetWidth;
    const height = canvas.offsetHeight;
    
    canvas.width = width;
    canvas.height = height;
    
    ctx.fillStyle = '#0d0f17';
    ctx.fillRect(0, 0, width, height);
    
    const profile = state.clusterProfiles[state.selectedClusterId];
    if (!profile) return;
    
    const cats = profile.favoriteCategories;
    const sortedCats = Object.keys(cats).sort((a, b) => cats[b] - cats[a]);
    
    const margin = { top: 10, right: 20, bottom: 20, left: 80 };
    const chartWidth = width - margin.left - margin.right;
    const chartHeight = height - margin.top - margin.bottom;
    
    const barHeight = Math.floor(chartHeight / Math.max(1, sortedCats.length)) - 6;
    
    sortedCats.forEach((cat, idx) => {
        const val = cats[cat];
        const y = margin.top + idx * (barHeight + 6);
        const barWidth = (val / 100) * chartWidth;
        
        // Category Label
        ctx.fillStyle = '#94a3b8';
        ctx.font = '11px Inter';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(cat, margin.left - 10, y + barHeight / 2);
        
        // Bar background track
        ctx.fillStyle = 'rgba(255, 255, 255, 0.03)';
        ctx.fillRect(margin.left, y, chartWidth, barHeight);
        
        // Bar Fill
        const grad = ctx.createLinearGradient(margin.left, 0, margin.left + barWidth, 0);
        grad.addColorStop(0, CLUSTER_COLORS[state.selectedClusterId % CLUSTER_COLORS.length]);
        grad.addColorStop(1, '#a5b4fc');
        
        ctx.fillStyle = grad;
        ctx.fillRect(margin.left, y, barWidth, barHeight);
        
        // Percentage Value Label
        ctx.fillStyle = '#ffffff';
        ctx.font = '10px Outfit';
        ctx.textAlign = 'left';
        ctx.fillText(`${val.toFixed(0)}%`, margin.left + Math.max(5, barWidth + 5), y + barHeight / 2);
    });
}

// Draw Demographic Polar Comparison Chart
function drawRadarChart() {
    const canvas = document.getElementById('radar-canvas');
    if (!canvas) return;
    
    const ctx = canvas.getContext('2d');
    const width = canvas.offsetWidth;
    const height = canvas.offsetHeight;
    
    canvas.width = width;
    canvas.height = height;
    
    ctx.fillStyle = '#0d0f17';
    ctx.fillRect(0, 0, width, height);
    
    const profile = state.clusterProfiles[state.selectedClusterId];
    if (!profile) return;
    
    // Calculate global metrics averages to compare
    const globalAvgs = {
        Age: state.rawCustomers.reduce((s, c) => s + c.Age, 0) / state.rawCustomers.length,
        Income: state.rawCustomers.reduce((s, c) => s + c.Annual_Income, 0) / state.rawCustomers.length,
        Spending_Score: state.rawCustomers.reduce((s, c) => s + c.Spending_Score, 0) / state.rawCustomers.length,
        Purchase_Frequency: state.rawCustomers.reduce((s, c) => s + c.Purchase_Frequency, 0) / state.rawCustomers.length,
        Recency: state.rawCustomers.reduce((s, c) => s + c.Recency, 0) / state.rawCustomers.length
    };
    
    // Normalize profile metrics (0 to 1) based on global maxima
    // Min/Max boundaries for normalization
    const bounds = {
        Age: [18, 70],
        Income: [15000, 160000],
        Spending_Score: [1, 100],
        Purchase_Frequency: [1, 50],
        Recency: [1, 260]
    };
    
    const features = ['Age', 'Income', 'Spending_Score', 'Purchase_Frequency', 'Recency'];
    const displayLabels = ['Age', 'Income', 'Spend', 'Freq', 'Recency'];
    
    const normalize = (val, feat) => {
        const b = bounds[feat];
        let scaled = (val - b[0]) / (b[1] - b[0]);
        if (feat === 'Recency') scaled = 1 - scaled; // Invert recency (low recency is positive)
        return Math.max(0.1, Math.min(1.0, scaled));
    };
    
    const profileNorm = [
        normalize(profile.Avg_Age, 'Age'),
        normalize(profile.Avg_Income, 'Income'),
        normalize(profile.Avg_Spend_Score, 'Spending_Score'),
        normalize(profile.Avg_Frequency, 'Purchase_Frequency'),
        normalize(profile.Avg_Recency, 'Recency')
    ];
    
    const globalNorm = [
        normalize(globalAvgs.Age, 'Age'),
        normalize(globalAvgs.Income, 'Income'),
        normalize(globalAvgs.Spending_Score, 'Spending_Score'),
        normalize(globalAvgs.Purchase_Frequency, 'Purchase_Frequency'),
        normalize(globalAvgs.Recency, 'Recency')
    ];
    
    const centerX = width / 2;
    const centerY = height / 2 - 5;
    const radius = Math.min(centerX, centerY) - 25;
    
    const numAxes = features.length;
    
    // Draw radar axis web
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 1;
    
    // 3 concentric web rings
    [0.33, 0.66, 1.0].forEach(level => {
        ctx.beginPath();
        for (let i = 0; i < numAxes; i++) {
            const angle = (i * 2 * Math.PI) / numAxes - Math.PI / 2;
            const x = centerX + Math.cos(angle) * radius * level;
            const y = centerY + Math.sin(angle) * radius * level;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();
    });
    
    // Draw Spokes & Labels
    ctx.fillStyle = '#64748b';
    ctx.font = '9px Outfit';
    ctx.textAlign = 'center';
    
    for (let i = 0; i < numAxes; i++) {
        const angle = (i * 2 * Math.PI) / numAxes - Math.PI / 2;
        const outerX = centerX + Math.cos(angle) * radius;
        const outerY = centerY + Math.sin(angle) * radius;
        
        ctx.beginPath();
        ctx.moveTo(centerX, centerY);
        ctx.lineTo(outerX, outerY);
        ctx.stroke();
        
        // Label positioning offsets
        const labelX = centerX + Math.cos(angle) * (radius + 14);
        const labelY = centerY + Math.sin(angle) * (radius + 10);
        ctx.fillText(displayLabels[i], labelX, labelY);
    }
    
    // Draw Global Baseline (Semi-transparent Grey Shape)
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.04)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < numAxes; i++) {
        const angle = (i * 2 * Math.PI) / numAxes - Math.PI / 2;
        const r = globalNorm[i] * radius;
        const x = centerX + Math.cos(angle) * r;
        const y = centerY + Math.sin(angle) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    
    // Draw Cluster Profile Shape (Colored Solid outline + Glowing background)
    const color = CLUSTER_COLORS[state.selectedClusterId % CLUSTER_COLORS.length];
    ctx.strokeStyle = color;
    ctx.fillStyle = CLUSTER_GLOWS[state.selectedClusterId % CLUSTER_GLOWS.length];
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < numAxes; i++) {
        const angle = (i * 2 * Math.PI) / numAxes - Math.PI / 2;
        const r = profileNorm[i] * radius;
        const x = centerX + Math.cos(angle) * r;
        const y = centerY + Math.sin(angle) * r;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
}

// Generate Legend Elements Dynamically
function renderLegends() {
    const container = document.getElementById('scatter-legend');
    if (!container) return;
    
    container.innerHTML = '';
    for (let c = 0; c < state.activeK; c++) {
        const profile = state.clusterProfiles[c];
        if (!profile) continue;
        
        const item = document.createElement('div');
        item.className = `legend-item ${c === state.selectedClusterId ? 'active' : ''}`;
        
        const dot = document.createElement('span');
        dot.className = 'legend-dot';
        dot.style.backgroundColor = CLUSTER_COLORS[c % CLUSTER_COLORS.length];
        
        const labelText = document.createTextNode(`${profile.name} (${profile.pct.toFixed(0)}%)`);
        
        item.appendChild(dot);
        item.appendChild(labelText);
        
        item.addEventListener('click', () => {
            state.selectedClusterId = c;
            updateUI();
        });
        
        container.appendChild(item);
    }
}

// Populate Selector options
function populateSegmentDropdown() {
    const select = document.getElementById('select-active-segment');
    if (!select) return;
    
    const currVal = select.value;
    select.innerHTML = '';
    
    for (let c = 0; c < state.activeK; c++) {
        const profile = state.clusterProfiles[c];
        if (!profile) continue;
        
        const opt = document.createElement('option');
        opt.value = c;
        opt.textContent = `${profile.name} (Cluster ${c})`;
        if (c === state.selectedClusterId) opt.selected = true;
        select.appendChild(opt);
    }
}

// Populate Dynamic Marketing Cards
function renderMarketingCards() {
    const container = document.getElementById('marketing-cards-container');
    if (!container) return;
    
    container.innerHTML = '';
    
    // Marketing strategies library based on label names
    const strategies = {
        "VIP / Elite Spenders": {
            class: "vip",
            channel: "Exclusive Email & Direct Relationship Executive",
            strategy: "Focus on maximizing lifetime value and offering white-glove treatment. They are not price-sensitive, so avoid discount fatigue.",
            actions: [
                "Invite to early access product drops and private VIP launches",
                "Offer a personal concierge service and direct feedback lines",
                "Promote premium cross-category loyalty tier benefits"
            ]
        },
        "Conservative High-Earners": {
            class: "conservative",
            channel: "Curated Newsletter & High-Value Direct Mail",
            strategy: "Engage with reliability and premium features. They make fewer orders but spend heavily. Position products as long-term investments.",
            actions: [
                "Recommend high-quality warranty upgrades and care kits",
                "Send seasonal catalogs with top-rated items in home & kitchen",
                "Provide detailed specifications and consumer reports comparison"
            ]
        },
        "Impulsive Budget Shoppers": {
            class: "impulsive",
            channel: "Social Media Ads (TikTok, Instagram) & Push Notifications",
            strategy: "Leverage FOMO (Fear Of Missing Out), flash sales, and influencer partnerships. Highly sensitive to design trends and immediate gratification.",
            actions: [
                "Deploy limited-time discount codes via mobile push notifications",
                "Showcase user-generated content and trending hashtag products",
                "Offer 'Buy Now, Pay Later' (BNPL) payment flexibility at checkout"
            ]
        },
        "Frugal Value Seekers": {
            class: "frugal",
            channel: "SMS Alerts & Discount/Clearance Sections",
            strategy: "Trigger on cost savings, clearance events, and value bundles. Highly price-elastic; marketing should focus entirely on value.",
            actions: [
                "Highlight clearance sales, buy-one-get-one deals, and free shipping thresholds",
                "Recommend budget-friendly essentials and bundles",
                "Target reactivating emails offering custom discounts on items left in cart"
            ]
        },
        "Steady Core Customers": {
            class: "steady",
            channel: "Retargeting Ads & Personalized Web Experience",
            strategy: "Maintain consistent touchpoints to prevent churn. Promote subscription models (Subscribe & Save) for recurring purchases.",
            actions: [
                "Suggest replenishment orders based on average purchase recency (e.g., 30-day cycles)",
                "Request product reviews in exchange for minor loyalty points",
                "Run standard cross-sell campaigns based on their primary categories"
            ]
        }
    };
    
    for (let c = 0; c < state.activeK; c++) {
        const profile = state.clusterProfiles[c];
        if (!profile) continue;
        
        // Match profile label or fallback to steady template
        let cardKey = Object.keys(strategies).find(k => profile.name.includes(k.split(' ')[0]));
        let cardData = strategies[cardKey] || strategies["Steady Core Customers"];
        
        const card = document.createElement('div');
        card.className = `marketing-card ${cardData.class}`;
        
        const listItems = cardData.actions.map(act => `
            <div class="m-action-item">
                <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2.5" fill="none" style="color:var(--color-${cardData.class})"><polyline points="20 6 9 17 4 12"/></svg>
                <span>${act}</span>
            </div>
        `).join('');
        
        card.innerHTML = `
            <div class="m-title-area">
                <span class="m-cluster-label">Cluster ${c} (${profile.pct.toFixed(0)}%)</span>
                <span class="m-channel-tag">${cardData.channel.split('&')[0]}</span>
            </div>
            <h3 class="m-title" style="color:var(--color-${cardData.class})">${profile.name}</h3>
            <p class="m-channel-tag" style="margin-top: 4px; font-size:11px; text-transform:none; color: #64748b">
                <strong>Primary Channel:</strong> ${cardData.channel}
            </p>
            <p class="m-strategy">${cardData.strategy}</p>
            <div class="m-action-list">
                <h4 style="font-size:11px; text-transform:uppercase; color:#94a3b8; margin-bottom:8px">Target Campaigns</h4>
                ${listItems}
            </div>
        `;
        
        container.appendChild(card);
    }
}

// Update DOM elements with active state calculations
function updateUI() {
    // 1. Update Ribbon KPIs
    document.getElementById('val-total-customers').textContent = state.rawCustomers.length.toLocaleString();
    document.getElementById('val-active-clusters').textContent = state.activeK;
    document.getElementById('val-silhouette-score').textContent = state.silhouetteScore.toFixed(3);
    
    // Evaluate Silhouette Score qualitatively
    const silEval = document.getElementById('val-sil-evaluation');
    if (state.silhouetteScore > 0.55) {
        silEval.textContent = 'Excellent separation';
        silEval.className = 'trend positive';
    } else if (state.silhouetteScore > 0.4) {
        silEval.textContent = 'Good structure';
        silEval.className = 'trend positive';
    } else {
        silEval.textContent = 'Weak structures';
        silEval.className = 'trend';
    }
    
    // Calculate global average monetary
    const globalMonetaryAvg = state.rawCustomers.reduce((s, c) => s + c.Monetary_Value, 0) / state.rawCustomers.length;
    document.getElementById('val-average-monetary').textContent = `$${Math.round(globalMonetaryAvg).toLocaleString()}`;
    
    // 2. Refresh active profiling card
    const profile = state.clusterProfiles[state.selectedClusterId];
    if (profile) {
        document.getElementById('seg-name').textContent = profile.name;
        document.getElementById('seg-name').style.color = CLUSTER_COLORS[state.selectedClusterId % CLUSTER_COLORS.length];
        document.getElementById('seg-badge').textContent = `Cluster ${state.selectedClusterId} (${profile.pct.toFixed(1)}%)`;
        document.getElementById('seg-desc').textContent = profile.desc;
        
        document.getElementById('seg-age').textContent = `${profile.Age.toFixed(1)} yrs`;
        document.getElementById('seg-income').textContent = `$${Math.round(profile.Annual_Income).toLocaleString()}`;
        document.getElementById('seg-spend').textContent = `${profile.Spending_Score.toFixed(1)} / 100`;
        document.getElementById('seg-freq').textContent = `${profile.Purchase_Frequency.toFixed(1)} orders/yr`;
        document.getElementById('seg-monetary').textContent = `$${Math.round(profile.Monetary_Value).toLocaleString()}/yr`;
        document.getElementById('seg-recency').textContent = `${Math.round(profile.Recency)} days ago`;
    }
    
    // 3. Redraw Canvases
    drawScatterPlot();
    drawCategoryBarChart();
    drawRadarChart();
    
    // 4. Update legend nodes and dropdown lists
    renderLegends();
    populateSegmentDropdown();
    renderMarketingCards();
}

// Setup Event Listeners and Routing
function setupEventListeners() {
    // Sidebar Navigation Tabs Routing
    const sections = ['dashboard', 'marketing', 'tutorial'];
    sections.forEach(sec => {
        const navItem = document.getElementById(`nav-${sec}`);
        if (navItem) {
            navItem.addEventListener('click', (e) => {
                e.preventDefault();
                
                // Toggle active class on nav tags
                sections.forEach(s => document.getElementById(`nav-${s}`).classList.remove('active'));
                navItem.classList.add('active');
                
                // Toggle active class on page section containers
                sections.forEach(s => document.getElementById(`sec-${s}`).classList.remove('active'));
                document.getElementById(`sec-${sec}`).classList.add('active');
                
                state.activeSection = sec;
                
                // Redraw canvas if dashboard returns active
                if (sec === 'dashboard') {
                    setTimeout(updateUI, 50);
                }
            });
        }
    });

    // Control parameters change handlers
    const rangeK = document.getElementById('select-k');
    const rangeKVal = document.getElementById('select-k-val');
    if (rangeK && rangeKVal) {
        rangeK.addEventListener('input', (e) => {
            rangeKVal.textContent = e.target.value;
            state.activeK = parseInt(e.target.value);
        });
        
        rangeK.addEventListener('change', () => {
            // Re-run pipeline when K is confirmed
            if (state.selectedClusterId >= state.activeK) {
                state.selectedClusterId = 0;
            }
            runPipeline();
            updateUI();
        });
    }
    
    // Feature options checkboxes mapping
    // Note: age & income are locked. Spending score, frequency, monetary value, recency are optional.
    const optionalCheckboxes = ['chk-spend', 'chk-freq', 'chk-monetary', 'chk-recency'];
    optionalCheckboxes.forEach(id => {
        const chk = document.getElementById(id);
        if (chk) {
            chk.addEventListener('change', () => {
                // Reassemble clustering features dynamically
                const features = ['Age', 'Annual_Income'];
                if (document.getElementById('chk-spend').checked) features.push('Spending_Score');
                if (document.getElementById('chk-freq').checked) features.push('Purchase_Frequency');
                if (document.getElementById('chk-monetary').checked) features.push('Monetary_Value');
                if (document.getElementById('chk-recency').checked) features.push('Recency');
                
                state.clusteringFeatures = features;
                runPipeline();
                updateUI();
            });
        }
    });

    // Dropdown profile segment change handler
    const selectSeg = document.getElementById('select-active-segment');
    if (selectSeg) {
        selectSeg.addEventListener('change', (e) => {
            state.selectedClusterId = parseInt(e.target.value);
            updateUI();
        });
    }

    // Toggle 2D PCA vs Features Scatter Plot mapping
    const btnPca = document.getElementById('toggle-pca');
    const btnFeat = document.getElementById('toggle-features');
    if (btnPca && btnFeat) {
        btnPca.addEventListener('click', () => {
            btnPca.classList.add('active');
            btnFeat.classList.remove('active');
            state.scatterMode = 'pca';
            drawScatterPlot();
        });
        
        btnFeat.addEventListener('click', () => {
            btnFeat.classList.add('active');
            btnPca.classList.remove('active');
            state.scatterMode = 'features';
            drawScatterPlot();
        });
    }

    // Regenerate Data Button trigger
    const btnGen = document.getElementById('btn-generate-data');
    if (btnGen) {
        btnGen.addEventListener('click', () => {
            state.rawCustomers = generateSyntheticDataset(1000);
            runPipeline();
            updateUI();
            
            // Pulse visual feedback
            btnGen.classList.add('btn-secondary');
            setTimeout(() => btnGen.classList.remove('btn-secondary'), 300);
        });
    }

    // Run Clustering explicitly
    const btnRun = document.getElementById('btn-run-clustering');
    if (btnRun) {
        btnRun.addEventListener('click', () => {
            runPipeline();
            updateUI();
            
            // Change text feedback
            const original = btnRun.textContent;
            btnRun.textContent = "Clustering Re-Run!";
            setTimeout(() => btnRun.textContent = original, 1000);
        });
    }
    
    // Canvas Mouse Interaction for Tooltips & Dot Selection
    const canvas = document.getElementById('scatter-canvas');
    const tooltip = document.getElementById('scatter-tooltip');
    
    if (canvas && tooltip) {
        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            // Map mouse coordinates to canvas internal pixel coordinates
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            
            const mouseX = (e.clientX - rect.left) * scaleX;
            const mouseY = (e.clientY - rect.top) * scaleY;
            
            // Find closest coordinate point
            let closestPoint = null;
            let minDistance = 14; // Pick radius threshold (in pixels)
            
            if (state.computedPoints) {
                state.computedPoints.forEach(p => {
                    const dist = Math.hypot(p.screenX - mouseX, p.screenY - mouseY);
                    if (dist < minDistance) {
                        minDistance = dist;
                        closestPoint = p;
                    }
                });
            }
            
            if (closestPoint) {
                state.hoveredCustomer = closestPoint.original;
                canvas.style.cursor = 'pointer';
                
                // Show tooltip
                const clusterProfile = state.clusterProfiles[closestPoint.cluster];
                const clusterName = clusterProfile ? clusterProfile.name : `Cluster ${closestPoint.cluster}`;
                const color = CLUSTER_COLORS[closestPoint.cluster % CLUSTER_COLORS.length];
                
                tooltip.style.display = 'block';
                tooltip.style.left = `${e.clientX - rect.left + 15}px`;
                tooltip.style.top = `${e.clientY - rect.top + 15}px`;
                
                tooltip.innerHTML = `
                    <div style="font-weight:700; margin-bottom: 4px; font-family:var(--font-heading)">${closestPoint.id}</div>
                    <div style="font-weight:600; font-size:10px; color:${color}; text-transform:uppercase; margin-bottom: 6px">${clusterName}</div>
                    <div style="color:var(--color-neutral-dim); line-height:1.4">
                        Age: <strong>${closestPoint.original.Age} yrs</strong><br/>
                        Income: <strong>$${closestPoint.original.Annual_Income.toLocaleString()}</strong><br/>
                        Spend Score: <strong>${closestPoint.original.Spending_Score}/100</strong>
                    </div>
                `;
                
                // Repaint to highlight hovered point
                drawScatterPlot();
            } else {
                if (state.hoveredCustomer !== null) {
                    state.hoveredCustomer = null;
                    tooltip.style.display = 'none';
                    canvas.style.cursor = 'crosshair';
                    drawScatterPlot();
                }
            }
        });
        
        canvas.addEventListener('mouseleave', () => {
            state.hoveredCustomer = null;
            tooltip.style.display = 'none';
            drawScatterPlot();
        });
        
        canvas.addEventListener('click', (e) => {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            const mouseX = (e.clientX - rect.left) * scaleX;
            const mouseY = (e.clientY - rect.top) * scaleY;
            
            let closestPoint = null;
            let minDistance = 14;
            
            if (state.computedPoints) {
                state.computedPoints.forEach(p => {
                    const dist = Math.hypot(p.screenX - mouseX, p.screenY - mouseY);
                    if (dist < minDistance) {
                        minDistance = dist;
                        closestPoint = p;
                    }
                });
            }
            
            if (closestPoint) {
                state.selectedCustomer = closestPoint.original;
                state.selectedClusterId = closestPoint.cluster;
                updateUI();
            } else {
                if (state.selectedCustomer !== null) {
                    state.selectedCustomer = null;
                    updateUI();
                }
            }
        });
    }
}

// Window resizing canvas scaling adjustments
window.addEventListener('resize', () => {
    if (state.activeSection === 'dashboard') {
        drawScatterPlot();
        drawCategoryBarChart();
        drawRadarChart();
    }
});

// ==========================================================================
// 4. Initialisation
// ==========================================================================

function init() {
    // Generate initial customer list
    state.rawCustomers = generateSyntheticDataset(1000);
    
    // Execute default clustering calculations
    runPipeline();
    
    // Setup UI navigation and action listeners
    setupEventListeners();
    
    // Update display widgets
    updateUI();
    
    console.log("Aura Analytics Dashboard initialized successfully.");
}

// Start application when DOM renders
document.addEventListener('DOMContentLoaded', init);
