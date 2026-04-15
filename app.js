/* =============================================
   AquaScan — Application Logic
   =============================================
   Handles:
   1. Image upload (drag & drop + file input)
   2. Water detection via pixel analysis
   3. Comparison mode (reference vs current)
   4. Single image analysis mode
   5. Gauge chart rendering
   6. Compensation calculation
   7. Report download
   ============================================= */

(function () {
    'use strict';

    // ───────────────────────────────────────────
    // STATE
    // ───────────────────────────────────────────
    const state = {
        referenceImage: null,   // File object
        currentImage: null,     // File object
        singleImage: null,      // File object
        analysisResult: null,   // { waterPercent, dryPercent, totalPixels, damageLevel }
        mode: null,             // 'comparison' | 'single'
    };

    // ───────────────────────────────────────────
    // COMPENSATION RATES (₹ per acre)
    // ───────────────────────────────────────────
    const COMPENSATION_RATES = [
        { min: 0,  max: 25, level: 'Minimal',    rate: 5000  },
        { min: 25, max: 50, level: 'Moderate',   rate: 10000 },
        { min: 50, max: 75, level: 'Severe',     rate: 15000 },
        { min: 75, max: 100, level: 'Total Loss', rate: 20000 },
    ];

    // Crop multipliers (some crops are more valuable)
    const CROP_MULTIPLIERS = {
        rice: 1.0,
        wheat: 1.1,
        cotton: 1.3,
        sugarcane: 1.4,
        maize: 1.0,
        soybean: 1.1,
        pulses: 1.2,
        vegetables: 1.5,
        other: 1.0,
    };

    // ───────────────────────────────────────────
    // DOM REFERENCES
    // ───────────────────────────────────────────
    const $ = (sel) => document.querySelector(sel);
    const $$ = (sel) => document.querySelectorAll(sel);

    // Drop zones
    const dropZoneRef = $('#drop-zone-ref');
    const dropZoneCur = $('#drop-zone-cur');
    const dropZoneSingle = $('#drop-zone-single');

    // File inputs
    const inputRef = $('#input-ref');
    const inputCur = $('#input-cur');
    const inputSingle = $('#input-single');

    // Previews
    const previewRef = $('#preview-ref');
    const previewCur = $('#preview-cur');
    const previewSingle = $('#preview-single');
    const previewImgRef = $('#preview-img-ref');
    const previewImgCur = $('#preview-img-cur');
    const previewImgSingle = $('#preview-img-single');

    // Buttons
    const btnAnalyze = $('#btn-analyze');
    const btnCalculateComp = $('#btn-calculate-comp');
    const btnDownloadReport = $('#btn-download-report');

    // Sections
    const resultsSection = $('#results-section');
    const compensationSection = $('#compensation-section');
    const analysisProgress = $('#analysis-progress');
    const resultsContent = $('#results-content');

    // Canvases
    const canvasOriginal = $('#canvas-original');
    const canvasOverlay = $('#canvas-overlay');
    const processCanvasRef = $('#process-canvas-ref');
    const processCanvasCur = $('#process-canvas-cur');
    const gaugeChart = $('#gauge-chart');

    // ───────────────────────────────────────────
    // INITIALIZATION
    // ───────────────────────────────────────────
    function init() {
        setupDropZone(dropZoneRef, inputRef, 'reference');
        setupDropZone(dropZoneCur, inputCur, 'current');
        setupDropZone(dropZoneSingle, inputSingle, 'single');

        // Remove buttons
        $('#remove-ref').addEventListener('click', (e) => { e.stopPropagation(); removeImage('reference'); });
        $('#remove-cur').addEventListener('click', (e) => { e.stopPropagation(); removeImage('current'); });
        $('#remove-single').addEventListener('click', (e) => { e.stopPropagation(); removeImage('single'); });

        // Analyze button
        btnAnalyze.addEventListener('click', handleAnalyze);

        // Compensation form
        $('#compensation-form').addEventListener('submit', handleCompensation);

        // Download report
        btnDownloadReport.addEventListener('click', downloadReport);

        // Smooth scroll for anchors
        $$('a[href^="#"]').forEach(a => {
            a.addEventListener('click', (e) => {
                const target = document.querySelector(a.getAttribute('href'));
                if (target) {
                    e.preventDefault();
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            });
        });

        // Intersection observer for fade-in animations
        setupScrollAnimations();
    }

    // ───────────────────────────────────────────
    // DRAG & DROP / FILE UPLOAD
    // ───────────────────────────────────────────
    function setupDropZone(zone, input, type) {
        // Click to browse
        zone.addEventListener('click', () => input.click());

        // File selected
        input.addEventListener('change', () => {
            if (input.files.length > 0) {
                handleFileSelect(input.files[0], type);
            }
        });

        // Drag events
        zone.addEventListener('dragover', (e) => {
            e.preventDefault();
            zone.classList.add('drag-over');
        });
        zone.addEventListener('dragleave', () => {
            zone.classList.remove('drag-over');
        });
        zone.addEventListener('drop', (e) => {
            e.preventDefault();
            zone.classList.remove('drag-over');
            if (e.dataTransfer.files.length > 0) {
                handleFileSelect(e.dataTransfer.files[0], type);
            }
        });
    }

    function handleFileSelect(file, type) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file (PNG, JPG, TIFF).');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            const dataUrl = e.target.result;

            if (type === 'reference') {
                state.referenceImage = dataUrl;
                previewImgRef.src = dataUrl;
                previewRef.style.display = 'block';
                dropZoneRef.querySelector('.drop-zone-content').style.display = 'none';
            } else if (type === 'current') {
                state.currentImage = dataUrl;
                previewImgCur.src = dataUrl;
                previewCur.style.display = 'block';
                dropZoneCur.querySelector('.drop-zone-content').style.display = 'none';
            } else if (type === 'single') {
                state.singleImage = dataUrl;
                previewImgSingle.src = dataUrl;
                previewSingle.style.display = 'block';
                dropZoneSingle.querySelector('.drop-zone-content').style.display = 'none';
            }

            updateAnalyzeButton();
        };
        reader.readAsDataURL(file);
    }

    function removeImage(type) {
        if (type === 'reference') {
            state.referenceImage = null;
            inputRef.value = '';
            previewRef.style.display = 'none';
            dropZoneRef.querySelector('.drop-zone-content').style.display = 'flex';
        } else if (type === 'current') {
            state.currentImage = null;
            inputCur.value = '';
            previewCur.style.display = 'none';
            dropZoneCur.querySelector('.drop-zone-content').style.display = 'flex';
        } else if (type === 'single') {
            state.singleImage = null;
            inputSingle.value = '';
            previewSingle.style.display = 'none';
            dropZoneSingle.querySelector('.drop-zone-content').style.display = 'flex';
        }
        updateAnalyzeButton();
    }

    function updateAnalyzeButton() {
        const comparisonReady = state.referenceImage && state.currentImage;
        const singleReady = state.singleImage;
        btnAnalyze.disabled = !(comparisonReady || singleReady);

        if (comparisonReady) {
            state.mode = 'comparison';
        } else if (singleReady) {
            state.mode = 'single';
        } else {
            state.mode = null;
        }
    }

    // ───────────────────────────────────────────
    // ANALYSIS
    // ───────────────────────────────────────────
    async function handleAnalyze() {
        if (!state.mode) return;

        // Show results section & progress
        resultsSection.classList.remove('hidden');
        analysisProgress.classList.remove('hidden');
        resultsContent.classList.add('hidden');
        compensationSection.classList.add('hidden');

        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

        // Simulate progress
        await animateProgress();

        let result;
        if (state.mode === 'comparison') {
            result = await analyzeComparison(state.referenceImage, state.currentImage);
        } else {
            result = await analyzeSingleImage(state.singleImage);
        }

        state.analysisResult = result;

        // Hide progress, show results
        analysisProgress.classList.add('hidden');
        resultsContent.classList.remove('hidden');
        compensationSection.classList.remove('hidden');

        // Render results
        renderResults(result);
    }

    function animateProgress() {
        return new Promise((resolve) => {
            const bar = $('#progress-bar');
            const text = $('#progress-text');
            const steps = [
                { pct: 15, msg: 'Loading satellite imagery...' },
                { pct: 30, msg: 'Preprocessing pixel data...' },
                { pct: 50, msg: 'Running water detection model...' },
                { pct: 70, msg: 'Analyzing waterlogged regions...' },
                { pct: 85, msg: 'Calculating coverage area...' },
                { pct: 95, msg: 'Generating overlay map...' },
                { pct: 100, msg: 'Analysis complete!' },
            ];

            let i = 0;
            const interval = setInterval(() => {
                if (i >= steps.length) {
                    clearInterval(interval);
                    setTimeout(resolve, 400);
                    return;
                }
                bar.style.width = steps[i].pct + '%';
                text.textContent = steps[i].msg;
                i++;
            }, 450);
        });
    }

    // ───────────────────────────────────────────
    // WATER DETECTION — SINGLE IMAGE
    // ───────────────────────────────────────────
    function analyzeSingleImage(imageSrc) {
        return new Promise((resolve) => {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.onload = () => {
                const w = img.width;
                const h = img.height;

                // Draw original on display canvas
                canvasOriginal.width = w;
                canvasOriginal.height = h;
                const ctxOrig = canvasOriginal.getContext('2d');
                ctxOrig.drawImage(img, 0, 0);

                // Process pixels
                processCanvasRef.width = w;
                processCanvasRef.height = h;
                const ctxProcess = processCanvasRef.getContext('2d');
                ctxProcess.drawImage(img, 0, 0);
                const imageData = ctxProcess.getImageData(0, 0, w, h);
                const pixels = imageData.data;

                let waterPixels = 0;
                const totalPixels = w * h;

                // Create overlay
                canvasOverlay.width = w;
                canvasOverlay.height = h;
                const ctxOverlay = canvasOverlay.getContext('2d');
                ctxOverlay.drawImage(img, 0, 0);
                const overlayData = ctxOverlay.getImageData(0, 0, w, h);
                const overlayPixels = overlayData.data;

                for (let i = 0; i < pixels.length; i += 4) {
                    const r = pixels[i];
                    const g = pixels[i + 1];
                    const b = pixels[i + 2];

                    const isWater = detectWaterPixel(r, g, b);

                    if (isWater) {
                        waterPixels++;
                        // Highlight water in blue overlay
                        overlayPixels[i] = 30;       // R
                        overlayPixels[i + 1] = 100;  // G
                        overlayPixels[i + 2] = 255;   // B
                        overlayPixels[i + 3] = 200;   // A
                    } else {
                        // Slight green tint for land
                        overlayPixels[i] = Math.min(255, pixels[i] * 0.7 + 20);
                        overlayPixels[i + 1] = Math.min(255, pixels[i + 1] * 0.8 + 40);
                        overlayPixels[i + 2] = Math.min(255, pixels[i + 2] * 0.6);
                        overlayPixels[i + 3] = 220;
                    }
                }

                ctxOverlay.putImageData(overlayData, 0, 0);

                const waterPercent = (waterPixels / totalPixels) * 100;
                const damageLevel = getDamageLevel(waterPercent);

                resolve({
                    waterPercent: Math.round(waterPercent * 100) / 100,
                    dryPercent: Math.round((100 - waterPercent) * 100) / 100,
                    totalPixels,
                    waterPixels,
                    damageLevel,
                });
            };
            img.src = imageSrc;
        });
    }

    // ───────────────────────────────────────────
    // WATER DETECTION — COMPARISON MODE
    // ───────────────────────────────────────────
    function analyzeComparison(refSrc, curSrc) {
        return new Promise((resolve) => {
            const refImg = new Image();
            const curImg = new Image();
            let loadedCount = 0;

            const onBothLoaded = () => {
                // Use current image dimensions
                const w = curImg.width;
                const h = curImg.height;

                // Draw current image as "original" display
                canvasOriginal.width = w;
                canvasOriginal.height = h;
                const ctxOrig = canvasOriginal.getContext('2d');
                ctxOrig.drawImage(curImg, 0, 0);

                // Get reference pixels
                processCanvasRef.width = w;
                processCanvasRef.height = h;
                const ctxRef = processCanvasRef.getContext('2d');
                ctxRef.drawImage(refImg, 0, 0, w, h);
                const refData = ctxRef.getImageData(0, 0, w, h).data;

                // Get current pixels
                processCanvasCur.width = w;
                processCanvasCur.height = h;
                const ctxCur = processCanvasCur.getContext('2d');
                ctxCur.drawImage(curImg, 0, 0);
                const curData = ctxCur.getImageData(0, 0, w, h).data;

                // Create overlay
                canvasOverlay.width = w;
                canvasOverlay.height = h;
                const ctxOverlay = canvasOverlay.getContext('2d');
                ctxOverlay.drawImage(curImg, 0, 0);
                const overlayImgData = ctxOverlay.getImageData(0, 0, w, h);
                const overlayPixels = overlayImgData.data;

                let waterPixels = 0;
                const totalPixels = w * h;

                for (let i = 0; i < curData.length; i += 4) {
                    const rRef = refData[i], gRef = refData[i + 1], bRef = refData[i + 2];
                    const rCur = curData[i], gCur = curData[i + 1], bCur = curData[i + 2];

                    // Check if current pixel is water (and reference was not)
                    const curIsWater = detectWaterPixel(rCur, gCur, bCur);
                    const refIsWater = detectWaterPixel(rRef, gRef, bRef);

                    // Also check pixel difference (significant change towards blue/dark)
                    const diffR = Math.abs(rCur - rRef);
                    const diffG = Math.abs(gCur - gRef);
                    const diffB = Math.abs(bCur - bRef);
                    const totalDiff = diffR + diffG + diffB;
                    const significantChange = totalDiff > 80;

                    const isNewWater = (curIsWater && !refIsWater) || (curIsWater && significantChange);
                    // Also catch areas that are water in both (already flooded)
                    const isWater = curIsWater;

                    if (isWater) {
                        waterPixels++;
                        overlayPixels[i] = 30;
                        overlayPixels[i + 1] = 100;
                        overlayPixels[i + 2] = 255;
                        overlayPixels[i + 3] = isNewWater ? 220 : 180;
                    } else {
                        overlayPixels[i] = Math.min(255, curData[i] * 0.7 + 20);
                        overlayPixels[i + 1] = Math.min(255, curData[i + 1] * 0.8 + 40);
                        overlayPixels[i + 2] = Math.min(255, curData[i + 2] * 0.6);
                        overlayPixels[i + 3] = 220;
                    }
                }

                ctxOverlay.putImageData(overlayImgData, 0, 0);

                const waterPercent = (waterPixels / totalPixels) * 100;
                const damageLevel = getDamageLevel(waterPercent);

                resolve({
                    waterPercent: Math.round(waterPercent * 100) / 100,
                    dryPercent: Math.round((100 - waterPercent) * 100) / 100,
                    totalPixels,
                    waterPixels,
                    damageLevel,
                });
            };

            refImg.crossOrigin = 'anonymous';
            curImg.crossOrigin = 'anonymous';

            refImg.onload = () => { loadedCount++; if (loadedCount === 2) onBothLoaded(); };
            curImg.onload = () => { loadedCount++; if (loadedCount === 2) onBothLoaded(); };

            refImg.src = refSrc;
            curImg.src = curSrc;
        });
    }

    // ───────────────────────────────────────────
    // PIXEL-LEVEL WATER DETECTION
    // ───────────────────────────────────────────
    function detectWaterPixel(r, g, b) {
        // Convert RGB to HSL
        const hsl = rgbToHsl(r, g, b);
        const h = hsl[0]; // 0-360
        const s = hsl[1]; // 0-100
        const l = hsl[2]; // 0-100

        // Water detection heuristics:

        // 1. Blue water: hue in blue range, decent saturation
        if (h >= 170 && h <= 260 && s > 12 && l > 10 && l < 75) {
            return true;
        }

        // 2. Dark water (muddy/standing water): very dark with low saturation
        if (l < 18 && s < 25) {
            return true;
        }

        // 3. Cyan/teal water
        if (h >= 160 && h <= 200 && s > 20 && l > 15 && l < 65) {
            return true;
        }

        // 4. Blue dominance check (b significantly higher than r and g)
        if (b > r * 1.3 && b > g * 1.1 && b > 50) {
            return true;
        }

        // 5. NDWI-like: (Green-NIR)/(Green+NIR) approximation using visible bands
        // Water absorbs red, reflects blue/green
        if (g > r && b > r && (r < 80) && (b + g) > (r * 2.5) && l < 60) {
            return true;
        }

        return false;
    }

    function rgbToHsl(r, g, b) {
        r /= 255; g /= 255; b /= 255;
        const max = Math.max(r, g, b);
        const min = Math.min(r, g, b);
        const l = (max + min) / 2;
        let h = 0, s = 0;

        if (max !== min) {
            const d = max - min;
            s = l > 0.5 ? d / (2 - max - min) : d / (max + min);

            switch (max) {
                case r: h = ((g - b) / d + (g < b ? 6 : 0)); break;
                case g: h = ((b - r) / d + 2); break;
                case b: h = ((r - g) / d + 4); break;
            }
            h *= 60;
        }

        return [Math.round(h), Math.round(s * 100), Math.round(l * 100)];
    }

    // ───────────────────────────────────────────
    // DAMAGE LEVEL
    // ───────────────────────────────────────────
    function getDamageLevel(percent) {
        for (const tier of COMPENSATION_RATES) {
            if (percent >= tier.min && percent <= tier.max) {
                return tier;
            }
        }
        return COMPENSATION_RATES[COMPENSATION_RATES.length - 1];
    }

    // ───────────────────────────────────────────
    // RENDER RESULTS
    // ───────────────────────────────────────────
    function renderResults(result) {
        // Stats
        $('#stat-waterlog').textContent = result.waterPercent + '%';
        $('#stat-dryland').textContent = result.dryPercent + '%';
        $('#stat-damage').textContent = result.damageLevel.level;
        $('#stat-pixels').textContent = result.totalPixels.toLocaleString();

        // Color-code damage
        const damageEl = $('#stat-damage');
        damageEl.style.color = getDamageColor(result.waterPercent);

        // Update compensation display
        $('#comp-waterlog-value').textContent = result.waterPercent + '% — ' + result.damageLevel.level;

        // Draw gauge
        drawGauge(result.waterPercent);

        // Scroll to results smoothly
        setTimeout(() => {
            resultsContent.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 200);
    }

    function getDamageColor(percent) {
        if (percent <= 25) return '#10b981';
        if (percent <= 50) return '#f59e0b';
        if (percent <= 75) return '#ef4444';
        return '#fca5a5';
    }

    // ───────────────────────────────────────────
    // GAUGE CHART
    // ───────────────────────────────────────────
    function drawGauge(percent) {
        const canvas = gaugeChart;
        const ctx = canvas.getContext('2d');
        const w = canvas.width;
        const h = canvas.height;
        const cx = w / 2;
        const cy = h - 30;
        const radius = Math.min(w, h) * 0.55;

        ctx.clearRect(0, 0, w, h);

        // Background arc
        ctx.beginPath();
        ctx.arc(cx, cy, radius, Math.PI, 2 * Math.PI, false);
        ctx.lineWidth = 28;
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.06)';
        ctx.lineCap = 'round';
        ctx.stroke();

        // Colored segments
        const segments = [
            { start: 0, end: 0.25, color: '#10b981' },
            { start: 0.25, end: 0.5, color: '#f59e0b' },
            { start: 0.5, end: 0.75, color: '#ef4444' },
            { start: 0.75, end: 1, color: '#dc2626' },
        ];

        segments.forEach(seg => {
            const startAngle = Math.PI + (seg.start * Math.PI);
            const endAngle = Math.PI + (seg.end * Math.PI);
            ctx.beginPath();
            ctx.arc(cx, cy, radius, startAngle, endAngle, false);
            ctx.lineWidth = 28;
            ctx.strokeStyle = seg.color + '33';
            ctx.lineCap = 'butt';
            ctx.stroke();
        });

        // Active arc (animated)
        const targetAngle = Math.PI + (Math.min(percent, 100) / 100) * Math.PI;
        const color = getDamageColor(percent);

        // Glow effect
        ctx.beginPath();
        ctx.arc(cx, cy, radius, Math.PI, targetAngle, false);
        ctx.lineWidth = 32;
        ctx.strokeStyle = color + '40';
        ctx.lineCap = 'round';
        ctx.stroke();

        // Main arc
        ctx.beginPath();
        ctx.arc(cx, cy, radius, Math.PI, targetAngle, false);
        ctx.lineWidth = 24;
        ctx.strokeStyle = color;
        ctx.lineCap = 'round';
        ctx.stroke();

        // Center text
        ctx.fillStyle = '#f1f5f9';
        ctx.font = '900 2.2rem Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(percent.toFixed(1) + '%', cx, cy - 30);

        ctx.fillStyle = '#94a3b8';
        ctx.font = '600 0.75rem Inter, sans-serif';
        ctx.fillText('WATERLOGGING', cx, cy);

        // Labels at start/end
        ctx.fillStyle = '#64748b';
        ctx.font = '600 0.65rem Inter, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText('0%', cx - radius - 10, cy + 20);
        ctx.textAlign = 'right';
        ctx.fillText('100%', cx + radius + 10, cy + 20);

        // Update label below gauge
        const label = $('#gauge-label');
        const level = getDamageLevel(percent);
        label.textContent = level.level + ' Damage';
        label.style.color = color;
    }

    // ───────────────────────────────────────────
    // COMPENSATION CALCULATION
    // ───────────────────────────────────────────
    function handleCompensation(e) {
        e.preventDefault();

        if (!state.analysisResult) {
            alert('Please run an analysis first.');
            return;
        }

        const name = $('#farmer-name').value.trim();
        const id = $('#farmer-id').value.trim();
        const area = parseFloat($('#land-area').value);
        const cropType = $('#crop-type').value;
        const district = $('#district').value.trim();

        if (!name || !id || !area || !cropType) {
            alert('Please fill in all required fields.');
            return;
        }

        const waterPercent = state.analysisResult.waterPercent;
        const tier = getDamageLevel(waterPercent);
        const cropMultiplier = CROP_MULTIPLIERS[cropType] || 1.0;
        const affectedArea = area * (waterPercent / 100);
        const baseAmount = tier.rate * affectedArea;
        const totalAmount = Math.round(baseAmount * cropMultiplier);

        // Show result
        $('#comp-placeholder').classList.add('hidden');
        const content = $('#comp-result-content');
        content.classList.remove('hidden');

        const cropNames = {
            rice: 'Rice (Paddy)', wheat: 'Wheat', cotton: 'Cotton',
            sugarcane: 'Sugarcane', maize: 'Maize', soybean: 'Soybean',
            pulses: 'Pulses', vegetables: 'Vegetables', other: 'Other',
        };

        $('#comp-total-amount').textContent = '₹' + totalAmount.toLocaleString('en-IN');
        $('#comp-out-name').textContent = name;
        $('#comp-out-id').textContent = id;
        $('#comp-out-crop').textContent = cropNames[cropType] || cropType;
        $('#comp-out-area').textContent = area + ' acres';
        $('#comp-out-waterlog').textContent = waterPercent + '%';
        $('#comp-out-damage').textContent = tier.level;
        $('#comp-out-rate').textContent = '₹' + tier.rate.toLocaleString('en-IN') + '/acre × ' + cropMultiplier + 'x';
        $('#comp-out-affected').textContent = affectedArea.toFixed(2) + ' acres';
        $('#comp-out-total').textContent = '₹' + totalAmount.toLocaleString('en-IN');

        // Color badge based on damage level
        const badge = $('#comp-badge');
        if (waterPercent > 75) {
            badge.innerHTML = '<i class="fa-solid fa-circle-exclamation"></i><span>Critical — Full Compensation</span>';
            badge.style.background = 'rgba(239, 68, 68, 0.1)';
            badge.style.color = '#ef4444';
            badge.style.borderColor = 'rgba(239, 68, 68, 0.2)';
        } else if (waterPercent > 50) {
            badge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i><span>Severe Damage — High Compensation</span>';
            badge.style.background = 'rgba(245, 158, 11, 0.1)';
            badge.style.color = '#f59e0b';
            badge.style.borderColor = 'rgba(245, 158, 11, 0.2)';
        } else {
            badge.innerHTML = '<i class="fa-solid fa-check-circle"></i><span>Compensation Approved</span>';
            badge.style.background = 'rgba(16, 185, 129, 0.1)';
            badge.style.color = '#10b981';
            badge.style.borderColor = 'rgba(16, 185, 129, 0.2)';
        }

        // Store for report
        state.compensationData = {
            name, id, area, cropType: cropNames[cropType],
            district, waterPercent, tier, affectedArea, totalAmount,
            cropMultiplier, date: new Date().toLocaleDateString('en-IN'),
        };

        // Scroll to result
        content.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    // ───────────────────────────────────────────
    // DOWNLOAD REPORT
    // ───────────────────────────────────────────
    function downloadReport() {
        if (!state.compensationData) return;
        const d = state.compensationData;

        const report = `
════════════════════════════════════════════════════
          AQUASCAN — WATERLOGGING COMPENSATION REPORT
════════════════════════════════════════════════════

Date:               ${d.date}
Report ID:          AQS-${Date.now().toString(36).toUpperCase()}

─────────────────────────────────────────
  FARMER DETAILS
─────────────────────────────────────────
Name:               ${d.name}
Farmer ID:          ${d.id}
District:           ${d.district || 'N/A'}

─────────────────────────────────────────
  FIELD DETAILS
─────────────────────────────────────────
Total Land Area:    ${d.area} acres
Crop Type:          ${d.cropType}
Crop Multiplier:    ${d.cropMultiplier}x

─────────────────────────────────────────
  ANALYSIS RESULTS
─────────────────────────────────────────
Waterlogging:       ${d.waterPercent}%
Damage Level:       ${d.tier.level}
Affected Area:      ${d.affectedArea.toFixed(2)} acres
Analysis Method:    Satellite Pixel Analysis

─────────────────────────────────────────
  COMPENSATION CALCULATION
─────────────────────────────────────────
Base Rate:          ₹${d.tier.rate.toLocaleString('en-IN')}/acre
Crop Multiplier:    ${d.cropMultiplier}x
Affected Area:      ${d.affectedArea.toFixed(2)} acres

╔═══════════════════════════════════════╗
║  TOTAL COMPENSATION:  ₹${d.totalAmount.toLocaleString('en-IN').padStart(12)}   ║
╚═══════════════════════════════════════╝

─────────────────────────────────────────
  RATE CHART
─────────────────────────────────────────
  0-25%  → Minimal    → ₹5,000/acre
 25-50%  → Moderate   → ₹10,000/acre
 50-75%  → Severe     → ₹15,000/acre
 75-100% → Total Loss → ₹20,000/acre

════════════════════════════════════════════════════
  Generated by AquaScan | aquascan.agri
════════════════════════════════════════════════════
`.trim();

        const blob = new Blob([report], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `AquaScan_Report_${d.name.replace(/\s+/g, '_')}_${d.date.replace(/\//g, '-')}.txt`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    }

    // ───────────────────────────────────────────
    // SCROLL ANIMATIONS
    // ───────────────────────────────────────────
    function setupScrollAnimations() {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('fade-in-up');
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.1 });

        $$('.step-card, .upload-card, .stat-card, .rate-table-card').forEach(el => {
            el.style.opacity = '0';
            observer.observe(el);
        });
    }

    // ───────────────────────────────────────────
    // BOOT
    // ───────────────────────────────────────────
    document.addEventListener('DOMContentLoaded', init);

})();
