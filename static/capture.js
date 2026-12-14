const video = document.querySelector("#camera");
const capturedImage = document.querySelector("#captured-image");
const cameraPlaceholder = document.querySelector("#camera-placeholder");
const faceGuide = document.querySelector("#face-guide");
const cameraTag = document.querySelector("#camera-tag");
const cameraHint = document.querySelector("#camera-hint");
const startButton = document.querySelector("#start-camera");
const captureButton = document.querySelector("#capture");
const meshCanvas = document.querySelector("#mesh");
const meshPlaceholder = document.querySelector("#mesh-placeholder");
const resultBadge = document.querySelector("#result-badge");
const resultMessage = document.querySelector("#result-message");
const metrics = document.querySelector("#metrics");
const pointCount = document.querySelector("#point-count");
const surfaceCount = document.querySelector("#surface-count");
const meshState = document.querySelector("#mesh-state");
const referenceInput = document.querySelector("#reference-photo");
const livenessState = document.querySelector("#liveness-state");
const verificationState = document.querySelector("#verification-state");
const deepfakeState = document.querySelector("#deepfake-state");

const TASKS_VISION_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

let stream = null;
let capturedUrl = null;
let landmarkerPromise = null;
let faceLandmarker = null;
let faceConnections = [];
let meshData = null;
let latestLandmarks = null;
let mediaRecorder = null;
let recordingChunks = [];
let challenge = null;
let analysisFrameId = null;
let challengeTimeout = null;
let lastAnalysisTime = 0;
let yaw = 0.35;
let pitch = 0.08;
let dragPosition = null;

function stopCamera() {
  if (analysisFrameId !== null) {
    cancelAnimationFrame(analysisFrameId);
    analysisFrameId = null;
  }
  if (challengeTimeout !== null) {
    clearTimeout(challengeTimeout);
    challengeTimeout = null;
  }
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
  mediaRecorder = null;
  challenge = null;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  faceGuide.classList.remove("visible");
  cameraTag.textContent = capturedImage.hidden ? "CAMERA OFF" : "CAPTURED";
  startButton.disabled = false;
  startButton.textContent = "Enable camera";
  captureButton.disabled = true;
}

function setResultState(label, message, kind = "") {
  resultBadge.textContent = label;
  resultBadge.className = `result-badge ${kind}`.trim();
  resultMessage.textContent = message;
}

async function loadFaceLandmarker() {
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const { FaceLandmarker, FilesetResolver } = await import(TASKS_VISION_URL);
      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      const landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: FACE_MODEL_URL },
        runningMode: "VIDEO",
        numFaces: 1,
      });
      faceConnections = FaceLandmarker.FACE_LANDMARKS_TESSELATION.map(({ start, end }) => [start, end]);
      return landmarker;
    })().catch((error) => {
      landmarkerPromise = null;
      throw error;
    });
  }
  return landmarkerPromise;
}

async function enableCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraHint.textContent = "Camera access requires HTTPS or localhost and a supported browser.";
    setResultState("UNAVAILABLE", "This browser cannot access a camera in the current context.", "error");
    return;
  }

  startButton.disabled = true;
  cameraHint.textContent = "Waiting for camera permission…";
  meshData = null;
  latestLandmarks = null;
  meshPlaceholder.hidden = false;
  meshPlaceholder.querySelector("p").textContent = "Your reconstructed face surface will appear here";
  metrics.hidden = true;
  livenessState.textContent = "—";
  verificationState.textContent = "—";
  deepfakeState.textContent = "—";
  meshCanvas.getContext("2d").clearRect(0, 0, meshCanvas.width, meshCanvas.height);
  if (capturedUrl) {
    URL.revokeObjectURL(capturedUrl);
    capturedUrl = null;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    video.srcObject = stream;
    await video.play();
    cameraPlaceholder.hidden = true;
    capturedImage.hidden = true;
    faceGuide.classList.add("visible");
    cameraTag.textContent = "LIVE PREVIEW";
    cameraHint.textContent = "Center your face inside the guide and use even lighting.";
    startButton.textContent = "Camera enabled";
    captureButton.disabled = !referenceInput.files?.[0];
    setResultState("CAMERA READY", "Choose a reference photo, then run the live challenge.");
  } catch (error) {
    stopCamera();
    const message = error.name === "NotAllowedError"
      ? "Camera permission was denied. Allow access in your browser settings and try again."
      : error.name === "NotFoundError"
        ? "No camera was found on this device."
        : "Could not start the camera. Check browser permissions and try again.";
    cameraHint.textContent = message;
    setResultState("CAMERA ERROR", message, "error");
  }
}

function captureFrame() {
  if (!video.videoWidth || !video.videoHeight) {
    cameraHint.textContent = "The camera is not ready yet. Wait for the preview and try again.";
    return null;
  }

  const side = Math.min(video.videoWidth, video.videoHeight);
  const left = Math.floor((video.videoWidth - side) / 2);
  const top = Math.floor((video.videoHeight - side) / 2);
  const canvas = document.createElement("canvas");
  canvas.width = Math.min(side, 960);
  canvas.height = canvas.width;
  const context = canvas.getContext("2d");
  context.translate(canvas.width, 0);
  context.scale(-1, 1);
  context.drawImage(video, left, top, side, side, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
}

function landmarkDistance(first, second) {
  return Math.hypot(first.x - second.x, first.y - second.y);
}

function eyeAspectRatio(points, indices) {
  const [outer, upperOuter, upperInner, inner, lowerInner, lowerOuter] = indices.map((index) => points[index]);
  const eyeWidth = landmarkDistance(outer, inner);
  if (!eyeWidth) return null;
  return (
    landmarkDistance(upperOuter, lowerOuter) +
    landmarkDistance(upperInner, lowerInner)
  ) / (2 * eyeWidth);
}

function relativeYaw(points) {
  const leftEye = points[33];
  const rightEye = points[263];
  const nose = points[1];
  const eyeWidth = Math.abs(rightEye.x - leftEye.x);
  if (!eyeWidth) return null;
  return (nose.x - (leftEye.x + rightEye.x) / 2) / eyeWidth;
}

function updateChallenge(points) {
  const currentYaw = relativeYaw(points);
  if (currentYaw === null) return;
  latestLandmarks = points;

  if (challenge.neutralYaw === null) {
    challenge.neutralSamples.push(currentYaw);
    if (challenge.neutralSamples.length >= 15) {
      challenge.neutralYaw = challenge.neutralSamples.reduce((sum, value) => sum + value, 0) /
        challenge.neutralSamples.length;
      cameraHint.textContent = challenge.sequence[0] === "blink"
        ? "Challenge 1 of 2: blink once, then open your eyes."
        : "Challenge 1 of 2: turn slightly away, then face the camera again.";
    }
    return;
  }

  const step = challenge.sequence[challenge.stepIndex];
  if (step === "blink") {
    const leftEye = eyeAspectRatio(points, [33, 160, 158, 133, 153, 144]);
    const rightEye = eyeAspectRatio(points, [362, 385, 387, 263, 373, 380]);
    if (leftEye !== null && rightEye !== null) {
      const ratio = (leftEye + rightEye) / 2;
      if (ratio < 0.17) challenge.eyeClosed = true;
      if (challenge.eyeClosed && ratio > 0.23) advanceChallenge();
    }
    return;
  }

  const delta = currentYaw - challenge.neutralYaw;
  if (Math.abs(delta) > 0.12) challenge.turnedAway = true;
  if (challenge.turnedAway && Math.abs(delta) < 0.06) {
    challenge.returnFrames += 1;
    if (challenge.returnFrames >= 5) advanceChallenge();
  } else {
    challenge.returnFrames = 0;
  }
}

function advanceChallenge() {
  if (!challenge) return;
  challenge.stepIndex += 1;
  challenge.eyeClosed = false;
  challenge.turnedAway = false;
  challenge.returnFrames = 0;
  if (challenge.stepIndex >= challenge.sequence.length) {
    void completeChallenge();
    return;
  }
  cameraHint.textContent = challenge.sequence[challenge.stepIndex] === "blink"
    ? "Challenge 2 of 2: blink once, then open your eyes."
    : "Challenge 2 of 2: turn slightly away, then face the camera again.";
}

function trackChallenge() {
  if (!challenge || !stream) return;
  const timestamp = performance.now();
  if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && timestamp - lastAnalysisTime >= 45) {
    lastAnalysisTime = timestamp;
    try {
      const result = faceLandmarker.detectForVideo(video, timestamp);
      const points = result.faceLandmarks?.[0];
      if (points?.length) {
        updateChallenge(points);
      } else {
        cameraHint.textContent = "Keep your face visible in the guide.";
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : "Face tracking failed.";
      void abortChallenge(detail);
      return;
    }
  }
  if (challenge) analysisFrameId = requestAnimationFrame(trackChallenge);
}

function createRecorder() {
  if (!window.MediaRecorder) throw new Error("This browser does not support video recording.");
  const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
    .find((type) => MediaRecorder.isTypeSupported?.(type));
  const recorder = mimeType
    ? new MediaRecorder(stream, { mimeType })
    : new MediaRecorder(stream);
  recordingChunks = [];
  recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size) recordingChunks.push(event.data);
  });
  recorder.addEventListener("error", (event) => {
    const detail = event.error?.message || "Video recording failed.";
    void abortChallenge(detail);
  });
  recorder.start(250);
  return recorder;
}

function stopRecording() {
  const recorder = mediaRecorder;
  mediaRecorder = null;
  if (!recorder) return Promise.resolve(new Blob(recordingChunks, { type: "video/webm" }));
  if (recorder.state === "inactive") {
    return Promise.resolve(new Blob(recordingChunks, { type: recorder.mimeType || "video/webm" }));
  }
  return new Promise((resolve) => {
    recorder.addEventListener("stop", () => {
      resolve(new Blob(recordingChunks, { type: recorder.mimeType || "video/webm" }));
    }, { once: true });
    recorder.stop();
  });
}

async function postForm(url, form) {
  const response = await fetch(url, { method: "POST", body: form });
  let body;
  try {
    body = await response.json();
  } catch {
    throw new Error(`The API returned an unreadable response (${response.status}).`);
  }
  if (!response.ok) throw new Error(body.detail || `The API request failed (${response.status}).`);
  return body;
}

async function runServerChecks(selfieBlob, videoBlob) {
  const reference = referenceInput.files?.[0];
  if (!reference) throw new Error("Choose a reference photo before running the check.");
  const faceForm = new FormData();
  faceForm.append("reference", reference);
  faceForm.append("live", selfieBlob, "live-selfie.jpg");
  const videoForm = new FormData();
  videoForm.append("file", videoBlob, "liveness-challenge.webm");

  const [faceResult, videoResult] = await Promise.allSettled([
    postForm("/v1/faces/compare", faceForm),
    postForm("/v1/deepfake/video", videoForm),
  ]);
  metrics.hidden = false;

  if (faceResult.status === "fulfilled") {
    const { match, similarity } = faceResult.value;
    verificationState.textContent = `${match ? "MATCH" : "NO MATCH"} · ${Number(similarity).toFixed(3)}`;
  } else {
    verificationState.textContent = "UNAVAILABLE";
  }
  if (videoResult.status === "fulfilled") {
    const probability = Number(videoResult.value.deepfake_probability);
    deepfakeState.textContent = `${(probability * 100).toFixed(1)}% fake`;
  } else {
    deepfakeState.textContent = "UNAVAILABLE";
  }

  const issues = [];
  if (faceResult.status === "rejected") issues.push(`ArcFace: ${faceResult.reason.message}`);
  if (videoResult.status === "rejected") issues.push(`ViT: ${videoResult.reason.message}`);
  if (issues.length) {
    setResultState("REVIEW REQUIRED", issues.join(" "), "error");
    resultMessage.textContent += " No identity decision was made.";
    return;
  }

  const matched = faceResult.value.match;
  const fakeProbability = Number(videoResult.value.deepfake_probability);
  const signalSummary = `ArcFace ${matched ? "matched" : "did not match"}; ViT fake probability ${(fakeProbability * 100).toFixed(1)}%.`;
  setResultState("REVIEW REQUIRED", `${signalSummary} Browser challenge passed, but all signals require human review.`);
}

async function completeChallenge() {
  if (!challenge) return;
  challenge = null;
  if (analysisFrameId !== null) {
    cancelAnimationFrame(analysisFrameId);
    analysisFrameId = null;
  }
  if (challengeTimeout !== null) {
    clearTimeout(challengeTimeout);
    challengeTimeout = null;
  }
  captureButton.disabled = true;
  cameraHint.textContent = "Challenge complete. Capturing a still and checking the recorded clip…";
  try {
    const sourceDimensions = { width: video.videoWidth, height: video.videoHeight };
    const videoBlob = await stopRecording();
    const selfieBlob = await captureFrame();
    if (!selfieBlob || !videoBlob.size) throw new Error("Could not capture the selfie or challenge video.");

    capturedUrl = URL.createObjectURL(selfieBlob);
    capturedImage.src = capturedUrl;
    capturedImage.hidden = false;
    cameraPlaceholder.hidden = true;
    cameraTag.textContent = "CAPTURED";
    await capturedImage.decode();
    stopCamera();

    if (latestLandmarks?.length) showLandmarks(latestLandmarks, sourceDimensions);
    livenessState.textContent = "CHALLENGE PASSED";
    meshState.textContent = "Browser landmarks";
    setResultState("CHECKING", "Submitting the reference, selfie, and challenge clip to the API.");
    await runServerChecks(selfieBlob, videoBlob);
  } catch (error) {
    stopCamera();
    const detail = error instanceof Error ? error.message : "Unknown processing error.";
    setResultState("CHECK FAILED", detail, "error");
    cameraHint.textContent = "Check camera permissions, network access, and API readiness, then try again.";
  } finally {
    startButton.disabled = false;
    startButton.textContent = "Retake";
    captureButton.disabled = true;
  }
}

async function abortChallenge(message) {
  challenge = null;
  if (analysisFrameId !== null) {
    cancelAnimationFrame(analysisFrameId);
    analysisFrameId = null;
  }
  if (challengeTimeout !== null) {
    clearTimeout(challengeTimeout);
    challengeTimeout = null;
  }
  await stopRecording();
  stopCamera();
  setResultState("CHALLENGE FAILED", message, "error");
  cameraHint.textContent = message;
}

async function startChallenge() {
  if (!stream) {
    setResultState("CAMERA OFF", "Enable the camera before starting the challenge.", "error");
    return;
  }
  if (!referenceInput.files?.[0]) {
    setResultState("REFERENCE REQUIRED", "Choose a reference identity photo first.", "error");
    return;
  }

  captureButton.disabled = true;
  startButton.disabled = true;
  try {
    faceLandmarker = await loadFaceLandmarker();
    mediaRecorder = createRecorder();
    challenge = {
      sequence: Math.random() < 0.5 ? ["blink", "turn"] : ["turn", "blink"],
      stepIndex: 0,
      neutralSamples: [],
      neutralYaw: null,
      eyeClosed: false,
      turnedAway: false,
      returnFrames: 0,
    };
    lastAnalysisTime = 0;
    livenessState.textContent = "IN PROGRESS";
    cameraHint.textContent = "Hold still briefly while the face is centered.";
    setResultState("CHALLENGE", "Follow the two random on-screen actions.");
    analysisFrameId = requestAnimationFrame(trackChallenge);
    challengeTimeout = setTimeout(() => {
      void abortChallenge("Challenge timed out. Keep your face visible and try again.");
    }, 30_000);
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Unknown model error.";
    stopCamera();
    setResultState("CHALLENGE ERROR", detail, "error");
    cameraHint.textContent = "Could not start the live challenge. Check browser support and try again.";
  }
}

function triangulateEdges(edges, vertexCount) {
  const adjacency = Array.from({ length: vertexCount }, () => new Set());
  for (const [start, end] of edges) {
    if (start >= 0 && end >= 0 && start < vertexCount && end < vertexCount && start !== end) {
      adjacency[start].add(end);
      adjacency[end].add(start);
    }
  }

  const triangles = [];
  for (let first = 0; first < vertexCount; first += 1) {
    for (const second of adjacency[first]) {
      if (second <= first) continue;
      for (const third of adjacency[first]) {
        if (third > second && adjacency[second].has(third)) {
          triangles.push([first, second, third]);
        }
      }
    }
  }
  return triangles;
}

function showLandmarks(landmarks, sourceDimensions) {
  const { width, height } = sourceDimensions;
  const side = Math.min(width, height);
  const cropLeft = (width - side) / 2;
  const cropTop = (height - side) / 2;
  const cropped = landmarks.map(({ x, y, z }) => ({
    x: (x * width - cropLeft) / side,
    y: (y * height - cropTop) / side,
    z,
  }));
  const triangles = triangulateEdges(faceConnections, cropped.length);
  meshData = {
    vertices: cropped.map(({ x, y, z }) => [x - 0.5, 0.5 - y, -z * 3]),
    textureCoordinates: cropped.map(({ x, y }) => [(1 - x) * capturedImage.naturalWidth, y * capturedImage.naturalHeight]),
    edges: faceConnections,
    triangles,
    texture: capturedImage,
  };
  metrics.hidden = false;
  pointCount.textContent = String(landmarks.length);
  surfaceCount.textContent = String(triangles.length);
  meshState.textContent = "Textured surface";
  meshPlaceholder.hidden = true;
  yaw = 0.35;
  pitch = 0.08;
  drawMesh();
  cameraHint.textContent = "3D landmarks were estimated in the browser.";
  setResultState("3D SURFACE READY", "Textured frontal face surface reconstructed. Drag to rotate; this is not a full head reconstruction.");
  startButton.disabled = false;
}

function drawTexturedTriangle(context, image, source, target) {
  const [sourceFirst, sourceSecond, sourceThird] = source;
  const [targetFirst, targetSecond, targetThird] = target;
  const sourceDx1 = sourceSecond.x - sourceFirst.x;
  const sourceDy1 = sourceSecond.y - sourceFirst.y;
  const sourceDx2 = sourceThird.x - sourceFirst.x;
  const sourceDy2 = sourceThird.y - sourceFirst.y;
  const determinant = sourceDx1 * sourceDy2 - sourceDx2 * sourceDy1;
  if (Math.abs(determinant) < 0.01) return;

  const targetDx1 = targetSecond.x - targetFirst.x;
  const targetDy1 = targetSecond.y - targetFirst.y;
  const targetDx2 = targetThird.x - targetFirst.x;
  const targetDy2 = targetThird.y - targetFirst.y;
  const a = (targetDx1 * sourceDy2 - targetDx2 * sourceDy1) / determinant;
  const c = (targetDx2 * sourceDx1 - targetDx1 * sourceDx2) / determinant;
  const b = (targetDy1 * sourceDy2 - targetDy2 * sourceDy1) / determinant;
  const d = (targetDy2 * sourceDx1 - targetDy1 * sourceDx2) / determinant;
  const e = targetFirst.x - a * sourceFirst.x - c * sourceFirst.y;
  const f = targetFirst.y - b * sourceFirst.x - d * sourceFirst.y;

  context.save();
  context.beginPath();
  context.moveTo(targetFirst.x, targetFirst.y);
  context.lineTo(targetSecond.x, targetSecond.y);
  context.lineTo(targetThird.x, targetThird.y);
  context.closePath();
  context.clip();
  context.transform(a, b, c, d, e, f);
  const left = Math.max(0, Math.floor(Math.min(sourceFirst.x, sourceSecond.x, sourceThird.x)));
  const top = Math.max(0, Math.floor(Math.min(sourceFirst.y, sourceSecond.y, sourceThird.y)));
  const right = Math.min(image.naturalWidth, Math.ceil(Math.max(sourceFirst.x, sourceSecond.x, sourceThird.x)));
  const bottom = Math.min(image.naturalHeight, Math.ceil(Math.max(sourceFirst.y, sourceSecond.y, sourceThird.y)));
  if (right > left && bottom > top) {
    context.drawImage(image, left, top, right - left, bottom - top, left, top, right - left, bottom - top);
  }
  context.restore();
}

function resizeCanvas() {
  const rect = meshCanvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  meshCanvas.width = Math.max(1, Math.floor(rect.width * ratio));
  meshCanvas.height = Math.max(1, Math.floor(rect.height * ratio));
  if (meshData) drawMesh();
}

function drawMesh() {
  if (!meshData) return;
  const context = meshCanvas.getContext("2d");
  const width = meshCanvas.width;
  const height = meshCanvas.height;
  const vertices = meshData.vertices;
  const edges = meshData.edges;
  const triangles = meshData.triangles;
  if (!vertices?.length || !triangles?.length) return;

  const bounds = [0, 1, 2].map((axis) => {
    let min = Infinity;
    let max = -Infinity;
    for (const point of vertices) {
      min = Math.min(min, point[axis]);
      max = Math.max(max, point[axis]);
    }
    return { min, max, center: (min + max) / 2 };
  });
  const extent = Math.max(...bounds.map(({ max, min }) => max - min), 1e-6);
  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);
  const scale = Math.min(width, height) * 0.78 / extent;
  const projected = vertices.map((point) => {
    const x = point[0] - bounds[0].center;
    const y = point[1] - bounds[1].center;
    const z = point[2] - bounds[2].center;
    const rotatedX = x * cosYaw + z * sinYaw;
    const yawZ = -x * sinYaw + z * cosYaw;
    const rotatedY = y * cosPitch - yawZ * sinPitch;
    const depth = y * sinPitch + yawZ * cosPitch;
    return { x: width / 2 + rotatedX * scale, y: height / 2 - rotatedY * scale, z: depth };
  });

  context.clearRect(0, 0, width, height);
  context.fillStyle = "#111720";
  context.fillRect(0, 0, width, height);

  const renderedTriangles = triangles
    .map((indices) => ({
      indices,
      depth: indices.reduce((sum, index) => sum + projected[index].z, 0) / 3,
    }))
    .sort((first, second) => first.depth - second.depth);
  for (const { indices, depth } of renderedTriangles) {
    const target = indices.map((index) => projected[index]);
    const source = indices.map((index) => {
      const [x, y] = meshData.textureCoordinates[index];
      return { x, y };
    });
    drawTexturedTriangle(context, meshData.texture, source, target);
    const shade = Math.max(0.02, Math.min(0.16, 0.08 - depth * 0.12));
    context.fillStyle = `rgba(9, 17, 25, ${shade})`;
    context.beginPath();
    context.moveTo(target[0].x, target[0].y);
    context.lineTo(target[1].x, target[1].y);
    context.lineTo(target[2].x, target[2].y);
    context.closePath();
    context.fill();
  }

  context.lineWidth = Math.max(0.35, width / 1600);
  context.strokeStyle = "rgba(136, 224, 195, 0.22)";
  for (const [first, second] of edges) {
    context.beginPath();
    context.moveTo(projected[first].x, projected[first].y);
    context.lineTo(projected[second].x, projected[second].y);
    context.stroke();
  }
}

meshCanvas.addEventListener("pointerdown", (event) => {
  if (!meshData) return;
  dragPosition = { x: event.clientX, y: event.clientY };
  meshCanvas.setPointerCapture(event.pointerId);
});

meshCanvas.addEventListener("pointermove", (event) => {
  if (!dragPosition) return;
  yaw += (event.clientX - dragPosition.x) * 0.01;
  pitch = Math.max(-1.1, Math.min(1.1, pitch + (event.clientY - dragPosition.y) * 0.01));
  dragPosition = { x: event.clientX, y: event.clientY };
  drawMesh();
});

meshCanvas.addEventListener("pointerup", () => { dragPosition = null; });
meshCanvas.addEventListener("pointercancel", () => { dragPosition = null; });
startButton.addEventListener("click", enableCamera);
captureButton.addEventListener("click", startChallenge);
referenceInput.addEventListener("change", () => {
  captureButton.disabled = !stream || !referenceInput.files?.[0];
});
window.addEventListener("resize", resizeCanvas);
window.addEventListener("pagehide", () => {
  stopCamera();
  if (capturedUrl) URL.revokeObjectURL(capturedUrl);
});
resizeCanvas();
