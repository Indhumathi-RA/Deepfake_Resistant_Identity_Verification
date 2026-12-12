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
const meshState = document.querySelector("#mesh-state");

const TASKS_VISION_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

let stream = null;
let capturedUrl = null;
let landmarkerPromise = null;
let faceConnections = [];
let meshData = null;
let yaw = 0.35;
let pitch = 0.08;
let dragPosition = null;

function stopCamera() {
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
        runningMode: "IMAGE",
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
  meshPlaceholder.hidden = false;
  meshPlaceholder.querySelector("p").textContent = "Your landmark preview will appear here";
  metrics.hidden = true;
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
    captureButton.disabled = false;
    setResultState("CAMERA READY", "Capture one frame for a local face-landmark preview.");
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

async function captureAndReconstruct() {
  captureButton.disabled = true;
  startButton.disabled = true;
  cameraHint.textContent = "Capturing one still frame…";
  try {
    const blob = await captureFrame();
    if (!blob) {
      captureButton.disabled = false;
      startButton.disabled = false;
      return;
    }

    stopCamera();
    capturedUrl = URL.createObjectURL(blob);
    capturedImage.src = capturedUrl;
    capturedImage.hidden = false;
    cameraPlaceholder.hidden = true;
    cameraTag.textContent = "CAPTURED";
    cameraHint.textContent = "Loading the face-landmark model and processing locally…";
    startButton.textContent = "Retake";
    setResultState("PROCESSING", "The captured frame remains in this browser.");
    await capturedImage.decode();

    const landmarker = await loadFaceLandmarker();
    const result = landmarker.detect(capturedImage);
    const landmarks = result.faceLandmarks?.[0];
    if (!landmarks?.length) {
      metrics.hidden = true;
      setResultState("NO FACE", "No face was detected. Retake the image with your face centered and well lit.", "error");
      cameraHint.textContent = "The frame was processed locally and was not uploaded.";
      startButton.disabled = false;
      return;
    }

    showLandmarks(landmarks);
  } catch (error) {
    const detail = error instanceof Error ? error.message : "Unknown model error.";
    setResultState("PROCESSING ERROR", `Could not load or run the face-landmark model: ${detail}`, "error");
    cameraHint.textContent = "Check your internet connection and browser compatibility, then retake the frame.";
    startButton.disabled = false;
    captureButton.disabled = true;
  }
}

function showLandmarks(landmarks) {
  meshData = {
    vertices: landmarks.map(({ x, y, z }) => [x - 0.5, 0.5 - y, -z * 3]),
    edges: faceConnections,
  };
  metrics.hidden = false;
  pointCount.textContent = String(landmarks.length);
  meshState.textContent = "In browser";
  meshPlaceholder.hidden = true;
  yaw = 0.35;
  pitch = 0.08;
  drawMesh();
  cameraHint.textContent = "The still frame was processed locally and was not uploaded.";
  setResultState("MESH READY", "3D landmark surface estimate ready. Drag to rotate; this does not verify identity or liveness.", "success");
  startButton.disabled = false;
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
  if (!vertices?.length || !edges?.length) return;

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
  context.lineWidth = Math.max(0.55, width / 1000);
  context.lineCap = "round";

  const lines = edges
    .map(([start, end]) => [projected[start], projected[end]])
    .filter(([start, end]) => start && end)
    .sort((a, b) => (a[0].z + a[1].z) - (b[0].z + b[1].z));
  for (const [start, end] of lines) {
    const depth = (start.z + end.z) / 2;
    const opacity = Math.max(0.16, Math.min(0.78, 0.48 + depth * 0.18));
    context.strokeStyle = `rgba(136, 224, 195, ${opacity})`;
    context.beginPath();
    context.moveTo(start.x, start.y);
    context.lineTo(end.x, end.y);
    context.stroke();
  }

  context.fillStyle = "rgba(224, 245, 239, 0.9)";
  for (const point of projected) {
    context.beginPath();
    context.arc(point.x, point.y, Math.max(0.7, width / 850), 0, Math.PI * 2);
    context.fill();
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
captureButton.addEventListener("click", captureAndReconstruct);
window.addEventListener("resize", resizeCanvas);
window.addEventListener("pagehide", () => {
  stopCamera();
  if (capturedUrl) URL.revokeObjectURL(capturedUrl);
});
resizeCanvas();
