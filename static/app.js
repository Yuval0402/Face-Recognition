const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const captureCanvas = document.getElementById("captureCanvas");
const statusEl = document.getElementById("status");
const personName = document.getElementById("personName");
const threshold = document.getElementById("threshold");

const startCamera = document.getElementById("startCamera");
const captureSample = document.getElementById("captureSample");
const captureBurst = document.getElementById("captureBurst");
const recognizeFace = document.getElementById("recognizeFace");
const trainModel = document.getElementById("trainModel");
const backupDb = document.getElementById("backupDb");
const exportDb = document.getElementById("exportDb");
const refreshPeople = document.getElementById("refreshPeople");
const refreshHistory = document.getElementById("refreshHistory");

const peopleRows = document.getElementById("peopleRows");
const historyRows = document.getElementById("historyRows");

let stream = null;

function setStatus(message, isError = false) {
    statusEl.textContent = message;
    statusEl.classList.toggle("error", isError);
}

async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    const payload = await response.json();
    if (!response.ok || payload.ok === false) {
        throw new Error(payload.error || "Request failed.");
    }
    return payload;
}

async function postJson(url, data = {}) {
    return requestJson(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
    });
}

function frameDataUrl() {
    if (!video.videoWidth || !video.videoHeight) {
        throw new Error("Camera is not ready.");
    }
    captureCanvas.width = video.videoWidth;
    captureCanvas.height = video.videoHeight;
    captureCanvas.getContext("2d").drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
    return captureCanvas.toDataURL("image/jpeg", 0.92);
}

function drawBoxes(faces) {
    overlay.width = video.clientWidth;
    overlay.height = video.clientHeight;
    const context = overlay.getContext("2d");
    context.clearRect(0, 0, overlay.width, overlay.height);
    if (!faces || !faces.length || !video.videoWidth || !video.videoHeight) return;

    const scaleX = overlay.width / video.videoWidth;
    const scaleY = overlay.height / video.videoHeight;
    context.lineWidth = 3;
    context.font = "16px Segoe UI, Arial, sans-serif";

    faces.forEach((face) => {
        const { x, y, width, height } = face.box;
        const left = x * scaleX;
        const top = y * scaleY;
        const boxWidth = width * scaleX;
        const boxHeight = height * scaleY;
        const score = face.similarity ?? face.quality ?? face.sample_count ?? 0;
        const label = `${face.name} (${Number(score).toFixed(2)})`;
        context.strokeStyle = face.name === "Unknown" ? "#b42318" : "#0f766e";
        context.fillStyle = context.strokeStyle;
        context.strokeRect(left, top, boxWidth, boxHeight);
        context.fillRect(left, Math.max(0, top - 28), Math.max(120, context.measureText(label).width + 16), 28);
        context.fillStyle = "#ffffff";
        context.fillText(label, left + 8, Math.max(18, top - 9));
    });
}

async function loadPeople() {
    const response = await fetch("/api/people");
    const rows = await response.json();
    peopleRows.innerHTML = rows.length
        ? rows.map((row) => `
            <tr>
                <td title="${row.id}">${row.name}</td>
                <td>${row.sample_count}</td>
                <td><button class="small danger" data-delete="${row.id}" type="button">Delete</button></td>
            </tr>`).join("")
        : `<tr><td colspan="3">No people</td></tr>`;
}

async function loadHistory() {
    const response = await fetch("/api/history?limit=12");
    const rows = await response.json();
    historyRows.innerHTML = rows.length
        ? rows.map((row) => `<tr><td>${row.person_name}</td><td>${Number(row.similarity).toFixed(3)}</td><td>${row.source}</td></tr>`).join("")
        : `<tr><td colspan="3">No events</td></tr>`;
}

async function withBusy(button, task) {
    button.disabled = true;
    try {
        await task();
    } catch (error) {
        setStatus(error.message, true);
    } finally {
        button.disabled = false;
    }
}

startCamera.addEventListener("click", () => withBusy(startCamera, async () => {
    stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
    });
    video.srcObject = stream;
    setStatus("Camera on");
}));

captureSample.addEventListener("click", () => withBusy(captureSample, async () => {
    const name = personName.value.trim();
    if (!name) throw new Error("Enter a name first.");
    setStatus("Saving sample...");
    const result = await postJson("/api/capture-sample", { name, image: frameDataUrl() });
    drawBoxes([result]);
    setStatus(`Saved sample. Quality ${Number(result.quality).toFixed(2)}`);
    await loadPeople();
}));

captureBurst.addEventListener("click", () => withBusy(captureBurst, async () => {
    const name = personName.value.trim();
    if (!name) throw new Error("Enter a name first.");
    let saved = 0;
    for (let index = 1; index <= 25; index += 1) {
        setStatus(`Saving sample ${index}/25...`);
        try {
            const result = await postJson("/api/capture-sample", { name, image: frameDataUrl(), allow_duplicate: true });
            saved += 1;
            drawBoxes([result]);
        } catch (error) {
            setStatus(error.message, true);
        }
        await new Promise((resolve) => setTimeout(resolve, 180));
    }
    setStatus(`Saved ${saved} sample(s)`);
    await loadPeople();
}));

trainModel.addEventListener("click", () => withBusy(trainModel, async () => {
    setStatus("Rebuilding embeddings...");
    await postJson("/api/train");
    setStatus("Embeddings rebuilt");
    await loadPeople();
}));

recognizeFace.addEventListener("click", () => withBusy(recognizeFace, async () => {
    setStatus("Recognizing...");
    const result = await postJson("/api/recognize", {
        image: frameDataUrl(),
        threshold: Number(threshold.value || 0.74),
    });
    drawBoxes(result.faces);
    setStatus(result.faces.length ? `Found ${result.faces.length} face(s)` : "No face detected");
    await loadHistory();
}));

backupDb.addEventListener("click", () => withBusy(backupDb, async () => {
    const result = await postJson("/api/backup");
    setStatus(`Backup: ${result.path}`);
}));

exportDb.addEventListener("click", () => withBusy(exportDb, async () => {
    const result = await postJson("/api/export");
    setStatus(`Export: ${result.path}`);
}));

peopleRows.addEventListener("click", async (event) => {
    const id = event.target.dataset.delete;
    if (!id) return;
    await requestJson(`/api/people/${id}`, { method: "DELETE" });
    setStatus("Person deleted");
    await loadPeople();
});

refreshPeople.addEventListener("click", loadPeople);
refreshHistory.addEventListener("click", loadHistory);
window.addEventListener("resize", () => drawBoxes([]));
window.addEventListener("error", (event) => setStatus(event.message, true));

loadPeople();
loadHistory();
