const form = document.getElementById("upload-form");
const videoInput = document.getElementById("video-input");
const analyzeButton = document.getElementById("analyze-button");
const statusText = document.getElementById("status");
const resultsSection = document.getElementById("results");

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (videoInput.files.length === 0) {
        return;
    }

    const formData = new FormData();
    formData.append("video", videoInput.files[0]);

    analyzeButton.disabled = true;
    resultsSection.hidden = true;
    statusText.className = "";
    statusText.textContent = "Analyzing video...";

    try {
        const response = await fetch("/analyze", { method: "POST", body: formData });
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Analysis failed.");
        }

        document.getElementById("result-resolution").textContent = `${data.video.width} x ${data.video.height}`;
        document.getElementById("result-fps").textContent = `${data.video.fps} fps`;
        document.getElementById("result-frames").textContent = data.video.frame_count;
        document.getElementById("result-duration").textContent = `${data.video.duration_seconds} s`;
        document.getElementById("result-decision").textContent = data.decision;

        statusText.textContent = "";
        resultsSection.hidden = false;
    } catch (error) {
        statusText.className = "error";
        statusText.textContent = error.message;
    } finally {
        analyzeButton.disabled = false;
    }
});
