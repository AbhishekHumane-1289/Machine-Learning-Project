/* ==========================================================================
   DigitSlate front-end interactivity:
   - Drag & drop upload preview + validation
   - Drawing canvas with mouse/touch support
   - Canvas -> /predict-canvas AJAX prediction
   - Dark/light theme toggle (persisted in-memory, not localStorage)
   - Toast notifications
   ========================================================================== */

(function () {
  "use strict";

  /* ---------------------- Toast notifications ---------------------- */
  function showToast(message, type = "info") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => toast.remove(), 3500);
  }

  /* ---------------------- Theme toggle ---------------------- */
  const themeToggle = document.getElementById("theme-toggle");
  let currentTheme = "dark";

  if (themeToggle) {
    themeToggle.addEventListener("click", () => {
      currentTheme = currentTheme === "dark" ? "light" : "dark";
      document.documentElement.setAttribute(
        "data-theme",
        currentTheme === "light" ? "light" : ""
      );
      themeToggle.textContent = currentTheme === "light" ? "◑" : "◐";
    });
  }

  /* ---------------------- Drag & drop upload ---------------------- */
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const previewImage = document.getElementById("preview-image");
  const dropzoneInner = document.getElementById("dropzone-inner");
  const uploadForm = document.getElementById("upload-form");
  const submitBtn = document.getElementById("submit-btn");

  const ALLOWED_EXT = ["png", "jpg", "jpeg", "bmp"];

  function validateFile(file) {
    const ext = file.name.split(".").pop().toLowerCase();
    if (!ALLOWED_EXT.includes(ext)) {
      showToast("Unsupported file type. Use PNG, JPG, JPEG, or BMP.", "error");
      return false;
    }
    if (file.size > 8 * 1024 * 1024) {
      showToast("File too large. Max size is 8MB.", "error");
      return false;
    }
    return true;
  }

  function showPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImage.src = e.target.result;
      previewImage.hidden = false;
      dropzoneInner.hidden = true;
    };
    reader.readAsDataURL(file);
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", () => {
      const file = fileInput.files[0];
      if (file && validateFile(file)) {
        showPreview(file);
      } else {
        fileInput.value = "";
      }
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });

    dropzone.addEventListener("drop", (e) => {
      const file = e.dataTransfer.files[0];
      if (file && validateFile(file)) {
        fileInput.files = e.dataTransfer.files;
        showPreview(file);
      }
    });
  }

  if (uploadForm) {
    uploadForm.addEventListener("submit", (e) => {
      if (!fileInput.files.length) {
        e.preventDefault();
        showToast("Please choose an image first.", "error");
        return;
      }
      submitBtn.textContent = "Predicting…";
      submitBtn.disabled = true;
    });
  }

  /* ---------------------- Drawing canvas ---------------------- */
  const canvas = document.getElementById("draw-canvas");
  const clearBtn = document.getElementById("clear-canvas");
  const predictCanvasBtn = document.getElementById("predict-canvas-btn");
  const canvasResult = document.getElementById("canvas-result");
  const canvasDigit = document.getElementById("canvas-digit");
  const canvasConfidence = document.getElementById("canvas-confidence");

  if (canvas) {
    const ctx = canvas.getContext("2d");
    let drawing = false;

    function resetCanvas() {
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 22;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
    }
    resetCanvas();

    function getPos(evt) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
      const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
      return { x: (clientX - rect.left) * scaleX, y: (clientY - rect.top) * scaleY };
    }

    function startDraw(evt) {
      drawing = true;
      const pos = getPos(evt);
      ctx.beginPath();
      ctx.moveTo(pos.x, pos.y);
      evt.preventDefault();
    }

    function draw(evt) {
      if (!drawing) return;
      const pos = getPos(evt);
      ctx.lineTo(pos.x, pos.y);
      ctx.stroke();
      evt.preventDefault();
    }

    function endDraw() {
      drawing = false;
    }

    canvas.addEventListener("mousedown", startDraw);
    canvas.addEventListener("mousemove", draw);
    canvas.addEventListener("mouseup", endDraw);
    canvas.addEventListener("mouseleave", endDraw);

    canvas.addEventListener("touchstart", startDraw, { passive: false });
    canvas.addEventListener("touchmove", draw, { passive: false });
    canvas.addEventListener("touchend", endDraw);

    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        resetCanvas();
        if (canvasResult) canvasResult.hidden = true;
      });
    }

    if (predictCanvasBtn) {
      predictCanvasBtn.addEventListener("click", async () => {
        const dataUrl = canvas.toDataURL("image/png");
        predictCanvasBtn.textContent = "Predicting…";
        predictCanvasBtn.disabled = true;

        try {
          const response = await fetch("/predict-canvas", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: dataUrl }),
          });
          const data = await response.json();

          if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
          }

          canvasDigit.textContent = data.predicted_digit;
          canvasConfidence.textContent = data.low_confidence
            ? `${data.confidence}% confident (uncertain — try a clearer digit)`
            : `${data.confidence}% confident`;
          canvasResult.hidden = false;
          showToast(
            data.low_confidence ? "Prediction is uncertain." : "Prediction complete!",
            data.low_confidence ? "error" : "success"
          );
        } catch (err) {
          showToast(err.message, "error");
        } finally {
          predictCanvasBtn.textContent = "Predict";
          predictCanvasBtn.disabled = false;
        }
      });
    }
  }
})();
