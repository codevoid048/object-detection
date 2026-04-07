document.addEventListener("DOMContentLoaded", function () {
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("id_file");
  const uploadForm = document.getElementById("uploadForm");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const copyShareBtn = document.getElementById("copyShareBtn");

  if (dropZone && fileInput) {
    dropZone.addEventListener("click", function () {
      fileInput.click();
    });

    ["dragenter", "dragover"].forEach(function (evt) {
      dropZone.addEventListener(evt, function (e) {
        e.preventDefault();
        dropZone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(function (evt) {
      dropZone.addEventListener(evt, function (e) {
        e.preventDefault();
        dropZone.classList.remove("dragover");
      });
    });

    dropZone.addEventListener("drop", function (e) {
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
      }
    });
  }

  if (uploadForm && loadingOverlay) {
    uploadForm.addEventListener("submit", function () {
      loadingOverlay.classList.remove("d-none");
    });
  }

  if (copyShareBtn) {
    copyShareBtn.addEventListener("click", async function () {
      const url = copyShareBtn.getAttribute("data-share-url");
      if (!url) {
        return;
      }
      try {
        await navigator.clipboard.writeText(url);
        copyShareBtn.textContent = "Copied";
        setTimeout(() => {
          copyShareBtn.textContent = "Copy Share Link";
        }, 1600);
      } catch (_error) {
        copyShareBtn.textContent = "Copy Failed";
      }
    });
  }
});
