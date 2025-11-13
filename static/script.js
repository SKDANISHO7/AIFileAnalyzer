document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("fileInput");
  const questionInput = document.getElementById("question");
  const askBtn = document.getElementById("askBtn");
  const messages = document.getElementById("messages");
  const modeSelect = document.getElementById("mode");
  const saveBtn = document.getElementById("saveBtn");
  const clearBtn = document.getElementById("clearBtn");

  function append(text, who="bot") {
    const d = document.createElement("div");
    d.className = "msg " + (who === "user" ? "user" : "bot");
    d.innerText = text;
    messages.appendChild(d);
    messages.scrollTop = messages.scrollHeight;
  }

  async function uploadAndAsk() {
    const file = fileInput.files[0];
    const q = questionInput.value.trim();
    const mode = modeSelect.value;
    if(!file || !q) {
      alert("Please upload a file and ask a question.");
      return;
    }

    append(q, "user");
    const loading = document.createElement("div");
    loading.className = "msg bot";
    loading.innerText = "⏳ Uploading & analyzing...";
    messages.appendChild(loading);
    messages.scrollTop = messages.scrollHeight;

    const fd = new FormData();
    fd.append("file", file);
    try {
      let res = await fetch("/upload", { method: "POST", body: fd });
      let jd = await res.json();
      if(!jd.file_name) {
        loading.innerText = "❌ Upload failed.";
        return;
      }

      const payload = { question: q, file_name: jd.file_name };
      const endpoint = mode === "embed" ? "/ask_embed" : "/ask_tfidf";

      res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      const out = await res.json();
      loading.innerText = out.error
        ? "❌ " + out.error
        : (out.method ? `(${out.method}) ` : "") + out.answer;

    } catch (err) {
      console.error(err);
      loading.innerText = "❌ Server error";
    } finally {
      questionInput.value = "";
    }
  }

  askBtn.addEventListener("click", uploadAndAsk);

  // Save chat
  saveBtn.addEventListener("click", () => {
    const text = [...messages.children]
      .map(m => (m.classList.contains("user") ? "👤 " : "🤖 ") + m.innerText)
      .join("\n\n");
    const blob = new Blob([text], { type: "text/plain" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "AI_File_Chat.txt";
    a.click();
  });

  // Clear chat
  clearBtn.addEventListener("click", () => {
    messages.innerHTML = "";
  });

  // Enter key press
  questionInput.addEventListener("keypress", e => {
    if (e.key === "Enter") uploadAndAsk();
  });
});
