/**
 * FAQ page: threaded conversation in session memory only (no localStorage).
 */
(function () {
  "use strict";

  const form = document.getElementById("faq-form");
  const input = document.getElementById("faq-input");
  const askBtn = document.getElementById("ask-btn");
  const askLabel = document.getElementById("ask-btn-label");
  const askSpinner = document.getElementById("ask-spinner");
  const charCount = document.getElementById("char-count");
  const threadList = document.getElementById("thread-list");
  const emptyState = document.getElementById("empty-state");
  const compactExamples = document.getElementById("compact-examples");
  const clearBtn = document.getElementById("clear-btn");

  if (!form || !input || !askBtn || !threadList || !emptyState) {
    return;
  }

  const maxChars = Number(input.getAttribute("data-max-chars") || input.maxLength || 500);
  let lastFailedQuestion = null;

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function allChips() {
    return document.querySelectorAll(".example-chip");
  }

  function setBusy(busy) {
    askBtn.disabled = busy;
    askBtn.setAttribute("aria-busy", busy ? "true" : "false");
    input.disabled = busy;
    allChips().forEach((chip) => {
      chip.disabled = busy;
    });
    if (askSpinner) {
      askSpinner.hidden = !busy;
    }
    askLabel.textContent = "Ask";
  }

  function updateCharCount() {
    if (!charCount) {
      return;
    }
    charCount.textContent = `${input.value.length} / ${maxChars}`;
  }

  function scrollToLatest() {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollTo({
      top: document.body.scrollHeight,
      behavior: reduced ? "auto" : "smooth",
    });
  }

  function enterThreadMode() {
    emptyState.hidden = true;
    if (compactExamples) {
      compactExamples.hidden = false;
    }
    if (clearBtn) {
      clearBtn.hidden = false;
    }
  }

  function clearConversation() {
    Array.from(threadList.children).forEach((el) => {
      if (el.id !== "empty-state") {
        el.remove();
      }
    });
    emptyState.hidden = false;
    if (compactExamples) {
      compactExamples.hidden = true;
    }
    if (clearBtn) {
      clearBtn.hidden = true;
    }
    lastFailedQuestion = null;
    input.value = "";
    updateCharCount();
  }

  function appendUserTurn(question) {
    const row = document.createElement("div");
    row.className = "user-turn msg-settle";
    row.innerHTML = `
      <span class="user-turn-label">You</span>
      <div class="user-bubble">${escapeHtml(question)}</div>`;
    threadList.appendChild(row);
    return row;
  }

  function appendLoadingSlot() {
    const slot = document.createElement("article");
    slot.className = "assistant-panel assistant-panel--loading msg-settle";
    slot.setAttribute("aria-busy", "true");
    slot.setAttribute("role", "status");
    slot.innerHTML = `
      <div class="loading-row">
        <span class="material-symbols-outlined spin" aria-hidden="true">progress_activity</span>
        <span>Checking scheme documents…</span>
      </div>
      <div class="progress-track" aria-hidden="true">
        <div class="progress-bar"></div>
      </div>`;
    threadList.appendChild(slot);
    return slot;
  }

  function schemeFromCitation(label) {
    if (!label) {
      return "";
    }
    const parts = String(label).split("—");
    if (parts.length > 1) {
      return parts.slice(1).join("—").trim();
    }
    return String(label).trim();
  }

  function renderAnswerHtml(payload) {
    const citation = payload.citation || {};
    const citationHtml =
      citation.url && citation.label
        ? `<a class="citation" href="${escapeHtml(citation.url)}" target="_blank" rel="noopener noreferrer">
             <span>${escapeHtml(citation.label)}</span>
             <span class="material-symbols-outlined" aria-hidden="true">open_in_new</span>
           </a>`
        : "";
    const scheme = schemeFromCitation(citation.label);
    const schemeHtml = scheme
      ? `<span class="scheme-tag">${escapeHtml(scheme)}</span>`
      : "";

    return `
      <div class="answer-head">
        <div class="answer-head-left">
          <span class="badge-verified">
            <span class="material-symbols-outlined" aria-hidden="true">verified</span>
            Verified
          </span>
          ${schemeHtml}
        </div>
        <span class="compliance-tag">Facts only</span>
      </div>
      <p class="answer-body">${escapeHtml(payload.text || "")}</p>
      <div class="answer-meta">
        <div class="answer-meta-row">
          ${citationHtml}
          <span class="footer-line">${escapeHtml(payload.footer || "")}</span>
        </div>
        <span class="disclaimer-repeat">${escapeHtml(payload.disclaimer || "Facts-only. No investment advice.")}</span>
      </div>`;
  }

  function renderRefusalHtml(payload) {
    const citation = payload.citation || {};
    const citationHtml =
      citation.url && citation.label
        ? `<a class="citation" href="${escapeHtml(citation.url)}" target="_blank" rel="noopener noreferrer">
             <span>${escapeHtml(citation.label)}</span>
             <span class="material-symbols-outlined" aria-hidden="true">open_in_new</span>
           </a>`
        : "";
    return `
      <div class="refusal-head">
        <span class="refusal-label">
          <span class="material-symbols-outlined" aria-hidden="true">policy</span>
          Boundary
        </span>
        <span class="refusal-pill">Refused</span>
      </div>
      <p class="answer-body">${escapeHtml(payload.text || "")}</p>
      <div class="answer-meta">
        ${citationHtml}
        <span class="footer-line">${escapeHtml(payload.footer || "")}</span>
        <span class="disclaimer-repeat">${escapeHtml(payload.disclaimer || "Facts-only. No investment advice.")}</span>
      </div>`;
  }

  function renderErrorHtml(title, message, canRetry) {
    const retry = canRetry
      ? `<button type="button" class="retry-btn" data-retry="1">
           <span class="material-symbols-outlined" aria-hidden="true">refresh</span>
           <span>Retry</span>
         </button>`
      : "";
    return `
      <div class="error-row">
        <span class="material-symbols-outlined" aria-hidden="true">error_outline</span>
        <div>
          <div class="error-title">${escapeHtml(title)}</div>
          <p class="error-message">${escapeHtml(message)}</p>
        </div>
      </div>
      <div class="error-actions">
        <span class="disclaimer-repeat">Facts-only. No investment advice.</span>
        ${retry}
      </div>`;
  }

  function replaceSlot(slot, className, role, html) {
    const panel = document.createElement("article");
    panel.className = `${className} msg-settle`;
    panel.setAttribute("role", role);
    panel.innerHTML = html;
    slot.replaceWith(panel);

    const retry = panel.querySelector("[data-retry]");
    if (retry && lastFailedQuestion) {
      retry.addEventListener("click", () => {
        submitQuestion(lastFailedQuestion);
      });
    }
    return panel;
  }

  function errorFromStatus(status, detail) {
    if (status === 422) {
      return {
        title: "Question could not be accepted",
        message:
          typeof detail === "string"
            ? detail
            : `Enter a question between 3 and ${maxChars} characters.`,
        retry: false,
      };
    }
    if (status === 429) {
      return {
        title: "Too many questions",
        message:
          typeof detail === "string"
            ? detail
            : "Please wait a minute and try again.",
        retry: true,
      };
    }
    if (status === 502) {
      return {
        title: "Model unavailable (502)",
        message: "Answer service could not be reached. Please retry shortly.",
        retry: true,
      };
    }
    if (status === 503) {
      return {
        title: "Corpus unavailable (503)",
        message:
          "The official scheme document index is temporarily unreachable. Please retry your question in a moment.",
        retry: true,
      };
    }
    return {
      title: "Something went wrong",
      message: "Please try again in a moment.",
      retry: true,
    };
  }

  async function submitQuestion(raw) {
    const question = String(raw || "").trim();
    if (!question) {
      enterThreadMode();
      const slot = appendLoadingSlot();
      replaceSlot(
        slot,
        "assistant-panel assistant-panel--error",
        "alert",
        renderErrorHtml(
          "Question could not be accepted",
          `Enter a question between 3 and ${maxChars} characters.`,
          false,
        ),
      );
      scrollToLatest();
      return;
    }

    enterThreadMode();
    appendUserTurn(question);
    const loadingSlot = appendLoadingSlot();
    input.value = "";
    updateCharCount();
    setBusy(true);
    scrollToLatest();

    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ question }),
      });

      let data = null;
      try {
        data = await response.json();
      } catch {
        data = null;
      }

      if (!response.ok) {
        const detail =
          data && typeof data.detail === "string" ? data.detail : null;
        const err = errorFromStatus(response.status, detail);
        lastFailedQuestion = err.retry ? question : null;
        replaceSlot(
          loadingSlot,
          "assistant-panel assistant-panel--error",
          "alert",
          renderErrorHtml(err.title, err.message, err.retry),
        );
        return;
      }

      lastFailedQuestion = null;
      if (data && data.type === "refusal") {
        replaceSlot(
          loadingSlot,
          "assistant-panel assistant-panel--refusal",
          "status",
          renderRefusalHtml(data),
        );
      } else {
        replaceSlot(
          loadingSlot,
          "assistant-panel",
          "status",
          renderAnswerHtml(data || {}),
        );
      }
    } catch {
      lastFailedQuestion = question;
      replaceSlot(
        loadingSlot,
        "assistant-panel assistant-panel--error",
        "alert",
        renderErrorHtml(
          "Something went wrong",
          "Please try again in a moment.",
          true,
        ),
      );
    } finally {
      setBusy(false);
      scrollToLatest();
    }
  }

  input.addEventListener("input", updateCharCount);
  updateCharCount();

  document.addEventListener("click", (event) => {
    const chip = event.target.closest(".example-chip");
    if (!chip || chip.disabled) {
      return;
    }
    const question = chip.getAttribute("data-question") || chip.textContent || "";
    submitQuestion(question);
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitQuestion(input.value);
  });

  if (clearBtn) {
    clearBtn.addEventListener("click", clearConversation);
  }

  function playIdleIntro() {
    if (!window.gsap || emptyState.hidden) {
      return;
    }
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return;
    }
    const tl = window.gsap.timeline({ defaults: { ease: "power3.out" } });
    tl.from(".hero-visual", { opacity: 0, scale: 0.9, duration: 0.7 })
      .from(
        ".hero-copy > *",
        { opacity: 0, y: 18, duration: 0.55, stagger: 0.08 },
        "-=0.35",
      )
      .from(
        ".example-card",
        { opacity: 0, y: 22, duration: 0.5, stagger: 0.09 },
        "-=0.28",
      );
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", playIdleIntro);
  } else {
    playIdleIntro();
  }
})();
