const agentButtons = [...document.querySelectorAll(".agent-choice")];
const pageAgentName = document.querySelector("#page-agent-name");
const modelName = document.querySelector("#model-name");
const traceStatus = document.querySelector("#trace-status");
const welcome = document.querySelector("#welcome");
const chatLog = document.querySelector("#chat-log");
const chatForm = document.querySelector("#chat-form");
const messageInput = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const requestStatus = document.querySelector("#request-status");
const clearButton = document.querySelector("#clear-chat");
const suggestions = document.querySelector("#suggestions");

let selectedAgent = "auto";
let isSending = false;

function agentTitle(agent) {
  return {
    auto: "HospitalReceptionist",
    admin: "HospitalAdminAgent",
    doctor: "HospitalDoctorAgent",
    receptionist: "HospitalReceptionist",
  }[agent] || "HospitalReceptionist";
}

function setVisibleConversation(hasMessages) {
  welcome.hidden = hasMessages;
  chatLog.classList.toggle("active", hasMessages);
}

function costLabel(value) {
  if (value === null || value === undefined) return "Cost unavailable";
  const amount = Number(value);
  return Number.isFinite(amount) ? `$${amount.toFixed(6)}` : "Cost unavailable";
}

function addText(parent, tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = text;
  parent.append(element);
  return element;
}

function appendMessage(message) {
  const isUser = message.role === "user";
  const item = document.createElement("article");
  item.className = `message ${isUser ? "user" : "assistant"}${message.error ? " error" : ""}`;

  addText(item, "div", "message-avatar", isUser ? "YOU" : "HB");
  const content = addText(item, "div", "message-content", "");
  addText(content, "div", "message-bubble", message.content || "");

  if (!isUser && !message.error) {
    const metadata = addText(content, "div", "message-meta", "");
    if (message.agent) {
      const routedTo = message.agent === "receptionist"
        ? "Receptionist asked for clarification"
        : `Routed to ${message.agent === "admin" ? "Administrator" : "Doctor"}`;
      addText(metadata, "span", "route-chip", routedTo);
    }
    const tools = Array.isArray(message.tools) ? message.tools : [];
    if (tools.length) {
      tools.forEach((tool) => addText(metadata, "span", "tool-chip", tool));
    } else {
      addText(metadata, "span", "", "No tools used");
    }
    addText(
      metadata,
      "span",
      "cost-chip",
      `Estimated API cost: ${costLabel(message.total_usd)}`,
    );

    const usage = message.usage || {};
    const details = document.createElement("details");
    details.className = "usage-details";
    addText(details, "summary", "", "Token and cost details");
    const detailsText = [
      `Chat: ${usage.chat_input_tokens ?? 0} input / ${usage.chat_output_tokens ?? 0} output tokens over ${usage.chat_model_calls ?? 0} model call(s).`,
    ];
    if (usage.embedding_queries) {
      detailsText.push(
        `Embeddings: ${usage.embedding_queries} query(s), ${usage.embedding_tokens ?? "usage unavailable"} tokens.`,
      );
    }
    detailsText.push(
      `Chat cost: ${costLabel(message.chat_usd)} · Embedding cost: ${costLabel(message.embedding_usd)}. Pinecone charges are excluded.`,
    );
    if (message.route_reason) {
      detailsText.push(`Routing: ${message.route_reason}`);
    }
    detailsText.forEach((line) => addText(details, "p", "", line));
    content.append(details);
  }

  chatLog.append(item);
  setVisibleConversation(true);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function showError(message) {
  appendMessage({ role: "assistant", error: true, content: message });
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.error || `Request failed (${response.status})`);
  }
  return result;
}

function updateAgent(agent) {
  selectedAgent = agent;
  pageAgentName.textContent = agentTitle(agent);
  agentButtons.forEach((button) => {
    const selected = button.dataset.agent === agent;
    button.setAttribute("aria-pressed", String(selected));
  });
  const cards = [...suggestions.querySelectorAll(".suggestion")];
  cards.forEach((card, index) => {
    card.hidden = agent === "doctor"
      ? index === 1
      : agent === "admin" && index === 0;
  });
  loadHistory();
}

async function loadHistory() {
  chatLog.replaceChildren();
  setVisibleConversation(false);
  try {
    const response = await fetch(`/api/history?agent=${encodeURIComponent(selectedAgent)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load conversation.");
    (data.messages || []).forEach(appendMessage);
    setVisibleConversation((data.messages || []).length > 0);
  } catch (error) {
    showError(error.message || "Could not load conversation.");
  }
}

async function loadConfig() {
  try {
    const response = await fetch("/api/config");
    const config = await response.json();
    if (!response.ok) throw new Error(config.error || "Configuration unavailable.");
    modelName.textContent = config.model || "Not configured";
    traceStatus.classList.toggle("enabled", Boolean(config.langsmith_tracing));
    traceStatus.querySelector("span:last-child").textContent = config.langsmith_tracing
      ? "LangSmith tracing is on; run data is sent to the configured project."
      : "LangSmith tracing is off.";
  } catch (error) {
    traceStatus.querySelector("span:last-child").textContent =
      error.message || "Tracing status unavailable.";
  }
}

function setSending(sending) {
  isSending = sending;
  sendButton.disabled = sending;
  messageInput.disabled = sending;
  clearButton.disabled = sending;
  agentButtons.forEach((button) => { button.disabled = sending; });
  requestStatus.textContent = sending ? "Searching records and preparing an answer…" : "Responses may take a little while.";
}

function showTyping() {
  const item = document.createElement("article");
  item.className = "message assistant typing";
  addText(item, "div", "message-avatar", "HB");
  const content = addText(item, "div", "message-content", "");
  const dots = addText(content, "div", "message-bubble typing-indicator", "");
  for (let index = 0; index < 3; index += 1) {
    dots.append(document.createElement("span"));
  }
  chatLog.append(item);
  setVisibleConversation(true);
  chatLog.scrollTop = chatLog.scrollHeight;
  return item;
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = messageInput.value.trim();
  if (!prompt || isSending) return;

  appendMessage({ role: "user", content: prompt });
  messageInput.value = "";
  messageInput.style.height = "auto";
  setSending(true);
  const typing = showTyping();
  try {
    const response = await requestJson("/api/chat", {
      method: "POST",
      body: JSON.stringify({ agent: selectedAgent, message: prompt }),
    });
    typing.remove();
    (response.messages || []).filter((message) => message.role === "assistant").forEach(appendMessage);
  } catch (error) {
    typing.remove();
    showError(error.message || "The request failed. Please try again.");
    messageInput.value = prompt;
  } finally {
    setSending(false);
    messageInput.focus();
  }
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

messageInput.addEventListener("input", () => {
  messageInput.style.height = "auto";
  messageInput.style.height = `${Math.min(messageInput.scrollHeight, 140)}px`;
});

agentButtons.forEach((button) => {
  button.addEventListener("click", () => updateAgent(button.dataset.agent));
});

suggestions.addEventListener("click", (event) => {
  const button = event.target.closest("[data-prompt]");
  if (!button) return;
  messageInput.value = button.dataset.prompt;
  messageInput.focus();
});

clearButton.addEventListener("click", async () => {
  try {
    await requestJson("/api/reset", {
      method: "POST",
      body: JSON.stringify({ agent: "auto" }),
    });
    await loadHistory();
  } catch (error) {
    showError(error.message || "Could not clear this conversation.");
  }
});

loadConfig();
loadHistory();
