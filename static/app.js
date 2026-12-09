"use strict";
const $ = (id) => document.getElementById(id);
let providers = [];
let agents = [];
let selected = [];
let currentId = null;
let activeId = null;
let renderedMessages = 0;
let historyOffset = 0;
let busy = false;
let editingId = null;
let providerRequest = 0;
let urlTimer;
let printableId = null;

function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}

async function api(path, method = "GET", body) {
  const options = { method };
  if (method !== "GET") {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body ?? {});
  }
  const response = await fetch(`/api/${path}`, options);
  if (!response.ok) {
    const data = await response.json();
    const detail = typeof data.detail === "string" ? data.detail
      : Array.isArray(data.detail) && data.detail.length ? data.detail[0].msg : "Please check your input and try again.";
    throw new Error(detail);
  }
  return response.json();
}

// SECURITY_NOTE: Agent names and model output are untrusted; render only as text.
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function updateControls() {
  $("start").disabled = busy || Boolean(activeId) || selected.length < 2 || selected.length > 8;
  $("stop").hidden = !activeId;
  $("stop").disabled = busy;
  $("reset-workspace").disabled = busy || $("save-agent").disabled;
  $("save-pdf").disabled = busy || !printableId || printableId !== currentId;
}

async function updateProvider(preserveModel = false) {
  clearTimeout(urlTimer);
  const requestId = ++providerRequest;
  const provider = providers.find((item) => item.id === $("provider").value);
  if (!provider) return;
  const isOllama = provider.id === "ollama";
  $("ollama-url-field").hidden = !isOllama;
  $("ollama-url").disabled = !isOllama;
  $("ollama-url").required = isOllama;
  $("model-suggestions").replaceChildren();
  if (!preserveModel) $("model").value = provider.default_model;
  if (!isOllama) {
    $("provider-note").textContent = provider.ready ? "Server API key configured." : `Set ${provider.id === "openai" ? "OPENAI_API_KEY" : "ANTHROPIC_API_KEY"} on the server.`;
    return;
  }
  if (!$("ollama-url").value) {
    $("provider-note").textContent = provider.default_url_error || "Enter an Ollama server URL to discover models.";
    return;
  }
  $("provider-note").textContent = "Checking installed Ollama models...";
  try {
    const result = await api("ollama/models", "POST", {url: $("ollama-url").value});
    if (requestId !== providerRequest) return;
    for (const model of result.models) {
      const option = element("option");
      option.value = model;
      $("model-suggestions").append(option);
    }
    if (!preserveModel && !$("model").value && result.models.length) $("model").value = result.models[0];
    $("provider-note").textContent = result.models.length
      ? "Choose an installed model from the suggestions, or enter a model name."
      : "No chat models found. Install one with ollama pull, or enter a model name.";
  } catch (error) {
    if (requestId === providerRequest) $("provider-note").textContent = `${error.message} You can still enter a model name.`;
  }
}

function resetAgentForm() {
  editingId = null;
  $("agent-form").reset();
  $("ollama-url").value = providers.find((item) => item.id === "ollama")?.default_url || "";
  $("agent-form-title").textContent = "+ Add an agent";
  $("save-agent").textContent = "Create agent";
  $("cancel-edit").hidden = true;
  updateProvider();
}

function editAgent(agent) {
  editingId = agent.id;
  $("name").value = agent.name;
  $("provider").value = agent.provider;
  $("model").value = agent.model;
  $("ollama-url").value = agent.ollama_url || providers.find((item) => item.id === "ollama")?.default_url || "";
  $("system-prompt").value = agent.system_prompt;
  $("web-search").checked = agent.web_search;
  $("agent-form-title").textContent = "Edit agent";
  $("save-agent").textContent = "Save changes";
  $("cancel-edit").hidden = false;
  $("add-agent").open = true;
  updateProvider(true);
  $("name").focus();
}

async function loadAgents() {
  agents = await api("agents");
  selected = selected.filter((id) => agents.some((agent) => agent.id === id));
  $("agents").replaceChildren();
  $("agent-count").textContent = agents.length;
  if (!agents.length) $("agents").append(element("p", "Your first collaborator starts here.", "muted small"));
  for (const agent of agents) {
    const row = element("div", undefined, "agent");
    const label = element("label");
    const checkbox = element("input");
    checkbox.type = "checkbox";
    checkbox.checked = selected.includes(agent.id);
    checkbox.addEventListener("change", () => {
      selected = checkbox.checked ? [...selected, agent.id] : selected.filter((id) => id !== agent.id);
      updateControls();
    });
    const info = element("div", undefined, "agent-info");
    info.append(element("strong", agent.name), element("span", `${agent.provider} / ${agent.model}`, "muted small"));
    label.append(checkbox, info);
    const edit = element("button", "Edit", "edit-agent");
    edit.type = "button";
    edit.setAttribute("aria-label", `Edit ${agent.name}`);
    edit.addEventListener("click", () => editAgent(agent));
    const remove = element("button", "\u00d7", "remove");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete ${agent.name}`);
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Delete ${agent.name}? Existing conversations will be preserved.`)) return;
      try { await api(`agents/${agent.id}`, "DELETE"); await loadAgents(); notice(); }
      catch (error) { notice(error.message); }
    });
    row.append(label, edit, remove);
    $("agents").append(row);
  }
  updateControls();
}

async function loadHistory(append = false) {
  if (!append) historyOffset = 0;
  const history = await api(`conversations?offset=${historyOffset}&limit=20`);
  if (!append) $("history").replaceChildren();
  if (!append && !history.length) $("history").append(element("p", "No conversations yet.", "muted small"));
  for (const conversation of history) {
    const button = element("button", undefined, "history-item");
    button.append(element("span", conversation.topic), element("small", conversation.status, "muted"));
    button.addEventListener("click", async () => {
      try { await openConversation(conversation.id); }
      catch (error) { notice(error.message); }
    });
    $("history").append(button);
  }
  historyOffset += history.length;
  $("older-history").hidden = history.length < 20;
  return history;
}

function renderConversation(conversation) {
  printableId = conversation.id;
  $("status").textContent = conversation.status;
  $("discussion-title").textContent = conversation.topic;
  const metadata = $("print-metadata");
  metadata.replaceChildren(
    element("p", `AgentTalk conversation | Created (UTC): ${conversation.created_at} | Status: ${conversation.status} | Planned rounds: ${conversation.rounds}`),
    element("p", "Participants (speaking order):"),
  );
  const participants = element("ol");
  for (const agent of conversation.agents) {
    participants.append(element("li", `${agent.name} (${agent.provider} / ${agent.model})`));
  }
  metadata.append(participants);
  if (conversation.error) metadata.append(element("p", `Error: ${conversation.error}`));
  if (conversation.status === "running") {
    metadata.append(element("p", "Conversation in progress. This PDF includes only the responses displayed at export time."));
  }
  if (!conversation.messages.length) metadata.append(element("p", "No responses recorded."));
  $("thinking").hidden = conversation.status !== "running";
  if (conversation.error) notice(conversation.error);
  const messages = $("messages");
  const nearBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 80;
  for (const message of conversation.messages.slice(renderedMessages)) {
    const article = element("article", undefined, "message");
    const header = element("header");
    header.append(element("strong", message.agent_name), element("span", `Round ${message.round}`, "muted small"));
    article.append(header, element("p", message.content));
    messages.append(article);
  }
  if (nearBottom && conversation.messages.length > renderedMessages) messages.scrollTop = messages.scrollHeight;
  renderedMessages = conversation.messages.length;
  updateControls();
}

async function openConversation(id) {
  currentId = id;
  printableId = null;
  updateControls();
  const conversation = await api(`conversations/${id}`);
  if (currentId !== id) return;
  renderedMessages = 0;
  $("messages").replaceChildren();
  notice();
  if (conversation.status === "running") activeId = id;
  renderConversation(conversation);
}

$("save-pdf").addEventListener("click", () => {
  if (busy || !printableId || printableId !== currentId) return;
  window.print();
});

$("provider").addEventListener("change", () => updateProvider());
$("ollama-url").addEventListener("input", () => {
  ++providerRequest;
  clearTimeout(urlTimer);
  $("model-suggestions").replaceChildren();
  $("provider-note").textContent = "Change the URL to refresh model suggestions.";
  urlTimer = setTimeout(() => updateProvider(true), 500);
});
$("cancel-edit").addEventListener("click", resetAgentForm);
$("agent-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  button.disabled = true;
  updateControls();
  try {
    const agent = await api(editingId ? `agents/${editingId}` : "agents", editingId ? "PUT" : "POST", {
      name: $("name").value, provider: $("provider").value,
      model: $("model").value, system_prompt: $("system-prompt").value,
      ollama_url: $("provider").value === "ollama" ? $("ollama-url").value : null,
      web_search: $("web-search").checked,
    });
    if (!editingId && selected.length < 8) selected.push(agent.id);
    resetAgentForm();
    await loadAgents();
    notice();
  } catch (error) { notice(error.message); }
  finally { button.disabled = false; updateControls(); }
});

$("reset-workspace").addEventListener("click", async () => {
  if (busy || $("save-agent").disabled) return;
  if (!window.confirm("Permanently delete ALL agents, conversations, and messages? Any active conversation will be stopped. This cannot be undone. Server API keys and installed Ollama models will not be changed.")) return;
  busy = true;
  updateControls();
  const workspace = document.querySelector(".workspace");
  workspace.inert = true;
  try {
    await api("reset", "POST", {confirmation: "RESET"});
    window.location.reload();
  } catch (error) {
    notice(`Could not reset the workspace: ${error.message}`);
    busy = false;
    workspace.inert = false;
    updateControls();
  }
});

$("conversation-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || activeId) return;
  busy = true;
  updateControls();
  try {
    const conversation = await api("conversations", "POST", {
      topic: $("topic").value, agent_ids: selected, rounds: Number($("rounds").value),
    });
    activeId = conversation.id;
    await openConversation(conversation.id);
    await loadHistory();
  } catch (error) { notice(error.message); }
  finally { busy = false; updateControls(); }
});

$("stop").addEventListener("click", async () => {
  if (!activeId || busy) return;
  busy = true;
  updateControls();
  try {
    await api(`conversations/${activeId}/stop`, "POST");
    activeId = null;
    if (currentId) renderConversation(await api(`conversations/${currentId}`));
    await loadHistory();
  } catch (error) { notice(error.message); }
  finally { busy = false; updateControls(); }
});

$("older-history").addEventListener("click", async () => {
  try { await loadHistory(true); }
  catch (error) { notice(error.message); }
});

async function poll() {
  try {
    if (activeId && !busy) {
      const polledId = activeId;
      const conversation = await api(`conversations/${polledId}`);
      if (activeId !== polledId || busy) return;
      if (conversation.status !== "running") {
        activeId = null;
        await loadHistory();
        if (conversation.error) notice(conversation.error);
      }
      if (conversation.id === currentId) renderConversation(conversation);
      updateControls();
    }
  } catch (error) { notice(`Connection error: ${error.message}`); }
  finally { window.setTimeout(poll, 1500); }
}

async function initialize() {
  try {
    providers = await api("providers");
    $("ollama-url").value = providers.find((item) => item.id === "ollama")?.default_url || "";
    updateProvider();
    await loadAgents();
    const history = await loadHistory();
    const running = history.find((item) => item.status === "running");
    if (running) await openConversation(running.id);
    else if (history.length) await openConversation(history[0].id);
  } catch (error) { notice(`Could not load the workspace: ${error.message}. Reload to retry.`); }
  updateControls();
  poll();
}
initialize();
