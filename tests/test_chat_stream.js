// Run with Node.js or JavaScriptCore's jsc from the repository root.
const elements = new Map();
function element(id) {
    if (!elements.has(id)) {
        elements.set(id, {
            children: [], style: {}, classList: {add() {}, remove() {}},
            textContent: "", value: "", disabled: false,
            appendChild(child) { this.children.push(child); },
            addEventListener(name, callback) { this[name] = callback; },
            focus() {},
            set innerHTML(value) { this.children = []; }
        });
    }
    return elements.get(id);
}
globalThis.document = {
    getElementById: element,
    createElement() { return {textContent: "", className: ""}; }
};
globalThis.window = {
    AISERVER_CONFIG: {
        chat: {api_url: "/v1/chat/completions", max_tokens: 100},
        images: {generate_url: "/generate", edit_url: "/edit"}
    },
    location: {hostname: "localhost"}
};
const storage = new Map();
globalThis.localStorage = {
    getItem(key) { return storage.get(key) || null; },
    setItem(key, value) { storage.set(key, value); },
    removeItem(key) { storage.delete(key); }
};
globalThis.confirm = () => true;
globalThis.console = {error() {}, log() {}};
globalThis.TextDecoder = class {
    decode(value) { return value || ""; }
};
globalThis.AbortController = class {
    constructor() { this.signal = {aborted: false}; }
    abort() { this.signal.aborted = true; }
};

if (typeof load === "function") {
    load("web/js/app.js");
} else {
    require("vm").runInThisContext(require("fs").readFileSync("web/js/app.js", "utf8"));
}

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function streamResponse() {
    const queue = [];
    let waiting;
    const reader = {
        read() {
            if (queue.length) return Promise.resolve(queue.shift());
            return new Promise(resolve => { waiting = resolve; });
        },
        cancel() { return Promise.resolve(); },
        releaseLock() {}
    };
    return {
        response: {
            ok: true, headers: {get: name => name.toLowerCase() === "content-type"
                ? "text/event-stream; charset=utf-8" : null},
            body: {getReader: () => reader}
        },
        push(value) {
            const result = {value, done: false};
            if (waiting) {
                const resolve = waiting;
                waiting = null;
                resolve(result);
            } else queue.push(result);
        },
        end() {
            const result = {done: true};
            if (waiting) {
                const resolve = waiting;
                waiting = null;
                resolve(result);
            } else queue.push(result);
        }
    };
}

function event(content, finishReason = null) {
    return "data: " + JSON.stringify({
        choices: [{index: 0, delta: content === null ? {} : {content},
            finish_reason: finishReason}]
    }) + "\r\n\r\n";
}

async function tick() {
    for (let i = 0; i < 10; i++) await Promise.resolve();
}

async function run() {
    let stream = streamResponse();
    let request;
    globalThis.fetch = async (url, options) => {
        request = JSON.parse(options.body);
        return stream.response;
    };
    element("message").value = "Hola";
    const pending = sendMessage();
    await tick();
    assert(request.stream === true, "Chat must request a stream");
    const first = event("Hola");
    stream.push(first.slice(0, 7));
    stream.push(first.slice(7, -1));
    stream.push(first.slice(-1));
    await tick();
    assert(element("chat").children[1].textContent === "Hola",
        "The first fragment must appear before the stream completes");
    stream.push(event(" mundo") + event(null, "stop") + "data: [DONE]\r\n\r\n");
    await pending;
    assert(element("chat").children[1].textContent === "Hola mundo", "Missing streamed text");
    assert(JSON.parse(storage.get("mlx_conversation"))[1].content === "Hola mundo",
        "The completed response must be saved");

    element("newChat").click();
    stream = streamResponse();
    element("message").value = "Pregunta";
    const filtered = sendMessage();
    await tick();
    for (const fragment of ["<|chan", "nel|>analysis secreto<|end|>", "<|start|>assistant",
        "<|channel|>final<|message|>", "Respuesta", "<|end", "|>"]) {
        stream.push(event(fragment));
        await tick();
        const displayed = element("chat").children.map(child => child.textContent).join(" ");
        assert(!displayed.includes("secreto") && !displayed.includes("<|"),
            "Reasoning and partial control tokens must not be displayed");
    }
    stream.push(event(null, "stop") + "data: [DONE]\n\n");
    await filtered;
    assert(element("chat").children[1].textContent === "Respuesta", "Final answer not displayed");

    element("newChat").click();
    stream = streamResponse();
    element("message").value = "Pregunta";
    const interrupted = sendMessage();
    await tick();
    stream.push(event("Parcial"));
    stream.end();
    await interrupted;
    assert(element("chat").children[1].textContent === "Parcial" &&
        element("chat").children[2].textContent.includes("interrumpió"),
        "An incomplete stream must show an error");
    assert(JSON.parse(storage.get("mlx_conversation")).length === 1,
        "An incomplete response must not be saved");

    element("newChat").click();
    stream = streamResponse();
    element("message").value = "Pregunta";
    const exhausted = sendMessage();
    await tick();
    stream.push(event("<|channel|>analysis secreto") + event(null, "length") + "data: [DONE]\n\n");
    await exhausted;
    assert(element("chat").children[1].textContent.includes("límite de tokens"),
        "An empty length-limited response must explain the failure");

    element("newChat").click();
    stream = streamResponse();
    stream.response.headers.get = name => name.toLowerCase() === "content-type"
        ? "text/event-stream" : name.toLowerCase() === "x-chat-context-trimmed" ? "true" : null;
    element("message").value = "Pregunta";
    const trimmed = sendMessage();
    await tick();
    assert(element("chat").children[1].textContent.includes("omitido mensajes antiguos"),
        "Trimming must be visible to the user");
    stream.push(event("Respuesta parcial") + event(null, "length") + "data: [DONE]\n\n");
    await trimmed;
    assert(element("chat").children[2].textContent === "Respuesta parcial" &&
        element("chat").children[3].textContent.includes("incompleta"),
        "A length-limited answer must be displayed with a warning");
    assert(JSON.parse(storage.get("mlx_conversation")).length === 2,
        "Warnings must not be added to the conversation");

    element("newChat").click();
    stream = streamResponse();
    element("message").value = "Pregunta";
    const malformed = sendMessage();
    await tick();
    stream.push("data: not json\n\n");
    await malformed;
    assert(element("chat").children[1].textContent.startsWith("❌ Error:"),
        "Malformed events must show an error");

    element("newChat").click();
    stream = streamResponse();
    element("message").value = "Pregunta";
    const cancelled = sendMessage();
    await tick();
    element("newChat").click();
    stream.push(event("Antigua") + "data: [DONE]\n\n");
    await cancelled;
    assert(element("chat").children.length === 0, "Cancelled responses must not enter a new chat");
    assert(localStorage.getItem("mlx_conversation") === null, "Cancelled responses must not be saved");
}

run().then(
    () => { if (typeof print === "function") print("Chat streaming tests passed"); },
    error => {
        if (typeof print === "function") {
            print(error.message + "\n" + error.stack);
            quit(1);
        } else {
            process.stderr.write((error.stack || error.message) + "\n");
            process.exitCode = 1;
        }
    }
);
