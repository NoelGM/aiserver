/* =========================
   CHAT CONFIGURATION
   ========================= */

const config = window.AISERVER_CONFIG;
if (!config) {
    document.getElementById("imageStatus").textContent =
        "No se pudo cargar la configuración del servidor. Recarga la página.";
    document.getElementById("editStatus").textContent =
        "No se pudo cargar la configuración del servidor. Recarga la página.";
    document.getElementById("chat").textContent =
        "No se pudo cargar la configuración del servidor. Recarga la página.";
    for (const id of ["send", "generateImage", "editImageButton"]) {
        document.getElementById(id).disabled = true;
    }
    throw new Error("Server configuration was not loaded.");
}

function apiUrl(template) {
    return template.replace("{hostname}", window.location.hostname);
}

const API_URL = apiUrl(config.chat.api_url);

/* =========================
   IMAGE CONFIGURATION
   ========================= */

const IMAGE_GENERATE_API = apiUrl(config.images.generate_url);
const IMAGE_EDIT_API = apiUrl(config.images.edit_url);


/* =========================
   CHAT STATE
   ========================= */

let messages =
    JSON.parse(
        localStorage.getItem("mlx_conversation") || "[]"
    ).map(message => message.role === "assistant"
        ? {...message, content: extractFinalAnswer(message.content)}
        : message
    ).filter(message => message.role !== "assistant" || message.content);

let chatRequest = null;

saveConversation();


const chat =
    document.getElementById("chat");

const input =
    document.getElementById("message");

const send =
    document.getElementById("send");

const newChat =
    document.getElementById("newChat");


/* =========================
   TABS
   ========================= */

const chatTab =
    document.getElementById("chatTab");

const imageTab =
    document.getElementById("imageTab");

const chatView =
    document.getElementById("chatView");

const imageView =
    document.getElementById("imageView");

const editTab = document.getElementById("editTab");
const editView = document.getElementById("editView");


function showChat() {
    chatTab.classList.add("active");
    imageTab.classList.remove("active");
    editTab.classList.remove("active");
    chatView.classList.remove("hidden");
    imageView.classList.add("hidden");
    editView.classList.add("hidden");
    newChat.style.display = "block";
    input.focus();
}

function showImages() {
    chatTab.classList.remove("active");
    imageTab.classList.add("active");
    editTab.classList.remove("active");
    chatView.classList.add("hidden");
    imageView.classList.remove("hidden");
    editView.classList.add("hidden");
    newChat.style.display = "none";
}

function showEdit() {
    chatTab.classList.remove("active");
    imageTab.classList.remove("active");
    editTab.classList.add("active");
    chatView.classList.add("hidden");
    imageView.classList.add("hidden");
    editView.classList.remove("hidden");
    newChat.style.display = "none";
}

/* =========================
   CHAT FUNCTIONS
   ========================= */

function saveConversation() {

    localStorage.setItem(
        "mlx_conversation",
        JSON.stringify(messages)
    );
}


function showMessage(role, text) {

    const div =
        document.createElement("div");

    div.className =
        "message " + role;

    div.textContent = text;

    chat.appendChild(div);

    chat.scrollTop =
        chat.scrollHeight;

    return div;
}


function redraw() {

    chat.innerHTML = "";

    messages.forEach(message => {

        if (
            message.role === "user" ||
            message.role === "assistant"
        ) {

            showMessage(
                message.role,
                message.content
            );

        }

    });

}


function extractFinalAnswer(content) {

    if (!content) {
        return "";
    }

    /*
    GPT-OSS devuelve:

    <|channel|>analysis
    ...
    <|end|>
    <|start|>assistant
    <|channel|>final
    <|message|>
    RESPUESTA
    */

    const finalChannel =
        /<\|channel\|>final\s*<\|message\|>/;

    if (finalChannel.test(content)) {

        content =
            content.split(finalChannel)[1];

    } else if (content.includes("<|channel|>")) {

        return "";

    }

    content =
        content.replace(
            /<\|(?:end|fim_suffix|im_end)\|>[\s\S]*$/,
            ""
        );

    return content.trim();
}

function extractStreamingAnswer(content) {
    // Keep incomplete control tokens out of the visible answer.
    const markers = [
        "<|channel|>", "<|end|>", "<|fim_suffix|>", "<|im_end|>"
    ];
    let withheld = 0;
    for (const marker of markers) {
        for (let length = 1; length < marker.length; length++) {
            if (content.endsWith(marker.slice(0, length))) {
                withheld = Math.max(withheld, length);
            }
        }
    }
    return extractFinalAnswer(withheld ? content.slice(0, -withheld) : content);
}

async function readChatStream(response, onContent) {
    if (!response.body ||
        !(response.headers.get("Content-Type") || "").includes("text/event-stream")) {
        throw new Error("Formato de respuesta inesperado");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let eventData = [];
    let raw = "";
    let finishReason = null;
    let completed = false;

    function processLine(line) {
        if (line === "") {
            if (!eventData.length) return;
            const data = eventData.join("\n");
            eventData = [];
            if (data === "[DONE]") {
                completed = true;
                return;
            }
            const event = JSON.parse(data);
            if (event.error) {
                throw new Error(event.error.message || event.error);
            }
            if (!Array.isArray(event.choices)) {
                throw new Error("Formato de respuesta inesperado");
            }
            const choice = event.choices.find(item => item.index === 0) || event.choices[0];
            if (!choice) return;
            if (choice.finish_reason) finishReason = choice.finish_reason;
            const content = choice.delta?.content;
            if (content != null) {
                if (typeof content !== "string") {
                    throw new Error("Formato de respuesta inesperado");
                }
                raw += content;
                onContent(extractStreamingAnswer(raw));
            }
        } else if (line.startsWith("data:")) {
            eventData.push(line.slice(5).replace(/^ /, ""));
        } else if (line === "data") {
            eventData.push("");
        }
    }

    try {
        while (!completed) {
            const {value, done} = await reader.read();
            buffer += decoder.decode(value, {stream: !done});
            if (done && buffer.endsWith("\r")) buffer += "\n";
            let newline;
            while ((newline = buffer.search(/\r\n|\n|\r(?!$)/)) !== -1) {
                const line = buffer.slice(0, newline);
                const separatorLength = buffer[newline] === "\r" && buffer[newline + 1] === "\n" ? 2 : 1;
                buffer = buffer.slice(newline + separatorLength);
                processLine(line);
                if (completed) break;
            }
            if (done) {
                if (!completed) throw new Error("La respuesta se interrumpió antes de completarse");
                break;
            }
        }
        await reader.cancel();
    } finally {
        reader.releaseLock();
    }

    return {answer: extractFinalAnswer(raw), finishReason};
}


async function sendMessage() {

    const text =
        input.value.trim();

    if (!text || send.disabled) {
        return;
    }

    input.value = "";

    messages.push({
        role: "user",
        content: text
    });

    showMessage(
        "user",
        text
    );

    saveConversation();

    send.disabled = true;
    send.textContent = "...";
    const controller = new AbortController();
    chatRequest = controller;
    let answerElement = null;

    try {

        const response =
            await fetch(
                API_URL,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },
                    signal: controller.signal,

                    body:
                        JSON.stringify({
                            messages: messages,
                            max_tokens: config.chat.max_tokens,
                            stream: true
                        })
                }
            );


        if (!response.ok) {

            const detail = await response.text();
            const contentType = response.headers.get("Content-Type") || "";
            const errorMessage = contentType.includes("application/json")
                ? JSON.parse(detail).error || detail
                : detail;

            throw new Error(
                "HTTP " + response.status +
                (errorMessage ? ": " + errorMessage : "")
            );

        }

        if (response.headers.get("X-Chat-Context-Trimmed") === "true") {
            showMessage("notice",
                "Para limitar el uso de memoria, se han omitido mensajes antiguos del contexto enviado al modelo. El historial sigue visible.");
        }

        const {answer, finishReason} = await readChatStream(response, content => {
            if (!content || controller.signal.aborted) return;
            if (!answerElement) answerElement = showMessage("assistant", content);
            else answerElement.textContent = content;
            chat.scrollTop = chat.scrollHeight;
        });

        if (controller.signal.aborted) return;


        if (!answer) {

            throw new Error(
                finishReason === "length"
                    ? "GPT-OSS agotó el límite de tokens antes de responder. " +
                      "Prueba con una pregunta más breve."
                    : "GPT-OSS no devolvió una respuesta final"
            );

        }


        messages.push({
            role: "assistant",
            content: answer
        });


        if (answerElement) answerElement.textContent = answer;
        else showMessage("assistant", answer);

        if (finishReason === "length") {
            showMessage("notice",
                "La respuesta puede estar incompleta: se alcanzó el límite de tokens de salida.");
        }

        saveConversation();

    }

    catch (error) {

        if (controller.signal.aborted) return;
        controller.abort();
        console.error(error);

        const errorMessage = "❌ Error: " + error.message;
        if (answerElement) {
            showMessage("notice",
                errorMessage + ". La respuesta parcial no se guardará en la conversación.");
        } else {
            showMessage("assistant", errorMessage);
        }

    }

    finally {

        if (chatRequest === controller) chatRequest = null;
        send.disabled = false;
        send.textContent = "Enviar";

        input.focus();

    }

}


/* =========================
   IMAGE GENERATION
   ========================= */

const imagePrompt =
    document.getElementById("imagePrompt");

const generateImageButton =
    document.getElementById("generateImage");

const imageStatus =
    document.getElementById("imageStatus");

const generatedImage =
    document.getElementById("generatedImage");


async function generateImage() {

    const prompt =
        imagePrompt.value.trim();

    if (
        !prompt ||
        generateImageButton.disabled
    ) {
        return;
    }


    generateImageButton.disabled = true;
    generateImageButton.textContent =
        "Generando...";

    imageStatus.textContent =
        "⏳ Generando imagen...";

    generatedImage.style.display =
        "none";


    try {

        const response =
            await fetch(
                IMAGE_GENERATE_API,
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body:
                        JSON.stringify({
                            prompt: prompt,
                            width: config.images.width,
                            height: config.images.height,
                            steps: config.images.steps
                        })
                }
            );


        if (!response.ok) {

            const detail = await response.text();
            const contentType = response.headers.get("Content-Type") || "";
            const errorMessage = contentType.includes("application/json")
                ? JSON.parse(detail).error || detail
                : detail;

            throw new Error(
                "HTTP " + response.status +
                (errorMessage ? ": " + errorMessage : "")
            );

        }


        const blob =
            await response.blob();


        const imageUrl =
            URL.createObjectURL(blob);


        generatedImage.src =
            imageUrl;

        generatedImage.style.display =
            "block";


        imageStatus.textContent =
            "✅ Imagen generada.";

    }

    catch (error) {

        console.error(error);

        imageStatus.textContent =
            "❌ Error: " + error.message;

    }

    finally {

        generateImageButton.disabled =
            false;

        generateImageButton.textContent =
            "Generar imagen";

    }

}



/* =========================
   IMAGE EDITING
   ========================= */

const editImageInput = document.getElementById("editImageInput");
const editPrompt = document.getElementById("editPrompt");
const editImageButton = document.getElementById("editImageButton");
const editStatus = document.getElementById("editStatus");
const editPreview = document.getElementById("editPreview");
const editPreviewContainer = document.getElementById("editPreviewContainer");
const editedImage = document.getElementById("editedImage");

editImageInput.addEventListener("change", function () {
    const file = editImageInput.files[0];
    editedImage.style.display = "none";

    if (!file) {
        editPreviewContainer.classList.add("hidden");
        return;
    }

    editPreview.src = URL.createObjectURL(file);
    editPreviewContainer.classList.remove("hidden");
    editStatus.textContent = "Fotografía seleccionada.";
});

async function editImage() {
    const file = editImageInput.files[0];
    const prompt = editPrompt.value.trim();

    if (!file) {
        editStatus.textContent = "Selecciona primero una fotografía.";
        return;
    }

    if (!prompt || editImageButton.disabled) {
        editStatus.textContent = "Escribe los cambios que deseas realizar.";
        return;
    }

    editImageButton.disabled = true;
    editImageButton.textContent = "Editando...";
    editStatus.textContent = "⏳ Editando la fotografía. Puede tardar un poco...";
    editedImage.style.display = "none";

    try {
        const imageData = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(new Error("No se pudo leer la fotografía."));
            reader.readAsDataURL(file);
        });

        const bitmap = await createImageBitmap(file);
        const scale = Math.min(1, config.images.max_dimension / bitmap.width,
            config.images.max_dimension / bitmap.height);
        const width = Math.max(config.images.min_dimension, Math.round(bitmap.width * scale));
        const height = Math.max(config.images.min_dimension, Math.round(bitmap.height * scale));
        bitmap.close();

        const response = await fetch(IMAGE_EDIT_API, {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                prompt: prompt,
                image: imageData,
                width: width,
                height: height,
                steps: config.images.steps
            })
        });

        if (!response.ok) {
            let detail = "";
            try {
                const errorData = await response.json();
                detail = errorData.error || "";
            } catch (_) {}
            throw new Error("HTTP " + response.status +
                (detail ? ": " + detail : ""));
        }

        const blob = await response.blob();
        editedImage.src = URL.createObjectURL(blob);
        editedImage.style.display = "block";
        editStatus.textContent = "✅ Fotografía editada correctamente.";

    } catch (error) {
        console.error(error);
        editStatus.textContent = "❌ Error: " + error.message;
    } finally {
        editImageButton.disabled = false;
        editImageButton.textContent = "Editar imagen";
    }
}

editImageButton.addEventListener("click", editImage);


/* =========================
   EVENT LISTENERS
   ========================= */

send.addEventListener(
    "click",
    sendMessage
);


input.addEventListener(
    "keydown",
    function(event) {

        if (
            event.key === "Enter" &&
            !event.shiftKey
        ) {

            event.preventDefault();

            sendMessage();

        }

    }
);


newChat.addEventListener(
    "click",
    function() {

        if (
            confirm(
                "¿Borrar esta conversación y empezar una nueva?"
            )
        ) {

            if (chatRequest) chatRequest.abort();
            messages = [];

            localStorage.removeItem(
                "mlx_conversation"
            );

            redraw();

        }

    }
);


chatTab.addEventListener(
    "click",
    showChat
);


imageTab.addEventListener(
    "click",
    showImages
);

editTab.addEventListener("click", showEdit);


generateImageButton.addEventListener(
    "click",
    generateImage
);


/* =========================
   INITIAL STATE
   ========================= */

redraw();
