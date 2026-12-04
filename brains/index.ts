interface ChatMessage {
    role: "system" | "user" | "assistant";
}

interface ChatCompletionResponse {
    choices: {
        message: ChatMessage;
        finish_reason: string;
    }[];
}

async function chatWithLlama(messages: ChatMessage[]): Promise<string> {
    const response = await fetch("http://127.0.0.1:9931/v1/chat/completions", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
        },
        body: JSON.stringify({
            messages,
            temperature: 0.7,
            max_tokens: 512,
            top_k: 40,
            repeat_penalty: 1.1,
        }),
    })
    if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
    }
    const data = (await response.json()) as ChatCompletionResponse;
    return data.choices[0]?.message?.content ?? "";
}

chatWithLlama([{ role: "user", content: "Hello from TypeScript!" }]).then(console.log);