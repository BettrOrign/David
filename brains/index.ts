interface ChatMessage {
    role: "system" | "user" | "assistant";
}

interface ChatCompletionResponse {
    choices: {
        message: ChatMessage;
        finish_reason: string;
    }[];
}

const hystory: ChatMessage[] = [];

async function fetchToLlama(messages: ChatMessage[]): Promise<string> {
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

async function sendMessage(message: string): Promise<string> {
    hystory.push({ role: "user", content: message});
    const respone = await fetchToLlama(hystory);
    hystory.push({ role: "assistant", content: respone});
    return respone;
}

console.log(await sendMessage("Hello, my name is Alex"));
console.log(hystory);
console.log(await sendMessage("What is my name?"));
console.log(hystory);