const { LlameWorker } = require('llama.cpp-ts');

const llameworker = await LlameWorker.load({
    modelPath: '/home/sirius/models/Ternary-Bonsai-2-2B-Q2_0.gguf',
    contextSize: 4096,
    systemPrompt: 'You are helpful assistant',
})