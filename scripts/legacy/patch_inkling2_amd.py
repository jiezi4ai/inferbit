import os

base = "<workspace>/src/llama.cpp-inkling2-amd"

# 1. Patch src/llama-arch.cpp
arch_cpp = os.path.join(base, "src/llama-arch.cpp")
with open(arch_cpp, "r") as f:
    text = f.read()

if 'name == "inkling2_loop"' not in text:
    old = '    if (name == "glm5next") { // pre-upstream converter\n        return LLM_ARCH_GLM5_NEXT;\n    }'
    new = old + '\n    if (name == "inkling2_loop") {\n        return LLM_ARCH_INKLING2;\n    }'
    assert old in text, "old not found in llama-arch.cpp"
    text = text.replace(old, new, 1)
    with open(arch_cpp, "w") as f:
        f.write(text)
    print("Patched llama-arch.cpp")

# 2. Patch src/llama-model.h
model_h = os.path.join(base, "src/llama-model.h")
with open(model_h, "r") as f:
    text = f.read()

if 'loop_msg_query' not in text:
    old = '    // inkling2 loop controllers: q, k, v, mlp\n    struct ggml_tensor * loop_down[4]     = {};\n    struct ggml_tensor * loop_gain[4]     = {};\n    struct ggml_tensor * loop_forget[4]   = {};'
    new = old + '\n    struct ggml_tensor * loop_msg_query   = nullptr;'
    assert old in text, "old not found in llama-model.h"
    text = text.replace(old, new, 1)
    with open(model_h, "w") as f:
        f.write(text)
    print("Patched llama-model.h")

print("Done step 1 & 2")
