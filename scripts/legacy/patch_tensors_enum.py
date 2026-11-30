import os

base = "<workspace>/src/llama.cpp-inkling2-amd"

# 1. Revert models/inkling2.cpp and redo cleanly
# First add enums to llama-arch.h
arch_h = os.path.join(base, "src/llama-arch.h")
with open(arch_h, "r") as f:
    text = f.read()

if 'LLM_TENSOR_LOOP_MSG_QUERY' not in text:
    old = '''    LLM_TENSOR_LOOP_MLP_DOWN,
    LLM_TENSOR_LOOP_MLP_GAIN,
    LLM_TENSOR_LOOP_MLP_FORGET,'''
    new = old + '''
    LLM_TENSOR_LOOP_MSG_QUERY,
    LLM_TENSOR_LOOP_Q_CTRL_DOWN,
    LLM_TENSOR_LOOP_Q_CTRL_GAIN,
    LLM_TENSOR_LOOP_Q_CTRL_FORGET,
    LLM_TENSOR_LOOP_K_CTRL_DOWN,
    LLM_TENSOR_LOOP_K_CTRL_GAIN,
    LLM_TENSOR_LOOP_K_CTRL_FORGET,
    LLM_TENSOR_LOOP_V_CTRL_DOWN,
    LLM_TENSOR_LOOP_V_CTRL_GAIN,
    LLM_TENSOR_LOOP_V_CTRL_FORGET,
    LLM_TENSOR_LOOP_FFN_CTRL_DOWN,
    LLM_TENSOR_LOOP_FFN_CTRL_GAIN,
    LLM_TENSOR_LOOP_FFN_CTRL_FORGET,'''
    assert old in text, "old not found in llama-arch.h"
    text = text.replace(old, new, 1)
    with open(arch_h, "w") as f:
        f.write(text)
    print("Patched llama-arch.h")

# 2. Add to llama-arch.cpp
arch_cpp = os.path.join(base, "src/llama-arch.cpp")
with open(arch_cpp, "r") as f:
    text = f.read()

if 'LLM_TENSOR_LOOP_MSG_QUERY' not in text:
    old1 = '''    { LLM_TENSOR_LOOP_MLP_DOWN,                          "blk.%d.loop_mlp_down" },
    { LLM_TENSOR_LOOP_MLP_GAIN,                          "blk.%d.loop_mlp_gain" },
    { LLM_TENSOR_LOOP_MLP_FORGET,                        "blk.%d.loop_mlp_forget" },'''
    new1 = old1 + '''
    { LLM_TENSOR_LOOP_MSG_QUERY,                         "blk.%d.loop_msg_query" },
    { LLM_TENSOR_LOOP_Q_CTRL_DOWN,                       "blk.%d.loop_q_ctrl_down" },
    { LLM_TENSOR_LOOP_Q_CTRL_GAIN,                       "blk.%d.loop_q_ctrl_gain" },
    { LLM_TENSOR_LOOP_Q_CTRL_FORGET,                     "blk.%d.loop_q_ctrl_forget" },
    { LLM_TENSOR_LOOP_K_CTRL_DOWN,                       "blk.%d.loop_k_ctrl_down" },
    { LLM_TENSOR_LOOP_K_CTRL_GAIN,                       "blk.%d.loop_k_ctrl_gain" },
    { LLM_TENSOR_LOOP_K_CTRL_FORGET,                     "blk.%d.loop_k_ctrl_forget" },
    { LLM_TENSOR_LOOP_V_CTRL_DOWN,                       "blk.%d.loop_v_ctrl_down" },
    { LLM_TENSOR_LOOP_V_CTRL_GAIN,                       "blk.%d.loop_v_ctrl_gain" },
    { LLM_TENSOR_LOOP_V_CTRL_FORGET,                     "blk.%d.loop_v_ctrl_forget" },
    { LLM_TENSOR_LOOP_FFN_CTRL_DOWN,                     "blk.%d.loop_ffn_ctrl_down" },
    { LLM_TENSOR_LOOP_FFN_CTRL_GAIN,                     "blk.%d.loop_ffn_ctrl_gain" },
    { LLM_TENSOR_LOOP_FFN_CTRL_FORGET,                   "blk.%d.loop_ffn_ctrl_forget" },'''
    assert old1 in text, "old1 not found in llama-arch.cpp"
    text = text.replace(old1, new1, 1)

    old2 = '''    {LLM_TENSOR_LOOP_MLP_DOWN,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_MLP_GAIN,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_MLP_FORGET,            {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},'''
    new2 = old2 + '''
    {LLM_TENSOR_LOOP_MSG_QUERY,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_Q_CTRL_DOWN,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_Q_CTRL_GAIN,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_Q_CTRL_FORGET,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_K_CTRL_DOWN,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_K_CTRL_GAIN,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_K_CTRL_FORGET,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_V_CTRL_DOWN,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_V_CTRL_GAIN,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_V_CTRL_FORGET,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_FFN_CTRL_DOWN,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_FFN_CTRL_GAIN,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_LOOP_FFN_CTRL_FORGET,       {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},'''
    assert old2 in text, "old2 not found in llama-arch.cpp"
    text = text.replace(old2, new2, 1)

    with open(arch_cpp, "w") as f:
        f.write(text)
    print("Patched llama-arch.cpp with tensor enums")

# 3. Update inkling2.cpp to use create_tensor(tn(...))
ink_cpp = os.path.join(base, "src/models/inkling2.cpp")
with open(ink_cpp, "r") as f:
    text = f.read()

old_t = '''            static const char * ml_down[4]    = {"blk.%d.loop_q_ctrl_down.weight",   "blk.%d.loop_k_ctrl_down.weight",   "blk.%d.loop_v_ctrl_down.weight",   "blk.%d.loop_ffn_ctrl_down.weight"};
            static const char * ml_gain[4]    = {"blk.%d.loop_q_ctrl_gain.weight",   "blk.%d.loop_k_ctrl_gain.weight",   "blk.%d.loop_v_ctrl_gain.weight",   "blk.%d.loop_ffn_ctrl_gain.weight"};
            static const char * ml_forget[4]  = {"blk.%d.loop_q_ctrl_forget.weight", "blk.%d.loop_k_ctrl_forget.weight", "blk.%d.loop_v_ctrl_forget.weight", "blk.%d.loop_ffn_ctrl_forget.weight"};

            const int64_t n_rank = hparams.loop_gate_rank;

            layer.loop_msg_query = ml->create_tensor(pimpl->ctx_layer.at(i), format("blk.%d.loop_msg_query.weight", i), {n_embd, 4}, TENSOR_NOT_REQUIRED);

            for (int m = 0; m < 4; ++m) {
                layer.loop_down[m] = create_tensor(tn(down[m], "weight", i), {2*n_embd, n_rank}, TENSOR_NOT_REQUIRED);
                if (!layer.loop_down[m]) {
                    layer.loop_down[m] = ml->create_tensor(pimpl->ctx_layer.at(i), format(ml_down[m], i), {2*n_embd, n_rank}, 0);
                }
                layer.loop_gain[m] = create_tensor(tn(gain[m], "weight", i), {n_rank, n_embd}, TENSOR_NOT_REQUIRED);
                if (!layer.loop_gain[m]) {
                    layer.loop_gain[m] = ml->create_tensor(pimpl->ctx_layer.at(i), format(ml_gain[m], i), {n_rank, n_embd}, 0);
                }
                layer.loop_forget[m] = create_tensor(tn(forget[m], "weight", i), {n_rank, n_embd}, TENSOR_NOT_REQUIRED);
                if (!layer.loop_forget[m]) {
                    layer.loop_forget[m] = ml->create_tensor(pimpl->ctx_layer.at(i), format(ml_forget[m], i), {n_rank, n_embd}, 0);
                }
            }'''

new_t = '''            static const llm_tensor ml_down[4]   = {LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN};
            static const llm_tensor ml_gain[4]   = {LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN};
            static const llm_tensor ml_forget[4] = {LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET};

            const int64_t n_rank = hparams.loop_gate_rank;

            layer.loop_msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", i), {n_embd, 4}, TENSOR_NOT_REQUIRED);

            for (int m = 0; m < 4; ++m) {
                layer.loop_down[m] = create_tensor(tn(down[m], "weight", i), {2*n_embd, n_rank}, TENSOR_NOT_REQUIRED);
                if (!layer.loop_down[m]) {
                    layer.loop_down[m] = create_tensor(tn(ml_down[m], "weight", i), {2*n_embd, n_rank}, 0);
                }
                layer.loop_gain[m] = create_tensor(tn(gain[m], "weight", i), {n_rank, n_embd}, TENSOR_NOT_REQUIRED);
                if (!layer.loop_gain[m]) {
                    layer.loop_gain[m] = create_tensor(tn(ml_gain[m], "weight", i), {n_rank, n_embd}, 0);
                }
                layer.loop_forget[m] = create_tensor(tn(forget[m], "weight", i), {n_rank, n_embd}, TENSOR_NOT_REQUIRED);
                if (!layer.loop_forget[m]) {
                    layer.loop_forget[m] = create_tensor(tn(ml_forget[m], "weight", i), {n_rank, n_embd}, 0);
                }
            }'''

assert old_t in text, "old_t not found"
text = text.replace(old_t, new_t, 1)
with open(ink_cpp, "w") as f:
    f.write(text)
print("Updated inkling2.cpp to use create_tensor(tn(...))")
