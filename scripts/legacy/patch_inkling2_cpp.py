import os

base = "<workspace>/src/llama.cpp-inkling2-amd"
ink_cpp = os.path.join(base, "src/models/inkling2.cpp")

with open(ink_cpp, "r") as f:
    text = f.read()

# 1. Patch load_arch_hparams
old_hparams = '''    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);'''

new_hparams = '''    uint32_t n_pattern = 0;
    ml.get_arr_n(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern);

    // Support mainline inkling2_loop GGUF format (24 physical layers expanded to 48 layer visits)
    if (hparams.loop_n_pass < 2) {
        uint32_t loop_end = 0;
        if (ml.get_key(ml.llm_kv(LLM_KV_LOOP_CORE_END), loop_end, false) ||
            ml.get_key("inkling2_loop.loop.end", loop_end, false)) {
            uint32_t loop_start = 0, loop_count = 0;
            if (!ml.get_key("inkling2_loop.loop.start", loop_start, false)) {
                ml.get_key(LLM_KV_LOOP_CORE_START, loop_start);
            }
            if (!ml.get_key("inkling2_loop.loop.count", loop_count, false)) {
                ml.get_key(LLM_KV_NUM_LOOPS, loop_count);
            }
            hparams.loop_core_start = loop_start;
            hparams.loop_core_end   = loop_end;
            hparams.loop_n_pass     = loop_count;
            const uint32_t n_phys  = hparams.n_layer_all;
            const uint32_t n_extra = (loop_count - 1) * (loop_end - loop_start);
            const uint32_t n_total = n_phys + n_extra;
            hparams.n_layer_all = n_total;

            auto orig_head    = hparams.n_head_arr;
            auto orig_head_kv = hparams.n_head_kv_arr;
            auto orig_ff      = hparams.n_ff_arr;
            auto orig_ff_exp  = hparams.n_ff_exp_arr;
            auto orig_exp_u   = hparams.n_expert_used_arr;
            auto orig_swa     = hparams.is_swa_impl;
            auto orig_recr    = hparams.is_recr_impl;

            for (uint32_t il = 0; il < n_total; ++il) {
                const uint32_t ip = hparams.loop_layer(il);
                hparams.n_head_arr[il]        = orig_head[ip];
                hparams.n_head_kv_arr[il]     = orig_head_kv[ip];
                hparams.n_ff_arr[il]          = orig_ff[ip];
                hparams.n_ff_exp_arr[il]      = orig_ff_exp[ip];
                hparams.n_expert_used_arr[il] = orig_exp_u[ip];
                hparams.is_swa_impl[il]       = orig_swa[ip];
                hparams.is_recr_impl[il]      = orig_recr[ip];
            }
            n_pattern = n_total;
        }
    }'''

assert old_hparams in text, "old_hparams not found"
text = text.replace(old_hparams, new_hparams, 1)

# 2. Patch load_arch_tensors
old_tensors = '''        // message controllers of the looped core: (attn, k, v, mlp) x (down, gain, forget)
        if (loop && i >= (int) hparams.loop_core_start && i < (int) hparams.loop_core_end) {
            static const llm_tensor down[4]   = {LLM_TENSOR_LOOP_ATTN_DOWN,   LLM_TENSOR_LOOP_K_DOWN,   LLM_TENSOR_LOOP_V_DOWN,   LLM_TENSOR_LOOP_MLP_DOWN};
            static const llm_tensor gain[4]   = {LLM_TENSOR_LOOP_ATTN_GAIN,   LLM_TENSOR_LOOP_K_GAIN,   LLM_TENSOR_LOOP_V_GAIN,   LLM_TENSOR_LOOP_MLP_GAIN};
            static const llm_tensor forget[4] = {LLM_TENSOR_LOOP_ATTN_FORGET, LLM_TENSOR_LOOP_K_FORGET, LLM_TENSOR_LOOP_V_FORGET, LLM_TENSOR_LOOP_MLP_FORGET};

            const int64_t n_rank = hparams.loop_gate_rank;

            for (int m = 0; m < 4; ++m) {
                layer.loop_down[m]   = create_tensor(tn(down[m],   "weight", i), {2*n_embd, n_rank}, 0);
                layer.loop_gain[m]   = create_tensor(tn(gain[m],   "weight", i), {n_rank, n_embd}, 0);
                layer.loop_forget[m] = create_tensor(tn(forget[m], "weight", i), {n_rank, n_embd}, 0);
            }
        }
    }

    if (loop) {
        const int64_t n_query = 2*(hparams.loop_core_end - hparams.loop_core_start);

        loop_res_query    = create_tensor(tn(LLM_TENSOR_LOOP_RES_QUERY,    "weight"), {n_embd, n_query}, 0);
        loop_kv_res_query = create_tensor(tn(LLM_TENSOR_LOOP_KV_RES_QUERY, "weight"), {n_embd, n_query}, 0);
    }'''

new_tensors = '''        // message controllers of the looped core: (attn, k, v, mlp) x (down, gain, forget)
        if (loop && i >= (int) hparams.loop_core_start && i < (int) hparams.loop_core_end) {
            static const llm_tensor down[4]   = {LLM_TENSOR_LOOP_ATTN_DOWN,   LLM_TENSOR_LOOP_K_DOWN,   LLM_TENSOR_LOOP_V_DOWN,   LLM_TENSOR_LOOP_MLP_DOWN};
            static const llm_tensor gain[4]   = {LLM_TENSOR_LOOP_ATTN_GAIN,   LLM_TENSOR_LOOP_K_GAIN,   LLM_TENSOR_LOOP_V_GAIN,   LLM_TENSOR_LOOP_MLP_GAIN};
            static const llm_tensor forget[4] = {LLM_TENSOR_LOOP_ATTN_FORGET, LLM_TENSOR_LOOP_K_FORGET, LLM_TENSOR_LOOP_V_FORGET, LLM_TENSOR_LOOP_MLP_FORGET};
            static const char * ml_down[4]    = {"blk.%d.loop_q_ctrl_down.weight",   "blk.%d.loop_k_ctrl_down.weight",   "blk.%d.loop_v_ctrl_down.weight",   "blk.%d.loop_ffn_ctrl_down.weight"};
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
            }
        }
    }

    if (loop) {
        const int64_t n_query = 2*(hparams.loop_core_end - hparams.loop_core_start);

        loop_res_query    = create_tensor(tn(LLM_TENSOR_LOOP_RES_QUERY,    "weight"), {n_embd, n_query}, TENSOR_NOT_REQUIRED);
        loop_kv_res_query = create_tensor(tn(LLM_TENSOR_LOOP_KV_RES_QUERY, "weight"), {n_embd, n_query}, TENSOR_NOT_REQUIRED);
    }'''

assert old_tensors in text, "old_tensors not found"
text = text.replace(old_tensors, new_tensors, 1)

# 3. Patch graph loop messages
old_graph = '''            if (pass > 0) {
                const int64_t row = 2*(ip - (int) hparams.loop_core_start);

                ggml_tensor * q_attn = ggml_view_2d(ctx0, model.loop_res_query,    n_embd, 2, model.loop_res_query->nb[1],    row*model.loop_res_query->nb[1]);
                ggml_tensor * q_kv   = ggml_view_2d(ctx0, model.loop_kv_res_query, n_embd, 2, model.loop_kv_res_query->nb[1], row*model.loop_kv_res_query->nb[1]);

                // rows: (attn, mlp) and (k, v)
                ggml_tensor * m_attn = mix_rows(mix(bank, bank_last, q_attn));
                ggml_tensor * m_kv   = mix_rows(mix(bank, bank_last, q_kv));

                for (int j = 0; j < 2; ++j) {
                    messages[j == 0 ? 0 : 3] = mix_row(m_attn, j);
                    messages[j == 0 ? 1 : 2] = mix_row(m_kv, j);
                }
            }'''

new_graph = '''            if (pass > 0) {
                if (layer.loop_msg_query) {
                    ggml_tensor * m_all = mix_rows(mix(bank, bank_last, layer.loop_msg_query));
                    for (int j = 0; j < 4; ++j) {
                        messages[j] = mix_row(m_all, j);
                    }
                } else {
                    const int64_t row = 2*(ip - (int) hparams.loop_core_start);

                    ggml_tensor * q_attn = ggml_view_2d(ctx0, model.loop_res_query,    n_embd, 2, model.loop_res_query->nb[1],    row*model.loop_res_query->nb[1]);
                    ggml_tensor * q_kv   = ggml_view_2d(ctx0, model.loop_kv_res_query, n_embd, 2, model.loop_kv_res_query->nb[1], row*model.loop_kv_res_query->nb[1]);

                    // rows: (attn, mlp) and (k, v)
                    ggml_tensor * m_attn = mix_rows(mix(bank, bank_last, q_attn));
                    ggml_tensor * m_kv   = mix_rows(mix(bank, bank_last, q_kv));

                    for (int j = 0; j < 2; ++j) {
                        messages[j == 0 ? 0 : 3] = mix_row(m_attn, j);
                        messages[j == 0 ? 1 : 2] = mix_row(m_kv, j);
                    }
                }
            }'''

assert old_graph in text, "old_graph not found"
text = text.replace(old_graph, new_graph, 1)

with open(ink_cpp, "w") as f:
    f.write(text)

print("Patched src/models/inkling2.cpp successfully!")
