import os

base = "<workspace>/src/llama.cpp-inkling2-amd"
fused_cu = os.path.join(base, "ggml/src/ggml-cuda/inkling2-fused.cu")

with open(fused_cu, "r") as f:
    text = f.read()

old_sup = '''bool ggml_cuda_ink2_depth_mix_supported(const int n_states, const int n_q) {
    return n_states >= 2 && n_states <= 6 && n_q >= 1 && n_q <= 3;
}'''

new_sup = '''bool ggml_cuda_ink2_depth_mix_supported(const int n_states, const int n_q) {
    return n_states >= 2 && n_states <= 6 && n_q >= 1 && n_q <= 4;
}'''

assert old_sup in text, "old_sup not found"
text = text.replace(old_sup, new_sup, 1)

old_sw = '''        INK2_MIX_CASE(2, 1); INK2_MIX_CASE(2, 2); INK2_MIX_CASE(2, 3);
        INK2_MIX_CASE(3, 1); INK2_MIX_CASE(3, 2); INK2_MIX_CASE(3, 3);
        INK2_MIX_CASE(4, 1); INK2_MIX_CASE(4, 2); INK2_MIX_CASE(4, 3);
        INK2_MIX_CASE(5, 1); INK2_MIX_CASE(5, 2); INK2_MIX_CASE(5, 3);
        INK2_MIX_CASE(6, 1); INK2_MIX_CASE(6, 2); INK2_MIX_CASE(6, 3);'''

new_sw = '''        INK2_MIX_CASE(2, 1); INK2_MIX_CASE(2, 2); INK2_MIX_CASE(2, 3); INK2_MIX_CASE(2, 4);
        INK2_MIX_CASE(3, 1); INK2_MIX_CASE(3, 2); INK2_MIX_CASE(3, 3); INK2_MIX_CASE(3, 4);
        INK2_MIX_CASE(4, 1); INK2_MIX_CASE(4, 2); INK2_MIX_CASE(4, 3); INK2_MIX_CASE(4, 4);
        INK2_MIX_CASE(5, 1); INK2_MIX_CASE(5, 2); INK2_MIX_CASE(5, 3); INK2_MIX_CASE(5, 4);
        INK2_MIX_CASE(6, 1); INK2_MIX_CASE(6, 2); INK2_MIX_CASE(6, 3); INK2_MIX_CASE(6, 4);'''

assert old_sw in text, "old_sw not found"
text = text.replace(old_sw, new_sw, 1)

with open(fused_cu, "w") as f:
    f.write(text)

print("Patched inkling2-fused.cu successfully!")
