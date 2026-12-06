"""Build a tiny random Qwen3.5-architecture model and tokenizer for an offline end-to-end test."""
import json
import os
import sys

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
tk = Tokenizer(models.BPE(unk_token=None))
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
corpus = ["Confidence: 0 10 20 30 40 50 60 70 80 90 100", "Solve the problem step by step. \\boxed{42}",
          "What is 2+3? Answer: A B C D", "Now give your final answer inside", "system user assistant"] * 50
tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                                   initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                              additional_special_tokens=["<|im_start|>", "<think>", "</think>"])
tok.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
tok.save_pretrained(out)
cfg = Qwen3_5TextConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=96, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                        linear_value_head_dim=16, linear_conv_kernel_dim=4,
                        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
Qwen3_5ForCausalLM(cfg).save_pretrained(out)
items = [{"id": "p%d" % i, "problem": "What is %d+%d?" % (i, i + 1), "answer": str(2 * i + 1),
          "level": "Level %d" % (1 + i % 5), "subject": "Algebra"} for i in range(40)]
json.dump(items, open(os.path.join(out, "items.json"), "w"))
print("tiny model at", out, "vocab", len(tok))
