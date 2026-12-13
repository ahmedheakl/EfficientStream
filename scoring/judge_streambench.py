"""The StreamBench judge: StreamChat's eval_video_qa_with_llama3_ours.py (github.com/hmxiong/StreamChat) with
Meta-Llama-3-8B-Instruct (STREAMBENCH_JUDGE), replicated with its quirks:
  * HF transformers, fp16, generate() on inputs_embeds with the model's default generation config
    (for this checkpoint: do_sample=True, temperature 0.6, top_p 0.9, max_length 4096), unseeded
  * the prompt assembled as its prepare_prompt() does: special tokens and contents joined with single spaces,
    no trailing assistant header
  * every {...} in the output is tried with ast.literal_eval and the last one that parses is merged into the record
    (none: the record has no llama_pred and counts as 'no')
scoring/score.py streambench then takes, per class, the share judged 'yes' and averages the classes.

usage: judge_streambench.py <input.jsonl: qid, question, label, predict, class> <output.jsonl>
"""
import ast, json, os, re, sys
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

JUDGE = os.environ.get("STREAMBENCH_JUDGE", "NousResearch/Meta-Llama-3-8B-Instruct")   # the paper used snapshot 53346005fb0ef11d3b6a83b12c895cca40156b6c


def prepare_prompt(tokenizer, messages):
    parts = ["<|begin_of_text|>"]
    for m in messages:
        parts += ["<|start_header_id|>", m["role"], "<|end_header_id|>", "\n\n", m["content"], "<|eot_id|>"]
    return tokenizer(" ".join(parts))


def messages_for(question, answer, prediction):
    return [
        {"role": "system", "content":
            "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs. "
            "Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:"
            "------"
            "##INSTRUCTIONS: "
            "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
            "- Consider synonyms or paraphrases as valid matches.\n"
            "- Evaluate the correctness of the prediction compared to the answer."},
        {"role": "user", "content":
            "Please evaluate the following video-based question-answer pair:\n\n"
            f"Question: {question}\n"
            f"Correct Answer: {answer}\n"
            f"Predicted Answer: {prediction}\n\n"
            "Provide your evaluation only as a yes/no and score where the score is an integer value between 0 and 5, with 5 indicating the highest meaningful match. "
            "Please generate the response in the form of a Python dictionary string with keys 'llama_pred' and 'score', where value of 'llama_pred' is  a string of 'yes' or 'no' and value of 'score' is in INTEGER, not STRING."
            "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
            "For example, your response should look like this: {'llama_pred': 'yes', 'score': 4.8}."},
    ]


def main(inp, outp):
    rows = [json.loads(l) for l in open(inp)]
    cfg = LlamaConfig.from_pretrained(JUDGE)
    tok = AutoTokenizer.from_pretrained(JUDGE, use_fast=True)
    model = LlamaForCausalLM.from_pretrained(JUDGE, low_cpu_mem_usage=True, config=cfg, device_map="auto",
                                             torch_dtype=torch.float16)
    tok.pad_token = tok.eos_token
    with open(outp, "w") as f:
        for pred in rows:
            ids = prepare_prompt(tok, messages_for(pred["question"], pred["label"], pred["predict"]))
            x = torch.tensor(ids["input_ids"], dtype=torch.long).to(model.device)
            att = torch.tensor(ids["attention_mask"]).to(model.device).unsqueeze(0)
            emb = model.model.embed_tokens(x).unsqueeze(0).to(dtype=torch.float16)
            with torch.inference_mode():
                out = model.generate(inputs_embeds=emb, attention_mask=att, pad_token_id=tok.eos_token_id)
            text = tok.batch_decode(out, skip_special_tokens=True)[0]
            result = {}
            for m in re.findall(r"\{.*?\}", text):
                try:
                    result = ast.literal_eval(m)
                except Exception:
                    pass          # StreamChat's script would raise here; the record stays unparsed instead
            rec = dict(pred); rec.update(result); rec["judge_raw"] = text[-300:]
            f.write(json.dumps(rec) + "\n"); f.flush()
    print(f"judged {len(rows)} answers: {outp}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
