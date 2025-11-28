import os, re, json
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import argparse
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from datasets import load_dataset, Dataset

###############################################################################################################################################################
################################################################# Extracting The Final Answer #################################################################
###############################################################################################################################################################
BOXED_RE = re.compile(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}')
SYSTEM_PROMPT = "You are a careful math problem solver. You are given a question and you need to reason step by step, and put your final answer within \\boxed{}"

def extract_final_answer(solution: str) -> str:
    s = solution or ""
    out = []
    needle = r"\boxed{"
    i = 0
    while True:
        start = s.find(needle, i)
        if start == -1:
            break
        j = start + len(needle)
        depth = 1
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            out.append(s[start + len(needle): j - 1])
            i = j
        else:
            break
    matches = out
    return matches[-1].strip() if matches else ""

###############################################################################################################################################################
########################################## Loading the Dataset, building the Prompt and Normalizing the final naswer ##########################################
###############################################################################################################################################################
def load_data(adr):
    dataset = load_dataset(adr, split="test")
    return dataset


def build_chat_prompt(tokenizer, question):
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT}
    user_msg = {"role": "user", "content": question}
    
    prompt = tokenizer.apply_chat_template([sys_msg, user_msg], tokenize=False, add_generation_prompt=True)
    return prompt


def normalize_answer(s: str) -> str:
    s = s.strip()
    # collapse whitespace
    s = re.sub(r"\s+", " ", s)
    # remove surrounding parentheses if redundant: ((x)) -> (x) (optional)
    s = s.strip()
    return s


def normalize_number(value):
    """
    Try to convert a value (string, int, float) to a float if it's numeric.
    Returns float if numeric, otherwise the original value.
    """
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        v = value.strip()
        try:
            return float(v)
        except ValueError:
            # handle cases like "194," "194." "1,234" etc.
            try:
                return float(v.replace(",", ""))
            except ValueError:
                return value  # not a number string
    return value


# def compare_and_scale(gt, pred, tol=1e-6):
#     """
#     Compare two values (ground truth, prediction).
#     If both are numbers -> convert to float and compare numerically.
#     Otherwise -> compare as strings.
#     """
#     gt_val = normalize_number(gt)
#     pred_val = normalize_number(pred)

#     if isinstance(gt_val, float) and isinstance(pred_val, float):
#         # both numeric
#         if abs(gt_val - pred_val) < tol:
#             return True, (gt_val, pred_val)
#         else:
#             return False, (gt_val, pred_val)
#     else:
#         # at least one is not numeric -> compare directly
#         return str(gt).strip() == str(pred).strip(), (gt_val, pred_val)

###############################################################################################################################################################
############################################################### Majority Voting answer Selection ##############################################################
###############################################################################################################################################################
def majority_vote_selection(candidates):
    
    ##### cabddates = [(solution_0, final_answer_0),...,(solution_i, final_answer_i)]
    final_answers_freqs = defaultdict(int)
    unique_responses = {}
    for idx, (response, ans) in enumerate(candidates):
        if ans == "":
            continue
        ans = normalize_answer(ans)
        
        if ans not in unique_responses:
            unique_responses[ans] = idx
        ##### 
        final_answers_freqs[ans] += 1

    if not final_answers_freqs:
        # no boxed answers;
        return "", "", [(0,0)]

    max_cnt = max(final_answers_freqs.values())
    # among keys with max count, pick the one with smallest first occurrence index
    winners = [k for k, v in final_answers_freqs.items() if v == max_cnt]
    winners.sort(key=lambda k: unique_responses[k])
    winner = winners[0]

    return winner, candidates[unique_responses[winner]][0], list(final_answers_freqs.items())

###############################################################################################################################################################
################################################################# Entropy Based answer Selection ##############################################################
###############################################################################################################################################################
@torch.no_grad()
def Entropy_based_selection(hf_model, tokenizer, question, completions):
    sys_msg = {"role": "system", "content": SYSTEM_PROMPT}
    user_msg = {"role": "user", "content": question}
    
    solution_entropy_pairs = {}
    for completion in completions:
        asst_msg = {"role": "assistant", "content": completion}
        
        tokenized_prompt = tokenizer.apply_chat_template([sys_msg, user_msg], tokenize=True, add_generation_prompt=False)
        tokenized_full = tokenizer.apply_chat_template([sys_msg, user_msg, asst_msg], tokenize=True, add_generation_prompt=False)
        
        input_ids = torch.tensor([tokenized_full], dtype=torch.long)
        labels = input_ids.clone()
        labels[0, :len(tokenized_prompt)] = -100
        attn = torch.ones_like(input_ids)

        logits = hf_model(input_ids=input_ids, attention_mask=attn).logits
        logits = logits[:, :-1, :].float()
        labels = labels[:, 1:]

        mask = (labels != -100)  # solution positions
        if mask.sum() == 0:
            return 0.0

        # probs over vocab at masked positions
        probs = torch.softmax(logits[mask], dim=-1)             # [N_mask, V]
        ent = float((-(probs * (probs.clamp_min(1e-12).log())).sum(dim=-1).mean()).item())

        solution_entropy_pairs[completion] = ent

    sorted_solution_entropy_pairs = dict(sorted(solution_entropy_pairs.items(), key=lambda x:x[1], reverse=True))

    return list(sorted_solution_entropy_pairs.items())[0]
    


###############################################################################################################################################################
############################################################################# Main ############################################################################
###############################################################################################################################################################
def main():
    """
    Qwen/Qwen2.5-0.5B-Instruct
    Qwen/Qwen2.5-1.5B-Instruct
    Qwen/Qwen2.5-3B-Instruct
    meta-llama/Llama-3.2-1B-Instruct
    meta-llama/Llama-3.2-3B-Instruct
    meta-llama/Meta-Llama-3-8B-Instruct
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--SEED", type=int, default=1234)
    parser.add_argument("--Dataset_repo", type=str, default="HuggingFaceH4/MATH-500")
    parser.add_argument("--Data_output_dir", type=str, default="./MATH500/Data/llama1_")
    parser.add_argument("--Model_Name", type=str, default="meta-llama/Llama-3.2-1B-Instruct", help="Pretrained Model Repository Name")
    parser.add_argument("--n_completions", type=int, default=32)
    parser.add_argument("--max_gen_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--vllm_TP_size", type=int, default=1)
    parser.add_argument("--splitting_metric", type=str, default="Majority_Voting", choices=["Majority_Voting", "Entropy"])
    parser.add_argument("--splitting_threshold", type=float, default=0.2, help="SFT is applied for score > splitting_threshold and RL for rest")
    parser.add_argument("--Mode", default="Generation", choices=["Generation", "Splitting"])
    args = parser.parse_args()

    if args.Mode == "Generation":
        ##### Dataset Declaration
        ds = load_data(args.Dataset_repo)
        
        ##### Model Declaration
        tokenizer = AutoTokenizer.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True)
        if args.splitting_metric == "Entropy":
            hf_model = AutoModelForCausalLM.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True)
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        llm = LLM(model=args.Model_Name, trust_remote_code=True, tensor_parallel_size=args.vllm_TP_size, enable_prefix_caching=True, max_model_len=2*1024, dtype="float16")
        sampling = SamplingParams(
            n=args.n_completions,
            temperature = args.temperature,
            top_p = args.top_p,
            max_tokens = args.max_gen_tokens,
            seed = args.SEED,
        )

        ##### Looping over the data 
        table = []
        idx = 0
        for data in tqdm(ds):
            prompt = build_chat_prompt(tokenizer, data['problem'])
            outputs = llm.generate([prompt], sampling, use_tqdm=False)
            solutions = [response.text for response in outputs[0].outputs]
            
            ##### [(solution_0, final_answer_0),...,(solution_N, final_answer_N)]
            solution_answer_pairs = [(response.text, extract_final_answer(response.text)) for response in outputs[0].outputs]

            ##### returns the completion(solution) with highest frequency and its corresponding final answer(ans) also the frequence of each of distinct completions(final_answers_freqs)
            if args.splitting_metric == "Majority_Voting":
                ans, solution, final_answers_freqs = majority_vote_selection(solution_answer_pairs)
                table.append({"ID": idx,
                              "problem": data['problem'],
                              "solution": solution,
                              "psudo_label": str(normalize_number(ans)),
                              "label": str(data["answer"]),
                              "score": str(final_answers_freqs[0][1]/args.n_completions)})
                idx += 1


            if args.splitting_metric == "Entropy":
                solution, ent_score = Entropy_based_selection(hf_model=hf_model, tokenizer=tokenizer, question=data['question'], completions=solutions)
                ans = extract_final_answer(solution)

                table.append({"ID": idx,
                                "problem": data['problem'],
                                "solution": solution,
                                "psudo_label": str(normalize_number(ans)),
                                "label": str(data["answer"]),
                                "score": str(ent_score)})
                idx += 1

        with open(args.Data_output_dir + args.splitting_metric + "_data_" + str(args.temperature) + "_" + str(args.n_completions) + "_" + str(args.max_gen_tokens) + ".json", mode='w') as file:
            json.dump(table, file, indent=4)




    elif args.Mode == "Splitting":
        dataset = pd.read_json(args.Data_output_dir + args.splitting_metric + "_data_" + str(args.temperature) + "_" + str(args.n_completions) + "_" + str(args.max_gen_tokens) + ".json")
        dataset = Dataset.from_pandas(dataset)
        
        sft_table = []
        rl_table = []
        sft_idx = 0
        rl_idx = 0
        for ds in dataset:
            if float(ds['score']) > args.splitting_threshold:
                sft_table.append({"ID": sft_idx,
                                  "problem": ds['problem'],
                                  "solution": ds['solution'],
                                  "psudo_label": str(normalize_number(ds['psudo_label'])),
                                  "label": str(normalize_number(ds['label'])),
                                  "score": str(ds['score'])})
                sft_idx += 1
            else:
                rl_table.append({"ID": rl_idx,
                                 "problem": ds['problem'],
                                 "solution": ds['solution'],
                                 "psudo_label": str(normalize_number(ds['psudo_label'])),
                                 "label": str(normalize_number(ds['label'])),
                                 "score": str(ds['score'])})
                rl_idx += 1
        
        folder_name_sft = args.Data_output_dir[:-len(args.Data_output_dir.split('/')[-1])-1] + "/" + args.splitting_metric+"_sft_data.json"
        folder_name_rl = args.Data_output_dir[:-len(args.Data_output_dir.split('/')[-1])-1] + "/" + args.splitting_metric+"_rl_data.json"
        with open(folder_name_sft, mode="w") as file:
            json.dump(sft_table, file, indent=4)
        with open(folder_name_rl, mode="w") as file:
            json.dump(rl_table, file, indent=4)
        
        


if __name__ == "__main__":
    main()