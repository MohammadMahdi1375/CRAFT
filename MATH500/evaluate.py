import os, re, json
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # also fix the typo!
# os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1"   # <-- key workaround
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
        if depth == 0:  # matched
            out.append(s[start + len(needle): j - 1])
            i = j
        else:
            # Unbalanced braces; stop or break as you prefer
            break
    matches = out
    return matches[-1].strip() if matches else ""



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


def check_equality(str1, str2):
    if str1 == str2:
        return True
    
    elif normalize_number(str1) == normalize_number(str2):
        return True
    
    elif str1.replace(" ", "") == str2.replace(" ", ""):
        return True
    
    elif re.sub(r"[^\w\s+-]", "", str1) == re.sub(r"[^\w\s+-]", "", str2):
        return True
    
    elif str1.replace("^\\circ", "") == str2.replace("^\\circ", ""):
        return True
    
    elif str1.startswith("\\text{") or str2.startswith("\\text{"):
        if str1.startswith("\\text{") and str1.endswith("}"):
            str1 = str1[len("\\text{"):-1]
        if str2.startswith("\\text{") and str2.endswith("}"):
            str2 = str2[len("\\text{"):-1]
        
        if str1 == str2:
            return True
    
    elif str1.startswith("\\frac{") or str2.startswith("\\frac{"):
        if str1.startswith("\\frac{") and str1.endswith("}"):
            str1 = re.sub(r"[^\w\s+-]", "", str1[len("\\frac{"):-1])
        if str2.startswith("\\frac{") and str2.endswith("}"):
            str2 = re.sub(r"[^\w\s+-]", "", str2[len("\\frac{"):-1])
        
        if str1 == str2:
            return True
    
    elif str1.startswith("\\dfrac{") or str2.startswith("\\dfrac{"):
        if str1.startswith("\\dfrac{") and str1.endswith("}"):
            str1 = str1[len("\\dfrac{"):-1]
        if str2.startswith("\\dfrac{") and str2.endswith("}"):
            str2 = str2[len("\\dfrac{"):-1]
        
        if str1 == str2:
            return True
    
    else:
        return False
  
  
def load_data(adr):
    dataset = load_dataset(adr, split="test")
    return dataset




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



def main():
    """
    Qwen/Qwen3-1.7B-Base
    Qwen/Qwen2.5-1.5B-Instruct
    meta-llama/Llama-3.2-1B-Instruct
    ./ACM/saved_models/qwen_grpo_merged_20_512_1e-5
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--SEED", type=int, default=1234)
    parser.add_argument("--Dataset_repo", type=str, default="HuggingFaceH4/MATH-500")
    parser.add_argument("--is_data_huggingface", type=bool, default=True)
    parser.add_argument("--Model_Name", type=str, default="./MATH500/saved_models/qwen05_grpo_merged_20_1024_1e-6_3264")
    parser.add_argument("--Evaluation_Mode", type=str, default="TTC", choices=["Base", "TTC"])
    parser.add_argument("--TTC_Mode", type=str, default="Majority_Voting", choices=["Majority_Voting", "Entropy"])
    parser.add_argument("--n_completions", type=int, default=32)
    parser.add_argument("--max_gen_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--vllm_TP_size", type=int, default=1)
    args = parser.parse_args()

    ##### Dataset Declaration
    if args.is_data_huggingface:
        ds = load_data(args.Dataset_repo)
    else:
        ds = pd.read_json(args.Dataset_repo)
        ds = Dataset.from_pandas(ds)

    ##### Model Declaration
    if args.TTC_Mode == "Entropy":
        hf_model = AutoModelForCausalLM.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.Model_Name, trust_remote_code=True)

    llm = LLM(model=args.Model_Name, trust_remote_code=True, gpu_memory_utilization=0.7, tensor_parallel_size=args.vllm_TP_size, dtype="float16")
    sampling = SamplingParams(
        n=args.n_completions,
        temperature = args.temperature,
        top_p = args.top_p,
        max_tokens = args.max_gen_tokens,
        seed = args.SEED,
    )

    n_correct = 0
    progress_bar = tqdm(enumerate(ds), desc="Processing")

    for i in tqdm(range(1)):
        for idx, data in progress_bar:
            prompt = build_chat_prompt(tokenizer, data['problem'])
            outputs = llm.generate([prompt], sampling, use_tqdm=False)
            solutions = [response.text for response in outputs[0].outputs]
            
            ##### [(solution_0, final_answer_0),...,(solution_N, final_answer_N)]
            solution_answer_pairs = [(response.text, extract_final_answer(response.text)) for response in outputs[0].outputs]

            if args.Evaluation_Mode == "Base":
                if check_equality(str(normalize_number(data["answer"])), str(normalize_number(solution_answer_pairs[0][1]))):
                    n_correct += 1
                print("\n################################################################################################################################################")
                print(solutions[0])
                print("___________________________")
                print(data["answer"])
                print(solution_answer_pairs[0][1])
                print("################################################################################################################################################")

            if args.Evaluation_Mode == "TTC":
                if args.TTC_Mode == "Majority_Voting":
                    ans, solution, final_answers_freqs = majority_vote_selection(solution_answer_pairs)
                    if check_equality(str(normalize_number(data["answer"])), str(normalize_number(ans))):
                        n_correct += 1
                    print("\n################################################################################################################################################")
                    print(solution)
                    print("___________________________")
                    print(data["answer"])
                    print(ans)
                    print("################################################################################################################################################")
                
                elif args.TTC_Mode == "Entropy":
                    solution, ent_score = Entropy_based_selection(hf_model=hf_model, tokenizer=tokenizer, question=data['question'], completions=solutions)
                    ans = extract_final_answer(solution)
                    if str(normalize_number(data["answer"])) ==  str(normalize_number(ans)):
                        n_correct += 1
                    print("\n################################################################################################################################################")
                    print(solution)
                    print("___________________________")
                    print(data["answer"])
                    print(ans)
                    print("################################################################################################################################################")
            progress_bar.set_postfix(correct_vs_total=f"{n_correct}/{idx+1}", Running_Acc=f"{(n_correct/(idx+1))*100:.2f}")

        print("\n======================================================")
        print(f"Number of correct reponses: {n_correct}/{len(ds)}.")
        print(f"Final Accuracy is: {100*(n_correct / len(ds)):.2f}")
        print("======================================================")

    print("\n=========== Config ===========")
    pairs = [
        ("Model_Name", args.Model_Name),
        ("Dataset_repo", args.Dataset_repo),
        ("Evaluation_Mode", args.Evaluation_Mode),
        ("TTC_Mode", args.TTC_Mode),
        ("n_completions", args.n_completions),
        ("max_gen_tokens", args.max_gen_tokens),
        ("temperature", args.temperature),
    ]
    w = max(len(k) for k, _ in pairs)
    for k, v in pairs:
        print(f"{k:<{w}} = {v}")

if __name__ == "__main__":
    main()
