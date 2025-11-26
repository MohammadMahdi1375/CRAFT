import os, re, json
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"          # also fix the typo!
# os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1"   # <-- key workaround
import torch
import argparse
import traceback
import pandas as pd
from tqdm import tqdm
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams
from datasets import load_dataset, Dataset


###############################################################################################################################################################
################################################################# Extracting The Final Answer #################################################################
###############################################################################################################################################################
SYSTEM_PROMPT = ("You are an expert Python programmer. "
                 "You are given a partial Python program (a function signature and docstring). "
                 "Complete the function so that it satisfies the specification. "
                 "Do not add extra explanations; only output valid Python code that completes the function.")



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




def sanitize_completion(raw: str) -> str:
    """
    Clean model completion so it is valid Python code:

    - Strip leading/trailing whitespace
    - Remove Markdown code fences like ```python ... ```
    - If there is a fenced block, keep ONLY the inner code.
    """
    s = raw.strip()

    # 1) If there's an explicit fenced block, extract inner content
    fence_match = re.search(r"```(?:python)?(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if fence_match:
        s = fence_match.group(1).strip()
    else:
        # 2) Otherwise, just remove any stray fences / language tags
        s = s.replace("```python", "").replace("```py", "")
        s = s.replace("```", "").strip()

    # (Optional) If the model sometimes adds explanations like:
    # "Here is the solution:" on top, try to drop obviously non-code header lines.
    lines = s.splitlines()
    # Heuristic: drop leading lines that don't look like code (no def / import / from / class)
    cleaned_lines = []
    started_code = False
    for line in lines:
        if not started_code:
            if re.match(r"^\s*(def|class|import|from)\b", line):
                started_code = True
                cleaned_lines.append(line)
            else:
                # skip obvious commentary lines at the top
                continue
        else:
            cleaned_lines.append(line)
    if cleaned_lines:
        s = "\n".join(cleaned_lines)

    return s.strip()


def load_data(adr):
    """
    If adr == 'humaneval', load the HumanEval test split from HF.
    Otherwise fall back to the old behavior.
    """
    if adr.lower() in ["humaneval", "openai/openai_humaneval"]:
        dataset = load_dataset("openai/openai_humaneval", split="test")
    else:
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





def run_humaneval_tests(prompt_code: str, completion_code: str, test_code: str, entry_point: str, timeout_sec: float = 5.0):
    """
    Very simple HumanEval checker:
    - prompt_code: the given 'prompt' from HumanEval (function signature + docstring)
    - completion_code: model's completion (typically the body of the function or continuation)
    - test_code: the 'test' field from HumanEval, which contains asserts.

    Returns:
        passed (bool), error_str (str)
    """
    full_program = prompt_code + "\n" + sanitize_completion(completion_code) + "\n\n" + test_code

    # Simple sandbox namespace
    ns = {}
    try:
        exec(full_program, ns)

        # NOTE: no timeout here; if you want a true timeout you need multiprocessing / signal.
        if entry_point not in ns:
            return False, f"Entry point `{entry_point}` not defined in completion."
        if "check" not in ns:
            return False, "No `check` function defined in test code."

        candidate = ns[entry_point]
        check_fn = ns["check"]

        # 4) Run the tests
        check_fn(candidate)

        # All asserts passed
        return True, ""
    
    except AssertionError as e:
        err = "".join(traceback.format_exception_only(type(e), e)).strip()
        return False, f"AssertionError: {err}"

    except Exception as e:
        err = "".join(traceback.format_exception_only(type(e), e)).strip()
        return False, err

def main():
    """
    Qwen/Qwen2.5-1.5B-Instruct
    meta-llama/Llama-3.2-1B-Instruct
    ./ACM/saved_models/qwen_grpo_merged_20_512_1e-5
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--SEED", type=int, default=1234)
    parser.add_argument("--Dataset_repo", type=str, default="openai/openai_humaneval")
    parser.add_argument("--is_data_huggingface", type=bool, default=True)
    parser.add_argument("--Model_Name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--Evaluation_Mode", type=str, default="TTC", choices=["Base", "TTC"])
    parser.add_argument("--TTC_Mode", type=str, default="Majority_Voting", choices=["Majority_Voting", "Entropy"])
    parser.add_argument("--n_completions", type=int, default=1)
    parser.add_argument("--max_gen_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.1)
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
    for idx, data in progress_bar:
        # 1) Build prompt from HumanEval 'prompt'
        prompt = build_chat_prompt(tokenizer, data['prompt'])

        # 2) Generate multiple completions
        outputs = llm.generate([prompt], sampling, use_tqdm=False)
        solutions = [response.text for response in outputs[0].outputs]

        # BASE: pass@1 style (only first completion)
        if args.Evaluation_Mode == "Base":
            passed, err = run_humaneval_tests(
                prompt_code=data["prompt"],
                completion_code=solutions[0],
                test_code=data["test"],
                entry_point=data["entry_point"],
            )
            if passed:
                n_correct += 1
            print("\n################################################################################################################################################")
            print("TASK:", data["task_id"])
            print("----- Sample -----")
            print(data["prompt"] + "\n" + sanitize_completion(solutions[0]) + "\n" + data['test'])
            print("----- ANY-PASS -----")
            print("PASSED" if task_passed else "FAILED (no completion passed tests)")
            print("################################################################################################################################################")
            
        # TTC: use all completions, but correctness is still via tests
        if args.Evaluation_Mode == "TTC":
            if args.TTC_Mode == "Majority_Voting":
                # For HumanEval, 'majority voting' is less meaningful; we usually care if ANY completion passes.
                # Here, we treat the task as correct if at least one completion passes all tests.
                task_passed = False
                for sol in solutions:
                    passed, err = run_humaneval_tests(
                        prompt_code=data["prompt"],
                        completion_code=sol,
                        test_code=data["test"],
                        entry_point=data["entry_point"],
                    )
                    if passed:
                        task_passed = True
                        break

                if task_passed:
                    n_correct += 1

                print("\n################################################################################################################################################")
                print("TASK:", data["task_id"])
                print("----- Sample -----")
                print(data["prompt"] + "\n" + sanitize_completion(solutions[0]) + "\n" + data['test'])
                print("----- ANY-PASS -----")
                print("PASSED" if task_passed else "FAILED (no completion passed tests)")
                print("################################################################################################################################################")

            elif args.TTC_Mode == "Entropy":
                # You *can* still use entropy to select one completion, then run tests on that one.
                solution, ent_score = Entropy_based_selection(
                    hf_model=hf_model,
                    tokenizer=tokenizer,
                    question=data['prompt'],   # 'prompt' instead of 'question'
                    completions=solutions
                )
                passed, err = run_humaneval_tests(
                    prompt_code=data["prompt"],
                    completion_code=solution,
                    test_code=data["test"],
                )
                if passed:
                    n_correct += 1

                print("\n################################################################################################################################################")
                print("TASK:", data["task_id"])
                print("----- PROMPT -----")
                print(data["prompt"])
                print("----- ENTROPY-CHOSEN COMPLETION (H={:.4f}) -----".format(ent_score))
                print(solution)
                print("----- RESULT -----")
                print("PASSED" if passed else f"FAILED ({err})")
                print("################################################################################################################################################")

        progress_bar.set_postfix(
            correct_vs_total=f"{n_correct}/{idx+1}",
            Running_Acc=f"{(n_correct/(idx+1))*100:.2f}"
        )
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
