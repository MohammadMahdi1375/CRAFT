
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "6465"

import os, json, re, argparse, math, random
from typing import List, Dict, Any, Optional
import torch
import pandas as pd
from transformers import TrainerCallback
from peft import LoraConfig, PeftModel, get_peft_model
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import GenerationConfig
from trl import GRPOConfig, GRPOTrainer
import torch.nn.functional as F


SYSTEM_PROMPT = "You are a careful math problem solver. You are given a question and you need to reason step by step, and put your final answer within \\boxed{}"
BOXED_RE = re.compile(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}')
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
    return matches[-1].strip() if matches else None


def load_data(adr):
    dataset = pd.read_json(adr)
    return Dataset.from_pandas(dataset)


def canon_answer(s: Optional[str]) -> Optional[str]:
    """Light canonicalization (whitespace, degrees). Keep as string to allow exact matches."""
    if s is None:
        return None
    s = s.strip()
    # collapse spaces
    s = re.sub(r"\s+", " ", s)
    # remove LaTeX degree marks or ° to compare numeric-degree answers as plain numbers
    x = s

    # _DEG_PATTERNS = [r"\^\s*\\circ", r"°"]
    # for pat in _DEG_PATTERNS:
    #     x = re.sub(pat, "", x)
    # If now numeric-like, compress to canonical numeric string
    try:
        val = float(x.replace(",", ""))
        # keep as integer-like if possible
        if math.isfinite(val) and abs(val - round(val)) < 1e-12:
            return str(int(round(val)))
        return f"{val:.12g}"
    except Exception:
        # not numeric; return normalized string
        return s



def build_prompt(tokenizer, problem: str):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)



def make_ttrl_reward_fn(train_k: int,
                        select_strategy: str = "first_k",
                        rng: Optional[random.Random] = None,
                        alpha_mv = 1, # weight for Majority Voting
                        beta_ig: float = 1,    # weight for Population Information Gain
                        center_ig: bool = False,  # center within winners
                        zscore_ig: bool = False, # stronger normalization within winners
                        clamp_ig: Optional[float] = None,  # e.g., 2.0 to clip outliers
                        ig_mode: str = "mean",   # "last" | "mean" | "last_k" | "exp_decay"
                        ig_last_k: int = 8,
                        ig_decay: float = 0.9,
                        gamma_ent: float = 0,        # weight for entropy on winners
                        ent_mode: str = "mean",        # "last" | "mean" | "last_k" | "exp_decay"
                        ent_last_k: int = 8,
                        ent_decay: float = 0.9,
                        ent_center: bool = False,      # normalization within winners
                        ent_zscore: bool = False,
                        clamp_ent: Optional[float] = None,
                        ent_gate_eta: float = 2.0,     # gate sharpness for consensus-based sign
                        ):
    """
    Returns a reward function closure compatible with TRL's GRPOTrainer.

    Steps per group:
      1) Extract answers, majority vote -> binary rewards (1/0) for all R rollouts.
      2) Compute group mean r_bar.
      3) Choose K indices (first_k or random_k).
      4) For the remaining (R-K) indices, set reward = r_bar so A_i=0,
         effectively removing their gradient contribution.

    Args:
      train_k: int, number of rollouts to keep for update (e.g., 32)
      select_strategy: "first_k" or "random_k"
      rng: optional Random instance for deterministic sampling if "random_k"
    """
    if rng is None:
        rng = random.Random(1234)

    ######################### Entropy #########################
    def _rollout_entropy_from_logits(
        logits: torch.Tensor,               # [R,T,V]
        lengths: Optional[torch.Tensor],    # [R]
        mode: str = "mean",
        k: int = 8,
        decay: float = 0.9,
    ) -> torch.Tensor:
        """
        Returns H_i for each rollout i using per-step token entropy:
          H_t = -sum_v pi_t(v) * log pi_t(v),  pi_t = softmax(logits_t)
        Then reduces over time according to `mode`. Output: [R] in nats.
        """
        R, T, V = logits.shape
        device = logits.device
        if lengths is None:
            lengths = torch.full((R,), T, device=device, dtype=torch.long)
        else:
            lengths = lengths.to(device).clamp_(min=1, max=T)

        log_pi = F.log_softmax(logits, dim=-1)      # [R,T,V]
        pi = log_pi.exp()                            # [R,T,V]
        H_t = -(pi * log_pi).sum(dim=-1)            # [R,T]

        arange_t = torch.arange(T, device=device).unsqueeze(0)  # [1,T]
        valid_mask = arange_t < lengths.unsqueeze(1)            # [R,T]
        H_t = H_t.masked_fill(~valid_mask, 0.0)

        if mode == "last":
            last_idx = lengths - 1
            Hi = H_t.gather(1, last_idx.unsqueeze(1)).squeeze(1)  # [R]
        elif mode == "mean":
            denom = lengths.clamp_min(1).to(H_t.dtype)
            Hi = H_t.sum(dim=1) / denom
        elif mode == "last_k":
            k = max(1, min(k, T))
            Hi = torch.empty(R, device=device, dtype=H_t.dtype)
            for i in range(R):
                L = int(lengths[i].item()); s = max(0, L - k)
                Hi[i] = H_t[i, s:L].mean() if L > 0 else torch.tensor(0.0, device=device)
        elif mode == "exp_decay":
            weights = decay ** (torch.arange(T, device=device).flip(0))
            weights = weights.flip(0)
            w = weights.unsqueeze(0).expand(R, -1) * valid_mask.to(weights.dtype)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            Hi = (H_t * w).sum(dim=1)
        else:
            raise ValueError(f"Unknown ent mode: {mode}")
        return Hi  # [R]
    
    ######################### Information Gain #########################
    def _population_ig_last_token(logits: torch.Tensor,              # [R, T, V] completions-only logits (same T for the group)
                                  lengths: Optional[torch.Tensor],
                                  mode: str = "last",
                                  k: int = 8,
                                  decay: float = 0.9
                                  ) -> torch.Tensor:
        """
        Returns E_i for each rollout i: Cross-Rollout KL (Population Information Gain).
        - Compute per-step KL(pi_i^t || pbar^t) where pi_i^t = softmax(logits[i,t]),
        pbar^t = mean_i pi_i^t.
        - Then reduce over t according to 'mode'.

        Output: [R] tensor in nats.
        """
        R, T, V = logits.shape
        device = logits.device

        if lengths is None:
            lengths = torch.full((R,), T, device=device, dtype=torch.long)
        else:
            lengths = lengths.to(device).clamp_(min=1, max=T)

        # per-step distributions
        log_pi = F.log_softmax(logits, dim=-1)    # [R,T,V]
        pi = log_pi.exp()                         # [R,T,V]

        # population mean over the CURRENT subset (winners): log p̄^t
        log_pbar = torch.logsumexp(log_pi, dim=0) - math.log(R)  # [T,V]

        # KL per rollout per step: KL(pi_i^t || p̄^t) = sum_v pi * (log_pi - log_pbar)
        kl_t = (pi * (log_pi - log_pbar)).sum(dim=-1)  # [R,T]

        # mask padding beyond each rollout's effective length
        arange_t = torch.arange(T, device=device).unsqueeze(0)   # [1,T]
        valid_mask = arange_t < lengths.unsqueeze(1)             # [R,T]
        kl_t = kl_t.masked_fill(~valid_mask, 0.0)

        if mode == "last":
            last_idx = lengths - 1
            Ei = kl_t.gather(1, last_idx.unsqueeze(1)).squeeze(1)  # [R]
        elif mode == "mean":
            denom = lengths.clamp_min(1).to(kl_t.dtype)
            Ei = kl_t.sum(dim=1) / denom
        elif mode == "last_k":
            k = max(1, min(k, T))
            Ei = torch.empty(R, device=device, dtype=kl_t.dtype)
            for i in range(R):
                L = int(lengths[i].item())
                s = max(0, L - k)
                Ei[i] = kl_t[i, s:L].mean() if L > 0 else torch.tensor(0.0, device=device)
        elif mode == "exp_decay":
            weights = ig_decay ** (torch.arange(T, device=device).flip(0))
            weights = weights.flip(0)  # recent steps heavier if decay<1
            w = weights.unsqueeze(0).expand(R, -1) * valid_mask.to(weights.dtype)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            Ei = (kl_t * w).sum(dim=1)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return Ei  # [R]


    
    def reward_fn(completions: List[List[Dict[str, str]]], **kwargs) -> List[float]:
        # 1) Extract generated texts (unchanged)
        texts: List[str] = []
        for c in completions:
            if isinstance(c, list) and len(c) > 0 and isinstance(c[0], dict) and "content" in c[0]:
                texts.append(c[0]["content"])
            elif isinstance(c, dict) and "content" in c:
                texts.append(c["content"])
            elif isinstance(c, str):
                texts.append(c)
            else:
                texts.append("")

        # 2) Majority-vote reward (your original logic)
        answers = [canon_answer(extract_final_answer(t)) for t in texts]
        counts: Dict[str, int] = {}
        first_idx: Dict[str, int] = {}
        for i, a in enumerate(answers):
            if a is None:
                continue
            if a not in counts:
                counts[a] = 0
                first_idx[a] = i
            counts[a] += 1

        rewards = [0.0] * len(answers)
        if counts:
            max_cnt = max(counts.values())
            winners = [k for k, v in counts.items() if v == max_cnt]
            winners.sort(key=lambda k: first_idx[k])  # earliest tie-break
            majority = winners[0]
            for i, a in enumerate(answers):
                if a == majority:
                    rewards[i] = alpha_mv * 1.0

        # 3) Cross-Rollout KL term on final token (if logits provided)
        logits = trainer.logits_Moh_7596  # expect [R,T,V]
        lengths = trainer.completion_mask_Moh_7596
        if isinstance(logits, torch.Tensor):
            R = logits.size(0)
            device = logits.device
            rewards_t = torch.tensor(rewards, device=device, dtype=logits.dtype)  # [R]
            winners_mask = rewards_t > 0.5
            winners_idx = torch.nonzero(winners_mask, as_tuple=True)[0]               # [W]

            if winners_idx.numel() >= 2:
                # Slice logits/lengths to **winners only**
                logits_win = logits[winners_idx]                       # [W,T,V]
                lengths_win = None
                if lengths is not None:
                    lengths_win = (lengths[winners_idx]
                                   if isinstance(lengths, torch.Tensor)
                                   else torch.as_tensor(lengths, device=device)[winners_idx])

                # Compute IG among winners (population = winners subset)
                E_w = _population_ig_last_token(
                    logits=logits_win,
                    lengths=lengths_win,
                    mode=ig_mode,
                    k=ig_last_k,
                    decay=ig_decay,
                )  # [W]

                # Normalize within winners only
                if zscore_ig:
                    mu, sigma = E_w.mean(), E_w.std(unbiased=False)
                    E_w = (E_w - mu) / (sigma + 1e-8)
                elif center_ig:
                    E_w = E_w - E_w.mean()
                else:
                    E_w = E_w

                if clamp_ig is not None:
                    E_w = torch.clamp(E_w, min=-clamp_ig, max=clamp_ig)

                # Add ONLY to winners
                rewards_t[winners_idx] = rewards_t[winners_idx] + beta_ig * E_w

            elif winners_idx.numel() == 1:
                # Single winner: KL to population-of-one is zero; no IG bonus (by design)
                pass

            


        # --- 4) Entropy-on-winners (adaptive gate by consensus) ---
            if winners_idx.numel() >= 2 and gamma_ent != 0.0:
                # consensus strength rho = max_cnt / R (computed above)
                rho = (max_cnt / max(1, len(rewards))) if counts else 0.0
                gate = (1.0 - rho) ** ent_gate_eta - (rho ** ent_gate_eta)  # >0 explore, <0 be confident

                # compute winner-only entropies
                H_w = _rollout_entropy_from_logits(
                    logits=logits_win,
                    lengths=lengths_win,
                    mode=ent_mode,
                    k=ent_last_k,
                    decay=ent_decay,
                )  # [W]

                # normalize/clamp within winners (optional)
                if ent_zscore:
                    mu, sigma = H_w.mean(), H_w.std(unbiased=False)
                    H_w = (H_w - mu) / (sigma + 1e-8)
                elif ent_center:
                    H_w = H_w - H_w.mean()

                if clamp_ent is not None:
                    H_w = torch.clamp(H_w, min=-clamp_ent, max=clamp_ent)

                # add ONLY to winners, with adaptive sign & magnitude
                rewards_t[winners_idx] = rewards_t[winners_idx] + gamma_ent * float(gate) * H_w
        # 4) Baseline r_bar and Keep-K masking (unchanged)

            rewards = [float(x) for x in rewards_t.tolist()]
        r_bar = sum(rewards) / max(len(rewards), 1)
        R = len(rewards)
        if train_k < R:
            if select_strategy == "random_k":
                keep = rng.sample(range(R), train_k)
            else:
                keep = list(range(train_k))
            keep_set = set(keep)
            for i in range(R):
                if i not in keep_set:
                    rewards[i] = r_bar

        return rewards

    return reward_fn









class RewardLogger(TrainerCallback):
    def __init__(self, out_path):
        self.out_path = out_path
        self.rank = int(os.getenv("RANK", "0"))  # log only on rank 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.rank != 0 or not logs:
            return
        rec = {
            "step": state.global_step,
            "epoch": logs.get("epoch"),
            "reward": logs.get("reward"),
            "reward_std": logs.get("reward_std"),
            "reward_fn_mean": logs.get("rewards/reward_fn/mean"),
            "reward_fn_std": logs.get("rewards/reward_fn/std"),
            "kl": logs.get("kl"),
            "entropy": logs.get("entropy"),
            "loss": logs.get("loss"),
        }
        with open(self.out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")



class NanGuard(TrainerCallback):
    def on_substep_end(self, args, state, control, **kwargs):
        # Called very frequently; use sparingly or switch to on_step_end.
        tr = kwargs.get("trainer")
        m = tr.model
        try:
            for name, p in m.named_parameters():
                if p.is_cuda and torch.isnan(p).any():
                    print(f"[NaNGuard] NaNs in param {name}")
                    raise RuntimeError("NaNs in parameters")
            # If trainer keeps the last logits, check them here:
            # if hasattr(tr, "last_logits"):
            #     L = tr.last_logits
            #     assert L.is_cuda
            #     if not torch.isfinite(L).all(): raise RuntimeError("non-finite logits")
        except Exception as e:
            raise


def main():
    """
    Qwen/Qwen2.5-0.5B-Instruct  0.06,0.07, 0.09 -  0.1
    meta-llama/Llama-3.2-1B-Instruct
    Qwen/Qwen2.5-1.5B-Instruct
    Qwen/Qwen3-1.7B-Base
    meta-llama/Llama-3.2-3B-Instruct
    Qwen/Qwen3-4B-Base
    Qwen/Qwen2.5-7B-Instruct
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--SEED", type=int, default=1234)
    parser.add_argument("--Dataset", type=str, default="./MATH500/Data/Majority_Voting_rl_data.json")
    parser.add_argument("--Data_output_dir", type=str, default="./MATH500/Data/")
    parser.add_argument("--Model_Name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--Lora_Adaptor", type=str, default="./MATH500/saved_models/qwen05_sft_10_1024_1e-5")
    parser.add_argument("--OUTPUT_DIR", type=str, default="./MATH500/saved_models/qwen05_grpo_20_1024_1e-6_3264")
    parser.add_argument("--MERGED_DIR", type=str, default="./MATH500/saved_models/qwen05_grpo_merged_20_1024_1e-6_3264")

    parser.add_argument("--rollout_size", type=int, default=8, help="Number of completions per prompt for voting (R).")
    parser.add_argument("--train_k", type=int, default=8, help="How many of R to actually train on by non-zero advantage (K).")
    parser.add_argument("--select_strategy", choices=["first_k","random_k"], default="first_k")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--EPOCHs", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--loss_type", default="dr_grpo", choices=["grpo", "dapo", "dr_grpo"])
    parser.add_argument("--scale_rewards", default="batch", choices=["group", "batch", "none"])
    parser.add_argument("--beta_kl", type=float, default=0.05, help="KL coeff vs. reference policy.")
    parser.add_argument("--Do_Sample", type=bool, default=True)
    parser.add_argument("--LOG_STEPS", type=int, default=1)
    parser.add_argument("--Max_Prompt_Tokens", type=int, default=1024)
    parser.add_argument("--Max_Completion_Tokens", type=int, default=1024)

    parser.add_argument("--Tuning_Mode", type=str, default="Adaptor", choices=["Lora", "Adaptor", "Model_Weights"])
    parser.add_argument("--train_from_ratio", type=float, default=0.5)
    parser.add_argument("--Lora_r", type=int, default=32)
    parser.add_argument("--Lora_alpha", type=int, default=64)
    parser.add_argument("--Lora_dropout", type=float, default=0.05)

    global args
    args = parser.parse_args()
    rng = random.Random(args.SEED)

    if os.path.exists(args.Data_output_dir + "rewards_steps_3264.json"):
        os.remove(args.Data_output_dir + "rewards_steps_3264.json")

    ##### Loading the model, Tokenizer and Lora                                 
    model = AutoModelForCausalLM.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True)
    # model = AutoModelForCausalLM.from_pretrained(args.Model_Name, trust_remote_code=True)
    
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True, use_fast=True)
    # tokenizer = AutoTokenizer.from_pretrained(args.Model_Name, trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.gradient_checkpointing_enable()
    model.config.use_cache = False  # must be False during training
    if args.Tuning_Mode == "Adaptor":
        model = PeftModel.from_pretrained(model, args.Lora_Adaptor)
        for n, p in model.named_parameters():
            p.requires_grad = ("lora_" in n)

    elif args.Tuning_Mode == "Lora":
        peft_config = LoraConfig(
            r=args.Lora_r,
            lora_alpha=args.Lora_alpha,
            lora_dropout=args.Lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj","k_proj","v_proj","o_proj",
                "up_proj","down_proj","gate_proj",
            ],)
        model = get_peft_model(model, peft_config)

    elif args.Tuning_Mode == "Model_Weights":
        train_from = int(args.train_from_ratio * len(model.model.layers))
        for name, param in model.named_parameters():
            if ".layers." in name:                     # transformer blocks
                layer_num = int(name.split(".layers.")[1].split(".")[0])
                param.requires_grad = (layer_num >= train_from)

            elif any(k in name for k in ["norm", "lm_head"]):  # keep norms & head trainable (optional)
                param.requires_grad = True
            
            else:
                param.requires_grad = False
            
    print(sum(p.numel() for p in model.parameters() if p.requires_grad))


    model.generation_config = GenerationConfig(
        do_sample=args.Do_Sample,     # GRPO benefits from sampling
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    ##### Loading the dataset
    dataset = load_data(args.Dataset)

    rows = []
    for ex in dataset:
        problem = str(ex["problem"]).strip()
        answer  = str(ex.get("solution", "")).strip()
        rows.append({
            "prompt": build_prompt(tokenizer, problem),
            # "answer": answer,
        })

    dataset = Dataset.from_list(rows)
    





















    class MemoryScrubber(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # aggressively drop big attrs that tend to accumulate
            trainer = kwargs.get("trainer", None)
            if trainer is not None:
                # These names may or may not exist depending on TRL version;
                # we just try/except them.
                for attr in [
                    "_last_completions",
                    "_last_logit_stats",
                    "_generation_batch",
                    "_grpo_cached_inputs",
                    "_cached_completions",
                    "last_logits",
                ]:
                    if hasattr(trainer, attr):
                        setattr(trainer, attr, None)

            # explicit CUDA cleanup
            torch.cuda.synchronize()
            torch.cuda.empty_cache()







    
    model.train()
    grpo_cfg = GRPOConfig(
        use_vllm=True,
        vllm_mode="colocate",
        vllm_tensor_parallel_size=1,
        vllm_gpu_memory_utilization=0.17,
        # vllm_mode="server",
        # vllm_server_base_url="http://127.0.0.1:8010/v1",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        num_train_epochs=args.EPOCHs,
        logging_steps=args.LOG_STEPS,
        fp16=True,
        remove_unused_columns=False,  # keep "answer" available in the batch
        # max_new_tokens=args.max_new_tokens,
        max_prompt_length=args.Max_Prompt_Tokens,
        max_completion_length=args.Max_Completion_Tokens,
        num_generations=args.rollout_size,  # valid here (not in GRPOConfig) on 0.21.x
        beta=args.beta_kl,
        repetition_penalty=1.0,
        loss_type=args.loss_type,
        scale_rewards=args.scale_rewards,


        # use_vllm=True,
        # vllm_mode="server",
        # vllm_server_base_url="http://127.0.0.1:8000",
        # Optional: steer vLLM sampling here (overrides defaults)
        # temperature=0.7,
        # top_p=0.95,
        ddp_timeout=3600,                  # force a raise instead of infinite wait
        dataloader_num_workers=0,          # kill dataloader deadlocks first
        dataloader_pin_memory=False,
    )

    reward_fn = make_ttrl_reward_fn(
        train_k=args.train_k,
        select_strategy=args.select_strategy,
        rng=rng
    )

    global trainer
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        args=grpo_cfg,
        train_dataset=dataset,
        reward_funcs=reward_fn,
        # peft_config=lora,
    )

    reward_log_path = os.path.join(args.Data_output_dir, "rewards_steps_3264.json")
    trainer.add_callback(RewardLogger(reward_log_path))
    trainer.add_callback(NanGuard())
    trainer.add_callback(MemoryScrubber())

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in trainer.model.parameters())
    print(f"[sanity] Trainable params (LoRA): {trainable:,} / {total:,}")
    trainer.train()

    if args.Tuning_Mode == "Adaptor" or args.Tuning_Mode == "Lora":
        print("[info] Merging LoRA and saving merged model ...")
        merged = trainer.model.merge_and_unload()  # PEFT->base weights
        merged.save_pretrained(args.MERGED_DIR)
        tokenizer.save_pretrained(args.MERGED_DIR)

    print(f"Adapter (for LoRA serving): {args.MERGED_DIR}")
    trainer.save_model(args.OUTPUT_DIR)
    tokenizer.save_pretrained(args.OUTPUT_DIR)
    print(f"Finetuned model: {args.OUTPUT_DIR}")


    # Small sanity print
    print("\n=== Config ===")
    pairs = [
        ("Model_Name", args.Model_Name),
        ("Lora_Adaptor", args.Lora_Adaptor),
        ("MERGED_DIR", args.MERGED_DIR),
        ("rollout_size", args.rollout_size),
        ("batch_size", args.batch_size),
        ("gradient_accumulation", args.gradient_accumulation),
        ("learning_rate", args.learning_rate),
        ("EPOCHs", args.EPOCHs),
        ("Max_Completion_Tokens", args.Max_Completion_Tokens),
        ("temperature", args.temperature),
        ("top_p", args.top_p),
        ("loss_type", args.loss_type),
        ("beta_kl", args.beta_kl),
        ("Tuning_Mode", args.Tuning_Mode),
    ]
    w = max(len(k) for k, _ in pairs)
    for k, v in pairs:
        print(f"{k:<{w}} = {v}")

if __name__ == "__main__":
    main()