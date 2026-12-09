# DPO (Direct Preference Optimization)

## Problem it solves
RLHF i.e. reinforcement Learning with human feedback is considerably more complex than supervised learning. It trains multiple language models and it samples from the chatbot inside the training loop at a significant Computational Cost. 
RLHF required 4 model in memory : 1. Pie Chatbot trained 2.Pie ref SFT Model Frozen 3. r Reward Model Frozen 4. V Value Function trained.
In Meta, Llama 3 paper, the team tried PPO i.e Proximal Polciy Optimisation and found that DPO required very less compute and performed even better.

## The objective / loss
L(theta) = -1/N Σ pairs log * sigma (m) 
with margin m = Beta log Pie(theta)(Yw)/Pie(ref)(Yw) - Beta log Pie(theta)(Yl)/Pie(ref)(Yl)

## How it works, step by step
Step 1. Let us consider Bradley Terry Loss : 


## Key knobs
<!-- e.g. beta for DPO, group size and KL coefficient for GRPO -->

## When to use it vs the others
<!-- 1–2 lines comparing to SFT / PPO / GRPO -->

## One gotcha
<!-- one thing that surprised you or is easy to get wrong -->

Paper: <link>