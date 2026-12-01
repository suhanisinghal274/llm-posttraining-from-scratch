# KL divergence: forward vs reverse, and why post-training cares

**Definition.** For distributions p, q over the same vocabulary:
KL(p‖q) = Σ_x p(x) · log(p(x) / q(x)) ≥ 0, with equality iff p = q. It is not symmetric.

## Cross-entropy = entropy + KL

H(p, q) = −Σ p log q = −Σ p log p + Σ p log(p/q) = **H(p) + KL(p‖q)**.

When p is the data distribution and q is the model, H(p) is fixed, so minimizing cross-entropy
(the usual next-token loss) is exactly minimizing KL(data‖model). The loss floor is H(p), not 0:
a held-out loss that stops dropping may be hitting the entropy of the data, not a model limit.

## Forward vs reverse

| | Forward KL(p‖q) | Reverse KL(q‖p) |
|---|---|---|
| Expectation under | target p | model q |
| Penalizes | q ≈ 0 where p > 0 | q > 0 where p ≈ 0 |
| Behavior | **mass-covering**: spreads q over all modes of p | **mode-seeking**: q locks onto one mode |
| Needs | samples from p | samples from q + log p |

Forward KL is what you get from maximum likelihood on data. Reverse KL is what you get when the
model generates and is scored by a reference (on-policy).

## Why it matters

- **SFT.** Next-token CE on demonstrations = forward KL(data‖model) on those demos. It says
  nothing about prompts outside the data, so the model can drift elsewhere. Notebook 03b measures
  that drift directly: per-token KL between SFT and base on the SFT model's own outputs. Most
  tokens barely move; a few (format, opening phrasing, stop behavior) carry most of it.
- **RLHF / PPO / GRPO.** The objective is E_{y~π}[r(x,y)] − β·KL(π‖π_ref): a *reverse* KL,
  estimated on the policy's own samples. It keeps the policy close to the SFT model so it can't
  exploit the reward model with off-distribution text. β trades reward against drift. DPO bakes
  the same KL-regularized objective into a closed-form loss on preference pairs.
- **Distillation.** Classic (Hinton) distillation minimizes forward KL(teacher‖student) on fixed
  data → student covers all teacher modes, can produce blurry/averaged outputs. On-policy
  distillation (e.g. GKD, MiniLLM) uses reverse KL on student samples → mode-seeking, sharper
  outputs, less hallucination where the teacher puts little mass. Small students often do better
  with reverse or mixed KL because they can't cover every mode anyway.

## Practical notes

- Per-token KL over the full vocab needs both log-softmaxes in fp32; fp16 logits underflow.
- RL libraries usually use sampled estimators (k1 = log π/π_ref, k3 = r − 1 − log r with
  r = π_ref/π) instead of the full-vocab sum, since they only have the sampled token.
