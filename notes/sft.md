# SFT (Supervised Fine Tuning)
## Problem it solves
We have heard of a term pre-training, it is basically a trained chat model that act as a well trained parrot trained on facts, grammer, math and code. It learned which next token i slikely and it continues to write the text based on the pattern it saw, similar to a trained parrot. Therefore the base model keeps writing our request and does not carry the ability to answer. Thus Post Training comes as a solution which takes the ability that pre-training built and directs it into something that people can use. 

Example of Model with Pre-training 
(Eg: <user>What is the capital of France? </user> <assistant> What is the capital of Germany? What is the capital of India? What is the capital of China? What is the capital of Singapore? ....... </assistant>

## The objective / loss
The objective here is to device an assiStant that: 1. Follows intrustions, 2. Give answers that people prefer, 3. Gets math and code right, 4. Thinks before a hard answer and 5. Uses tools.
Supervised Fine tuning: |||||||||||||||||||||||||| ///// 
(| -> Pre Training, / -> Fine Tuning). Thus A bit more training on a much smaller set of examples.

Let us consider a chat template, (How a chat model works)
<system>You are a helpful assistant. -> This is basically a system prompt : the rules
<user> Create a sentence three word with all starting from letter A. <assistant> Apples are amazing <end>  -> Turn-1
<user> Make it short. <assistant> Apples amazing <end>  -> Turn-2

The reason why model keeps writing our request in base model and not answer is because  :It never leanred what <assistant> tag means, so it feelback on the web's pattern. Thus SFT teaches it the template that after <assistant> tag comes can answer and after that <end> token. Therefore the model learns to STOP.

In Post Training, every method must answer two questions - 1. Who writes the reply? 2. Who judges it?
In SFT : 1. A Person 2. Nobody, Its the answer to copy.

## How it works, step by step
It uses "Next Token Prediction" (Similar to Pre-Training)
Example: <user> Create a sentence three word with all starting from letter A. <assistant> Apples are amazing . <end> 
STep 1) The base model gives a probability to each token. 
      Apple : 0.05 , are : 0.9 , amazing : 0.1 , ". " : 0.6 , <end> : 0.2
      Here apple is 0.05 because right after assistant tag, it doesn't expect an answer. But once apples is there "are" is           easy : 0.9 . Also, <end> has 0.2 because base model doesn't expect to stop. thus unlikely.

Step 2) Now to train the model, we need a number to evaluate loss and reduce it. Thus each probability becomes the cost.
      Cost : -log p (Less likely the toke, bigger the cost)
      therefore, apples cost = - log (0.05) = 3.0
      Similarly, calculate the cost for all 5 tokens . are = - log (0.9), amazing = -log (0.1), "." = -log (0.6) , <end> = -log (0.2)

Step 3) Calculate average cost of token 
      Average cost = (3.0 + 0.1 + 2.3 + 0.5 + 1.6)/5 = 1.5  
      Here we only grade the reply and token included because we want the model to learn to answer not to write like ours.
Step 5) Some papers, write this loss as 
      L (sft) = -1/T Σ (T , t=1) log p (yt | x,y<t)
      Here L (sft) = loss, 
      -1/T Σ (T , t=1) = Average time
      log p = token's fine/loss
      p is probab of yt
      x = Given (x) request
      y<t = Reply so far
STep 6) Now Till Loss = 1.5, Training changes the weights to push loss down using Backpropogation. 
      It pushes every reply token up but not equally, Lower the probability -> Bigger the Push
      After this step, Low bars rise more and high bars barely move. 
      Loss = 0.8 
Step 7) After SFT. Model Writes as 
      <user> Can you help me write an email for leave to my boss.
      <assistant> Subject : request for leave 
                  Dear (Boss Name),
                  I hope this email finds you well............

## Key knobs
Example of Model with Pre-training 
(Eg: <user>What is the capital of France? </user> <assistant> What is the capital of Germany? What is the capital of India? What is the capital of China? What is the capital of Singapore? ....... </assistant>

Model After SFT 
<user> Can you help me write an email for leave to my boss.
      <assistant> Subject : request for leave 
                  Dear (Boss Name),
                  I hope this email finds you well............

## When to use it vs the others
BASE MODEL + SFT 

Concept Reference : https://youtu.be/5l3l9aEwHlo?si=bM9YQ8TOPjEgPzIa [00:01:35 - 00:09:52] HH:MM:SEC

