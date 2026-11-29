# GPT from Scratch: From Neural Networks to Transformers

A hands-on journey into the fundamentals of neural networks, language modeling, and GPT architectures, developed through the **YZ50** program.

This repository documents a nine-week progression from implementing a single neuron to building a GPT-style Transformer language model and experimenting with a Byte Pair Encoding (BPE) tokenizer.

The main objective was to understand how modern language models work by implementing their core components, training models, analyzing their behavior, and experimenting with different architectures.

## Project Overview

The repository follows a progressive learning path:

- **Neural Networks & Backpropagation:** Understanding neurons, computational graphs, gradients, and optimization.
- **Language Modeling:** Building Bigram and neural network-based character language models.
- **Model Architectures:** Exploring MLPs, WaveNet-inspired hierarchical structures, and Transformers.
- **Attention Mechanisms:** Implementing self-attention and multi-head attention.
- **Tokenization:** Building a BPE tokenizer and examining the challenges of tokenizing Turkish text.

## Weekly Progress

| Week | Topic | Main Concepts & Implementations |
|---|---|---|
| 1 | Neural Network Fundamentals | Neurons, weights, biases, forward passes, loss functions, numerical gradients, and gradient descent. |
| 2 | Backpropagation | A custom `Value` class, computational graphs, chain rule, automatic differentiation, and an MLP built from basic components. |
| 3 | Bigram Language Models | Character-level language modeling, probability distributions, sampling, softmax, and negative log-likelihood (NLL). |
| 4 | MLP Language Models | Character embeddings, context windows, train/validation/test splits, initialization, activation analysis, and Batch Normalization. |
| 5 | Manual Backpropagation | Deriving gradients manually and comparing them against PyTorch autograd, including cross-entropy and BatchNorm gradients. |
| 6 | WaveNet Architecture | Custom neural network layers, hierarchical context processing, and WaveNet-inspired character-level language modeling. |
| 7 | Self-Attention | Query, Key, and Value representations, causal masking, positional embeddings, and scaled dot-product attention. |
| 8 | GPT & Transformers | Multi-head attention, feed-forward networks, residual connections, Layer Normalization, and GPT-style language model training. |
| 9 | BPE Tokenization | UTF-8 encoding, byte-level tokenization, merge operations, encoding/decoding, and comparisons with GPT-4's `cl100k_base` tokenizer. |

## Technical Highlights

### 1. Implementing Backpropagation

Built a simplified version of micrograd to understand how gradients propagate through computational graphs.

- Implemented a custom `Value` class.
- Built computational graphs and a backward pass.
- Applied the chain rule to calculate gradients.
- Compared analytical gradients with numerical derivatives and PyTorch autograd.

### 2. Building Language Models

Progressively developed character-level language models:

- Bigram models using frequency counts and neural network weights.
- MLP models using learned character embeddings and context windows.
- WaveNet-inspired models using hierarchical context aggregation.
- GPT-style models using causal self-attention and Transformer blocks.

### 3. Understanding Transformer Architecture

Implemented the key components of a GPT-style architecture using PyTorch:

- Token and positional embeddings
- Query, Key, and Value projections
- Causal self-attention
- Multi-head attention
- Feed-forward networks
- Residual connections
- Layer Normalization

The models were trained on character-level text data, with experiments involving English and Turkish text.

### 4. Building a BPE Tokenizer

Implemented a byte-level Byte Pair Encoding tokenizer from scratch using a Turkish text corpus based on *Nutuk*.

Experiments included:

- Converting Unicode text into UTF-8 bytes.
- Identifying and merging the most frequent adjacent byte pairs.
- Implementing custom `encode()` and `decode()` functions.
- Testing lossless text reconstruction, including Turkish characters and emojis.
- Comparing tokenization behavior with OpenAI's `cl100k_base`.
- Investigating how GPT-4's regex-based pre-tokenization behaves with Turkish suffixes and apostrophes.

## Tech Stack

- **Python**
- **PyTorch**
- **NumPy**
- **Matplotlib**
- **Graphviz**
- **tiktoken**
- **regex**

## Repository Structure

The repository is organized chronologically, with each week's exercises, implementations, datasets, and experiment outputs kept in its respective folder.

```text
gpt_from_scratch-yz50/
│
├── week1.ipynb
├── week2/
├── week3/
├── week4/
├── week5/
├── week6/
├── week7/
├── week8/
└── week9/
```

## Learning Philosophy

The focus throughout this project was not simply to use existing machine learning libraries, but to understand the mechanisms behind them.

Where possible, core concepts were implemented manually before moving to higher-level PyTorch abstractions. Experiments were used to investigate model behavior, compare architectures, and understand the trade-offs involved in language modeling.

**From a single neuron to GPT — understanding the building blocks behind modern language models.**
