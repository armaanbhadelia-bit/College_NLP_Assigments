import random
import sys
from collections import defaultdict, Counter

def split_massive_corpus(filepath):
    print("Pass 1: Counting lines for randomized splits...")
    with open(filepath, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
        
    if total_lines < 1000000:
        print(f"Warning: Corpus has {total_lines} lines, assignment requires at least 1,000,000.")

    # Shuffle line numbers rather than full text strings to save memory
    indices = list(range(total_lines))
    random.shuffle(indices)
    
    test_idx = set(indices[:1000])
    dev_idx = set(indices[1000:2000])
    
    train, dev, test = [], [], []
    
    print("Pass 2: Routing sentences into Train, Dev, and Test sets...")
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            # Strip newline characters but keep Gujarati text intact
            clean_line = line.strip() 
            if i in test_idx:
                test.append(clean_line)
            elif i in dev_idx:
                dev.append(clean_line)
            else:
                train.append(clean_line)
                
    return train, dev, test

class LaplaceLanguageModel:
    def __init__(self, n):
        self.n = n
        self.ngram_counts = defaultdict(Counter)
        self.context_counts = Counter()
        self.vocab = set()
        
    def train(self, data):
        for sentence in data:
            tokens = sentence.split()
            self.vocab.update(tokens)
            
            # Pad sequences with start/end markers for context tracking
            if self.n > 1:
                tokens = ['<s>'] * (self.n - 1) + tokens + ['</s>']
                
            for i in range(len(tokens) - self.n + 1):
                ngram = tuple(tokens[i:i+self.n])
                context = tuple(tokens[i:i+self.n-1])
                target_word = ngram[-1]
                
                if self.n == 1:
                    self.ngram_counts[()][target_word] += 1
                    self.context_counts[()] += 1
                else:
                    self.ngram_counts[context][target_word] += 1
                    self.context_counts[context] += 1
                    
        self.vocab_size = len(self.vocab)
        
    def get_probability(self, context, word):
        count_ngram = self.ngram_counts[context][word]
        count_context = self.context_counts[context]
        # Add-One (Laplace) Smoothing Formula
        return (count_ngram + 1) / (count_context + self.vocab_size)

if __name__ == "__main__":
    # Replace with your actual file name
    file_path = "tokenized_guj.txt" 
    
    train_data, dev_data, test_data = split_massive_corpus(file_path)
    print(f"Data Split Success -> Train: {len(train_data)} | Dev: {len(dev_data)} | Test: {len(test_data)}\n")
    
    models = {}
    model_names = {1: "Unigram", 2: "Bigram", 3: "Trigram", 4: "Quadrigram"}
    
    # Train all 4 models sequentially 
    for n in [1, 2, 3, 4]:
        print(f"Training {model_names[n]} model...")
        model = LaplaceLanguageModel(n)
        model.train(train_data)
        models[n] = model
        print(f"[{model_names[n]}] Vocabulary Size: {model.vocab_size}")
        print(f"[{model_names[n]}] Total unique contexts stored: {len(model.context_counts)}\n")