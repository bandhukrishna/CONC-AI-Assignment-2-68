import torch
import time
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import difflib
import re

def load_llm():
    """
    Loads the tokenizer and model for local inference.
    """
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    
    print("Loading model...")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    
    return model, tokenizer

def get_answer(model, tokenizer, question: str) -> str:
    """
    Generates an answer from the local LLM.
    """
    input_ids = tokenizer(question, return_tensors="pt").input_ids
    outputs = model.generate(input_ids, max_new_tokens=50)
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def normalize_text(text: str) -> str:
    """
    Normalizes text for comparison by removing non-alphanumeric characters
    and converting to lowercase.
    """
    text = re.sub(r'[^\w\s]', '', text)
    return text.lower().strip()

def calculate_accuracy(true_answer: str, generated_answer: str) -> float:
    """
    Calculates a simple text-based accuracy score.
    
    This function compares the normalized text of the true answer and the
    generated answer. It is a simple metric and may not be perfect for
    all cases, especially for numerical answers where minor differences
    matter.
    """
    true_norm = normalize_text(true_answer)
    generated_norm = normalize_text(generated_answer)
    
    # Using a simple ratio of matching sequence
    s = difflib.SequenceMatcher(None, true_norm, generated_norm)
    return s.ratio()

def print_results_table(results):
    """
    Prints the results in a formatted table.
    """
    print("\n" + "=" * 80)
    print(" " * 30 + "Performance Results")
    print("=" * 80)
    
    # Print header
    print(f"{'Question':<50} | {'Inference Speed (s)':<20} | {'Accuracy Score':<15}")
    print("-" * 50 + "+" + "-" * 22 + "+" + "-" * 17)
    
    # Print data rows
    for r in results:
        print(f"{r['question']:<50} | {r['inference_time']:.4f} | {r['accuracy_score']:.4f}")
    
    print("=" * 80)

if __name__ == "__main__":
    # Check for required libraries
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    except ImportError:
        print("Required libraries 'torch' and 'transformers' are not installed.")
        print("Please run the following commands to install them:")
        print("pip install torch")
        print("pip install transformers")
        exit()

    # Define the QA pairs
    qa_pairs = [
        {
            "question": "What was consolidated PAT of HDFC Bank in FY2024-25?",
            "answer": "17,830 crore"
        },
        {
            "question": "What were HDFC Bank’s total deposits as on March 31, 2025?",
            "answer": "25,27,900 crore"
        },
        {
            "question": "What were total advances of HDFC Bank as on March 31, 2025?",
            "answer": "27,73,500 crore"
        },
        {
            "question": "What is the Employee Stock Option in Mar '25?",
            "answer": "₹3,805.19 Cr"
        },
        {
            "question": "What is the Reserves in Mar '25?",
            "answer": "₹517,218.98 Cr"
        },
        {
            "question": "What is the Deposits in Mar '25?",
            "answer": "₹2,710,898.23 Cr"
        },
        {
            "question": "What is the Borrowings in Mar '25?",
            "answer": "₹634,605.57 Cr"
        },
        {
            "question": "What is the Total Debt in Mar '25?",
            "answer": "₹3,345,503.80 Cr"
        },
        {
            "question": "What is the Minority Interest in Mar '25?",
            "answer": "₹16,359.04 Cr"
        },
        {
            "question": "What is the Policy Holders Funds in Mar '25?",
            "answer": "₹320,601.53 Cr"
        },
        {
            "question": "What is the Other Liabilities & Provisions in Mar '25?",
            "answer": "₹188,163.66 Cr"
        },
        {
            "question": "What is the Total Liabilities in Mar '25?",
            "answer": "₹4,392,417.42 Cr"
        },
        {
            "question": "What is the Cash & Balances with RBI in Mar '25?",
            "answer": "₹144,390.25 Cr"
        }
    ]

    # Load the model and tokenizer once
    model, tokenizer = load_llm()
    print("-" * 20)

    results = []
    total_inference_time = 0
    total_accuracy_score = 0
    num_questions = len(qa_pairs)

    for qa_pair in qa_pairs:
        question = qa_pair["question"]
        true_answer = qa_pair["answer"]
        
        # Measure the time before inference
        start_time = time.perf_counter()
        
        # Get the generated answer
        generated_answer = get_answer(model, tokenizer, question)
        
        # Measure the time after inference
        end_time = time.perf_counter()
        
        # Calculate inference time
        inference_time = end_time - start_time
        total_inference_time += inference_time
        
        # Calculate accuracy
        accuracy_score = calculate_accuracy(true_answer, generated_answer)
        total_accuracy_score += accuracy_score
        
        results.append({
            "question": question[:47] + "..." if len(question) > 50 else question,
            "inference_time": inference_time,
            "accuracy_score": accuracy_score,
        })
        
    print_results_table(results)

    # Print summary statistics
    avg_inference_time = total_inference_time / num_questions
    avg_accuracy = total_accuracy_score / num_questions
    print("--- Summary ---")
    print(f"Average Inference Speed: {avg_inference_time:.4f} seconds per question")
    print(f"Average Accuracy Score: {avg_accuracy:.4f}")
