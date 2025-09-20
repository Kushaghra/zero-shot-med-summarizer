import evaluate

def evaluate_summaries(gold_summaries, model_summaries):
    rouge = evaluate.load("rouge")
    results = rouge.compute(predictions=model_summaries, references=gold_summaries)
    return results