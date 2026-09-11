with open("eval_E1.py", "r") as f:
    text = f.read()

text = text.replace("metrics['acc']", "metrics['accuracy']")
text = text.replace("metrics['prec']", "metrics['precision']")
text = text.replace("metrics['rec']", "metrics['recall']")
text = text.replace("metrics['f1']", "metrics['f1_score']")

with open("eval_E1.py", "w") as f:
    f.write(text)
