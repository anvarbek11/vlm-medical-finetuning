import io
import base64
import logging
import re
from collections import defaultdict

from PIL import Image
Image.MAX_IMAGE_PIXELS = None

from lmms_eval.tasks.shared_utils import extract_choice_letter_robust

eval_logger = logging.getLogger("lmms-eval")


def gmai_doc_to_visual(doc):
    image_data = base64.b64decode(doc['image'])
    image = Image.open(io.BytesIO(image_data))
    image = image.convert("RGB")
    return [image]

def gmai_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = doc["question"].strip()
    question = question + "\nOptions:"
    dict_opt = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E"}
    for item in dict_opt:
        if doc.get(item):
            question = question + "\n" + f"{dict_opt[item]}: " + doc[item]
    if lmms_eval_specific_kwargs:
        if "pre_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["pre_prompt"] != "":
            question = f"{lmms_eval_specific_kwargs['pre_prompt']}{question}"
        if "post_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["post_prompt"] != "":
            question = f"{question}{lmms_eval_specific_kwargs['post_prompt']}"
    return question

def gmai_process_results(doc, results):
    """Process model output and compare to ground truth using robust parser."""
    pred = results[0] if results else ""
    gt = doc["answer"].upper().strip().replace(".", "")
    pred_ans = extract_choice_letter_robust(pred, "ABCDE")
    score = 1.0 if (pred_ans and pred_ans == gt) else 0.0
    return {"accuracy": {"question_id": doc['index'], "score": score}}


def gmai_aggregate_results(results):
    if not results:
        return 0
    question2scores = defaultdict(list)
    for result in results:
        qid = result.get("question_id")
        score = result.get("score", 0.0)
        if qid is not None:
            question2scores[qid].append(score)
    total_score = sum(sum(scores) for scores in question2scores.values())
    total_items = sum(len(scores) for scores in question2scores.values())
    accuracy = (total_score / total_items) * 100.0 if total_items > 0 else 0.0
    eval_logger.info(f"GMAI Accuracy: {accuracy:.2f}%")
    return accuracy
