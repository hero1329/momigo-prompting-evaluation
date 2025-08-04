from typing import List, Dict, Optional
from prompt_optimizer.rag import query_rag
from openai import OpenAI
from pydantic import BaseModel
from tqdm import tqdm
from rich import print as rprint
from rich.console import Console
import os
import json

client = OpenAI()
console = Console()

MAX_EVALUATION_EXAMPLES: Optional[int] = None  #

current_dir = os.path.dirname(__file__)
file_path = os.path.join(current_dir, "data", "input", "WELLCOME_PRENATAL.json")
prompt_path = os.path.join(current_dir, "data", "input", "WELLCOME_PRENATAL.md")

with open(file_path, "r", encoding="utf-8") as f:
    evaluation_items = json.load(f)

# Đọc nội dung file Markdown
with open(prompt_path, "r", encoding="utf-8") as f:
    START_PROMPT = f.read()

class FactEvaluation(BaseModel):
    fact: str
    passed: bool
    reason: str


class ResponseEvaluation(BaseModel):
    fact_evaluations: List[FactEvaluation]


def evaluate_single_fact(question: str, response: str, fact: str) -> FactEvaluation:
    prompt = f"""Bạn là một người đánh giá đang kiểm tra xem một thông tin cụ thể có xuất hiện trong câu trả lời hay không.

Câu hỏi: {question}

Thông tin cần kiểm tra: {fact}

Câu trả lời cần đánh giá:
{response}

Xác định xem thông tin cụ thể này có xuất hiện trong câu trả lời hay không. Cân nhắc cả những đề cập rõ ràng và bao phủ ngầm.
Hãy đưa ra lý do rõ ràng cho quyết định của bạn.
"""

    result = client.responses.parse(
        model="gpt-4.1-nano",
        input=[
            {
                "role": "system",
                "content": "Đánh giá xem thông tin cụ thể có xuất hiện trong câu trả lời hay không.",
            },
            {"role": "user", "content": prompt},
        ],
        text_format=FactEvaluation,
    )

    return result.output_parsed


def evaluate_single_response(
    question: str, response: str, required_facts: List[str]
) -> ResponseEvaluation:
    fact_evaluations = []
    passed_count = 0

    for fact in required_facts:
        evaluation = evaluate_single_fact(question, response, fact)
        fact_evaluations.append(evaluation)
        if evaluation.passed:
            passed_count += 1

    return ResponseEvaluation(fact_evaluations=fact_evaluations)


def process_and_evaluate_single_question(
    prompt_template: str, item: Dict
) -> Dict[str, any]:
    question = item["question"]
    response = query_rag(prompt_template, question)

    evaluation = evaluate_single_response(question, response, item["required_facts"])
    passed_count = sum(1 for eval in evaluation.fact_evaluations if eval.passed)

    return {
        "question": question,
        "response": response,
        "score": passed_count / len(item["required_facts"]),
        "fact_evaluations": [eval.model_dump() for eval in evaluation.fact_evaluations],
    }


def evaluate(prompt_template: str):
    rprint(
        f"[bold blue]🔍[/bold blue] [bold green]Evaluating prompt:[/bold green] [yellow]{prompt_template}[/yellow]"
    )

    total_passed = 0
    total_facts = 0
    evaluated_responses = []
    failure_reasons = []

    items_to_evaluate = (
        evaluation_items[:MAX_EVALUATION_EXAMPLES]
        if MAX_EVALUATION_EXAMPLES
        else evaluation_items
    )

    with tqdm(
        total=len(items_to_evaluate),
        desc="Progress",
        position=0,
        colour="green",
        bar_format="{desc}: {percentage:3.0f}%|{bar:30}| {n_fmt}/{total_fmt}",
    ) as pbar_questions:
        with tqdm(
            total=0,
            desc="Current Score",
            position=1,
            bar_format="{desc}: {n_fmt}/{total_fmt} {postfix}",
        ) as pbar_facts:
            with tqdm(
                total=0,
                desc="Current Question:",
                position=2,
                bar_format="{desc}",
                postfix="",
            ) as pbar_question:
                for item in items_to_evaluate:
                    result = process_and_evaluate_single_question(prompt_template, item)
                    evaluated_responses.append(result)

                    passed_count = sum(
                        1 for eval in result["fact_evaluations"] if eval["passed"]
                    )
                    total_passed += passed_count
                    total_facts += len(item["required_facts"])

                    for eval in result["fact_evaluations"]:
                        if not eval["passed"]:
                            failure_reasons.append(
                                {
                                    "question": item["question"],
                                    "fact": eval["fact"],
                                    "reason": eval["reason"],
                                }
                            )

                    pbar_questions.update(1)
                    pbar_facts.total = total_facts
                    pbar_facts.n = total_passed
                    pbar_facts.set_postfix_str(f"({total_passed/total_facts:.2f})")
                    pbar_question.set_description_str(
                        f"Current Question: {item['question']}"
                    )
                    pbar_facts.refresh()
                    pbar_question.refresh()

    total_score = sum(result["score"] for result in evaluated_responses) / len(
        evaluated_responses
    )

    return total_score, failure_reasons


def run():
    prompt_template = START_PROMPT
    total_score, failure_reasons = evaluate(prompt_template)
    print(f"\nOverall Score: {total_score:.2f}")

    if failure_reasons:
        print("\nAnalyzing failure patterns...")
        failure_summary = client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[
                {
                    "role": "system",
                    "content": "Phân tích các lý do thất bại sau đây và cung cấp bản tóm tắt ngắn gọn về các mẫu và vấn đề chính.",
                },
                {
                    "role": "user",
                    "content": f"Dưới đây là các lý do thất bại:\n{str(failure_reasons)}",
                },
            ],
        )
        print("\nFailure Analysis:")
        print(failure_summary.choices[0].message.content)
