import json
from typing import NamedTuple

import torch


class Response(NamedTuple):
    student: int
    exercise: int
    concepts: tuple
    score: float


def parse_response(student_id, log, nodes):
    student = student_id - 1
    exercise = log["exer_id"] - 1
    concepts = tuple(dict.fromkeys(k - 1 for k in log["knowledge_code"]))
    score = log["score"]
    if not 0 <= student < nodes["stu"] or not 0 <= exercise < nodes["exer"]:
        raise ValueError(f"Response IDs outside the dataset vocabulary: {student_id}, {exercise + 1}")
    if not concepts or min(concepts) < 0 or max(concepts) >= nodes["k"]:
        raise ValueError(f"Invalid knowledge_code for exercise {exercise + 1}: {log['knowledge_code']}")
    if score not in (0, 1):
        raise ValueError(f"Expected a binary response, got {score}")
    return Response(student, exercise, concepts, score)


def read_train(directory, nodes):
    with (directory / "train_set.json").open() as stream:
        return [parse_response(row["user_id"], row, nodes) for row in json.load(stream)]


def read_test(directory, nodes):
    with (directory / "test_set.json").open() as stream:
        for student in json.load(stream):
            yield [parse_response(student["user_id"], log, nodes) for log in student["logs"]]


class Batch:
    def __init__(self, responses, device):
        students = torch.tensor([row.student for row in responses])
        exercises = torch.tensor([row.exercise for row in responses])
        student_ids, student_index = students.unique(return_inverse=True)
        exercise_ids, exercise_index = exercises.unique(return_inverse=True)
        self.seeds = {"stu": student_ids, "exer": exercise_ids}
        self.student_index = student_index.to(device)
        self.exercise_index = exercise_index.to(device)
        self.labels = torch.tensor([row.score for row in responses], dtype=torch.float32, device=device)
        self.concept_counts = torch.tensor([len(row.concepts) for row in responses], device=device)
        self.concept_rows = torch.arange(len(responses), device=device).repeat_interleave(self.concept_counts)
        self.concept_ids = torch.tensor([k for row in responses for k in row.concepts], device=device)
